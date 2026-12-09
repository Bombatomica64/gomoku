"""Train the learned evaluation (see src/nn.rs for the architecture).

    python train.py train samples.bin net.bin [--epochs 8] [--scale 1000]
    python train.py check samples.bin net.bin   # compare with Rust's samples.bin.eval
    python train.py score samples.bin net.bin --teacher t.npy   # validation metrics of a net

Distillation: with `--teacher t.npy` (from distill.py, one row per sample,
one column per teacher network) the target is
alpha * mean(teacher columns) + (1 - alpha) * game result.

Region pooling (`--regions K`, written as GMN4): besides the global sum, the
clipped cell vectors are summed over a 3x3 grid of board regions (rows and
columns 0-5, 6-12, 13-18); each region sum goes through a K-wide layer shared
by the regions of its type (corner, edge, centre), clipped to [0, 1], and the
9 K outputs join the global sum at the input of the hidden layer.

samples.bin comes from `Gomoku --dumpnn` (record layout in src/tune.rs).
"""

import argparse
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 32
Q = 256
SIDE = 46
VIEW_ROWS = 3 * SIDE * SIDE
ROWS = 2 * VIEW_ROWS
CAPS = 10
POOL_DIV = 32.0
REC = np.dtype([("cells", "u1", 361), ("caps", "u1", 2), ("score", "<i4"), ("res", "u1"), ("game", "<u4")])
assert REC.itemsize == 372
MATE_BOUND = 1_000_000 - 1000

# Direction vectors (dx, dy), same order as DIR in src/board.rs:
# +x, +y, +x+y, -x+y.
DIRS = [(1, 0), (0, 1), (1, 1), (-1, 1)]


def band(i):
    return 0 if i < 6 else (1 if i < 13 else 2)


# Region of cell y * 19 + x, and the type of each region (0 corner, 1 edge, 2 centre).
REGION = [band(y) * 3 + band(x) for y in range(19) for x in range(19)]
REGION_TYPE = [0, 1, 0, 1, 2, 1, 0, 1, 0]


def slot(i):
    return i + 4 if i < 0 else i + 3


def side_view(key, own, slots):
    """Same as side_view in src/nn.rs."""
    bits = 0
    for k, sl in enumerate(slots):
        v = (key >> (2 * sl)) & 3
        if v == own:
            bits |= 1 << k
        elif v != 0:
            return 2 * ((1 << k) - 1) + 2 * bits + (1 if v == 3 else 0)
    return 30 + bits


def view_table(own):
    return np.array(
        [side_view(k, own, (3, 2, 1, 0)) * SIDE + side_view(k, own, (4, 5, 6, 7)) for k in range(65536)],
        dtype=np.int64,
    )


VIEWS = None


def views(device):
    global VIEWS
    if VIEWS is None:
        VIEWS = [torch.from_numpy(view_table(o)).to(device) for o in (1, 2)]
    return VIEWS


def indices(cells):
    """cells: (B, 19, 19) long, 0 empty / 1 own / 2 opponent, [y][x].
    Returns (B, 361, 8) table rows (4 directions x own/opponent view), exactly
    as Net::cell_vector in Rust."""
    b = cells.shape[0]
    pad = torch.full((b, 27, 27), 3, dtype=torch.long, device=cells.device)
    pad[:, 4:23, 4:23] = cells
    keys = []
    for dx, dy in DIRS:
        k = torch.zeros((b, 19, 19), dtype=torch.long, device=cells.device)
        for i in (-4, -3, -2, -1, 1, 2, 3, 4):
            v = pad[:, 4 + i * dy : 23 + i * dy, 4 + i * dx : 23 + i * dx]
            k |= v << (2 * slot(i))
        keys.append(k)
    keys = torch.stack(keys, dim=-1)  # B, 19, 19, 4
    own_v, opp_v = views(cells.device)
    c = cells.unsqueeze(-1)
    # Cell content relative to the viewer: 0 empty, 1 viewer's stone, 2 other.
    rel_opp = torch.where(c == 0, c, 3 - c)
    own = c * SIDE * SIDE + own_v[keys]
    opp = VIEW_ROWS + rel_opp * SIDE * SIDE + opp_v[keys]
    return torch.cat([own, opp], dim=-1).reshape(b, 361, 8)


class Net(nn.Module):
    def __init__(self, h=32, k=0):
        super().__init__()
        self.k = k
        # Sums the 8 rows of each cell without materialising them.
        self.e = nn.EmbeddingBag(ROWS, D, mode="sum")
        nn.init.normal_(self.e.weight, 0.0, 0.02)
        self.cell_bias = nn.Parameter(torch.full((D,), 0.25))
        if k:
            self.rw = nn.Parameter(torch.randn(3, k, D) * (0.5 / D**0.5))
            self.rb = nn.Parameter(torch.full((3, k), 0.1))
            onehot = torch.zeros(9, 361)
            onehot[torch.tensor(REGION), torch.arange(361)] = 1.0
            self.register_buffer("rmat", onehot)
            self.register_buffer("rtype", torch.tensor(REGION_TYPE))
        self.l1 = nn.Linear(D + 9 * k + CAPS, h)
        self.l2 = nn.Linear(h, 1)

    def forward(self, idx, caps):
        b = idx.shape[0]
        f = self.e(idx.reshape(b * 361, -1)).view(b, 361, D) + self.cell_bias
        g = f.clamp(0.0, 1.0)
        # Sum over cells / POOL_DIV, as in nn.rs (a threat lives on a few cells).
        a = g.sum(dim=1) / POOL_DIV  # B, D
        if self.k:
            reg = torch.einsum("rc,bcd->brd", self.rmat, g) / POOL_DIV  # B, 9, D
            y = torch.einsum("brd,rkd->brk", reg, self.rw[self.rtype]) + self.rb[self.rtype]
            x = torch.cat([a, y.clamp(0.0, 1.0).reshape(b, 9 * self.k), caps], dim=1)
        else:
            x = torch.cat([a, caps], dim=1)
        h = self.l1(x).clamp(0.0, 1.0)
        return self.l2(h).squeeze(1)


def caps_onehot(caps):
    """caps: (B, 2) uint8 -> (B, 10) one-hot of own and opponent pairs (capped at 4)."""
    c = caps.long().clamp(max=4)
    out = torch.zeros((caps.shape[0], CAPS), device=caps.device)
    out.scatter_(1, c[:, :1], 1.0)
    out.scatter_(1, c[:, 1:] + 5, 1.0)
    return out


def targets(score, res, scale, lam):
    s = score.float()
    p_search = torch.sigmoid(s / scale)
    p_search = torch.where(s > MATE_BOUND, torch.ones_like(p_search), p_search)
    p_search = torch.where(s < -MATE_BOUND, torch.zeros_like(p_search), p_search)
    return lam * p_search + (1.0 - lam) * res.float() / 2.0


def augment(cells):
    """Random symmetry of the square (same one for the whole batch)."""
    k = int(torch.randint(0, 4, (1,)))
    cells = torch.rot90(cells, k, dims=(1, 2))
    if torch.rand(1).item() < 0.5:
        cells = torch.flip(cells, dims=(2,))
    return cells


def batches(data, ids, bs, device, shuffle, teacher=None):
    """Batches of (cells, caps, score, res, teacher probability or None)."""
    order = np.random.permutation(ids) if shuffle else ids
    for i in range(0, len(order), bs):
        sel = np.sort(order[i : i + bs])
        chunk = data[sel]
        cells = torch.from_numpy(chunk["cells"].astype(np.int64)).to(device).view(-1, 19, 19)
        caps = torch.from_numpy(chunk["caps"].copy()).to(device)
        score = torch.from_numpy(chunk["score"].astype(np.int64)).to(device)
        res = torch.from_numpy(chunk["res"].astype(np.int64)).to(device)
        tp = None if teacher is None else torch.from_numpy(teacher[sel]).to(device)
        yield cells, caps, score, res, tp


def train_target(score, res, tp, args):
    if tp is None:
        return targets(score, res, args.scale, args.lam)
    return args.alpha * tp + (1.0 - args.alpha) * res.float() / 2.0


def evaluate(model, data, ids, args, device, teacher=None):
    """Validation BCE against the training target; with a teacher also returns
    BCE against the old blend (search score + result), the game result and the
    teacher, as a dict."""
    model.eval()
    tot = {"target": 0.0, "blend": 0.0, "result": 0.0, "teacher": 0.0}
    n = 0
    bce = lambda logit, t: F.binary_cross_entropy_with_logits(logit, t, reduction="sum").item()
    with torch.no_grad():
        for cells, caps, score, res, tp in batches(data, ids, 2048, device, False, teacher):
            logit = model(indices(cells), caps_onehot(caps))
            tot["target"] += bce(logit, train_target(score, res, tp, args))
            tot["blend"] += bce(logit, targets(score, res, args.scale, args.lam))
            tot["result"] += bce(logit, res.float() / 2.0)
            if tp is not None:
                tot["teacher"] += bce(logit, tp)
            n += len(res)
    model.train()
    return {k: v / max(n, 1) for k, v in tot.items()}


def fmt(m):
    return f"target {m['target']:.5f} (blend {m['blend']:.5f}, result {m['result']:.5f}, teacher {m['teacher']:.5f})"


def load_teacher(args, n):
    if not args.teacher:
        return None
    t = np.load(args.teacher)
    assert len(t) == n, f"teacher has {len(t)} rows, samples {n}"
    return t.reshape(n, -1).mean(axis=1).astype(np.float32)


def export(model, path, scale):
    """GMN2, or GMN4 with region pooling (layouts in src/nn.rs)."""
    m = model
    with open(path, "wb") as f:
        f.write(b"GMN4" if m.k else b"GMN2")
        f.write(struct.pack("<IIf", D, m.l1.out_features, scale))
        if m.k:
            f.write(struct.pack("<I", m.k))
        e = torch.round(m.e.weight.detach() * Q).clamp(-32768, 32767).to(torch.int16).cpu().numpy()
        f.write(e.astype("<i2").tobytes())
        cb = torch.round(m.cell_bias.detach() * Q).clamp(-32768, 32767).to(torch.int16).cpu().numpy()
        f.write(cb.astype("<i2").tobytes())
        if m.k:
            f.write(m.rw.detach().cpu().numpy().astype("<f4").tobytes())
            f.write(m.rb.detach().cpu().numpy().astype("<f4").tobytes())
        f.write(m.l1.weight.detach().cpu().numpy().astype("<f4").tobytes())
        f.write(m.l1.bias.detach().cpu().numpy().astype("<f4").tobytes())
        f.write(m.l2.weight.detach().cpu().numpy().reshape(-1).astype("<f4").tobytes())
        f.write(m.l2.bias.detach().cpu().numpy().astype("<f4").tobytes())


def load(path, device):
    b = open(path, "rb").read()
    assert b[:4] in (b"GMN2", b"GMN4"), f"{path}: bad magic"
    d, h, scale = struct.unpack("<IIf", b[4:16])
    assert d == D
    at = 16
    k = 0
    if b[:4] == b"GMN4":
        (k,) = struct.unpack("<I", b[16:20])
        at = 20
    m = Net(h, k).to(device)

    def take(n, dt):
        nonlocal at
        a = np.frombuffer(b, dtype=dt, count=n, offset=at)
        at += a.nbytes
        return torch.from_numpy(a.astype(np.float32)).to(device)

    with torch.no_grad():
        m.e.weight.copy_(take(ROWS * D, "<i2").view(ROWS, D) / Q)
        m.cell_bias.copy_(take(D, "<i2") / Q)
        if k:
            m.rw.copy_(take(3 * k * D, "<f4").view(3, k, D))
            m.rb.copy_(take(3 * k, "<f4").view(3, k))
        n_in = D + 9 * k + CAPS
        m.l1.weight.copy_(take(h * n_in, "<f4").view(h, n_in))
        m.l1.bias.copy_(take(h, "<f4"))
        m.l2.weight.copy_(take(h, "<f4").view(1, h))
        m.l2.bias.copy_(take(1, "<f4"))
    assert at == len(b), f"{path}: {len(b) - at} trailing bytes"
    return m, scale


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.memmap(args.samples, dtype=REC, mode="r")
    games = data["game"]  # opening key: games sharing an opening stay on one side
    test = np.nonzero(games % 20 == 0)[0]
    tr = np.nonzero(games % 20 != 0)[0]
    teacher = load_teacher(args, len(data))
    print(f"{len(data)} positions, {len(tr)} train / {len(test)} validation, device {device}, hidden {args.hidden}"
          + (f", teacher {args.teacher} alpha {args.alpha}" if teacher is not None else "")
          + (f", regions {args.regions}" if args.regions else ""), flush=True)
    model = Net(args.hidden, args.regions).to(device)
    head = list(model.l1.parameters()) + list(model.l2.parameters()) + [model.cell_bias]
    if args.regions:
        head += [model.rw, model.rb]
    opt = torch.optim.AdamW(
        [{"params": [model.e.weight], "weight_decay": 1e-4}, {"params": head, "weight_decay": 0.0}], lr=args.lr
    )
    steps = args.epochs * ((len(tr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    best = None
    for ep in range(args.epochs):
        t0 = time.time()
        tot, n = 0.0, 0
        for cells, caps, score, res, tp in batches(data, tr, args.batch, device, True, teacher):
            cells = augment(cells)
            logit = model(indices(cells), caps_onehot(caps))
            t = train_target(score, res, tp, args)
            loss = F.binary_cross_entropy_with_logits(logit, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(t)
            n += len(t)
        m = evaluate(model, data, test, args, device, teacher)
        print(f"epoch {ep + 1}: train {tot / n:.5f} | validation {fmt(m)} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or m["target"] < best:
            best = m["target"]
            export(model, args.net, args.scale)
    q, _ = load(args.net, device)
    print(f"best validation {best:.5f}; after quantization {fmt(evaluate(q, data, test, args, device, teacher))} -> {args.net}")


def score(args):
    """Validation metrics of an existing network on these samples."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.memmap(args.samples, dtype=REC, mode="r")
    test = np.nonzero(data["game"] % 20 == 0)[0]
    teacher = load_teacher(args, len(data))
    model, _ = load(args.net, device)
    print(f"{args.net} on {len(test)} validation positions: {fmt(evaluate(model, data, test, args, device, teacher))}")


def check(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.memmap(args.samples, dtype=REC, mode="r")
    rust = np.fromfile(args.samples + ".eval", dtype="<f4")
    n = min(len(rust), 4096)
    model, _ = load(args.net, device)
    model.eval()
    with torch.no_grad():
        out = []
        for cells, caps, _, _, _ in batches(data, np.arange(n), 1024, device, False):
            out.append(model(indices(cells), caps_onehot(caps)).cpu().numpy())
    py = np.concatenate(out)
    diff = np.abs(py - rust[:n])
    print(f"{n} positions: max |python - rust| = {diff.max():.2e}, mean {diff.mean():.2e}")
    sys.exit(0 if diff.max() < 1e-3 else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "check", "score"])
    ap.add_argument("samples")
    ap.add_argument("net")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--scale", type=float, default=1850.0, help="eval units per logit (Texel K of the engine that made the data)")
    ap.add_argument("--lam", type=float, default=0.75, help="weight of the search score vs the game result")
    ap.add_argument("--teacher", help="distill.py teacher.npy: train on the teacher's win probability")
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the teacher vs the game result")
    ap.add_argument("--regions", type=int, default=0, help="region pooling: K outputs per 3x3-grid region (GMN4)")
    a = ap.parse_args()
    {"train": train, "check": check, "score": score}[a.mode](a)
