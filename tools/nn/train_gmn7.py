"""Train, bake and check GMN7 networks (see src/nn/gmn7.rs for the engine side).

    python train_gmn7.py train  samples.bin net.bin --teacher t.npy [--d 64 --regions 32 --hidden 128 --h2 32]
    python train_gmn7.py export net.bin.pt net.bin       # bake a checkpoint into a GMN7 file
    python train_gmn7.py init   net.bin [--d 64 ...]     # untrained (random) network, for tests and benchmarks
    python train_gmn7.py check  samples.bin net.bin      # compare with Rust's samples.bin.eval
    python train_gmn7.py score  samples.bin net.bin --teacher t.npy   # validation metrics (.bin baked or .pt float)

Architecture (Rapfi's "mapping" idea, on our Subject-rules data):

- Every cell and direction has an 11-cell line (offsets -5..5 along the
  direction, the cell itself included). Each cell is empty / own / opponent /
  off the board. Its code is Rapfi's border-aware base-3 code (442503 codes,
  397488 reachable), the same in Rust.
- Training: a 1D convolutional "mapping" net reads the 11 cells (one-hot, 4
  states) and outputs D values. There are two of them, one for the horizontal
  and vertical lines and one for the diagonals. Each batch only evaluates the
  distinct lines it contains (torch.unique), so every line shape seen in the
  data shares the conv weights: no sparse table rows to learn.
- Per cell: bias + the 4 line vectors, clipped to [0, 1]; summed over the
  board and over a 3x3 grid of regions (divided by 32); each region sum goes
  through a K-wide layer shared by regions of the same type (corner, edge,
  centre), clipped; with the captured-pair one-hots this feeds H1 (clipped)
  -> H2 (clipped, optional) -> 1 logit. Target and loss as in train.py.
- Export ("baking"): the mapping nets are run once on all 397488 reachable
  lines and written as two int16 tables (Q = 256), clamped so that no cell
  sum can leave the int16 range. The engine then needs 4 table rows per cell
  and updates them incrementally. `check` / `score` / the final validation
  line of `train` use the baked integer tables, exactly as the engine does.

samples.bin comes from `Gomoku --dumpnn` (record layout in src/tune.rs); with
GOMOKU_NN=net.bin, --dumpnn also writes the engine's logits to samples.bin.eval.
"""

import argparse
import math
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SHAPES = 442503
REACHABLE = 397488
Q = 256
CAPS = 10
POOL_DIV = 32.0
MAGIC = b"GMN7"
REC = np.dtype([("cells", "u1", 361), ("caps", "u1", 2), ("score", "<i4"), ("res", "u1"), ("game", "<u4")])
assert REC.itemsize == 372
MATE_BOUND = 1_000_000 - 1000

# (dx, dy) of each direction, same order as DIR in src/board.rs: +x, +y, +x+y, -x+y.
# Directions 0 and 1 use table 0, the diagonals table 1.
DIRS = [(1, 0), (0, 1), (1, 1), (-1, 1)]


def band(i):
    return 0 if i < 6 else (1 if i < 13 else 2)


REGION = [band(y) * 3 + band(x) for y in range(19) for x in range(19)]
REGION_TYPE = [0, 1, 0, 1, 2, 1, 0, 1, 0]


# ----------------------------------------------------------------- line codes


def border_code(left, right):
    """Rapfi's code of an empty line with `left` / `right` on-board cells
    before / after the centre (capped at 5); same as border_code in gmn7.rs."""
    half, length = 5, 11
    if left == half and right == half:
        return 0
    if right == half:
        code = 2 * 3**length
        for i in range(1, half - left):
            code += 3 ** (length - i)
        return code
    code = 3**length
    left_dist, right_dist = half - left, half - right
    right_twos = min(left_dist, right_dist)
    left_twos = min(left_dist, right_dist - 1)
    for i in range(right_twos):
        code += 2 * 3**i
    for i in range(left_twos):
        code += 2 * 3 ** (length - 1 - i)
    for i in range(right_twos, right_dist - 1):
        code += 3**i
    for i in range(left_twos, left_dist - 1):
        code += 3 ** (length - 1 - i)
    return code


def geometry():
    """BASE (19, 19, 4): border code of every cell and direction."""
    base = np.zeros((19, 19, 4), dtype=np.int64)
    for y in range(19):
        for x in range(19):
            for d, (dx, dy) in enumerate(DIRS):
                def steps(sx, sy):
                    k = 0
                    while k < 5 and 0 <= x + (k + 1) * sx < 19 and 0 <= y + (k + 1) * sy < 19:
                        k += 1
                    return k

                base[y, x, d] = border_code(steps(-dx, -dy), steps(dx, dy))
    return base


def line_table():
    """LINES (SHAPES, 11) uint8: the cells of each code at offsets -5..5
    (0 empty, 1 own, 2 opponent, 3 off the board; unreachable codes all 3),
    and the sorted reachable codes."""
    lines = np.full((SHAPES, 11), 3, dtype=np.uint8)
    seen = np.zeros(SHAPES, dtype=bool)
    for left in range(6):
        for right in range(6):
            offs = list(range(-left, right + 1))
            m = np.arange(3 ** len(offs), dtype=np.int64)
            code = np.full(len(m), border_code(left, right), dtype=np.int64)
            digits = []
            for k, o in enumerate(offs):
                dg = (m // 3**k) % 3
                digits.append(dg)
                code += dg * 3 ** (5 - o)
            assert code.max() < SHAPES and not seen[code].any() and len(np.unique(code)) == len(code)
            seen[code] = True
            for k, o in enumerate(offs):
                lines[code, o + 5] = digits[k]
    valid = np.nonzero(seen)[0]
    assert len(valid) == REACHABLE
    return lines, valid


_CACHE = {}


def tables(device):
    key = str(device)
    if key not in _CACHE:
        lines, valid = line_table()
        _CACHE[key] = (
            torch.from_numpy(lines).to(device),
            torch.from_numpy(valid).to(device),
            torch.from_numpy(geometry()).to(device),
        )
    return _CACHE[key]


POW3 = [3 ** (5 - o) for o in range(-5, 6)]


def board_codes(cells):
    """cells: (B, 19, 19) long, 0 empty / 1 own / 2 opponent, [y][x].
    Returns (B, 361, 4) line codes, exactly as LineAcc in Rust."""
    b = cells.shape[0]
    _, _, base = tables(cells.device)
    pad = torch.zeros((b, 29, 29), dtype=torch.long, device=cells.device)
    pad[:, 5:24, 5:24] = cells
    out = []
    for d, (dx, dy) in enumerate(DIRS):
        c = base[:, :, d].unsqueeze(0).expand(b, 19, 19).clone()
        for o in range(-5, 6):
            c += pad[:, 5 + o * dy : 24 + o * dy, 5 + o * dx : 24 + o * dx] * POW3[o + 5]
        out.append(c)
    return torch.stack(out, dim=-1).reshape(b, 361, 4)


# ---------------------------------------------------------------------- model


class LineMap(nn.Module):
    """11 cells (4 states each) -> D values: 5 valid 3-tap convolutions
    (11 -> 9 -> 7 -> 5 -> 3 -> 1 positions), each after the first in a
    residual block with a 1x1 convolution, then a linear output layer."""

    def __init__(self, mid, d, act):
        super().__init__()
        self.act = {"silu": F.silu, "relu": F.relu, "mish": F.mish}[act]
        self.c0 = nn.Conv1d(4, mid, 3)
        self.c3 = nn.ModuleList([nn.Conv1d(mid, mid, 3) for _ in range(4)])
        self.c1 = nn.ModuleList([nn.Conv1d(mid, mid, 1) for _ in range(4)])
        self.out = nn.Linear(mid, d)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()

    def forward(self, tokens):
        x = F.one_hot(tokens.long(), 4).float().transpose(1, 2)  # U, 4, 11
        x = self.act(self.c0(x))
        for c3, c1 in zip(self.c3, self.c1):
            x = x[:, :, 1:-1] + self.act(c1(self.act(c3(x))))
        return self.out(x.squeeze(2))


class Head(nn.Module):
    """Pooling and the layers after it (shared by the float and baked nets)."""

    def __init__(self, d, k, h1, h2):
        super().__init__()
        self.d, self.k, self.h1, self.h2 = d, k, h1, h2
        if k:
            self.rw = nn.Parameter(torch.randn(3, k, d) * (0.5 / d**0.5))
            self.rb = nn.Parameter(torch.full((3, k), 0.1))
        onehot = torch.zeros(9, 361)
        onehot[torch.tensor(REGION), torch.arange(361)] = 1.0
        self.register_buffer("rmat", onehot)
        self.register_buffer("rtype", torch.tensor(REGION_TYPE))
        self.l1 = nn.Linear(d + 9 * k + CAPS, h1)
        if h2:
            self.l2 = nn.Linear(h1, h2)
        self.l3 = nn.Linear(h2 or h1, 1)

    def forward(self, g, caps):
        """g: (B, 361, D) clipped cell vectors (float, multiples of 1/Q when baked)."""
        b = g.shape[0]
        reg = torch.einsum("rc,bcd->brd", self.rmat, g) / POOL_DIV  # B, 9, D
        a = reg.sum(dim=1)
        parts = [a]
        if self.k:
            y = torch.einsum("brd,rkd->brk", reg, self.rw[self.rtype]) + self.rb[self.rtype]
            parts.append(y.clamp(0.0, 1.0).reshape(b, 9 * self.k))
        parts.append(caps)
        h = self.l1(torch.cat(parts, dim=1)).clamp(0.0, 1.0)
        if self.h2:
            h = self.l2(h).clamp(0.0, 1.0)
        return self.l3(h).squeeze(1)


class Gmn7(nn.Module):
    """Float model with the mapping nets (training)."""

    def __init__(self, d=64, k=32, h1=128, h2=32, mid=128, act="silu"):
        super().__init__()
        self.cfg = dict(d=d, k=k, h1=h1, h2=h2, mid=mid, act=act)
        self.d = d
        self.maps = nn.ModuleList([LineMap(mid, d, act), LineMap(mid, d, act)])
        self.cell_bias = nn.Parameter(torch.full((d,), 0.1))
        self.head = Head(d, k, h1, h2)
        self.amp = False

    def features(self, codes):
        """codes (B, 361, 4) -> pre-activation cell vectors (B, 361, D)."""
        lines, _, _ = tables(codes.device)
        b = codes.shape[0]
        out = self.cell_bias.expand(b, 361, self.d)
        for t in range(2):
            c = codes[:, :, 2 * t : 2 * t + 2].reshape(-1)
            u, inv = torch.unique(c, return_inverse=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and codes.is_cuda):
                f = self.maps[t](lines[u])
            out = out + f.float()[inv].view(b, 361, 2, self.d).sum(dim=2)
        return out

    def forward(self, cells, caps):
        return self.head(self.features(board_codes(cells)).clamp(0.0, 1.0), caps)

    @torch.no_grad()
    def bake(self, chunk=32768):
        """Integer tables (2, SHAPES, D) and cell bias (D,), as written to the file."""
        dev = self.cell_bias.device
        lines, valid, _ = tables(dev)
        qb = torch.round(self.cell_bias.float() * Q).clamp(-32768, 32767)
        # Exact i16 sums in Rust: |bias| + 4 * |row| <= 32767 per lane.
        lim = torch.div(32767 - qb.abs(), 4, rounding_mode="floor")
        tabs = torch.zeros((2, SHAPES, self.d), dtype=torch.int16, device=dev)
        was = self.training
        self.eval()
        for t in range(2):
            for i in range(0, len(valid), chunk):
                idx = valid[i : i + chunk]
                rows = self.maps[t](lines[idx]).float()
                tabs[t, idx] = torch.maximum(torch.minimum(torch.round(rows * Q), lim), -lim).to(torch.int16)
        self.train(was)
        return tabs, qb.to(torch.int16)


class Baked(nn.Module):
    """A GMN7 file: integer tables as in the engine, float head."""

    def __init__(self, tabs, qb, head, scale):
        super().__init__()
        self.d = qb.shape[0]
        self.register_buffer("tabs", tabs.to(torch.int32))
        self.register_buffer("qb", qb.to(torch.int32))
        self.head = head
        self.scale = scale

    def forward(self, cells, caps):
        codes = board_codes(cells)
        s = self.qb + self.tabs[0][codes[:, :, 0]] + self.tabs[0][codes[:, :, 1]]
        s = s + self.tabs[1][codes[:, :, 2]] + self.tabs[1][codes[:, :, 3]]
        g = s.clamp(0, Q).float() / Q
        return self.head(g, caps)


def write_bin(path, tabs, qb, head, scale):
    d, k, h1, h2 = head.d, head.k, head.h1, head.h2
    f32 = lambda t: t.detach().float().cpu().numpy().astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IIIIfII", d, k, h1, h2, scale, SHAPES, Q))
        f.write(tabs.cpu().numpy().astype("<i2").tobytes())
        f.write(qb.cpu().numpy().astype("<i2").tobytes())
        if k:
            f.write(f32(head.rw))
            f.write(f32(head.rb))
        f.write(f32(head.l1.weight))
        f.write(f32(head.l1.bias))
        if h2:
            f.write(f32(head.l2.weight))
            f.write(f32(head.l2.bias))
        f.write(f32(head.l3.weight.reshape(-1)))
        f.write(f32(head.l3.bias))


def read_bin(path, device):
    b = open(path, "rb").read()
    assert b[:4] == MAGIC, f"{path}: not a GMN7 file"
    d, k, h1, h2, scale, shapes, q = struct.unpack("<IIIIfII", b[4:32])
    assert shapes == SHAPES and q == Q, (shapes, q)
    at = 32

    def take(n, dt):
        nonlocal at
        a = np.frombuffer(b, dtype=dt, count=n, offset=at)
        at += a.nbytes
        return torch.from_numpy(a.copy()).to(device)

    tabs = take(2 * SHAPES * d, "<i2").view(2, SHAPES, d)
    qb = take(d, "<i2")
    head = Head(d, k, h1, h2).to(device)
    with torch.no_grad():
        if k:
            head.rw.copy_(take(3 * k * d, "<f4").view(3, k, d))
            head.rb.copy_(take(3 * k, "<f4").view(3, k))
        n_in = d + 9 * k + CAPS
        head.l1.weight.copy_(take(h1 * n_in, "<f4").view(h1, n_in))
        head.l1.bias.copy_(take(h1, "<f4"))
        if h2:
            head.l2.weight.copy_(take(h2 * h1, "<f4").view(h2, h1))
            head.l2.bias.copy_(take(h2, "<f4"))
        head.l3.weight.copy_(take(h2 or h1, "<f4").view(1, -1))
        head.l3.bias.copy_(take(1, "<f4"))
    assert at == len(b), f"{path}: {len(b) - at} trailing bytes"
    return Baked(tabs, qb, head, scale).to(device)


def save_ckpt(model, path, scale):
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "scale": scale}, path)


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device)
    m = Gmn7(**ck["cfg"]).to(device)
    m.load_state_dict(ck["state"])
    return m, ck["scale"]


def load_any(path, device):
    """A .bin (baked) or .pt (float checkpoint) network."""
    if path.endswith(".pt"):
        return load_ckpt(path, device)[0]
    return read_bin(path, device)


def export(model, path, scale):
    tabs, qb = model.bake()
    write_bin(path, tabs, qb, model.head, scale)


# ------------------------------------------------------------ data and loss
# (same as train.py: split, targets, teacher)


def caps_onehot(caps):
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


def train_target(score, res, tp, args):
    if tp is None:
        return targets(score, res, args.scale, args.lam)
    return args.alpha * tp + (1.0 - args.alpha) * res.float() / 2.0


def augment(cells):
    """Random symmetry of the square (same one for the whole batch)."""
    k = int(torch.randint(0, 4, (1,)))
    cells = torch.rot90(cells, k, dims=(1, 2))
    if torch.rand(1).item() < 0.5:
        cells = torch.flip(cells, dims=(2,))
    return cells


def batches(data, ids, bs, device, shuffle, teacher=None):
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


def evaluate(model, data, ids, args, device, teacher=None):
    model.eval()
    tot = {"target": 0.0, "blend": 0.0, "result": 0.0, "teacher": 0.0}
    n = 0
    bce = lambda logit, t: F.binary_cross_entropy_with_logits(logit, t, reduction="sum").item()
    with torch.no_grad():
        for cells, caps, score, res, tp in batches(data, ids, args.eval_batch, device, False, teacher):
            logit = model(cells, caps_onehot(caps)).float()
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


def device_of(args):
    if args.cpu or not torch.cuda.is_available():
        torch.set_num_threads(args.threads)
        return "cpu"
    return "cuda"


# ---------------------------------------------------------------------- modes


def train(args):
    device = device_of(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = np.memmap(args.samples, dtype=REC, mode="r")
    games = data["game"]
    test = np.nonzero(games % 20 == 0)[0]
    tr = np.nonzero(games % 20 != 0)[0]
    teacher = load_teacher(args, len(data))
    model = Gmn7(args.d, args.regions, args.hidden, args.h2, args.mid, args.act).to(device)
    model.amp = args.amp
    n_map = sum(p.numel() for p in model.maps.parameters())
    print(f"{len(data)} positions, {len(tr)} train / {len(test)} validation, device {device}, "
          f"D {args.d} K {args.regions} H {args.hidden}->{args.h2} mapping mid {args.mid} ({n_map} params, {args.act})"
          + (f", teacher {args.teacher} alpha {args.alpha}" if teacher is not None else ""), flush=True)
    maps = list(model.maps.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("maps.")]
    opt = torch.optim.AdamW([{"params": maps, "weight_decay": args.wd}, {"params": rest, "weight_decay": 0.0}], lr=args.lr)
    steps_per_epoch = (len(tr) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.05)
    best = None
    ckpt = args.net + ".pt"
    for ep in range(args.epochs):
        t0 = time.time()
        tot, n = 0.0, 0
        for step, (cells, caps, score, res, tp) in enumerate(batches(data, tr, args.batch, device, True, teacher)):
            cells = augment(cells)
            logit = model(cells, caps_onehot(caps))
            t = train_target(score, res, tp, args)
            loss = F.binary_cross_entropy_with_logits(logit, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            tot += loss.item() * len(t)
            n += len(t)
            if args.log_every and step % args.log_every == 0:
                print(f"  epoch {ep + 1} step {step}/{steps_per_epoch}: train {tot / n:.5f} ({time.time() - t0:.0f}s)", flush=True)
        m = evaluate(model, data, test, args, device, teacher)
        print(f"epoch {ep + 1}: train {tot / n:.5f} | validation {fmt(m)} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or m["target"] < best:
            best = m["target"]
            save_ckpt(model, ckpt, args.scale)
            export(model, args.net, args.scale)
    q = read_bin(args.net, device)
    print(f"best validation {best:.5f}; baked {fmt(evaluate(q, data, test, args, device, teacher))} -> {args.net} (+ {ckpt})")


def export_mode(args):
    device = device_of(args)
    model, scale = load_ckpt(args.samples, device)  # first positional: checkpoint
    export(model, args.net, scale)
    print(f"{args.samples} -> {args.net}")


def init(args):
    device = device_of(args)
    torch.manual_seed(args.seed)
    model = Gmn7(args.d, args.regions, args.hidden, args.h2, args.mid, args.act).to(device)
    # Spread the untrained head so the check sees a wide range of logits.
    with torch.no_grad():
        model.cell_bias.uniform_(-0.3, 0.5)
        for p in model.head.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    export(model, args.samples, args.scale)  # first positional: output file
    print(f"random GMN7 D={args.d} K={args.regions} H={args.hidden}->{args.h2} -> {args.samples}")


def score(args):
    device = device_of(args)
    data = np.memmap(args.samples, dtype=REC, mode="r")
    test = np.nonzero(data["game"] % 20 == 0)[0]
    teacher = load_teacher(args, len(data))
    model = load_any(args.net, device)
    print(f"{args.net} on {len(test)} validation positions: {fmt(evaluate(model, data, test, args, device, teacher))}")


def check(args):
    device = device_of(args)
    data = np.memmap(args.samples, dtype=REC, mode="r")
    rust = np.fromfile(args.samples + ".eval", dtype="<f4")
    n = min(len(rust), args.n)
    model = read_bin(args.net, device)
    model.eval()
    with torch.no_grad():
        out = []
        for cells, caps, _, _, _ in batches(data, np.arange(n), 512, device, False):
            out.append(model(cells, caps_onehot(caps)).cpu().numpy())
    py = np.concatenate(out)
    diff = np.abs(py - rust[:n])
    print(f"{n} positions: max |python - rust| = {diff.max():.2e}, mean {diff.mean():.2e} "
          f"(logits: mean |x| {np.abs(py).mean():.3f}, std {py.std():.3f})")
    sys.exit(0 if diff.max() < 1e-3 else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "export", "init", "check", "score"])
    ap.add_argument("samples", help="samples.bin (train/check/score), checkpoint .pt (export), output file (init)")
    ap.add_argument("net", nargs="?", default="", help="GMN7 file (train writes it and <net>.pt)")
    ap.add_argument("--d", type=int, default=64, help="cell vector width: 32, 64 or 128")
    ap.add_argument("--regions", type=int, default=32, help="K outputs per 3x3-grid region (0 = none)")
    ap.add_argument("--hidden", type=int, default=128, help="H1")
    ap.add_argument("--h2", type=int, default=32, help="H2 (0 = single hidden layer)")
    ap.add_argument("--mid", type=int, default=128, help="mapping conv width")
    ap.add_argument("--act", default="silu", choices=["silu", "relu", "mish"], help="mapping activation")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5, help="weight decay of the mapping nets")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient norm clip (0 = off)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False, help="bf16 mapping nets on CUDA (the bake is fp32)")
    ap.add_argument("--scale", type=float, default=1850.0, help="eval units per logit")
    ap.add_argument("--lam", type=float, default=0.75, help="weight of the search score vs the game result")
    ap.add_argument("--teacher", help="distill.py teacher.npy: train on the teacher's win probability")
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the teacher vs the game result")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=4096, help="check: positions compared")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (when not on CUDA)")
    a = ap.parse_args()
    if a.mode in ("train", "check", "score", "export") and not a.net:
        ap.error(f"{a.mode} needs a network path")
    {"train": train, "export": export_mode, "init": init, "check": check, "score": score}[a.mode](a)
