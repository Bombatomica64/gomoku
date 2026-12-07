"""Train the learned evaluation (see src/nn.rs for the architecture).

    python train.py train samples.bin net.bin [--epochs 8] [--scale 1000]
    python train.py check samples.bin net.bin   # compare with Rust's samples.bin.eval (and .pol)
    python train.py score samples.bin net.bin --teacher t.npy   # validation metrics of a net

Distillation: with `--teacher t.npy` (from distill.py, one row per sample,
one column per teacher network) the value target is
alpha * mean(teacher columns) + (1 - alpha) * game result.

Network shape: `--d 32|64` lanes per cell vector, `--mix` for the 3x3
spatial mix, `--policy policy.npz` (distill.py --topk) to train the per-cell
policy head on the teachers' move distribution, weighted by `--pol-weight`.
Networks are written as GMN3; `check` and `score` also read GMN2.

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

Q = 256
# Mix weights are stored with 1.0 == MIX_ONE.
MIX_ONE = 512
SIDE = 46
VIEW_ROWS = 3 * SIDE * SIDE
ROWS = 2 * VIEW_ROWS
CAPS = 10
POOL_DIV = 32.0
FLAG_MIX = 1
FLAG_POLICY = 2
REC = np.dtype([("cells", "u1", 361), ("caps", "u1", 2), ("score", "<i4"), ("res", "u1"), ("game", "<u4")])
assert REC.itemsize == 372
MATE_BOUND = 1_000_000 - 1000

# Direction vectors (dx, dy), same order as DIR in src/board.rs:
# +x, +y, +x+y, -x+y.
DIRS = [(1, 0), (0, 1), (1, 1), (-1, 1)]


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
    def __init__(self, h=32, d=32, mix=False, policy=False):
        super().__init__()
        self.d = d
        # Sums the 8 rows of each cell without materialising them.
        self.e = nn.EmbeddingBag(ROWS, d, mode="sum")
        nn.init.normal_(self.e.weight, 0.0, 0.02)
        self.cell_bias = nn.Parameter(torch.full((d,), 0.25))
        if mix:
            # Depthwise 3x3, starting as the identity (m = g).
            w = torch.zeros(d, 1, 3, 3)
            w[:, 0, 1, 1] = 1.0
            self.mix_w = nn.Parameter(w)
            self.mix_b = nn.Parameter(torch.zeros(d))
        else:
            self.mix_w = self.mix_b = None
        self.l1 = nn.Linear(d + CAPS, h)
        self.l2 = nn.Linear(h, 1)
        self.pol = nn.Linear(d, 1) if policy else None
        # Set by `load`: compute the mix in integers exactly as Rust does
        # (the weights are then the quantized ones).
        self.quantized = False

    def mixed(self, g):
        """Depthwise 3x3 over the board, cells off the board count as 0
        (Mix::apply in nn.rs). g: (B, 361, d) in [0, 1]."""
        b = g.shape[0]
        x = g.transpose(1, 2).reshape(b, self.d, 19, 19)
        if self.quantized:
            # Integers held exactly in float64. Each product g_q * w_q is
            # rounded half up to Q units (mix_product in nn.rs), then the 9
            # are summed, the bias added and the result clipped to [0, Q].
            gq = F.pad(torch.round(x.double() * Q), (1, 1, 1, 1))
            wq = torch.round(self.mix_w.double() * MIX_ONE)
            s = 0
            for ky in range(3):
                for kx in range(3):
                    prod = gq[:, :, ky : ky + 19, kx : kx + 19] * 64 * wq[:, 0, ky, kx].view(1, -1, 1, 1)
                    s = s + torch.floor((prod + (1 << 14)) / (1 << 15))
            bq = torch.round(self.mix_b.double() * Q).view(1, -1, 1, 1)
            m = (s + bq).clamp(0, Q).float() / Q
        else:
            m = F.conv2d(x, self.mix_w, self.mix_b, padding=1, groups=self.d).clamp(0.0, 1.0)
        return m.reshape(b, self.d, 361).transpose(1, 2)

    def forward(self, idx, caps):
        """Value logit (B,) and policy logits (B, 361) or None."""
        b = idx.shape[0]
        f = self.e(idx.reshape(b * 361, -1)).view(b, 361, self.d) + self.cell_bias
        m = f.clamp(0.0, 1.0)
        if self.mix_w is not None:
            m = self.mixed(m)
        # Sum over cells / POOL_DIV, as in nn.rs (a threat lives on a few cells).
        a = m.sum(dim=1) / POOL_DIV  # B, d
        x = torch.cat([a, caps], dim=1)
        h = self.l1(x).clamp(0.0, 1.0)
        pol = None if self.pol is None else self.pol(m).squeeze(-1)
        return self.l2(h).squeeze(1), pol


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


def augment(cells, pidx):
    """Random symmetry of the square (same one for the whole batch), applied
    to the cells (B, 19, 19) and to the policy cell indices y * 19 + x."""
    k = int(torch.randint(0, 4, (1,)))
    flip = torch.rand(1).item() < 0.5

    def sym(x):
        x = torch.rot90(x, k, dims=(1, 2))
        return torch.flip(x, dims=(2,)) if flip else x

    cells = sym(cells)
    if pidx is not None:
        # moved[new cell] = old cell; invert it to map the old indices.
        moved = sym(torch.arange(361, device=pidx.device).view(1, 19, 19)).reshape(361)
        new_of_old = torch.empty_like(moved)
        new_of_old[moved] = torch.arange(361, device=pidx.device)
        pidx = new_of_old[pidx]
    return cells, pidx


class Batch:
    """One batch: board cells (B, 19, 19), captures (B, 2), search score and
    game result, teacher win probability (or None), teacher policy as top-k
    cell indices and probabilities (or None)."""

    def __init__(self, data, sel, device, teacher, policy):
        chunk = data[sel]
        self.cells = torch.from_numpy(chunk["cells"].astype(np.int64)).to(device).view(-1, 19, 19)
        self.caps = torch.from_numpy(chunk["caps"].copy()).to(device)
        self.score = torch.from_numpy(chunk["score"].astype(np.int64)).to(device)
        self.res = torch.from_numpy(chunk["res"].astype(np.int64)).to(device)
        self.tp = None if teacher is None else torch.from_numpy(teacher[sel]).to(device)
        self.pidx = self.pp = None
        if policy is not None:
            self.pidx = torch.from_numpy(policy[0][sel].astype(np.int64)).to(device)
            self.pp = torch.from_numpy(policy[1][sel].astype(np.float32)).to(device)

    def run(self, model):
        return model(indices(self.cells), caps_onehot(self.caps))


def batches(data, ids, bs, device, shuffle, teacher=None, policy=None):
    order = np.random.permutation(ids) if shuffle else ids
    for i in range(0, len(order), bs):
        yield Batch(data, np.sort(order[i : i + bs]), device, teacher, policy)


def train_target(bt, args):
    if bt.tp is None:
        return targets(bt.score, bt.res, args.scale, args.lam)
    return args.alpha * bt.tp + (1.0 - args.alpha) * bt.res.float() / 2.0


def policy_loss(pol, cells, pidx, pp):
    """Cross-entropy of the softmax over empty cells against the teacher's
    sparse distribution, per position; and whether the top cell matches the
    teacher's."""
    occupied = cells.reshape(pol.shape) != 0
    logits = pol.masked_fill(occupied, -1e9)
    logp = F.log_softmax(logits, dim=1)
    # Teacher mass on occupied cells (only when fewer than k cells are empty) is 0 anyway.
    pp = pp.masked_fill(occupied.gather(1, pidx), 0.0)
    ce = -(pp * logp.gather(1, pidx)).sum(dim=1)
    teacher_top = pidx.gather(1, pp.argmax(dim=1, keepdim=True)).squeeze(1)
    return ce, logits.argmax(dim=1) == teacher_top


def evaluate(model, data, ids, args, device, teacher=None, policy=None):
    """Validation metrics, as a dict: BCE against the training target, the old
    blend (search score + result), the game result and the teacher; with a
    policy head and teacher policy, its cross-entropy and top-1 agreement."""
    model.eval()
    tot = {"target": 0.0, "blend": 0.0, "result": 0.0, "teacher": 0.0, "pol_ce": 0.0, "pol_top1": 0.0}
    n = 0
    bce = lambda logit, t: F.binary_cross_entropy_with_logits(logit, t, reduction="sum").item()
    with torch.no_grad():
        for bt in batches(data, ids, 2048, device, False, teacher, policy):
            logit, pol = bt.run(model)
            tot["target"] += bce(logit, train_target(bt, args))
            tot["blend"] += bce(logit, targets(bt.score, bt.res, args.scale, args.lam))
            tot["result"] += bce(logit, bt.res.float() / 2.0)
            if bt.tp is not None:
                tot["teacher"] += bce(logit, bt.tp)
            if pol is not None and bt.pidx is not None:
                ce, top1 = policy_loss(pol, bt.cells, bt.pidx, bt.pp)
                tot["pol_ce"] += ce.sum().item()
                tot["pol_top1"] += top1.float().sum().item()
            n += len(bt.res)
    model.train()
    return {k: v / max(n, 1) for k, v in tot.items()}


def fmt(m, with_policy):
    s = f"target {m['target']:.5f} (blend {m['blend']:.5f}, result {m['result']:.5f}, teacher {m['teacher']:.5f})"
    if with_policy:
        s += f", policy CE {m['pol_ce']:.4f} top-1 {m['pol_top1']:.3f}"
    return s


def load_teacher(args, n):
    if not args.teacher:
        return None
    t = np.load(args.teacher)
    assert len(t) == n, f"teacher has {len(t)} rows, samples {n}"
    return t.reshape(n, -1).mean(axis=1).astype(np.float32)


def load_policy(args, n):
    """(idx uint16 (N, k), p float16 (N, k)) from distill.py --topk, or None."""
    if not args.policy:
        return None
    z = np.load(args.policy)
    idx, p = z["idx"], z["p"]
    assert len(idx) == n and len(p) == n, f"policy has {len(idx)} rows, samples {n}"
    return idx, p


def q16(t, scale):
    return torch.round(t.detach() * scale).clamp(-32768, 32767).to(torch.int16).cpu().numpy().astype("<i2")


def f32(t):
    return t.detach().cpu().numpy().astype("<f4")


def export(model, path, scale):
    """GMN3 (layout in src/nn.rs)."""
    m = model
    flags = (FLAG_MIX if m.mix_w is not None else 0) | (FLAG_POLICY if m.pol is not None else 0)
    with open(path, "wb") as f:
        f.write(b"GMN3")
        f.write(struct.pack("<IIfI", m.d, m.l1.out_features, scale, flags))
        f.write(q16(m.e.weight, Q).tobytes())
        f.write(q16(m.cell_bias, Q).tobytes())
        if m.mix_w is not None:
            # (d, 1, 3, 3) -> neighbour (dy + 1) * 3 + (dx + 1), then lane.
            w = q16(m.mix_w.reshape(m.d, 9).t(), MIX_ONE)
            b = q16(m.mix_b, Q)
            # Rust sums the mix in i16 (Mix::fits_i16); real weights are far below.
            bound = (np.abs(w.astype(np.int64)) // 2 + 1).sum(axis=0) + np.abs(b.astype(np.int64))
            assert bound.max() <= 32767, "mix weights too large"
            f.write(w.tobytes())
            f.write(b.tobytes())
        f.write(f32(m.l1.weight).tobytes())
        f.write(f32(m.l1.bias).tobytes())
        f.write(f32(m.l2.weight).reshape(-1).tobytes())
        f.write(f32(m.l2.bias).tobytes())
        if m.pol is not None:
            f.write(f32(m.pol.weight).reshape(-1).tobytes())
            f.write(f32(m.pol.bias).tobytes())


def load(path, device):
    """A GMN2 or GMN3 network, with the integer mix of Rust."""
    b = open(path, "rb").read()
    magic = b[:4]
    assert magic in (b"GMN2", b"GMN3"), f"{path}: bad magic {magic}"
    d, h, scale = struct.unpack("<IIf", b[4:16])
    at = 16
    flags = 0
    if magic == b"GMN3":
        (flags,) = struct.unpack("<I", b[16:20])
        at = 20
    m = Net(h, d, mix=bool(flags & FLAG_MIX), policy=bool(flags & FLAG_POLICY)).to(device)
    m.quantized = True

    def take(n, dt):
        nonlocal at
        a = np.frombuffer(b, dtype=dt, count=n, offset=at)
        at += a.nbytes
        return torch.from_numpy(a.astype(np.float32)).to(device)

    with torch.no_grad():
        m.e.weight.copy_(take(ROWS * d, "<i2").view(ROWS, d) / Q)
        m.cell_bias.copy_(take(d, "<i2") / Q)
        if m.mix_w is not None:
            m.mix_w.copy_(take(9 * d, "<i2").view(9, d).t().reshape(d, 1, 3, 3) / MIX_ONE)
            m.mix_b.copy_(take(d, "<i2") / Q)
        m.l1.weight.copy_(take(h * (d + CAPS), "<f4").view(h, d + CAPS))
        m.l1.bias.copy_(take(h, "<f4"))
        m.l2.weight.copy_(take(h, "<f4").view(1, h))
        m.l2.bias.copy_(take(1, "<f4"))
        if m.pol is not None:
            m.pol.weight.copy_(take(d, "<f4").view(1, d))
            m.pol.bias.copy_(take(1, "<f4"))
    assert at == len(b), f"{path}: {len(b) - at} trailing bytes"
    return m, scale


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.memmap(args.samples, dtype=REC, mode="r")
    games = data["game"]  # opening key: games sharing an opening stay on one side
    test = np.nonzero(games % 20 == 0)[0]
    tr = np.nonzero(games % 20 != 0)[0]
    teacher = load_teacher(args, len(data))
    policy = load_policy(args, len(data))
    print(f"{len(data)} positions, {len(tr)} train / {len(test)} validation, device {device}, "
          f"d {args.d}, hidden {args.hidden}, mix {args.mix}"
          + (f", teacher {args.teacher} alpha {args.alpha}" if teacher is not None else "")
          + (f", policy {args.policy} weight {args.pol_weight}" if policy is not None else ""), flush=True)
    model = Net(args.hidden, args.d, args.mix, policy is not None).to(device)
    head = [p for n, p in model.named_parameters() if n != "e.weight"]
    opt = torch.optim.AdamW(
        [{"params": [model.e.weight], "weight_decay": 1e-4}, {"params": head, "weight_decay": 0.0}], lr=args.lr
    )
    steps = args.epochs * ((len(tr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    best = None
    with_pol = policy is not None
    for ep in range(args.epochs):
        t0 = time.time()
        tot, tot_pol, n = 0.0, 0.0, 0
        for bt in batches(data, tr, args.batch, device, True, teacher, policy):
            bt.cells, bt.pidx = augment(bt.cells, bt.pidx)
            logit, pol = bt.run(model)
            t = train_target(bt, args)
            loss = F.binary_cross_entropy_with_logits(logit, t)
            if with_pol:
                pol_loss = policy_loss(pol, bt.cells, bt.pidx, bt.pp)[0].mean()
                loss = loss + args.pol_weight * pol_loss
                tot_pol += pol_loss.item() * len(t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(t)
            n += len(t)
        m = evaluate(model, data, test, args, device, teacher, policy)
        pol_part = f" (policy CE {tot_pol / n:.4f})" if with_pol else ""
        print(f"epoch {ep + 1}: train {tot / n:.5f}{pol_part} | validation {fmt(m, with_pol)} "
              f"({time.time() - t0:.0f}s)", flush=True)
        # Best by validation value loss plus weighted policy loss, as trained.
        key = m["target"] + (args.pol_weight * m["pol_ce"] if with_pol else 0.0)
        if best is None or key < best:
            best = key
            export(model, args.net, args.scale)
    q, _ = load(args.net, device)
    print(f"best validation {best:.5f}; after quantization "
          f"{fmt(evaluate(q, data, test, args, device, teacher, policy), with_pol)} -> {args.net}")


def score(args):
    """Validation metrics of an existing network on these samples."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.memmap(args.samples, dtype=REC, mode="r")
    test = np.nonzero(data["game"] % 20 == 0)[0]
    teacher = load_teacher(args, len(data))
    policy = load_policy(args, len(data))
    model, _ = load(args.net, device)
    with_pol = policy is not None and model.pol is not None
    m = evaluate(model, data, test, args, device, teacher, policy)
    print(f"{args.net} on {len(test)} validation positions: {fmt(m, with_pol)}")


def check(args):
    """Compare with the logits Rust wrote next to samples.bin (`--dumpnn` with
    GOMOKU_NN): value logits in .eval and, for a network with a policy head,
    the policy logits of the 361 cells in .pol (NaN on occupied cells)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.memmap(args.samples, dtype=REC, mode="r")
    rust = np.fromfile(args.samples + ".eval", dtype="<f4")
    n = min(len(rust), 4096)
    model, _ = load(args.net, device)
    model.eval()
    vals, pols = [], []
    with torch.no_grad():
        for bt in batches(data, np.arange(n), 1024, device, False):
            logit, pol = bt.run(model)
            vals.append(logit.cpu().numpy())
            if pol is not None:
                pols.append(pol.cpu().numpy())
    diff = np.abs(np.concatenate(vals) - rust[:n])
    print(f"{n} positions: value max |python - rust| = {diff.max():.2e}, mean {diff.mean():.2e}")
    ok = diff.max() < 1e-3
    if model.pol is not None:
        rust_pol = np.fromfile(args.samples + ".pol", dtype="<f4").reshape(-1, 361)[:n]
        py_pol = np.concatenate(pols)
        empty = data["cells"][:n] == 0
        assert np.array_equal(empty, ~np.isnan(rust_pol)), "Rust wrote policy logits for other cells"
        pdiff = np.abs(py_pol[empty] - rust_pol[empty])
        print(f"{empty.sum()} empty cells: policy max |python - rust| = {pdiff.max():.2e}, mean {pdiff.mean():.2e}")
        ok = ok and pdiff.max() < 1e-3
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "check", "score"])
    ap.add_argument("samples")
    ap.add_argument("net")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--d", type=int, default=32, choices=[32, 64], help="lanes per cell vector")
    ap.add_argument("--mix", action="store_true", help="3x3 depthwise spatial mix of the cell vectors")
    ap.add_argument("--scale", type=float, default=1850.0, help="eval units per logit (Texel K of the engine that made the data)")
    ap.add_argument("--lam", type=float, default=0.75, help="weight of the search score vs the game result")
    ap.add_argument("--teacher", help="distill.py teacher.npy: train on the teacher's win probability")
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the teacher vs the game result")
    ap.add_argument("--policy", help="distill.py policy.npz: train the policy head on the teachers' moves")
    ap.add_argument("--pol-weight", type=float, default=1.0, help="weight of the policy loss")
    a = ap.parse_args()
    {"train": train, "check": check, "score": score}[a.mode](a)
