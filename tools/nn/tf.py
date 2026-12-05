"""Policy/value transformer for Gomoku (the "teacher" and root move guide).

KataGo-style (2026 transformer nets): one token per board cell, pre-norm
blocks with RMSNorm, multi-head attention with 2D rotary positions and a
SwiGLU feed-forward. The cell embedding says empty / own / opponent; the
captured-pair counts are a learned vector added to every token.

Heads:
  - policy: one logit per cell (occupied cells masked), trained on the move
    the alpha-beta engine played;
  - value: probability that the side to move wins, trained on a blend of the
    engine's search score and the game result.

    python tf.py train tf-r1.bin [tf-r2.bin ...] --out tf.pt
    python tf.py export tf.pt tf.bin      # weights for the Rust engine

Data comes from `Gomoku --dumpnn --policy` (record layout in src/tune.rs).
"""

import argparse
import math
import os
import random
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 19
CELLS = N * N
CAPS = 10
MATE_BOUND = 1_000_000 - 1000
REC = np.dtype(
    [
        ("cells", "u1", CELLS),
        ("caps", "u1", 2),
        ("score", "<i4"),
        ("res", "u1"),
        ("game", "<u4"),
        ("move", "<u2"),
        ("quiet", "u1"),
    ]
)
assert REC.itemsize == 375

# Compact record for RL self-play (soft MCTS policy distribution + backed-up root Q).
RL_K = 16
RL_REC = np.dtype(
    [
        ("cells", "u1", CELLS),
        ("caps", "u1", 2),
        ("q", "<f4"),
        ("res", "u1"),
        ("has_pol", "u1"),
        ("pol_idx", "<u2", RL_K),
        ("pol_prob", "<f2", RL_K),
    ]
)
assert RL_REC.itemsize == 433


def symmetries():
    """The 8 symmetries of the board as permutations: new[i] = old[perm[i]]."""
    idx = np.arange(CELLS).reshape(N, N)
    out = []
    for k in range(4):
        r = np.rot90(idx, k)
        out.append(r.reshape(-1).copy())
        out.append(np.fliplr(r).reshape(-1).copy())
    return out


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        # One fused kernel; the variance is accumulated in fp32 even for fp16 x.
        return F.rms_norm(x, (x.shape[-1],), self.w.to(x.dtype), self.eps)


def rope_tables(head_dim, base=100.0):
    """cos/sin for 2D rotary positions: the first half of each head's
    dimensions rotates with x, the second half with y."""
    q = head_dim // 4  # rotation pairs per axis
    freqs = base ** (-torch.arange(q, dtype=torch.float32) / q)
    ys, xs = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    ax = xs.reshape(-1, 1).float() * freqs  # CELLS, q
    ay = ys.reshape(-1, 1).float() * freqs
    ang = torch.cat([ax, ay], dim=1)  # CELLS, head_dim/2
    # Shaped (1, CELLS, 1, head_dim/2) for (B, T, H, hd) tensors.
    return torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]


def apply_rope(x, cos, sin):
    # x: B, T, H, hd; pairs are (x[..., :hd/2], x[..., hd/2:]).
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.heads = heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.gate_up = nn.Linear(d, 2 * ffn, bias=False)
        self.down = nn.Linear(ffn, d, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).view(b, t, 3, self.heads, d // self.heads).unbind(2)  # B, T, H, hd
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        g, u = self.gate_up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Net(nn.Module):
    def __init__(self, layers=6, d=192, heads=6, ffn=512):
        super().__init__()
        assert (d // heads) % 4 == 0, "head size must be a multiple of 4 for 2D RoPE"
        self.cfg = dict(layers=layers, d=d, heads=heads, ffn=ffn)
        self.cell = nn.Embedding(3, d)
        # Distance to the nearest edge along each axis (0..9), the same table for
        # x and y so the input stays symmetric under rotations and reflections.
        # RoPE only gives relative positions; walls matter for blocked shapes.
        self.edge = nn.Embedding(10, d)
        ys, xs = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
        ex = torch.minimum(xs, N - 1 - xs).reshape(-1)
        ey = torch.minimum(ys, N - 1 - ys).reshape(-1)
        self.register_buffer("ex", ex, persistent=False)
        self.register_buffer("ey", ey, persistent=False)
        self.glob = nn.Linear(CAPS, d, bias=False)
        self.blocks = nn.ModuleList(Block(d, heads, ffn) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.policy = nn.Linear(d, 1)
        self.v1 = nn.Linear(d, d)
        self.v2 = nn.Linear(d, 1)
        cos, sin = rope_tables(d // heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for blk in self.blocks:  # small residual branches at init
            nn.init.normal_(blk.proj.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(blk.down.weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, cells, caps):
        # The residual stream stays fp32 (embeddings are fp32 under autocast);
        # the matmuls and attention run in fp16.
        x = self.cell(cells) + self.glob(caps).unsqueeze(1) + self.edge(self.ex) + self.edge(self.ey)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        x = self.norm(x)
        pol = self.policy(x).squeeze(-1).float()
        pol = pol.masked_fill(cells != 0, -1e4)
        val = self.v2(F.silu(self.v1(x.mean(dim=1)))).squeeze(-1).float()
        return pol, val


def caps_onehot(caps):
    c = caps.long().clamp(max=4)
    out = torch.zeros((caps.shape[0], CAPS), device=caps.device)
    out.scatter_(1, c[:, :1], 1.0)
    out.scatter_(1, c[:, 1:] + 5, 1.0)
    return out


def value_target(score, res, scale, lam):
    s = score.float()
    p = torch.sigmoid(s / scale)
    p = torch.where(s > MATE_BOUND, torch.ones_like(p), p)
    p = torch.where(s < -MATE_BOUND, torch.zeros_like(p), p)
    return lam * p + (1 - lam) * res.float() / 2


class Data:
    """All positions on the training device, split by opening key so games
    from the same opening (and its symmetric versions) stay on one side.
    About 375 bytes per position."""

    def __init__(self, paths, device, scale, lam):
        recs = np.concatenate([np.fromfile(p, dtype=REC) for p in paths])
        test = recs["game"].astype(np.int64) % 20 == 0

        def pack(mask):
            r = recs[mask]
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
            score, res = t(r["score"]), t(r["res"])
            qflag = t(r["quiet"])
            return dict(
                cells=t(r["cells"]),
                caps=t(r["caps"]),
                vt=value_target(score, res, scale, lam),  # fp32 soft targets
                res=res.float() / 2.0,
                # No policy target in proven-lost positions (the engine's move
                # there is just whichever delay it found first) or moves flagged
                # as blunders (bit 1 of quiet byte).
                keep=(score >= -MATE_BOUND) & ((qflag & 2) == 0),
                quiet=(qflag & 1) != 0,
                move=t(r["move"].astype(np.int16)),
            )

        self.n = len(recs)
        self.train, self.test = pack(~test), pack(test)
        sy = symmetries()
        self.syms = torch.tensor(np.array(sy), dtype=torch.long, device=device)
        self.inv = torch.tensor(np.array([np.argsort(x) for x in sy]), dtype=torch.long, device=device)

    @staticmethod
    def size(split):
        return len(split["move"])

    def batches(self, split, bs, shuffle, seed=0, rank=0, world=1):
        """Batches of (cells, caps, value target, res, keep, quiet, move).
        Training batches get a random board symmetry per sample, all on the
        device; with several ranks, each takes its share of the same shuffled order."""
        n = self.size(split)
        dev = split["move"].device
        if shuffle:
            order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(dev)
            per = n // (world * bs) * bs  # whole batches, the same count on every rank
            order = order[rank * per : (rank + 1) * per]
        else:
            order = torch.arange(n, device=dev)
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            cells, move = split["cells"][idx], split["move"][idx].long()
            if shuffle:
                k = torch.randint(0, 8, (len(idx),), device=dev)
                cells = torch.gather(cells, 1, self.syms[k])
                move = self.inv[k, move]
            yield (
                cells.int(),
                split["caps"][idx],
                split["vt"][idx],
                split["res"][idx],
                split["keep"][idx],
                split["quiet"][idx],
                move,
            )


def policy_loss_legal(pol, cells, move, keep, smooth=0.0):
    """Cross-entropy on kept positions, with optional label smoothing over empty
    (legal) cells only so no target mass is placed on occupied cells."""
    logp = F.log_softmax(pol, dim=1)
    nll = -logp.gather(1, move.unsqueeze(1)).squeeze(1)
    if smooth > 0.0:
        empty = (cells == 0).float()
        n_empty = empty.sum(dim=1).clamp(min=1.0)
        uni = -(logp * empty).sum(dim=1) / n_empty
        nll = (1.0 - smooth) * nll + smooth * uni
    kf = keep.float()
    nk = kf.sum().clamp(min=1.0)
    return (nll * kf).sum() / nk


def soft_policy_loss(pol, pol_idx, pol_prob, has_pol):
    """Cross-entropy against a sparse soft policy distribution (top-K moves)."""
    logp = F.log_softmax(pol, dim=1)
    gathered = logp.gather(1, pol_idx.long())
    prob = pol_prob.float()
    terms = torch.where(prob > 0.0, prob * gathered, torch.zeros_like(gathered))
    ce = -terms.sum(dim=1)
    hf = has_pol.float()
    nh = hf.sum().clamp(min=1.0)
    return (ce * hf).sum() / nh


def losses(model, batch, smooth=0.0):
    cells, caps, vt, res, keep, quiet, move = batch
    with torch.autocast("cuda", dtype=torch.float16, enabled=cells.is_cuda):
        pol, val = model(cells, caps_onehot(caps))
    lp = policy_loss_legal(pol, cells, move, keep, smooth=smooth)
    lv = F.binary_cross_entropy_with_logits(val, vt)
    with torch.no_grad():
        kf = keep.float()
        nk = kf.sum().clamp(min=1.0)
        acc = ((pol.argmax(dim=1) == move).float() * kf).sum() / nk
    return lp, lv, acc


@torch.inference_mode()
def evaluate(model, data, bs):
    """Return (policy CE, value BCE vs blend, value BCE vs outcome, top-1, quiet top-1)."""
    model.eval()
    dev = data.test["move"].device
    p_sum = torch.zeros((), device=dev)
    k_cnt = torch.zeros((), device=dev)
    acc_sum = torch.zeros((), device=dev)
    q_acc_sum = torch.zeros((), device=dev)
    q_cnt = torch.zeros((), device=dev)
    vb_sum = torch.zeros((), device=dev)
    vr_sum = torch.zeros((), device=dev)
    n_tot = 0
    for cells, caps, vt, res, keep, quiet, move in data.batches(data.test, bs, False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=cells.is_cuda):
            pol, val = model(cells, caps_onehot(caps))
        kf = keep.float()
        qf = (keep & quiet).float()
        ce = F.cross_entropy(pol, move, reduction="none")
        hit = (pol.argmax(dim=1) == move).float()
        p_sum += (ce * kf).sum()
        acc_sum += (hit * kf).sum()
        k_cnt += kf.sum()
        q_acc_sum += (hit * qf).sum()
        q_cnt += qf.sum()
        vb_sum += F.binary_cross_entropy_with_logits(val, vt, reduction="sum")
        vr_sum += F.binary_cross_entropy_with_logits(val, res, reduction="sum")
        n_tot += len(cells)
    model.train()
    n_tot = max(n_tot, 1)
    k_c = k_cnt.clamp(min=1.0).item()
    q_c = q_cnt.clamp(min=1.0).item()
    return (
        p_sum.item() / k_c,
        vb_sum.item() / n_tot,
        vr_sum.item() / n_tot,
        acc_sum.item() / k_c,
        q_acc_sum.item() / q_c,
    )


def export(args):
    """Write the weights for src/tf.rs (format in its header) and, with
    --samples, the reference outputs of the first --n positions (361 policy
    logits + value logit each, f32) to <out>.ref for `Gomoku --tfcheck`."""
    ckpt, out = args.data[0], args.data[1]
    if ckpt == "random":
        torch.manual_seed(1)
        model = Net(args.layers, args.d, args.heads, args.ffn)
        for p in model.parameters():  # non-trivial values everywhere, norms included
            nn.init.normal_(p, mean=1.0 if p.dim() == 1 else 0.0, std=0.1)
        scale = args.scale
    else:
        c = torch.load(ckpt, map_location="cpu")
        model = Net(**c["cfg"])
        model.load_state_dict(c["state"])
        scale = c["scale"]
    model.eval()
    sd = {k: v.float().contiguous().numpy() for k, v in model.state_dict().items()}
    order = ["cell.weight", "edge.weight", "glob.weight"]
    for i in range(model.cfg["layers"]):
        order += [f"blocks.{i}.{n}" for n in ("n1.w", "qkv.weight", "proj.weight", "n2.w", "gate_up.weight", "down.weight")]
    order += ["norm.w", "policy.weight", "policy.bias", "v1.weight", "v1.bias", "v2.weight", "v2.bias"]
    assert sorted(order) == sorted(sd), set(sd) ^ set(order)
    cfg = model.cfg
    with open(out, "wb") as f:
        f.write(b"GMT1")
        f.write(struct.pack("<4If", cfg["layers"], cfg["d"], cfg["heads"], cfg["ffn"], scale))
        for k in order:
            f.write(sd[k].astype("<f4").tobytes())
    print(f"{out}: {sum(v.size for v in sd.values()) / 1e6:.2f}M parameters, scale {scale}")
    if args.samples:
        recs = np.memmap(args.samples, dtype=REC, mode="r")[: args.n]
        with torch.no_grad():
            pol, val = model(torch.from_numpy(recs["cells"].astype(np.int64)), caps_onehot(torch.from_numpy(recs["caps"].copy())))
        ref = torch.cat([pol, val.unsqueeze(1)], dim=1).numpy().astype("<f4")
        ref.tofile(out + ".ref")
        print(f"{len(recs)} reference outputs -> {out}.ref")


def train(args):
    world = torch.cuda.device_count() if args.ddp else 1
    if world > 1:
        import torch.multiprocessing as mp

        mp.spawn(train_worker, args=(world, args), nprocs=world)
    else:
        train_worker(0, 1, args)


def train_worker(rank, world, args):
    """One training process (one GPU); with world > 1 the gradients are
    averaged across GPUs with DDP and each rank sees a disjoint part of the
    same shuffle."""
    if world > 1:
        import torch.distributed as dist

        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29511")
        dist.init_process_group("nccl", rank=rank, world_size=world)
        torch.cuda.set_device(rank)
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    cuda = device.startswith("cuda")
    torch.manual_seed(args.seed)  # same initial weights on every rank
    data = Data(args.data, device, args.scale, args.lam)
    if args.init:
        c = torch.load(args.init, map_location="cpu")
        raw = Net(**c["cfg"]).to(device)
        raw.load_state_dict(c["state"])
    else:
        raw = Net(args.layers, args.d, args.heads, args.ffn).to(device)
    model = raw
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(raw, device_ids=[rank])
    if cuda and args.compile:
        model = torch.compile(model)
    main = rank == 0
    if main:
        params = sum(p.numel() for p in raw.parameters())
        print(
            f"{data.n} positions ({Data.size(data.train)} train), {params / 1e6:.2f}M parameters, "
            f"{world} x {torch.cuda.get_device_name(rank) if cuda else 'cpu'}, batch {args.batch} per GPU, "
            f"scale {args.scale}, lam {args.lam}, smooth {args.smooth}, ema {args.ema}"
            + (f", init {args.init}" if args.init else ""),
            flush=True,
        )
    decay = [p for p in raw.parameters() if p.dim() >= 2]
    other = [p for p in raw.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": other, "weight_decay": 0.0}], lr=args.lr, fused=cuda
    )
    per_epoch = max(Data.size(data.train) // (world * args.batch), 1)
    total_steps = max(args.epochs * per_epoch, 1)
    warmup = max(int(0.03 * total_steps), 1)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = min((step - warmup) / max(total_steps - warmup, 1), 1.0)
        return args.min_lr_frac + 0.5 * (1.0 - args.min_lr_frac) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    ema = {k: v.detach().clone() for k, v in raw.state_dict().items()} if (main and args.ema > 0.0) else None
    best = None
    start = time.time()
    for ep in range(args.epochs):
        if ep > 0 and (time.time() - start) / ep * (ep + 1) > args.hours * 3600:
            if main:
                print(f"stopping after {ep} epochs: another one would pass --hours {args.hours}", flush=True)
            break
        t0 = time.time()
        run = torch.zeros(3, device=device)  # summed on the device: no sync per step
        for i, batch in enumerate(data.batches(data.train, args.batch, True, seed=args.seed * 1000 + ep, rank=rank, world=world)):
            lp, lv, acc = losses(model, batch, smooth=args.smooth)
            opt.zero_grad(set_to_none=True)
            scaler.scale(lp + args.vw * lv).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            old_scale = scaler.get_scale() if cuda else 1.0
            scaler.step(opt)  # fused AdamW skips overflowed steps on the GPU
            scaler.update()
            if not cuda or scaler.get_scale() >= old_scale:
                sched.step()
                if ema is not None:
                    d = args.ema
                    with torch.no_grad():
                        for k, v in raw.state_dict().items():
                            ema[k].mul_(d).add_(v, alpha=1.0 - d)
            run += torch.stack([lp.detach(), lv.detach(), acc.detach()])
            if main and i % 500 == 0:
                sp, sv, sa = (run / (i + 1)).tolist()
                print(f"  step {i}/{per_epoch}: policy {sp:.3f} value {sv:.4f} acc {sa:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if main:
            sp, sv, sa = (run / max(per_epoch, 1)).tolist()
            p, vb, vr, a, qa = evaluate(raw, data, 2 * args.batch)
            save_state = raw.state_dict()
            best_p, best_vb, best_vr, best_a, best_qa = p, vb, vr, a, qa
            tag = "raw"
            if ema is not None:
                bak = {k: v.detach().clone() for k, v in raw.state_dict().items()}
                raw.load_state_dict(ema)
                ep_p, ep_vb, ep_vr, ep_a, ep_qa = evaluate(raw, data, 2 * args.batch)
                raw.load_state_dict(bak)
                if ep_p + args.vw * ep_vb < p + args.vw * vb:
                    save_state = {k: v.clone() for k, v in ema.items()}
                    best_p, best_vb, best_vr, best_a, best_qa = ep_p, ep_vb, ep_vr, ep_a, ep_qa
                    tag = "ema"
            print(
                f"epoch {ep + 1}: train policy {sp:.3f} value {sv:.4f} | "
                f"val({tag}) policy {best_p:.3f} v_bld {best_vb:.4f} v_res {best_vr:.4f} "
                f"top1 {best_a:.3f} quiet_top1 {best_qa:.3f} "
                f"({time.time() - t0:.0f}s, {per_epoch * world * args.batch / max(time.time() - t0, 1e-3):.0f} pos/s, "
                f"lr {opt.param_groups[0]['lr']:.2e}, loss scale {scaler.get_scale():.0f})",
                flush=True,
            )
            score = best_p + args.vw * best_vb
            if best is None or score < best:
                best = score
                torch.save({"cfg": raw.cfg, "state": save_state, "scale": args.scale}, args.out)
        if world > 1:
            torch.distributed.barrier()
    if main:
        print(f"saved {args.out}")
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "export"])
    ap.add_argument("data", nargs="+", help="train: sample files; export: checkpoint (or 'random') and output file")
    ap.add_argument("--samples", help="export: also write reference outputs for these samples")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", default="tf.pt")
    ap.add_argument("--init", help="warm-start weights from an existing checkpoint")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ffn", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256, help="per GPU")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.05, help="cosine floor as a fraction of --lr")
    ap.add_argument("--vw", type=float, default=1.0, help="value loss weight")
    ap.add_argument("--smooth", type=float, default=0.02, help="policy label smoothing over legal empty cells")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA weight decay (0 disables)")
    ap.add_argument("--scale", type=float, default=2200.0, help="eval units per logit (calibrated on search scores)")
    ap.add_argument("--lam", type=float, default=0.5, help="weight on search score vs game outcome in value target")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hours", type=float, default=1e9, help="time budget: no epoch is started that would end past it")
    ap.add_argument("--no-compile", dest="compile", action="store_false", help="skip torch.compile")
    ap.add_argument("--no-ddp", dest="ddp", action="store_false", help="use one GPU even if more are present")
    a = ap.parse_args()
    train(a) if a.mode == "train" else export(a)
