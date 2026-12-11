#!/usr/bin/env python3
"""KataGo-style Policy/Value/Aux Transformer v2 (62M Recommended B: 18L/d512/16h/ffn1536).

Upgrades over tools/nn/tf.py (2.7M GMT1):
- Larger backbone with F.scaled_dot_product_attention (Flash/SDPA), bf16 AMP,
  torch.compile, and EMA weights (decay=0.999).
- Explicit Rules::SUBJECT conditioning: cell state (0/1/2), edge distances,
  last-1 & last-2 move embeddings (with 25% history dropout during training so
  relabelling legacy quiet.bin without move history has zero shift),
  captured-pair one-hots (10), and pending-five flags (2).
- KataGo auxiliary targets (zero extra latency at root inference):
    1. Policy head (361 logits, occupied cells masked)
    2. Opponent next-move policy head (361 logits, unmasked for capture replies)
    3. Value head (mean + max pool -> 1 logit, trained on search+result blend)
    4. Auxiliary scalar head (final capture margin / 5, log1p(remaining) / log(362))

Modes:
  python3 tf_v2.py train tf2_1.bin [tf2_2.bin ...] --out tf62m.pt [options]
  python3 tf_v2.py score tf62m.pt tf2_val.bin
  python3 tf_v2.py label tf62m.pt quiet.bin teacher.npy [--batch 512]
  python3 tf_v2.py check [--layers 4 --d 128 --heads 4 --ffn 384]
"""

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 19
CELLS = N * N
CAPS = 10
MATE_BOUND = 1_000_000 - 1000
NO_MOVE = 65535

# Matches TF2_RECORD (384 bytes) in src/tune.rs
TF2_REC = np.dtype([
    ("cells", "u1", CELLS),
    ("caps", "u1", 2),
    ("score", "<i4"),
    ("res", "u1"),
    ("game", "<u4"),
    ("mv", "<u2"),
    ("opp_mv", "<u2"),
    ("last1", "<u2"),
    ("last2", "<u2"),
    ("margin", "i1"),
    ("remaining", "<u2"),
    ("flags", "u1"),
])
assert TF2_REC.itemsize == 384

# Matches NN_RECORD (372 bytes) in src/tune.rs (legacy quiet.bin)
NN_REC = np.dtype([
    ("cells", "u1", CELLS),
    ("caps", "u1", 2),
    ("score", "<i4"),
    ("res", "u1"),
    ("game", "<u4"),
])
assert NN_REC.itemsize == 372


def build_symmetries():
    """8 dihedral permutations: new[i] = old[perm[i]], and inverse maps old_idx -> new_idx."""
    idx = np.arange(CELLS, dtype=np.int64).reshape(N, N)
    perms = []
    for k in range(4):
        r = np.rot90(idx, k)
        perms.append(r.reshape(-1).copy())
        perms.append(np.fliplr(r).reshape(-1).copy())
    perms = np.stack(perms, axis=0)  # (8, 361)
    invs = np.argsort(perms, axis=1)  # (8, 361): inv[s, old_pos] = new_pos
    return perms, invs


PERMS_NP, INVS_NP = build_symmetries()


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def rope_2d(head_dim: int, base: float = 100.0):
    quarter = head_dim // 4
    inv_freq = 1.0 / (base ** (torch.arange(0, quarter, dtype=torch.float32) / quarter))
    coords = torch.arange(N, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    ang = torch.cat([xx.reshape(-1, 1) * inv_freq.unsqueeze(0), yy.reshape(-1, 1) * inv_freq.unsqueeze(0)], dim=-1)
    return torch.cos(ang), torch.sin(ang)  # (361, head_dim // 2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w12 = nn.Linear(d, 2 * ffn, bias=False)
        self.w3 = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        qkv = self.qkv(self.n1(x)).view(b, s, 3, self.heads, self.hd)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(b, s, d))
        g, u = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x


class NetV2(nn.Module):
    def __init__(self, layers: int = 18, d: int = 512, heads: int = 16, ffn: int = 1536):
        super().__init__()
        assert d % heads == 0 and (d // heads) % 4 == 0
        self.cfg = dict(layers=layers, d=d, heads=heads, ffn=ffn)
        self.cell_emb = nn.Embedding(3, d)
        self.edge_emb = nn.Embedding(10, d)  # symmetric edge distance min(c, 18-c) in 0..9, summed for x and y (D4-equivariant!)
        self.last1_vec = nn.Parameter(torch.zeros(d))
        self.last2_vec = nn.Parameter(torch.zeros(d))
        self.global_proj = nn.Linear(CAPS + 2, d, bias=False)
        self.blocks = nn.ModuleList([Block(d, heads, ffn) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.policy = nn.Linear(d, 1)
        self.opp_policy = nn.Linear(d, 1)
        self.val_l1 = nn.Linear(2 * d, d // 2)
        self.val_out = nn.Linear(d // 2, 1)
        self.aux_out = nn.Linear(d // 2, 2)

        ex = torch.tensor([min(x, N - 1 - x) for _ in range(N) for x in range(N)], dtype=torch.long)
        ey = torch.tensor([min(y, N - 1 - y) for y in range(N) for _ in range(N)], dtype=torch.long)
        self.register_buffer("ex", ex, persistent=False)
        self.register_buffer("ey", ey, persistent=False)
        cos, sin = rope_2d(d // heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, cells: torch.Tensor, gvec: torch.Tensor, last1: torch.Tensor = None, last2: torch.Tensor = None):
        """
        cells: (B, 361) long in {0, 1, 2}
        gvec:  (B, 12) float [own_caps_oh(5), opp_caps_oh(5), own_pending, opp_pending]
        last1, last2: optional (B,) long in {0..360} or <0 / >=361 for none
        Returns: (policy(B,361), opp_policy(B,361), value(B,), aux(B,2))
        """
        b = cells.shape[0]
        # D4-equivariant border distance embedding: edge(x) + edge(y) is invariant under x<->y and flips!
        pos = self.edge_emb(self.ex) + self.edge_emb(self.ey)  # (361, d)
        x = self.cell_emb(cells) + pos.unsqueeze(0) + self.global_proj(gvec).unsqueeze(1)
        if last1 is not None:
            valid1 = (last1 >= 0) & (last1 < CELLS)
            if valid1.any():
                idx1 = last1.clamp(0, CELLS - 1)
                x = x + (F.one_hot(idx1, CELLS).to(x.dtype) * valid1.to(x.dtype).unsqueeze(1)).unsqueeze(-1) * self.last1_vec
        if last2 is not None:
            valid2 = (last2 >= 0) & (last2 < CELLS)
            if valid2.any():
                idx2 = last2.clamp(0, CELLS - 1)
                x = x + (F.one_hot(idx2, CELLS).to(x.dtype) * valid2.to(x.dtype).unsqueeze(1)).unsqueeze(-1) * self.last2_vec

        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        x = self.norm(x)
        pol = self.policy(x).squeeze(-1)
        opp = self.opp_policy(x).squeeze(-1)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
        vh = F.silu(self.val_l1(pooled))
        val = self.val_out(vh).squeeze(-1)
        aux = self.aux_out(vh)
        return pol, opp, val, aux


def make_gvec(caps: torch.Tensor, pending: torch.Tensor = None) -> torch.Tensor:
    b = caps.shape[0]
    c = caps.long().clamp(max=4)
    g = torch.zeros((b, CAPS + 2), device=caps.device, dtype=torch.float32)
    g.scatter_(1, c[:, :1], 1.0)
    g.scatter_(1, c[:, 1:2] + 5, 1.0)
    if pending is not None:
        g[:, 10:12] = pending.float()
    return g


def save_ckpt(path, model, ema_model=None, scale=1850.0, meta=None):
    src = ema_model if ema_model is not None else model
    raw = src._orig_mod if hasattr(src, "_orig_mod") else src
    payload = {"cfg": raw.cfg, "state": {k: v.detach().cpu() for k, v in raw.state_dict().items()}, "scale": scale}
    if meta:
        payload["meta"] = meta
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_ckpt(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = NetV2(**ck["cfg"]).to(device)
    m.load_state_dict(ck["state"])
    return m, ck


class MultiShard:
    def __init__(self, paths, dtype=TF2_REC):
        self.maps = [np.memmap(p, dtype=dtype, mode="r") for p in paths]
        self.lens = [len(m) for m in self.maps]
        self.ends = np.cumsum(self.lens)
        self.total = int(self.ends[-1])

    def split_train_val(self):
        tr_parts, va_parts = [], []
        off = 0
        for m in self.maps:
            g = m["game"]
            va = np.nonzero(g % 20 == 0)[0] + off
            tr = np.nonzero(g % 20 != 0)[0] + off
            tr_parts.append(tr)
            va_parts.append(va)
            off += len(m)
        return np.concatenate(tr_parts), np.concatenate(va_parts)

    def fetch(self, ids: np.ndarray):
        if len(self.maps) == 1:
            return np.array(self.maps[0][ids])
        out = np.empty(len(ids), dtype=self.maps[0].dtype)
        sids = np.searchsorted(self.ends, ids, side="right")
        for s in np.unique(sids):
            mask = sids == s
            base = int(self.ends[s - 1]) if s > 0 else 0
            out[mask] = self.maps[s][ids[mask] - base]
        return out


def prepare_batch(chunk, device, augment: bool, hist_drop: float, rng: np.random.Generator):
    cells = chunk["cells"].astype(np.int64)
    mv = chunk["mv"].astype(np.int64)
    opp = chunk["opp_mv"].astype(np.int64)
    l1 = chunk["last1"].astype(np.int64)
    l2 = chunk["last2"].astype(np.int64)

    if augment:
        s = rng.integers(0, 8, size=len(chunk))
        p = PERMS_NP[s]
        inv = INVS_NP[s]
        cells = np.take_along_axis(cells, p, axis=1)
        mv = inv[np.arange(len(chunk)), mv]
        has_opp = opp < CELLS
        opp = np.where(has_opp, inv[np.arange(len(chunk)), np.minimum(opp, CELLS - 1)], -1)
        has_l1 = l1 < CELLS
        l1 = np.where(has_l1, inv[np.arange(len(chunk)), np.minimum(l1, CELLS - 1)], -1)
        has_l2 = l2 < CELLS
        l2 = np.where(has_l2, inv[np.arange(len(chunk)), np.minimum(l2, CELLS - 1)], -1)
        if hist_drop > 0.0:
            drop = rng.random(len(chunk)) < hist_drop
            l1 = np.where(drop, -1, l1)
            l2 = np.where(drop, -1, l2)
    else:
        opp = np.where(opp < CELLS, opp, -1)
        l1 = np.where(l1 < CELLS, l1, -1)
        l2 = np.where(l2 < CELLS, l2, -1)

    flags = chunk["flags"]
    pending = np.stack([(flags >> 1) & 1, (flags >> 2) & 1], axis=1).astype(np.float32)
    quiet = (flags & 1).astype(np.bool_)
    blunder = ((flags >> 3) & 1).astype(np.bool_)
    aux = np.stack([chunk["margin"].astype(np.float32) / 5.0, np.log1p(chunk["remaining"].astype(np.float32)) / math.log(362.0)], axis=1)

    return (
        torch.from_numpy(cells).to(device, non_blocking=True),
        torch.from_numpy(chunk["caps"].copy()).to(device, non_blocking=True),
        torch.from_numpy(pending).to(device, non_blocking=True),
        torch.from_numpy(l1).to(device, non_blocking=True),
        torch.from_numpy(l2).to(device, non_blocking=True),
        torch.from_numpy(mv).to(device, non_blocking=True),
        torch.from_numpy(opp).to(device, non_blocking=True),
        torch.from_numpy(chunk["score"].astype(np.float32)).to(device, non_blocking=True),
        torch.from_numpy(chunk["res"].astype(np.float32) / 2.0).to(device, non_blocking=True),
        torch.from_numpy(aux).to(device, non_blocking=True),
        torch.from_numpy(quiet).to(device, non_blocking=True),
        torch.from_numpy(blunder).to(device, non_blocking=True),
    )


def compute_losses(model, batch, scale: float, lam: float, amp_dtype):
    cells, caps, pending, l1, l2, mv, opp, score, res, aux_t, quiet, blunder = batch
    gvec = make_gvec(caps, pending)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=cells.is_cuda and amp_dtype is not None):
        pol, opp_p, val, aux = model(cells, gvec, l1, l2)
    pol_f = pol.float().masked_fill(cells != 0, -1e9)
    # Mask blunder moves out of policy loss if flagged
    pol_target = torch.where(blunder, torch.full_like(mv, -100), mv)
    p_loss = F.cross_entropy(pol_f, pol_target, ignore_index=-100)
    o_loss = F.cross_entropy(opp_p.float(), opp, ignore_index=-1) if (opp >= 0).any() else pol_f.new_tensor(0.0)

    p_search = torch.sigmoid(score / scale)
    p_search = torch.where(score > MATE_BOUND, torch.ones_like(p_search), p_search)
    p_search = torch.where(score < -MATE_BOUND, torch.zeros_like(p_search), p_search)
    v_target = lam * p_search + (1.0 - lam) * res
    v_bce_all = F.binary_cross_entropy_with_logits(val.float(), v_target, reduction="none")
    # Emphasize quiet positions (weight 1.0) while still learning from tactical positions (weight 0.25)
    v_w = torch.where(quiet, torch.ones_like(v_bce_all), torch.full_like(v_bce_all, 0.25))
    v_loss = (v_bce_all * v_w).sum() / v_w.sum().clamp_min(1.0)
    a_loss = F.smooth_l1_loss(aux.float(), aux_t)

    total = p_loss + 0.15 * o_loss + 1.5 * v_loss + 0.25 * a_loss
    res_bce_q = F.binary_cross_entropy_with_logits(val.float()[quiet], res[quiet], reduction="sum") if quiet.any() else val.new_tensor(0.0)
    top1 = (pol_f.argmax(dim=1) == mv).float().sum()
    return total, p_loss.detach(), o_loss.detach(), v_loss.detach(), a_loss.detach(), res_bce_q.detach(), int(quiet.sum().item()), float(top1.item())


@torch.no_grad()
def evaluate(model, shard, val_ids, args, device, amp_dtype):
    model.eval()
    rng = np.random.default_rng(0)
    n_tot = n_q = 0
    s_p = s_o = s_v = s_a = s_rq = s_top1 = 0.0
    for i in range(0, len(val_ids), args.eval_batch):
        sel = val_ids[i : i + args.eval_batch]
        batch = prepare_batch(shard.fetch(sel), device, False, 0.0, rng)
        _, pl, ol, vl, al, rq, nq, top1 = compute_losses(model, batch, args.scale, args.lam, amp_dtype)
        bs = len(sel)
        s_p += pl.item() * bs
        s_o += ol.item() * bs
        s_v += vl.item() * bs
        s_a += al.item() * bs
        s_rq += rq.item()
        n_q += nq
        s_top1 += top1
        n_tot += bs
    model.train()
    return {
        "policy": s_p / max(n_tot, 1),
        "opp": s_o / max(n_tot, 1),
        "val_blend": s_v / max(n_tot, 1),
        "aux": s_a / max(n_tot, 1),
        "quiet_res_bce": s_rq / max(n_q, 1),
        "top1": s_top1 / max(n_tot, 1),
    }


def cmd_train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else None)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    shard = MultiShard(args.data, TF2_REC)
    tr_ids, va_ids = shard.split_train_val()
    if args.max_val and len(va_ids) > args.max_val:
        rng_v = np.random.default_rng(args.seed)
        va_ids = np.sort(rng_v.choice(va_ids, size=args.max_val, replace=False))

    model = NetV2(args.layers, args.d, args.heads, args.ffn).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"NetV2 {model.cfg} params={n_params/1e6:.2f}M device={device} amp={amp_dtype} | "
          f"total={shard.total} train={len(tr_ids)} val={len(va_ids)}", flush=True)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW([{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))

    steps_per_ep = (len(tr_ids) + args.batch - 1) // args.batch
    total_steps = args.epochs * steps_per_ep
    if args.max_steps and args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(0.03 * total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = np.random.default_rng(args.seed)
    gstep = 0
    best_score = math.inf
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    t_train_start = time.time()
    deadline = (t_train_start + args.max_hours * 3600.0) if args.max_hours > 0 else float("inf")
    stop_early = False

    for ep in range(1, args.epochs + 1):
        if stop_early:
            break
        t0 = time.time()
        order = rng.permutation(tr_ids)
        sum_p = sum_v = sum_tot = 0.0
        n_ep = 0
        for step_i in range(0, len(order), args.batch):
            if gstep >= total_steps:
                stop_early = True
                break
            if time.time() >= deadline:
                print(f"Reached --max-hours {args.max_hours:.2f}h at ep {ep} step {step_i//args.batch}/{steps_per_ep}; wrapping up.", flush=True)
                stop_early = True
                break
            sel = np.sort(order[step_i : step_i + args.batch])
            batch = prepare_batch(shard.fetch(sel), device, True, args.hist_drop, rng)
            lr = lr_at(gstep)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss, pl, ol, vl, al, _, _, _ = compute_losses(model, batch, args.scale, args.lam, amp_dtype)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            # EMA update
            with torch.no_grad():
                d_ema = min(args.ema, (1 + gstep) / (10 + gstep))
                for pe, pm in zip(ema.parameters(), raw_model.parameters()):
                    pe.lerp_(pm, 1.0 - d_ema)

            bs = len(sel)
            sum_tot += loss.item() * bs
            sum_p += pl.item() * bs
            sum_v += vl.item() * bs
            n_ep += bs
            gstep += 1
            if args.log_every and (gstep % args.log_every == 0):
                dt = time.time() - t0
                print(f"  ep {ep} step {step_i//args.batch}/{steps_per_ep} lr={lr:.2e} "
                      f"tot={sum_tot/n_ep:.4f} pol={sum_p/n_ep:.4f} val={sum_v/n_ep:.4f} "
                      f"({n_ep/max(dt,1e-3):.0f} pos/s, {dt:.0f}s)", flush=True)
            if args.val_every and (gstep % args.val_every == 0):
                m = evaluate(ema, shard, va_ids, args, device, amp_dtype)
                comb = m["policy"] + 1.5 * m["quiet_res_bce"]
                print(f"  [mid-val gstep {gstep}] EMA val pol={m['policy']:.4f} top1={100*m['top1']:.2f}% "
                      f"opp={m['opp']:.4f} quiet_res_BCE={m['quiet_res_bce']:.5f} aux={m['aux']:.4f}", flush=True)
                if comb < best_score:
                    best_score = comb
                    save_ckpt(args.out, model, ema_model=ema, scale=args.scale, meta={"epoch": ep, "gstep": gstep, "val": m})
                    print(f"    -> saved best checkpoint to {args.out}", flush=True)

        if n_ep > 0:
            m = evaluate(ema, shard, va_ids, args, device, amp_dtype)
            dt = time.time() - t0
            comb = m["policy"] + 1.5 * m["quiet_res_bce"]
            print(f"epoch {ep}/{args.epochs} ({dt:.0f}s): train_pol={sum_p/n_ep:.4f} train_val={sum_v/n_ep:.4f} | "
                  f"EMA val pol={m['policy']:.4f} top1={100*m['top1']:.2f}% opp={m['opp']:.4f} "
                  f"quiet_res_BCE={m['quiet_res_bce']:.5f} aux={m['aux']:.4f}", flush=True)
            if comb < best_score:
                best_score = comb
                save_ckpt(args.out, model, ema_model=ema, scale=args.scale, meta={"epoch": ep, "gstep": gstep, "val": m})
                print(f"  -> saved best checkpoint to {args.out}", flush=True)
    print(f"DONE best_comb={best_score:.5f} wall={time.time()-t_train_start:.1f}s -> {args.out}", flush=True)


@torch.no_grad()
def cmd_label(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else None)
    model, _ = load_ckpt(args.ckpt, device)
    model.eval()
    if device.type == "cuda":
        model = torch.compile(model)
    recs = np.memmap(args.quiet, dtype=NN_REC, mode="r")
    n = len(recs)
    out = np.empty((n, 1), dtype=np.float32)
    t0 = time.time()
    for step_idx, i in enumerate(range(0, n, args.batch), 1):
        ch = recs[i : min(i + args.batch, n)]
        cells = torch.from_numpy(np.ascontiguousarray(ch["cells"]).astype(np.int64)).to(device)
        caps = torch.from_numpy(np.ascontiguousarray(ch["caps"])).to(device)
        gvec = make_gvec(caps, None)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda" and amp_dtype is not None):
            _, _, val, _ = model(cells, gvec, None, None)
        out[i : i + len(ch), 0] = torch.sigmoid(val.float()).cpu().numpy()
        if step_idx % 1000 == 0:
            done = min(i + args.batch, n)
            dt = time.time() - t0
            print(f"  labeled {done}/{n} ({100.0*done/n:.1f}%) at {done/max(dt,1e-3):.0f} pos/s ({dt:.0f}s)", flush=True)
    np.save(args.out, out)
    va = np.nonzero(recs["game"] % 20 == 0)[0]
    p = np.clip(out[va, 0], 1e-6, 1.0 - 1e-6)
    res = recs["res"][va].astype(np.float32) / 2.0
    bce = float(-(res * np.log(p) + (1.0 - res) * np.log(1.0 - p)).mean())
    print(f"Labeled {n} quiet positions in {time.time()-t0:.1f}s -> {args.out} | val result BCE ({len(va)} pos) = {bce:.5f}", flush=True)


@torch.no_grad()
def cmd_check(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(42)
    # 1. Verify D4 permutation/inverse index consistency for cells, mv, opp_mv, last1/last2
    grid = np.arange(CELLS, dtype=np.int64)
    for s in range(8):
        transformed = grid[PERMS_NP[s]]
        for orig_pos in (0, 18, 180, 342, 360):
            new_pos = INVS_NP[s, orig_pos]
            assert transformed[new_pos] == orig_pos, f"perm/inv mismatch s={s} pos={orig_pos}"

    # 2. Verify forward pass shapes, finiteness, and optional last1/last2 history dropout
    m = NetV2(args.layers, args.d, args.heads, args.ffn).to(device).eval()
    n_params = sum(p.numel() for p in m.parameters())
    cells = torch.randint(0, 3, (4, CELLS), device=device)
    caps = torch.randint(0, 5, (4, 2), device=device)
    pend = torch.randint(0, 2, (4, 2), device=device).float()
    gvec = make_gvec(caps, pend)
    l1 = torch.tensor([180, 0, -1, 360], device=device)
    l2 = torch.tensor([181, -1, -1, 359], device=device)
    p1, o1, v1, a1 = m(cells, gvec, l1, l2)
    p2, o2, v2, a2 = m(cells, gvec, None, None)
    assert p1.shape == (4, CELLS) and o1.shape == (4, CELLS) and v1.shape == (4,) and a1.shape == (4, 2)
    assert all(torch.isfinite(t).all() for t in (p1, o1, v1, a1, p2, o2, v2, a2))
    # With zero-initialized last1/last2 vecs, with-history and without-history match identically at init
    assert (p1 - p2).abs().max().item() < 1e-6
    m62 = NetV2(18, 512, 16, 1536)
    p62 = sum(p.numel() for p in m62.parameters())
    print(f"OK: NetV2 {m.cfg} ({n_params/1e6:.2f}M) forward & D4 perm/inv passed | 62M target = {p62/1e6:.2f}M params")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("data", nargs="+", help="TF2_RECORD .bin files from Gomoku --dumptf2")
    pt.add_argument("--out", required=True)
    pt.add_argument("--layers", type=int, default=18)
    pt.add_argument("--d", type=int, default=512)
    pt.add_argument("--heads", type=int, default=16)
    pt.add_argument("--ffn", type=int, default=1536)
    pt.add_argument("--epochs", type=int, default=8)
    pt.add_argument("--batch", type=int, default=128)
    pt.add_argument("--eval-batch", type=int, default=256)
    pt.add_argument("--lr", type=float, default=6e-4)
    pt.add_argument("--wd", type=float, default=1e-2)
    pt.add_argument("--ema", type=float, default=0.999)
    pt.add_argument("--scale", type=float, default=1850.0)
    pt.add_argument("--lam", type=float, default=0.5)
    pt.add_argument("--hist-drop", type=float, default=0.25)
    pt.add_argument("--max-val", type=int, default=100_000)
    pt.add_argument("--log-every", type=int, default=1000)
    pt.add_argument("--val-every", type=int, default=0, help="optional mid-epoch validation & checkpoint interval in steps")
    pt.add_argument("--max-steps", type=int, default=0, help="optional step budget (also sets cosine LR horizon)")
    pt.add_argument("--max-hours", type=float, default=0.0, help="optional hard wall-time cap in hours")
    pt.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    pt.add_argument("--seed", type=int, default=1)
    pt.add_argument("--cpu", action="store_true")

    pl = sub.add_parser("label")
    pl.add_argument("ckpt")
    pl.add_argument("quiet")
    pl.add_argument("out")
    pl.add_argument("--batch", type=int, default=512)
    pl.add_argument("--cpu", action="store_true")

    pc = sub.add_parser("check")
    pc.add_argument("--layers", type=int, default=4)
    pc.add_argument("--d", type=int, default=128)
    pc.add_argument("--heads", type=int, default=4)
    pc.add_argument("--ffn", type=int, default=384)
    pc.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    {"train": cmd_train, "label": cmd_label, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
