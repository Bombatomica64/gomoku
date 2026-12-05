"""Reinforcement learning (KataGo-style GPU-batched PUCT MCTS Expert Iteration)
for the Gomoku policy/value transformer.

Scheme:
  1. Self-play (GPU-batched, multi-GPU): N parallel games per GPU run C99 PUCT
     MCTS (tools/nn/mcts_env.c, verified bit-for-bit against src/board.rs) with:
       - Playout Cap Randomization (PCR): p_full fraction of moves get a full
         search (e.g. 160 sims + Dirichlet root noise) and record soft MCTS
         visit distributions; the rest get a fast search (e.g. 32 sims) and
         record value-only targets.
       - Random D4 symmetry on every leaf NN evaluation (averages out axial
         2D RoPE orientation bias and distills D4 equivariance into targets).
       - 75% random 3-7 stone openings in the 9x9 centre (matching --arena) +
         25% empty-board openings, temperature-annealed move sampling.
  2. Training: warm-started from the current checkpoint, trains on a sliding
     replay window of recent RL iterations (soft policy CE on MCTS visits +
     value BCE on 0.5*Q_root + 0.5*outcome) mixed with a supervised anchor
     slice (anti-forgetting), using cosine LR, EMA weights, and D4 augmentation.
  3. Evaluation: every iteration measures both held-out supervised validation
     metrics and a paired GPU MCTS arena match against the initial baseline net.
  4. Export: writes standard GMT1 weights compatible with src/tf.rs & --tfcheck.

Usage:
    python tools/nn/rl.py --init tf.pt --anchor tf-r3.bin --out-dir out_rl \\
        --iters 6 --games 2400 --hours 3.5
"""

import argparse
import ctypes
import gc
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tf as tfmod

CELLS = tfmod.CELLS
RL_K = tfmod.RL_K
RL_REC = tfmod.RL_REC


def compile_mcts_lib(c_path=None, so_path=None):
    """Compile tools/nn/mcts_env.c into a shared library if needed and load it."""
    here = Path(__file__).resolve().parent
    c_path = Path(c_path) if c_path else (here / "mcts_env.c")
    so_path = Path(so_path) if so_path else (here / "libmcts_env.so")
    if not so_path.exists() or (c_path.exists() and c_path.stat().st_mtime > so_path.stat().st_mtime):
        cmd = ["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.mcts_init_tables.argtypes = []
    lib.mcts_batch_create.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.mcts_batch_create.restype = ctypes.c_void_p
    lib.mcts_batch_destroy.argtypes = [ctypes.c_void_p]
    lib.mcts_reset_game.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.mcts_reset_game.restype = ctypes.c_int
    lib.mcts_reset_opening.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.mcts_reset_opening.restype = ctypes.c_int
    lib.mcts_get_state.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.mcts_start_move.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    lib.mcts_step_select.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.mcts_step_select.restype = ctypes.c_int
    lib.mcts_step_expand.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.mcts_poll_done.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mcts_poll_done.restype = ctypes.c_int
    lib.mcts_finish_move.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.mcts_finish_move.restype = ctypes.c_int
    lib.mcts_init_tables()
    return lib


def load_model(ckpt_path, device, compile_model=False):
    c = torch.load(ckpt_path, map_location="cpu")
    raw = tfmod.Net(**c["cfg"]).to(device)
    raw.load_state_dict(c["state"])
    raw.eval()
    m = torch.compile(raw) if (compile_model and str(device).startswith("cuda")) else raw
    return raw, m, c


@torch.inference_mode()
def infer_batch(model, cells_np, caps_np, ne, batch_cap, device, syms=None, inv=None):
    """Run fp16 GPU inference on fixed shape batch_cap (avoids torch.compile
    recompilation) with optional random D4 symmetry per leaf."""
    cells_t = torch.from_numpy(cells_np).to(device=device, dtype=torch.int64, non_blocking=True)
    caps_t = torch.from_numpy(caps_np).to(device=device, non_blocking=True)
    k = None
    if syms is not None:
        k = torch.randint(0, 8, (batch_cap,), device=device)
        cells_t = torch.gather(cells_t, 1, syms[k])
    with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
        pol, val = model(cells_t.int(), tfmod.caps_onehot(caps_t))
    if syms is not None:
        # Un-permute policy logits back to original orientation: orig[i] = new[inv[k, i]].
        pol = torch.gather(pol, 1, inv[k])
    return (
        np.ascontiguousarray(pol[:ne].float().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(val[:ne].float().cpu().numpy(), dtype=np.float32),
    )


def selfplay_worker(rank, world, ckpt_path, out_path, cfg):
    """One self-play worker pinned to one GPU (or CPU)."""
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    seed = cfg["seed"] + rank * 10007
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    lib = compile_mcts_lib(cfg["c_path"], cfg["so_path"])
    _, model, _ = load_model(ckpt_path, device, compile_model=cfg["compile"])
    sy = tfmod.symmetries()
    syms = torch.tensor(np.array(sy), dtype=torch.long, device=device)
    inv = torch.tensor(np.array([np.argsort(x) for x in sy]), dtype=torch.long, device=device)

    B = cfg["parallel_games"]
    target_games = cfg["games_per_worker"]
    mb = lib.mcts_batch_create(B, seed)

    # Per-slot trajectory buffers
    trajs = [[] for _ in range(B)]
    open_plies = [0] * B
    is_full_move = [False] * B

    def start_next_move(g):
        full = bool(rng.random() < cfg["p_full"])
        is_full_move[g] = full
        sims = cfg["sims_full"] if full else cfg["sims_fast"]
        lib.mcts_start_move(
            mb, g, sims, int(full),
            ctypes.c_float(cfg["dir_alpha"]),
            ctypes.c_float(cfg["noise_eps"]),
            ctypes.c_float(cfg["c_puct"]),
            ctypes.c_float(cfg["fpu_red"]),
        )

    for g in range(B):
        use_rand_open = int(rng.random() < cfg["rand_open_prob"])
        open_plies[g] = lib.mcts_reset_game(mb, g, use_rand_open)
        start_next_move(g)

    out_cells = np.zeros((B, CELLS), dtype=np.uint8)
    out_caps = np.zeros((B, 2), dtype=np.uint8)
    out_games = np.zeros(B, dtype=np.int32)
    out_sides = np.zeros(B, dtype=np.int32)
    done_games = np.zeros(B, dtype=np.int32)

    st_cells = np.zeros(CELLS, dtype=np.uint8)
    st_caps = np.zeros(2, dtype=np.uint8)
    c_side = ctypes.c_int(0)
    c_ply = ctypes.c_int(0)
    c_status = ctypes.c_int(0)
    pol_idx = np.zeros(RL_K, dtype=np.uint16)
    pol_prob = np.zeros(RL_K, dtype=np.float32)
    q_val = ctypes.c_float(0.0)
    mv_val = ctypes.c_uint16(0)

    records = []
    games_done = 0
    total_evals = 0
    wins = [0, 0, 0]  # black, white, draw
    t0 = time.time()

    while games_done < target_games:
        ne = lib.mcts_step_select(
            mb, out_cells.ctypes.data, out_caps.ctypes.data,
            out_games.ctypes.data, out_sides.ctypes.data,
        )
        if ne > 0:
            total_evals += ne
            pl, vl = infer_batch(model, out_cells, out_caps, ne, B, device, syms=syms, inv=inv)
            lib.mcts_step_expand(mb, ne, out_games.ctypes.data, pl.ctypes.data, vl.ctypes.data)

        nd = lib.mcts_poll_done(mb, done_games.ctypes.data)
        for j in range(nd):
            g = int(done_games[j])
            lib.mcts_get_state(
                mb, g, st_cells.ctypes.data, st_caps.ctypes.data,
                ctypes.byref(c_side), ctypes.byref(c_ply), ctypes.byref(c_status),
            )
            rel_ply = c_ply.value - open_plies[g]
            if rel_ply < 8:
                temp = cfg["temp_early"]
            elif rel_ply < 14:
                temp = 0.5
            else:
                temp = cfg["temp_late"]

            new_st = lib.mcts_finish_move(
                mb, g, ctypes.c_float(temp),
                pol_idx.ctypes.data, pol_prob.ctypes.data,
                ctypes.byref(q_val), ctypes.byref(mv_val),
            )
            # Record position (only train policy on full-playout moves that aren't hopeless losses).
            has_pol = 1 if (is_full_move[g] and q_val.value > 0.02) else 0
            trajs[g].append((
                st_cells.copy(), st_caps.copy(), c_side.value,
                float(q_val.value), has_pol, pol_idx.copy(), pol_prob.astype(np.float16).copy(),
            ))

            game_over = (new_st != 0) or (c_ply.value + 1 >= cfg["max_ply"])
            if game_over:
                if new_st == 1:
                    rb = 2  # black won
                    wins[0] += 1
                elif new_st == 2:
                    rb = 0  # white won
                    wins[1] += 1
                else:
                    rb = 1  # draw
                    wins[2] += 1
                for cells_s, caps_s, side_s, q_s, hp_s, pi_s, pp_s in trajs[g]:
                    res_s = rb if side_s == 0 else (2 - rb)
                    records.append((cells_s, caps_s, q_s, res_s, hp_s, pi_s, pp_s))
                trajs[g].clear()
                games_done += 1
                if rank == 0 and (games_done % max(target_games // 4, 50) == 0 or games_done == target_games):
                    dt = max(time.time() - t0, 1e-3)
                    print(
                        f"  [selfplay gpu0] {games_done}/{target_games} games ({len(records)} pos, "
                        f"{total_evals / dt:.0f} eval/s, B/W/D={wins[0]}/{wins[1]}/{wins[2]}, {dt:.0f}s)",
                        flush=True,
                    )
                if games_done < target_games:
                    use_rand_open = int(rng.random() < cfg["rand_open_prob"])
                    open_plies[g] = lib.mcts_reset_game(mb, g, use_rand_open)
                    start_next_move(g)
            else:
                start_next_move(g)

    lib.mcts_batch_destroy(mb)
    arr = np.empty(len(records), dtype=RL_REC)
    for i, (c_s, cp_s, q_s, r_s, hp_s, pi_s, pp_s) in enumerate(records):
        arr["cells"][i] = c_s
        arr["caps"][i] = cp_s
        arr["q"][i] = q_s
        arr["res"][i] = r_s
        arr["has_pol"][i] = hp_s
        arr["pol_idx"][i] = pi_s
        arr["pol_prob"][i] = pp_s
    arr.tofile(out_path)


def generate_selfplay(ckpt_path, out_path, cfg):
    world = torch.cuda.device_count() if (torch.cuda.is_available() and not cfg["single_gpu"]) else 1
    per = math.ceil(cfg["games"] / world)
    wcfg = dict(cfg, games_per_worker=per)
    if world > 1:
        import torch.multiprocessing as mp
        parts = [f"{out_path}.rank{r}" for r in range(world)]
        ctx = mp.get_context("spawn")
        procs = []
        for r in range(world):
            p = ctx.Process(target=selfplay_worker, args=(r, world, ckpt_path, parts[r], wcfg))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"selfplay worker exited with code {p.exitcode}")
        arrs = [np.fromfile(p, dtype=RL_REC) for p in parts]
        merged = np.concatenate(arrs)
        merged.tofile(out_path)
        for p in parts:
            os.remove(p)
        return merged
    else:
        selfplay_worker(0, 1, ckpt_path, out_path, wcfg)
        return np.fromfile(out_path, dtype=RL_REC)


def make_fixed_openings(lib, pairs, seed=9001):
    """Deterministic distinct legal 3-7 stone openings in the 9x9 centre for paired eval."""
    rng = np.random.default_rng(seed)
    openings = []
    seen = set()
    probe = lib.mcts_batch_create(1, seed)
    while len(openings) < pairs:
        n = int(rng.integers(3, 8))
        seq = [9 * 19 + 9]
        used = {seq[0]}
        while len(seq) < n:
            x = int(rng.integers(5, 14))
            y = int(rng.integers(5, 14))
            idx = y * 19 + x
            if idx not in used:
                used.add(idx)
                seq.append(idx)
        key = tuple(sorted((i % 2, m) for i, m in enumerate(seq)))
        if key in seen:
            continue
        arr = np.array(seq, dtype=np.uint16)
        if lib.mcts_reset_opening(probe, 0, arr.ctypes.data, len(arr)) < 0:
            continue
        seen.add(key)
        openings.append(arr)
    lib.mcts_batch_destroy(probe)
    return openings


@torch.inference_mode()
def eval_mcts_match(ckpt_a, ckpt_b, pairs, sims, c_path, so_path, compile_model=False, seed=9001):
    """Paired GPU MCTS match: Model A vs Model B from identical openings with swapped colours."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    lib = compile_mcts_lib(c_path, so_path)
    _, model_a, _ = load_model(ckpt_a, device, compile_model=compile_model)
    _, model_b, _ = load_model(ckpt_b, device, compile_model=compile_model)

    openings = make_fixed_openings(lib, pairs, seed=seed)
    tasks = [(oi, True) for oi in range(pairs)] + [(oi, False) for oi in range(pairs)]
    B = min(len(tasks), 64)
    mb = lib.mcts_batch_create(B, seed)

    slot_task = [-1] * B
    next_task = 0
    pair_pts = [[0.0, 0] for _ in range(pairs)]
    wins_a = wins_b = draws = 0

    def assign(g):
        nonlocal next_task
        if next_task >= len(tasks):
            slot_task[g] = -1
            return False
        t_idx = next_task
        next_task += 1
        oi, _ = tasks[t_idx]
        op = openings[oi]
        lib.mcts_reset_opening(mb, g, op.ctypes.data, len(op))
        slot_task[g] = t_idx
        lib.mcts_start_move(mb, g, sims, 0, ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(1.5), ctypes.c_float(0.2))
        return True

    active_slots = 0
    for g in range(B):
        if assign(g):
            active_slots += 1

    out_cells = np.zeros((B, CELLS), dtype=np.uint8)
    out_caps = np.zeros((B, 2), dtype=np.uint8)
    out_games = np.zeros(B, dtype=np.int32)
    out_sides = np.zeros(B, dtype=np.int32)
    done_games = np.zeros(B, dtype=np.int32)
    pol_idx = np.zeros(RL_K, dtype=np.uint16)
    pol_prob = np.zeros(RL_K, dtype=np.float32)
    q_val = ctypes.c_float(0.0)
    mv_val = ctypes.c_uint16(0)
    st_cells = np.zeros(CELLS, dtype=np.uint8)
    st_caps = np.zeros(2, dtype=np.uint8)
    c_side = ctypes.c_int(0)
    c_ply = ctypes.c_int(0)
    c_status = ctypes.c_int(0)

    buf_cells = np.zeros((B, CELLS), dtype=np.uint8)
    buf_caps = np.zeros((B, 2), dtype=np.uint8)

    while active_slots > 0:
        ne = lib.mcts_step_select(
            mb, out_cells.ctypes.data, out_caps.ctypes.data,
            out_games.ctypes.data, out_sides.ctypes.data,
        )
        if ne > 0:
            # Route leaves to Model A or Model B based on which model owns the current root move.
            idx_a, idx_b = [], []
            for i in range(ne):
                g = int(out_games[i])
                _, a_black = tasks[slot_task[g]]
                a_color = 0 if a_black else 1
                if int(out_sides[i]) == a_color:
                    idx_a.append(i)
                else:
                    idx_b.append(i)
            pl_all = np.zeros((ne, CELLS), dtype=np.float32)
            vl_all = np.zeros(ne, dtype=np.float32)
            for idxs, mdl in ((idx_a, model_a), (idx_b, model_b)):
                if not idxs:
                    continue
                m = len(idxs)
                if compile_model:
                    buf_cells[:m] = out_cells[idxs]
                    buf_caps[:m] = out_caps[idxs]
                    pl, vl = infer_batch(mdl, buf_cells, buf_caps, m, B, device)
                else:
                    pl, vl = infer_batch(mdl, np.ascontiguousarray(out_cells[idxs]), np.ascontiguousarray(out_caps[idxs]), m, m, device)
                pl_all[idxs] = pl
                vl_all[idxs] = vl
            lib.mcts_step_expand(mb, ne, out_games.ctypes.data, pl_all.ctypes.data, vl_all.ctypes.data)

        nd = lib.mcts_poll_done(mb, done_games.ctypes.data)
        for j in range(nd):
            g = int(done_games[j])
            new_st = lib.mcts_finish_move(
                mb, g, ctypes.c_float(0.0),
                pol_idx.ctypes.data, pol_prob.ctypes.data,
                ctypes.byref(q_val), ctypes.byref(mv_val),
            )
            lib.mcts_get_state(
                mb, g, st_cells.ctypes.data, st_caps.ctypes.data,
                ctypes.byref(c_side), ctypes.byref(c_ply), ctypes.byref(c_status),
            )
            if new_st != 0 or c_ply.value >= 160:
                oi, a_black = tasks[slot_task[g]]
                a_color = 0 if a_black else 1
                if new_st == 1:
                    pts = 1.0 if a_color == 0 else 0.0
                elif new_st == 2:
                    pts = 1.0 if a_color == 1 else 0.0
                else:
                    pts = 0.5
                if pts == 1.0:
                    wins_a += 1
                elif pts == 0.0:
                    wins_b += 1
                else:
                    draws += 1
                pair_pts[oi][0] += pts
                pair_pts[oi][1] += 1
                if not assign(g):
                    active_slots -= 1
            else:
                lib.mcts_start_move(mb, g, sims, 0, ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(1.5), ctypes.c_float(0.2))

    lib.mcts_batch_destroy(mb)
    n = wins_a + wins_b + draws
    score = (wins_a + 0.5 * draws) / max(n, 1)
    elo = -400.0 * math.log10(1.0 / score - 1.0) if 0.0 < score < 1.0 else (999.0 if score >= 1.0 else -999.0)
    full = [p[0] / 2.0 for p in pair_pts if p[1] == 2]
    m = len(full)
    mean = sum(full) / max(m, 1)
    var = sum((x - mean) ** 2 for x in full) / max(m - 1, 1)
    se = math.sqrt(var / max(m, 1))
    elo_err = 400.0 / math.log(10.0) * se / max(score * (1.0 - score), 1e-6) * 1.96
    return wins_a, wins_b, draws, score, elo, elo_err


def train_rl_step(ckpt_in, ckpt_out, rl_files, anchor_data, args, iter_idx):
    """Fine-tune the transformer on RL replay buffer + supervised anchor mix."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cuda = device.startswith("cuda")
    torch.manual_seed(args.seed + iter_idx * 97)

    c = torch.load(ckpt_in, map_location="cpu")
    raw = tfmod.Net(**c["cfg"]).to(device)
    raw.load_state_dict(c["state"])
    model = torch.compile(raw) if (cuda and args.compile) else raw

    # Load sliding window of RL records onto GPU.
    rl_recs = np.concatenate([np.fromfile(p, dtype=RL_REC) for p in rl_files])
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    rl_cells = t(rl_recs["cells"])
    rl_caps = t(rl_recs["caps"])
    rl_q = t(rl_recs["q"])
    rl_res = t(rl_recs["res"]).float() / 2.0
    rl_vt = args.rl_lam * rl_q + (1.0 - args.rl_lam) * rl_res
    rl_hp = t(rl_recs["has_pol"]) != 0
    rl_pi = t(rl_recs["pol_idx"].astype(np.int16))
    rl_pp = t(rl_recs["pol_prob"])
    n_rl = len(rl_recs)

    sy = tfmod.symmetries()
    syms = torch.tensor(np.array(sy), dtype=torch.long, device=device)
    inv = torch.tensor(np.array([np.argsort(x) for x in sy]), dtype=torch.long, device=device)

    bs = args.batch
    steps_per_ep = max(n_rl // bs, 1)
    total_steps = max(args.train_epochs * steps_per_ep, 1)

    decay = [p for p in raw.parameters() if p.dim() >= 2]
    other = [p for p in raw.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": other, "weight_decay": 0.0}],
        lr=args.lr,
        fused=cuda,
    )
    warmup = max(int(0.05 * total_steps), 1)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = min((step - warmup) / max(total_steps - warmup, 1), 1.0)
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    ema = {k: v.detach().clone() for k, v in raw.state_dict().items()} if args.ema > 0 else None

    # Anchor iterator (for anti-forgetting)
    n_anc = tfmod.Data.size(anchor_data.train) if anchor_data is not None else 0
    anc_bs = int(round(bs * args.anchor_frac)) if n_anc > 0 else 0
    rl_bs = bs - anc_bs

    t0 = time.time()
    for ep in range(args.train_epochs):
        order = torch.randperm(n_rl, device=device)
        anc_order = torch.randperm(n_anc, device=device) if anc_bs > 0 else None
        anc_pos = 0
        run = torch.zeros(4, device=device)
        n_steps = n_rl // rl_bs
        for step in range(n_steps):
            idx = order[step * rl_bs : (step + 1) * rl_bs]
            cells = rl_cells[idx]
            caps = rl_caps[idx]
            vt = rl_vt[idx]
            hp = rl_hp[idx]
            pi = rl_pi[idx].long()
            pp = rl_pp[idx]

            # D4 symmetry on RL batch
            k = torch.randint(0, 8, (rl_bs,), device=device)
            cells = torch.gather(cells, 1, syms[k])
            pi = inv[k.unsqueeze(1), pi]

            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                pol, val = model(cells.int(), tfmod.caps_onehot(caps))
                lp_rl = tfmod.soft_policy_loss(pol, pi, pp, hp)
                lv_rl = F.binary_cross_entropy_with_logits(val, vt)
                loss = lp_rl + args.vw * lv_rl

            if anc_bs > 0:
                if anc_pos + anc_bs > n_anc:
                    anc_order = torch.randperm(n_anc, device=device)
                    anc_pos = 0
                aidx = anc_order[anc_pos : anc_pos + anc_bs]
                anc_pos += anc_bs
                acells = anchor_data.train["cells"][aidx]
                acaps = anchor_data.train["caps"][aidx]
                avt = anchor_data.train["vt"][aidx]
                akeep = anchor_data.train["keep"][aidx]
                amove = anchor_data.train["move"][aidx].long()
                ak = torch.randint(0, 8, (anc_bs,), device=device)
                acells = torch.gather(acells, 1, syms[ak])
                amove = inv[ak, amove]
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    apol, aval = model(acells.int(), tfmod.caps_onehot(acaps))
                    lp_a = tfmod.policy_loss_legal(apol, acells, amove, akeep, smooth=0.02)
                    lv_a = F.binary_cross_entropy_with_logits(aval, avt)
                w_a = args.anchor_frac
                loss = (1.0 - w_a) * loss + w_a * (lp_a + args.vw * lv_a)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            old_scale = scaler.get_scale() if cuda else 1.0
            scaler.step(opt)
            scaler.update()
            if not cuda or scaler.get_scale() >= old_scale:
                sched.step()
                if ema is not None:
                    d = args.ema
                    with torch.no_grad():
                        for kk, vv in raw.state_dict().items():
                            ema[kk].mul_(d).add_(vv, alpha=1.0 - d)
            with torch.no_grad():
                top1 = ((pol.argmax(dim=1) == pi[:, 0]).float() * hp.float()).sum() / hp.float().sum().clamp(min=1.0)
                run += torch.stack([lp_rl.detach(), lv_rl.detach(), top1, hp.float().mean()])
        sp, sv, sa, sh = (run / max(n_steps, 1)).tolist()
        print(
            f"  [train iter {iter_idx} ep {ep + 1}/{args.train_epochs}] "
            f"rl_pol {sp:.3f} rl_val {sv:.4f} mcts_top1 {sa:.3f} (full_frac {sh:.2f}, {time.time() - t0:.0f}s)",
            flush=True,
        )

    save_state = ema if ema is not None else raw.state_dict()
    torch.save({"cfg": raw.cfg, "state": {k: v.cpu() for k, v in save_state.items()}, "scale": c.get("scale", 2200.0)}, ckpt_out)
    if anchor_data is not None:
        raw.load_state_dict(save_state)
        p, vb, vr, a, qa = tfmod.evaluate(raw, anchor_data, 2 * bs)
        print(
            f"  [val iter {iter_idx}] sup_pol {p:.3f} sup_top1 {a:.3f} quiet_top1 {qa:.3f} "
            f"v_bld {vb:.4f} v_res {vr:.4f}",
            flush=True,
        )
        return p, vb, vr, a, qa
    return None


def main():
    ap = argparse.ArgumentParser(description="GPU-batched PUCT MCTS Expert Iteration for Gomoku transformer")
    ap.add_argument("--init", required=True, help="initial pretrained checkpoint (e.g. tf.pt)")
    ap.add_argument("--anchor", nargs="*", default=[], help="supervised TF_RECORD files for anchor mix + validation")
    ap.add_argument("--out-dir", default="rl_out")
    ap.add_argument("--c-path", default=None, help="path to mcts_env.c")
    ap.add_argument("--iters", type=int, default=6, help="number of RL iterations")
    ap.add_argument("--games", type=int, default=2000, help="self-play games per iteration")
    ap.add_argument("--parallel-games", type=int, default=128, help="concurrent games per GPU")
    ap.add_argument("--sims-full", type=int, default=160, help="MCTS simulations on full-playout moves")
    ap.add_argument("--sims-fast", type=int, default=32, help="MCTS simulations on fast-playout moves")
    ap.add_argument("--p-full", type=float, default=0.25, help="Playout Cap Randomization full-search probability")
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--fpu-red", type=float, default=0.20)
    ap.add_argument("--dir-alpha", type=float, default=0.0, help="<=0 uses KataGo 10/n_legal")
    ap.add_argument("--noise-eps", type=float, default=0.25)
    ap.add_argument("--temp-early", type=float, default=1.0)
    ap.add_argument("--temp-late", type=float, default=0.15)
    ap.add_argument("--rand-open-prob", type=float, default=0.75)
    ap.add_argument("--max-ply", type=int, default=160)
    ap.add_argument("--window", type=int, default=3, help="replay buffer window (last W iterations)")
    ap.add_argument("--anchor-frac", type=float, default=0.25, help="fraction of each training batch from supervised anchor")
    ap.add_argument("--train-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--vw", type=float, default=1.5, help="value loss weight")
    ap.add_argument("--rl-lam", type=float, default=0.5, help="blend of MCTS Q vs game outcome in RL value target")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--eval-pairs", type=int, default=50, help="paired GPU MCTS match openings vs baseline (0 disables)")
    ap.add_argument("--eval-sims", type=int, default=64)
    ap.add_argument("--hours", type=float, default=1e9, help="time budget in hours")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--single-gpu", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = str(out_dir / "libmcts_env.so")
    compile_mcts_lib(args.c_path, so_path)

    device0 = "cuda:0" if torch.cuda.is_available() else "cpu"
    anchor_data = None
    if args.anchor:
        anchor_data = tfmod.Data(args.anchor, device0, scale=2200.0, lam=0.5)
        raw0, _, _ = load_model(args.init, device0, compile_model=False)
        p, vb, vr, a, qa = tfmod.evaluate(raw0, anchor_data, 2 * args.batch)
        print(
            f"[baseline {args.init}] sup_pol {p:.3f} sup_top1 {a:.3f} quiet_top1 {qa:.3f} "
            f"v_bld {vb:.4f} v_res {vr:.4f}",
            flush=True,
        )
        del raw0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cur_ckpt = args.init
    best_ckpt = str(out_dir / "tf-rl-best.pt")
    latest_ckpt = str(out_dir / "tf-rl-latest.pt")
    best_score = -1.0
    rl_files = []
    start = time.time()

    for it in range(1, args.iters + 1):
        elapsed_h = (time.time() - start) / 3600.0
        if it > 1 and elapsed_h / (it - 1) * it > args.hours:
            print(f"Stopping before iter {it}: would exceed --hours {args.hours}", flush=True)
            break
        it_t0 = time.time()
        print(f"\n=== RL Iteration {it}/{args.iters} (elapsed {elapsed_h:.2f}h) ===", flush=True)
        rl_path = str(out_dir / f"iter_{it:02d}.rl.bin")
        sp_cfg = dict(
            c_path=args.c_path,
            so_path=so_path,
            compile=args.compile,
            single_gpu=args.single_gpu,
            games=args.games,
            parallel_games=args.parallel_games,
            sims_full=args.sims_full,
            sims_fast=args.sims_fast,
            p_full=args.p_full,
            c_puct=args.c_puct,
            fpu_red=args.fpu_red,
            dir_alpha=args.dir_alpha,
            noise_eps=args.noise_eps,
            temp_early=args.temp_early,
            temp_late=args.temp_late,
            rand_open_prob=args.rand_open_prob,
            max_ply=args.max_ply,
            seed=args.seed + it * 100003,
        )
        arr = generate_selfplay(cur_ckpt, rl_path, sp_cfg)
        print(
            f"  [selfplay iter {it}] {len(arr):,} positions "
            f"({(arr['has_pol'] == 1).sum():,} full-policy) -> {rl_path} ({time.time() - it_t0:.0f}s)",
            flush=True,
        )
        rl_files.append(rl_path)
        window_files = rl_files[-args.window :]

        next_ckpt = str(out_dir / f"tf-rl-iter{it:02d}.pt")
        train_rl_step(cur_ckpt, next_ckpt, window_files, anchor_data, args, it)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cur_ckpt = next_ckpt
        # Copy latest
        torch.save(torch.load(cur_ckpt, map_location="cpu"), latest_ckpt)

        if args.eval_pairs > 0:
            t_ev = time.time()
            wa, wb, dr, sc, elo, err = eval_mcts_match(
                cur_ckpt, args.init, args.eval_pairs, args.eval_sims,
                args.c_path, so_path, compile_model=args.compile, seed=9001,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"  [eval iter {it} vs baseline] A {wa} - B {wb} - D {dr} "
                f"score {sc * 100:.1f}% elo {elo:+.0f} +/-{err:.0f} ({time.time() - t_ev:.0f}s)",
                flush=True,
            )
            if sc >= best_score:
                best_score = sc
                torch.save(torch.load(cur_ckpt, map_location="cpu"), best_ckpt)
        else:
            torch.save(torch.load(cur_ckpt, map_location="cpu"), best_ckpt)

    # Export best checkpoint to GMT1 binary format for Rust.
    export_src = best_ckpt if Path(best_ckpt).exists() else latest_ckpt
    if Path(export_src).exists():
        export_dst = str(out_dir / "tf-rl.bin")
        exp_args = argparse.Namespace(data=[export_src, export_dst], samples=None, n=32)
        tfmod.export(exp_args)
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Best: {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
