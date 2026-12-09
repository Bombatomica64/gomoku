"""Label positions with the transformer's value head, for distilling it into
the small learned evaluation (train.py --teacher).

    python distill.py label tf-a.pt [tf-b.pt ...] --data tf-r2.bin tf-r3.bin --out dir

Reads `Gomoku --dumpnn --policy` files (tf.py's 375-byte records), keeps the
quiet positions (the ones the learned evaluation sees at the leaves) and
writes, in this order:
  dir/quiet.bin    the same positions as 372-byte train.py records
  dir/teacher.npy  float32 (N, K): win probability of the side to move,
                   one column per checkpoint
  dir/policy.npz   with --topk: the checkpoints' averaged move distribution,
                   its `topk` most likely cells per position (`idx` uint16,
                   y * 19 + x as in the records; `p` float16, renormalised)
With several GPUs the positions are split between them.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf as tfmod  # noqa: E402

NN_REC = np.dtype([("cells", "u1", 361), ("caps", "u1", 2), ("score", "<i4"), ("res", "u1"), ("game", "<u4")])
assert NN_REC.itemsize == 372


def quiet_records(paths):
    recs = np.concatenate([np.fromfile(p, dtype=tfmod.REC) for p in paths])
    return recs[(recs["quiet"] & 1) != 0]


def label_worker(rank, world, ckpts, quiet_path, out_dir, bs, topk):
    """Positions [lo, hi) of this rank, all checkpoints on one device."""
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    recs = np.memmap(quiet_path, dtype=NN_REC, mode="r")
    lo, hi = len(recs) * rank // world, len(recs) * (rank + 1) // world
    models = []
    for ck in ckpts:
        c = torch.load(ck, map_location="cpu")
        m = tfmod.Net(**c["cfg"]).to(device).eval()
        m.load_state_dict(c["state"])
        models.append(m)
    val_out = np.empty((hi - lo, len(ckpts)), dtype=np.float32)
    if topk:
        pidx = np.empty((hi - lo, topk), dtype=np.uint16)
        pp = np.empty((hi - lo, topk), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for i in range(lo, hi, bs):
            chunk = recs[i : min(i + bs, hi)]
            cells = torch.from_numpy(np.ascontiguousarray(chunk["cells"])).to(device).int()
            caps = torch.from_numpy(np.ascontiguousarray(chunk["caps"])).to(device)
            probs = 0
            for k, m in enumerate(models):
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                    pol, val = m(cells, tfmod.caps_onehot(caps))
                val_out[i - lo : i - lo + len(chunk), k] = torch.sigmoid(val.float()).cpu().numpy()
                if topk:
                    probs = probs + torch.softmax(pol.float(), dim=1)  # occupied cells are masked in the model
            if topk:
                top = torch.topk(probs, topk, dim=1)
                p = top.values / top.values.sum(dim=1, keepdim=True)
                pidx[i - lo : i - lo + len(chunk)] = top.indices.cpu().numpy().astype(np.uint16)
                pp[i - lo : i - lo + len(chunk)] = p.cpu().numpy().astype(np.float16)
    np.save(os.path.join(out_dir, f"teacher-part{rank}.npy"), val_out)
    if topk:
        np.savez(os.path.join(out_dir, f"policy-part{rank}.npz"), idx=pidx, p=pp)
    print(f"rank {rank}: positions {lo}-{hi} in {time.time() - t0:.0f}s on {device}", flush=True)


def label(args):
    os.makedirs(args.out, exist_ok=True)
    q = quiet_records(args.data)
    nn = np.zeros(len(q), dtype=NN_REC)
    for f in ("cells", "caps", "score", "res", "game"):
        nn[f] = q[f]
    quiet_path = os.path.join(args.out, "quiet.bin")
    nn.tofile(quiet_path)
    print(f"{len(q)} quiet positions -> {quiet_path}", flush=True)
    world = max(torch.cuda.device_count(), 1)
    if world > 1:
        mp.spawn(label_worker, args=(world, args.ckpts, quiet_path, args.out, args.batch, args.topk), nprocs=world)
    else:
        label_worker(0, 1, args.ckpts, quiet_path, args.out, args.batch, args.topk)
    parts = [os.path.join(args.out, f"teacher-part{r}.npy") for r in range(world)]
    t = np.concatenate([np.load(f) for f in parts])
    np.save(os.path.join(args.out, "teacher.npy"), t)
    for f in parts:
        os.remove(f)
    if args.topk:
        parts = [os.path.join(args.out, f"policy-part{r}.npz") for r in range(world)]
        z = [np.load(f) for f in parts]
        np.savez(os.path.join(args.out, "policy.npz"), idx=np.concatenate([a["idx"] for a in z]),
                 p=np.concatenate([a["p"] for a in z]))
        for f in parts:
            os.remove(f)
    res = nn["res"].astype(np.float32) / 2
    for k, ck in enumerate(args.ckpts):
        p = np.clip(t[:, k], 1e-6, 1 - 1e-6)
        bce = -(res * np.log(p) + (1 - res) * np.log(1 - p)).mean()
        print(f"teacher {ck}: mean {p.mean():.3f}, BCE vs game result {bce:.4f} (all positions)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["label"])
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=0, help="also save the averaged policy's top-k cells")
    a = ap.parse_args()
    label(a)
