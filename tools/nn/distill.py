"""Label positions with the transformer's value head, for distilling it into
the small learned evaluation (train.py --teacher).

    python distill.py label tf-a.pt [tf-b.pt ...] --data tf-r2.bin tf-r3.bin --out dir

Reads `Gomoku --dumpnn --policy` files (tf.py's 375-byte records), keeps the
quiet positions (the ones the learned evaluation sees at the leaves) and
writes, in this order:
  dir/quiet.bin    the same positions as 372-byte train.py records
  dir/teacher.npy  float32 (N, K): win probability of the side to move,
                   one column per checkpoint
With several GPUs each checkpoint runs on its own device.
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


def label_worker(rank, ckpts, quiet_path, out_dir, bs):
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    recs = np.memmap(quiet_path, dtype=NN_REC, mode="r")
    for k, ck in enumerate(ckpts):
        if k % max(torch.cuda.device_count(), 1) != rank:
            continue
        c = torch.load(ck, map_location="cpu")
        model = tfmod.Net(**c["cfg"]).to(device).eval()
        model.load_state_dict(c["state"])
        out = np.empty(len(recs), dtype=np.float32)
        t0 = time.time()
        with torch.inference_mode():
            for i in range(0, len(recs), bs):
                chunk = recs[i : i + bs]
                cells = torch.from_numpy(np.ascontiguousarray(chunk["cells"])).to(device).int()
                caps = torch.from_numpy(np.ascontiguousarray(chunk["caps"])).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                    _, val = model(cells, tfmod.caps_onehot(caps))
                out[i : i + len(chunk)] = torch.sigmoid(val.float()).cpu().numpy()
        np.save(os.path.join(out_dir, f"teacher-{k}.npy"), out)
        print(f"{ck}: {len(recs)} positions in {time.time() - t0:.0f}s on {device}", flush=True)


def label(args):
    os.makedirs(args.out, exist_ok=True)
    q = quiet_records(args.data)
    nn = np.zeros(len(q), dtype=NN_REC)
    for f in ("cells", "caps", "score", "res", "game"):
        nn[f] = q[f]
    quiet_path = os.path.join(args.out, "quiet.bin")
    nn.tofile(quiet_path)
    print(f"{len(q)} quiet positions -> {quiet_path}", flush=True)
    world = min(max(torch.cuda.device_count(), 1), len(args.ckpts))
    if world > 1:
        mp.spawn(label_worker, args=(args.ckpts, quiet_path, args.out, args.batch), nprocs=world)
    else:
        label_worker(0, args.ckpts, quiet_path, args.out, args.batch)
    cols = [np.load(os.path.join(args.out, f"teacher-{k}.npy")) for k in range(len(args.ckpts))]
    np.save(os.path.join(args.out, "teacher.npy"), np.stack(cols, axis=1))
    for k in range(len(args.ckpts)):
        os.remove(os.path.join(args.out, f"teacher-{k}.npy"))
    t = np.stack(cols, axis=1)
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
    a = ap.parse_args()
    label(a)
