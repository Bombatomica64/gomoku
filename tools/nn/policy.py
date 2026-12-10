"""Train the learned move ordering (src/policy.rs) on `Gomoku --dumppol` data.

The model is linear in table lookups, so it is trained as a softmax
regression over each position's candidate cells, with minibatch Adam in
numpy (no GPU needed):

    logit(c) = line[k0] + line[k1] + line[k2] + line[k3]
             + combo[c] + mycap[.] + opcap[.] + thr[.]

    uv run --with numpy tools/nn/policy.py train --data p1.bin --val p2a.bin --out policy.bin

Positions whose opening key is 0 mod 16 are held out of `--data` as well,
so `--val` is optional.
"""

import argparse
import sys

import numpy as np

LINE, NP4 = 1 << 16, 13
COMBO, CAP = NP4 * NP4, 24
CAND = np.dtype([("k", "<u2", 4), ("combo", "<u2"), ("mc", "u1"), ("oc", "u1"), ("th", "u1"), ("pad", "u1")])
assert CAND.itemsize == 14


def load(path, limit=0, hold=0):
    """Read a dump; return (train, held) datasets, `held` being the positions
    whose opening key is 0 mod `hold` (none when `hold` is 0). A dataset is
    (candidate offsets [n+1], labels, candidates)."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    starts, counts, labels, held = [], [], [], []
    off, size = 0, len(raw)
    while off < size and not (limit and len(starts) >= limit):
        h = raw[off:off + 8].tobytes()
        key = int.from_bytes(h[0:4], "little")
        n = int.from_bytes(h[4:6], "little")
        labels.append(int.from_bytes(h[6:8], "little"))
        starts.append(off + 8)
        counts.append(n)
        held.append(hold > 0 and key % hold == 0)
        off += 8 + 14 * n
    held = np.array(held, dtype=bool)
    out = []
    for want in (False, True):
        sel = np.flatnonzero(held == want)
        cnt = np.array([counts[i] for i in sel], dtype=np.int64)
        offsets = np.zeros(len(sel) + 1, dtype=np.int64)
        np.cumsum(cnt, out=offsets[1:])
        buf = np.empty(int(offsets[-1]) * 14, dtype=np.uint8)
        for j, i in enumerate(sel):
            a = offsets[j] * 14
            buf[a:a + 14 * counts[i]] = raw[starts[i]:starts[i] + 14 * counts[i]]
        out.append((offsets, np.array([labels[i] for i in sel], dtype=np.int64), buf.view(CAND)))
    return out[0], out[1]


class Model:
    def __init__(self):
        self.p = {
            "line": np.zeros(LINE),
            "combo": np.zeros(COMBO),
            "mycap": np.zeros(CAP),
            "opcap": np.zeros(CAP),
            "thr": np.zeros(CAP),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def logits(self, c):
        p = self.p
        k = c["k"]
        return (p["line"][k[:, 0]] + p["line"][k[:, 1]] + p["line"][k[:, 2]] + p["line"][k[:, 3]]
                + p["combo"][c["combo"]] + p["mycap"][c["mc"]] + p["opcap"][c["oc"]] + p["thr"][c["th"]])

    @staticmethod
    def softmax(z, offsets):
        starts = offsets[:-1]
        mx = np.maximum.reduceat(z, starts)
        counts = np.diff(offsets)
        e = np.exp(z - np.repeat(mx, counts))
        s = np.add.reduceat(e, starts)
        return e / np.repeat(s, counts), mx, s

    def loss_acc(self, data, batch=20000):
        offsets, labels, cands = data
        nll, hit, n = 0.0, 0, len(labels)
        for a in range(0, n, batch):
            b = min(n, a + batch)
            off = offsets[a:b + 1] - offsets[a]
            z = self.logits(cands[offsets[a]:offsets[b]])
            pr, _, _ = self.softmax(z, off)
            lab = off[:-1] + labels[a:b]
            nll -= np.log(pr[lab] + 1e-12).sum()
            best = np.maximum.reduceat(z, off[:-1])
            hit += int((z[lab] >= best).sum())
        return nll / n, hit / n

    def step(self, c, offsets, labels, lr, l2):
        z = self.logits(c)
        pr, _, _ = self.softmax(z, offsets)
        g = pr
        g[offsets[:-1] + labels] -= 1.0
        g /= len(labels)
        grads = {
            "line": sum(np.bincount(c["k"][:, i], weights=g, minlength=LINE) for i in range(4)),
            "combo": np.bincount(c["combo"], weights=g, minlength=COMBO),
            "mycap": np.bincount(c["mc"], weights=g, minlength=CAP),
            "opcap": np.bincount(c["oc"], weights=g, minlength=CAP),
            "thr": np.bincount(c["th"], weights=g, minlength=CAP),
        }
        grads["line"] += l2 * self.p["line"]
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k, gk in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def export(self, path):
        p = self.p
        # Centre the line table so the i16 range is used well (softmax is
        # shift-invariant per position; every candidate has 4 line entries).
        shift = float(np.median(p["line"]))
        line = np.clip(np.round((p["line"] - shift) * 256), -32768, 32767).astype("<i2")
        with open(path, "wb") as f:
            f.write(b"GPL1")
            f.write(line.tobytes())
            f.writelines(np.round(p[k] * 256).astype("<i4").tobytes() for k in ("combo", "mycap", "opcap", "thr"))


def train(args):
    rng = np.random.default_rng(args.seed)
    tr, held = load(args.data, args.limit, hold=16)
    va = [("held-out", held)]
    if args.val:
        va.append((args.val, load(args.val, args.val_limit)[0]))
    print(f"train {len(tr[1])} positions, {len(tr[2])} candidates", flush=True)
    m = Model()
    offsets, labels, cands = tr
    n = len(labels)
    for ep in range(args.epochs):
        lr = args.lr * (0.5 ** ep)
        order = rng.permutation(n // args.batch)
        for bi in order:
            a, b = bi * args.batch, (bi + 1) * args.batch
            off = offsets[a:b + 1] - offsets[a]
            m.step(cands[offsets[a]:offsets[b]], off, labels[a:b], lr, args.l2)
        msg = " ".join(f"{name}: nll {l:.4f} top1 {acc:.3f}" for name, d in va for l, acc in [m.loss_acc(d)])
        print(f"epoch {ep + 1} lr {lr:g} | {msg}", flush=True)
    m.export(args.out)
    print(f"-> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--val")
    t.add_argument("--out", default="policy.bin")
    t.add_argument("--limit", type=int, default=0, help="read at most this many positions")
    t.add_argument("--val-limit", type=int, default=100000)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--lr", type=float, default=0.05)
    t.add_argument("--l2", type=float, default=1e-6)
    t.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)


if __name__ == "__main__":
    sys.exit(main())
