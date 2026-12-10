#!/usr/bin/env python3
"""Elo ladder between Gomocup-protocol engines under the subject rules.

Every game goes through `Gomoku --referee`, so our rules code (captures,
endgame capture, double-three) judges every move. Each opening is played twice
with colours swapped. Results are appended to a JSONL file, so an interrupted
run resumes where it stopped and new engines can join later.

  tools/ladder/ladder.py run --engines tools/ladder/engines.json \\
      --results ladder.jsonl --openings 20 --time 500 --jobs 3
  tools/ladder/ladder.py table --results ladder.jsonl [--anchor ours]

engines.json: [{"name": "ours", "cmd": "/abs/Gomoku --pbrain --p threads=4",
                "cwd": "", "threads": 4}, ...]
`--gauntlet NAME` plays only the pairs that include NAME.
"""
import argparse
import itertools
import json
import math
import os
import random
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# GOMOKU_REFEREE points at a frozen copy of the binary, so a rebuild or
# `cargo clean` during a long run can't change or remove the referee.
REFEREE = os.environ.get("GOMOKU_REFEREE") or os.path.join(ROOT, "target", "release", "Gomoku")


def load_results(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def gen_openings(n, seed, freestyle):
    cmd = [REFEREE, "--openings", str(n), "--seed", str(seed)] + (["--freestyle"] if freestyle else [])
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines()


def book_openings(path, n):
    """The first n openings of a book file (`x,y x,y ...`, `#` comments)."""
    with open(path) as f:
        out = [s for s in (line.split("#", 1)[0].strip() for line in f) if s]
    if len(out) < n:
        sys.exit(f"{path}: only {len(out)} openings, {n} wanted")
    return out[:n]


def play(black, white, opening, args):
    cmd = [REFEREE, "--referee", "--black", black["cmd"], "--white", white["cmd"],
           "--black-cwd", black.get("cwd", ""), "--white-cwd", white.get("cwd", ""),
           "--opening", opening, "--time", str(args.time), "--forfeit", str(args.forfeit)]
    if args.freestyle:
        cmd.append("--freestyle")
    if args.allow_four_three:
        cmd.append("--allow-four-three")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        return {"result": "?", "reason": f"referee-{e.errno}"}
    line = (p.stdout.strip().splitlines() or ["result=? reason=no-output"])[-1]
    rec = dict(kv.split("=", 1) for kv in line.split() if "=" in kv)
    return rec


def run(args):
    engines = json.load(open(args.engines))
    if args.only:
        keep = set(args.only.split(","))
        engines = [e for e in engines if e["name"] in keep]
    by_name = {e["name"]: e for e in engines}
    if args.book:
        openings = book_openings(args.book, args.openings)
    else:
        openings = gen_openings(args.openings, args.seed, args.freestyle)
    done = {(r["black"], r["white"], r["opening"]) for r in load_results(args.results)
            if r.get("result") in ("B", "W", "D") and r.get("time") == args.time}
    tasks = []
    for a, b in itertools.combinations(by_name, 2):
        if args.gauntlet and args.gauntlet not in (a, b):
            continue
        for o in openings:
            for bl, wh in ((a, b), (b, a)):
                if (bl, wh, o) not in done:
                    tasks.append((bl, wh, o))
    random.Random(args.seed).shuffle(tasks)
    print(f"{len(tasks)} games to play ({len(done)} already in {args.results})", flush=True)
    lock = threading.Lock()
    count = [0]

    def one(t):
        bl, wh, o = t
        rec = play(by_name[bl], by_name[wh], o, args)
        rec.update(black=bl, white=wh, opening=o, time=args.time)
        with lock:
            count[0] += 1
            with open(args.results, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{count[0]}/{len(tasks)}] {bl} (B) vs {wh} (W): {rec.get('result')} "
                  f"{rec.get('reason')} plies={rec.get('plies')} ms B {rec.get('ms_b')} W {rec.get('ms_w')}",
                  flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(one, tasks))
    table(args)


def fit_elo(games, names, iters=2000):
    """Bradley-Terry maximum likelihood (draws count half), Elo with mean 0."""
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    w = [[0.0] * k for _ in range(k)]  # w[i][j]: points of i against j
    for a, b, s in games:
        w[idx[a]][idx[b]] += s
        w[idx[b]][idx[a]] += 1 - s
    # A tiny prior (one draw against a virtual average player) keeps
    # perfect scores finite.
    g = [1.0] * k
    for _ in range(iters):
        new = []
        for i in range(k):
            wins = sum(w[i]) + 0.5
            den = sum((w[i][j] + w[j][i]) / (g[i] + g[j]) for j in range(k) if j != i) + 1.0 / (g[i] + 1.0)
            new.append(wins / den if den > 0 else g[i])
        m = math.exp(sum(math.log(x) for x in new) / k)
        g = [x / m for x in new]
    return [400 * math.log10(x) for x in g]


def table(args):
    recs = [r for r in load_results(args.results) if r.get("result") in ("B", "W", "D")]
    if args.time_filter:
        recs = [r for r in recs if r.get("time") == args.time_filter]
    names = sorted({r["black"] for r in recs} | {r["white"] for r in recs})
    if len(names) < 2:
        print("not enough games")
        return
    games = [(r["black"], r["white"], {"B": 1.0, "W": 0.0, "D": 0.5}[r["result"]]) for r in recs]
    elo = fit_elo(games, names)
    rng = random.Random(1)
    boots = []
    for _ in range(args.bootstrap):
        sample = [games[rng.randrange(len(games))] for _ in games]
        boots.append(fit_elo(sample, names, iters=300))
    anchor = names.index(args.anchor) if args.anchor in names else None
    shift = elo[anchor] if anchor is not None else 0.0
    n_games = {n: 0 for n in names}
    points = {n: 0.0 for n in names}
    forfeits = {n: 0 for n in names}
    max_ms = {n: 0 for n in names}
    for r in recs:
        s = {"B": 1.0, "W": 0.0, "D": 0.5}[r["result"]]
        for n, pts, key in ((r["black"], s, "ms_b"), (r["white"], 1 - s, "ms_w")):
            n_games[n] += 1
            points[n] += pts
            if pts == 0 and r["reason"].split("-")[0] in ("timeout", "crash", "illegal", "no"):
                forfeits[n] += 1
            if r.get(key):
                max_ms[n] = max(max_ms[n], int(r[key].split("/")[1]))
    order = sorted(range(len(names)), key=lambda i: -elo[i])
    print(f"\n{len(recs)} games" + (f", anchor {args.anchor} = 0" if anchor is not None else ", mean 0"))
    print(f"{'#':>2} {'engine':<24} {'Elo':>6} {'95% CI':>15} {'games':>6} {'score':>7} {'losses by forfeit':>18} {'max move ms':>12}")
    for rank, i in enumerate(order, 1):
        n = names[i]
        diffs = sorted((b[i] - (b[anchor] if anchor is not None else 0)) for b in boots)
        lo = diffs[int(0.025 * len(diffs))] if diffs else float("nan")
        hi = diffs[int(0.975 * len(diffs)) - 1] if diffs else float("nan")
        print(f"{rank:>2} {n:<24} {elo[i] - shift:>6.0f} {f'[{lo:.0f}, {hi:.0f}]':>15} {n_games[n]:>6} "
              f"{100 * points[n] / max(n_games[n], 1):>6.1f}% {forfeits[n]:>18} {max_ms[n]:>12}")
    # Pairwise score matrix.
    print("\nscore of row against column (points/games):")
    print(" " * 24 + "".join(f"{n[:10]:>12}" for n in (names[i] for i in order)))
    for i in order:
        row = []
        for j in order:
            if i == j:
                row.append(f"{'-':>12}")
                continue
            pts = g = 0
            for a, b, s in games:
                if (a, b) == (names[i], names[j]):
                    pts, g = pts + s, g + 1
                elif (a, b) == (names[j], names[i]):
                    pts, g = pts + 1 - s, g + 1
            row.append(f"{f'{pts:g}/{g}' if g else '':>12}")
        print(f"{names[i]:<24}" + "".join(row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engines", required=True)
    r.add_argument("--results", required=True)
    r.add_argument("--openings", type=int, default=20)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--time", type=int, default=500, help="per-move time sent to engines (ms)")
    r.add_argument("--forfeit", type=int, default=5000, help="a move slower than this loses (ms)")
    r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--gauntlet", help="only pairs including this engine")
    r.add_argument("--only", help="comma-separated engine names to include")
    r.add_argument("--book", help="take openings from this book file (Gomoku --makebook) instead of --seed")
    r.add_argument("--freestyle", action="store_true")
    r.add_argument("--allow-four-three", action="store_true",
                   help="accept moves our double-three rule forbids only because a 'three' is already a four")
    t = sub.add_parser("table")
    t.add_argument("--results", required=True)
    for p in (r, t):
        p.add_argument("--anchor", default="ours")
        p.add_argument("--bootstrap", type=int, default=200)
        p.add_argument("--time-filter", type=int, default=0)
    args = ap.parse_args()
    if not os.path.exists(REFEREE):
        sys.exit(f"{REFEREE} missing: run `cargo build --release` first")
    run(args) if args.cmd == "run" else table(args)


if __name__ == "__main__":
    main()
