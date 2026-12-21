#!/usr/bin/env python3
"""Challenge this Gomoku engine with any pbrain-compatible 42 Gomoku AI.

Each opening from books/balanced.txt is played twice with colours swapped under
the 42 subject rules (captures, 10-stone win, breakable five, no double-three),
judged by `./Gomoku --referee`.

Examples:
  python3 tools/ladder/challenge.py --opponent "./my_pbrain"
  python3 tools/ladder/challenge.py --opponent "./my_pbrain" --pairs 20 --time 500 --jobs 2
  GOMOKU_NN=/path/to/nn-gmn7-d64-k32-h128.bin python3 tools/ladder/challenge.py --opponent "./my_pbrain"
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def find_binary():
    for rel in ("Gomoku", os.path.join("target", "release", "Gomoku")):
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    sys.exit(
        "Gomoku binary not found. Build it first (no GUI packages needed):\n"
        "  cargo build --release --no-default-features"
    )


def load_book(path, n):
    with open(path) as f:
        ops = [s for s in (line.split("#", 1)[0].strip() for line in f) if s]
    if len(ops) < n:
        sys.exit(f"{path}: only {len(ops)} openings available, {n} requested")
    return ops[:n]


def elo_ci(wins, losses, draws):
    n = wins + losses + draws
    if n == 0:
        return "n/a"
    s = (wins + 0.5 * draws) / n
    se = math.sqrt(max(s * (1.0 - s), 1e-6) / n)
    lo, hi = max(1e-4, s - 1.96 * se), min(1.0 - 1e-4, s + 1.96 * se)
    elo = lambda p: -400.0 * math.log10(1.0 / p - 1.0)
    if s <= 1e-4:
        return "<-700"
    if s >= 1.0 - 1e-4:
        return ">+700"
    mid = elo(s)
    half = max(abs(elo(hi) - mid), abs(mid - elo(lo)))
    return f"{mid:+.0f} ±{half:.0f}"


def play_one(referee, black_cmd, black_cwd, white_cmd, white_cwd, opening, args):
    cmd = [
        referee, "--referee",
        "--black", black_cmd, "--white", white_cmd,
        "--black-cwd", black_cwd, "--white-cwd", white_cwd,
        "--opening", opening,
        "--time", str(args.time),
        "--forfeit", str(args.forfeit),
    ]
    if args.freestyle:
        cmd.append("--freestyle")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        return {"result": "?", "reason": f"referee-error-{e.errno}"}
    line = (p.stdout.strip().splitlines() or ["result=? reason=no-output"])[-1]
    return dict(kv.split("=", 1) for kv in line.split() if "=" in kv)


def main():
    ap = argparse.ArgumentParser(description="Play a paired match against this Gomoku engine.")
    ap.add_argument("--opponent", required=True, help="Command to launch your pbrain engine")
    ap.add_argument("--opponent-cwd", default="", help="Working directory for your engine")
    ap.add_argument("--name", default="challenger", help="Display name for your engine")
    ap.add_argument("--pairs", type=int, default=20, help="Number of openings (2*pairs games total)")
    ap.add_argument("--time", type=int, default=500, help="Time per move in ms (default: 500)")
    ap.add_argument("--forfeit", type=int, default=5000, help="Hard move timeout in ms (default: 5000)")
    ap.add_argument("--threads", type=int, default=4, help="Threads for our engine (default: 4)")
    ap.add_argument("--jobs", type=int, default=2, help="Games to run in parallel (default: 2)")
    ap.add_argument("--ours-p", default="nn=1", help="Extra --p params for our engine (default: nn=1)")
    ap.add_argument("--ours-name", default="ours", help="Display name for our engine")
    ap.add_argument("--book", default=os.path.join(ROOT, "books", "balanced.txt"), help="Opening book")
    ap.add_argument("--freestyle", action="store_true", help="Play freestyle (no captures, no double-three)")
    ap.add_argument("--out", default="", help="Optional JSONL file to append game records")
    args = ap.parse_args()

    referee = os.environ.get("GOMOKU_REFEREE") or find_binary()
    ours_p = f"threads={args.threads}" + (f",{args.ours_p}" if args.ours_p else "")
    ours_cmd = f"{referee} --pbrain" + (" --freestyle" if args.freestyle else "") + f" --p {ours_p}"
    opp_cwd = os.path.expanduser(args.opponent_cwd) if args.opponent_cwd else ""
    openings = load_book(args.book, args.pairs)

    tasks = []
    for i, op in enumerate(openings):
        tasks.append((i, True, op))   # ours = Black
        tasks.append((i, False, op))  # ours = White

    total = len(tasks)
    print(
        f"Match: {args.ours_name} ({ours_p}) vs {args.name} | "
        f"{total} games ({args.pairs} paired openings, {args.time} ms/move, "
        f"{'freestyle' if args.freestyle else '42 subject rules'})",
        flush=True,
    )

    lock = threading.Lock()
    done = [0]
    wins_ours, wins_opp, draws = [0], [0], [0]
    reasons = Counter()
    forfeits_ours, forfeits_opp = [0], [0]

    def run(t):
        idx, ours_black, op = t
        if ours_black:
            rec = play_one(referee, ours_cmd, ROOT, args.opponent, opp_cwd, op, args)
        else:
            rec = play_one(referee, args.opponent, opp_cwd, ours_cmd, ROOT, op, args)
        res = rec.get("result", "?")
        reason = rec.get("reason", "unknown")
        if (res == "B" and ours_black) or (res == "W" and not ours_black):
            winner = args.ours_name
        elif (res == "W" and ours_black) or (res == "B" and not ours_black):
            winner = args.name
        elif res == "D":
            winner = "draw"
        else:
            winner = "error"

        is_forfeit = reason not in ("five", "capture", "draw")
        with lock:
            done[0] += 1
            reasons[reason] += 1
            if winner == args.ours_name:
                wins_ours[0] += 1
                if is_forfeit:
                    forfeits_opp[0] += 1
            elif winner == args.name:
                wins_opp[0] += 1
                if is_forfeit:
                    forfeits_ours[0] += 1
            elif winner == "draw":
                draws[0] += 1
            if args.out:
                rec.update(
                    opening_idx=idx,
                    black=args.ours_name if ours_black else args.name,
                    white=args.name if ours_black else args.ours_name,
                    opening=op,
                    time=args.time,
                )
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            b_lbl = args.ours_name if ours_black else args.name
            w_lbl = args.name if ours_black else args.ours_name
            print(
                f"[{done[0]:3d}/{total}] op {idx:2d} {b_lbl}(B) vs {w_lbl}(W) -> {winner} "
                f"({reason}, plies={rec.get('plies', '?')}, ms B={rec.get('ms_b', '?')} W={rec.get('ms_w', '?')}) "
                f"| {args.ours_name} {wins_ours[0]}-{wins_opp[0]}-{draws[0]}",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(run, tasks))

    w, l, d = wins_ours[0], wins_opp[0], draws[0]
    pct = 100.0 * (w + 0.5 * d) / max(1, w + l + d)
    print("\n=== SUMMARY ===")
    print(f"{args.ours_name} {w} - {args.name} {l} - draws {d}  ({args.ours_name} score {pct:.1f}%, Elo {elo_ci(w, l, d)})")
    print(f"Forfeits: {args.ours_name}={forfeits_ours[0]}, {args.name}={forfeits_opp[0]}")
    print("Endings:  " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))


if __name__ == "__main__":
    main()
