#!/usr/bin/env python3
"""Play matches between two Gomocup-protocol ("pbrain") engines on a 19x19
freestyle board (5 or more wins, no captures).

Each random opening is played twice with colours swapped, so the first-move
advantage cancels out.

  tools/match.py --a "./target/release/Gomoku --pbrain --freestyle" \
                 --b "./pbrain-rapfi" --b-cwd ~/scratch/.../run-classical \
                 --games 20 --time 500
"""
import argparse
import os
import random
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

N = 19


class Engine:
    def __init__(self, cmd, cwd, time_ms):
        self.p = subprocess.Popen(
            shlex.split(cmd), cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send(f"START {N}")
        self.wait_ok()
        self.send(f"INFO timeout_turn {time_ms}")
        self.send("INFO timeout_match 10000000")
        self.send("INFO rule 0")
        self.send("INFO max_memory 0")
        self.last_msg = ""

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait_ok(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine died")
            if line.strip().upper().startswith("OK"):
                return

    def read_move(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine died")
            line = line.strip()
            if line.startswith("MESSAGE") or line.startswith("DEBUG") or line.startswith("ERROR"):
                if "depth" in line.lower():
                    self.last_msg = line
                continue
            parts = line.split(",")
            if len(parts) == 2 and all(x.strip().isdigit() for x in parts):
                return int(parts[0]), int(parts[1])

    def close(self):
        try:
            self.send("END")
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


def five(board, x, y, c):
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            i, j = x + s * dx, y + s * dy
            while 0 <= i < N and 0 <= j < N and board[j][i] == c:
                n += 1
                i += s * dx
                j += s * dy
        if n >= 5:
            return True
    return False


def play(opening, black_cmd, white_cmd, time_ms):
    """Returns 'B', 'W', 'D' or 'xB'/'xW' (illegal move / timeout loss), plus stats."""
    (bc, bcwd), (wc, wcwd) = black_cmd, white_cmd
    eb, ew = Engine(bc, bcwd, time_ms), Engine(wc, wcwd, time_ms)
    board = [[0] * N for _ in range(N)]
    moves = list(opening)
    for i, (x, y) in enumerate(moves):
        board[y][x] = 1 if i % 2 == 0 else 2
    engines = [eb, ew]
    tmax = [0.0, 0.0]
    try:
        # Feed the opening with BOARD to whoever moves next.
        side = len(moves) % 2
        e = engines[side]
        e.send("BOARD")
        for i, (x, y) in enumerate(moves):
            own = 1 if (i % 2) == side else 2
            e.send(f"{x},{y},{own}")
        t0 = time.time()
        e.send("DONE")
        mv = e.read_move()
        tmax[side] = max(tmax[side], time.time() - t0)
        other_started = False
        while True:
            x, y = mv
            if not (0 <= x < N and 0 <= y < N) or board[y][x] != 0:
                return ("xB" if side == 0 else "xW"), moves, tmax
            board[y][x] = side + 1
            moves.append(mv)
            if five(board, x, y, side + 1):
                return ("B" if side == 0 else "W"), moves, tmax
            if len(moves) >= N * N:
                return "D", moves, tmax
            side ^= 1
            e = engines[side]
            if not other_started:
                other_started = True
                e.send("BOARD")
                for i, (mx, my) in enumerate(moves):
                    own = 1 if (i % 2) == side else 2
                    e.send(f"{mx},{my},{own}")
                t0 = time.time()
                e.send("DONE")
            else:
                t0 = time.time()
                e.send(f"TURN {x},{y}")
            mv = e.read_move()
            tmax[side] = max(tmax[side], time.time() - t0)
    finally:
        eb.close()
        ew.close()


def random_opening(rng, n):
    c = N // 2
    used = set()
    out = []
    while len(out) < n:
        x, y = c + rng.randint(-2, 2), c + rng.randint(-2, 2)
        if (x, y) not in used:
            used.add((x, y))
            out.append((x, y))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--a-cwd", default=".")
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-cwd", default=".")
    ap.add_argument("--games", type=int, default=10, help="number of opening pairs")
    ap.add_argument("--time", type=int, default=500)
    ap.add_argument("--stones", type=int, default=3, help="random opening stones")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    A = (args.a, os.path.expanduser(args.a_cwd))
    B = (args.b, os.path.expanduser(args.b_cwd))
    tasks = []
    for g in range(args.games):
        op = random_opening(rng, args.stones)
        tasks.append((g, op, A, B, "A"))  # A black
        tasks.append((g, op, B, A, "B"))  # B black
    score = {"A": 0.0, "B": 0.0}
    tally = {"A": 0, "B": 0, "D": 0}

    def run(t):
        g, op, black, white, black_name = t
        res, moves, tmax = play(op, black, white, args.time)
        white_name = "B" if black_name == "A" else "A"
        if res in ("B", "xW"):
            win = black_name
        elif res in ("W", "xB"):
            win = white_name
        else:
            win = None
        return g, black_name, res, win, len(moves), tmax

    with ThreadPoolExecutor(args.jobs) as ex:
        for g, black_name, res, win, n, tmax in ex.map(run, tasks):
            if win:
                score[win] += 1
                tally[win] += 1
            else:
                score["A"] += 0.5
                score["B"] += 0.5
                tally["D"] += 1
            print(f"opening {g:3d} black={black_name} result={res:3s} winner={win} moves={n} "
                  f"maxtime black={tmax[0]*1000:.0f}ms white={tmax[1]*1000:.0f}ms", flush=True)
    total = len(tasks)
    print(f"\nA {tally['A']} - B {tally['B']} - draws {tally['D']}  (A score {score['A']/total*100:.1f}%)")


if __name__ == "__main__":
    main()
