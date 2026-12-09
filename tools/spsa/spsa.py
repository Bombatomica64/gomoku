#!/usr/bin/env python3
"""Asynchronous SPSA (fishtest-style) over Gomoku search parameters.

Each iteration plays one game pair (same opening, colours swapped) of
theta+ vs theta- at a fixed node budget with `Gomoku --arena --pairs 1`, and
updates theta with the pair result (wins - losses of theta+, in -2..2).
State is saved to state.json after every update so the run can resume.
"""
import json, os, random, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.environ.get("SPSA_DIR", os.getcwd())
BIN = os.environ.get("SPSA_BIN", os.path.join(HERE, "Gomoku"))
STATE = os.path.join(HERE, "state.json")
LOG = os.path.join(HERE, "spsa.log")
BASE = "nn=1,threads=1,nodes={nodes},time=100000,hard=100000"

# name: (start, min, max, c_end)
PARAMS = {
    "rfp":   (1500, 300, 4000, 250),
    "rfpd":  (3, 1, 8, 1),
    "rfpi":  (50, 0, 100, 15),
    "razor": (1500, 200, 4000, 250),
    "fp":    (1500, 200, 4000, 250),
    "lmp":   (2, 1, 8, 1),
    "lmpd":  (4, 1, 10, 1),
    "lmr2":  (150, 50, 300, 20),
    "lmrb":  (35, -100, 150, 20),
    "lmrh":  (6000, 1000, 30000, 1500),
    "iir":   (4, 2, 10, 1),
    "asp":   (400, 50, 2000, 80),
    "wmin":  (12, 6, 24, 2),
    "qdepth": (6, 2, 12, 1),
}
N = int(os.environ.get("SPSA_N", 4000))      # iterations (game pairs)
WORKERS = int(os.environ.get("SPSA_WORKERS", 7))
NODES = int(os.environ.get("SPSA_NODES", 100000))
R_END, ALPHA, GAMMA = float(os.environ.get("SPSA_R", 0.008)), 0.602, 0.101
A_BIG = 0.1 * N

lock = threading.Lock()
if os.path.exists(STATE):
    st = json.load(open(STATE))
else:
    st = {"k": 0, "done": 0, "theta": {n: float(p[0]) for n, p in PARAMS.items()}, "wins": 0, "losses": 0, "draws": 0}


def clamp(n, v):
    return min(max(v, PARAMS[n][1]), PARAMS[n][2])


def spec(vals):
    return ",".join(f"{n}={int(round(v))}" for n, v in vals.items())


def gains(k):
    out = {}
    for n, (_, _, _, c_end) in PARAMS.items():
        c = c_end * N ** GAMMA
        a = R_END * c_end ** 2 * (A_BIG + N) ** ALPHA
        out[n] = (a / (A_BIG + k) ** ALPHA, c / k ** GAMMA)
    return out


def play(k):
    with lock:
        theta = dict(st["theta"])
    g = gains(k)
    rng = random.Random(k * 7919 + 13)
    flip = {n: rng.choice((-1, 1)) for n in PARAMS}
    plus = {n: clamp(n, theta[n] + g[n][1] * flip[n]) for n in PARAMS}
    minus = {n: clamp(n, theta[n] - g[n][1] * flip[n]) for n in PARAMS}
    base = BASE.format(nodes=NODES)
    out = subprocess.run(
        [BIN, "--arena", "--a", base + "," + spec(plus), "--b", base + "," + spec(minus),
         "--pairs", "1", "--jobs", "1", "--seed", str(100000 + k)],
        capture_output=True, text=True).stdout
    m = re.search(r"RESULT A (\d+) - B (\d+) - D (\d+)", out)
    w, l, d = map(int, m.groups())
    with lock:
        for n in PARAMS:
            a_k, c_k = g[n]
            st["theta"][n] = clamp(n, st["theta"][n] + a_k / c_k * (w - l) * flip[n])
        st["done"] += 1
        st["wins"] += w; st["losses"] += l; st["draws"] += d
        json.dump(st, open(STATE + ".tmp", "w"))
        os.replace(STATE + ".tmp", STATE)
        with open(LOG, "a") as f:
            f.write(f"{st['done']} k={k} r={w - l:+d} " + spec(st["theta"]) + "\n")


def main():
    start = st["k"]
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = []
        for k in range(start + 1, N + 1):
            with lock:
                st["k"] = k
            futs.append(ex.submit(play, k))
            # keep at most 2x WORKERS in flight so theta stays fresh
            while sum(not f.done() for f in futs) >= WORKERS:
                time.sleep(0.2)
            futs = [f for f in futs if not f.done() or f.exception()]
            for f in futs:
                if f.done() and f.exception():
                    print("worker error:", f.exception(), flush=True)
                    futs.remove(f)
            if k % 100 == 0:
                el = time.time() - t0
                print(f"k={k} {el/60:.1f}min {spec(st['theta'])}", flush=True)
    print("FINAL", spec(st["theta"]), flush=True)


if __name__ == "__main__":
    main()
