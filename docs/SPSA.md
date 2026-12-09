# Search parameter tuning with SPSA

This document records how the search parameters of the engine were tuned
automatically from game results, what changed, and how the result was
validated. It is written so the work can be explained and reproduced.

Branch: `t3/spsa-search`, based on `main` at `23998de` (R4 search levers +
R2 GMN4 learned evaluation, `nn=1`).

## 1. Why tune the search parameters

The search (`src/search.rs`, see `docs/AI.md` §2) contains many pruning and
reduction rules, each controlled by a number: how large a margin must be before
a branch is cut, how many plies a late move is reduced, how wide the move list
is, and so on. These numbers were set by hand (and by a few A/B tests). They
interact with each other, so tuning them one at a time is slow and misses the
interactions. SPSA tunes all of them together from game results.

## 2. The parameters

All of them are runtime parameters (`Params` in `src/search.rs`, set with
`-p` / `--a` / `--b` as `name=value`). Four were hard-coded constants before
this work and were exposed as parameters first (commit `aff31fc`); with the old
values the engine is bit-for-bit identical (same moves and node counts on the
fixed-depth `--bench`).

| param | meaning | main | range tuned | SPSA result |
|---|---|---:|---|---:|
| `rfp` | reverse futility pruning (static null move) margin per ply of depth: at a non-PV quiet node, return the static eval if `eval - rfp*depth >= beta` | 1500 | 300–4000 | **797** |
| `rfpd` | max remaining depth where `rfp` applies | 3 | 1–8 | **6** |
| `rfpi` | `rfp` margin discount when the eval is improving, % of `rfp` *(new, was fixed 50%)* | 50 | 0–100 | 69 |
| `razor` | razoring margin (depth 1–2: drop into quiescence when eval is far below alpha) | 1500 | 200–4000 | 1440 |
| `fp` | move-level futility margin (depth 1–2: stop trying quiet moves when eval + margin <= alpha) | 1500 | 200–4000 | 1321 |
| `lmp` | late-move-count pruning base (quiet moves searched before pruning = `lmp + depth`) | 2 | 1–8 | 2 |
| `lmpd` | max remaining depth for `lmp` | 4 | 1–10 | 3 |
| `lmr2` | late move reduction strength, % (reduction ≈ `lmrb/100 + lmr2/100·0.6·ln(depth)·ln(move#)`) | 150 | 50–300 | 141 |
| `lmrb` | LMR base, hundredths of a ply *(new, was fixed 0.35)* | 35 | −100–150 | 47 |
| `lmrh` | LMR: one ply less reduction per `lmrh` of move history *(new, was fixed 6000)* | 6000 | 1000–30000 | 6997 |
| `iir` | internal iterative reduction: min depth to reduce by 1 when there is no hash move | 4 | 2–10 | 4 |
| `asp` | aspiration window half-width around the previous iteration's score *(new, was fixed 400)* | 400 | 50–2000 | 424 |
| `wmin` | minimum move-list (beam) width at every ply | 12 | 6–24 | **18** |
| `qdepth` | max quiescence depth | 6 | 2–12 | 5 |

Not tuned: time management (`id_cut`, `min_depth`, `hard`), because the
tuning games use a fixed node budget and cannot see time; the per-ply beam
table `width[0..9]` (10 more dimensions, partly covered by `wmin`); evaluation
weights (the evaluation is the learned network).

## 3. Method: SPSA

SPSA (Simultaneous Perturbation Stochastic Approximation) is the standard way
chess engines (Stockfish's fishtest) tune search parameters from games.

Each iteration `k`:

1. Draw a random sign `Δᵢ = ±1` for every parameter `i`.
2. Build two engines: `θ⁺ = θ + cₖ·Δ` and `θ⁻ = θ − cₖ·Δ` (every parameter is
   moved at once, half up and half down).
3. Play one game pair between them: the same random opening twice, colours
   swapped (so opening and colour advantage cancel).
4. Result `r = wins(θ⁺) − wins(θ⁻)` ∈ {−2, …, 2}.
5. Update every parameter: `θᵢ += aₖ / cₖ · r · Δᵢ`.

If `θ⁺` wins, the parameters move towards `θ⁺`; otherwise towards `θ⁻`. Over
thousands of games the noise averages out and θ follows the gradient of the
winning probability. One game pair gives information about all 14 parameters
at once, which is why SPSA needs far fewer games than tuning one by one.

Gain schedule (fishtest conventions): `cₖ = c / k^0.101`, `aₖ = a / (A + k)^0.602`,
`A = 0.1·N`. Per parameter, `c` is chosen so that `c_N` (the perturbation at
the end) is `c_end`, a step you'd expect to change strength a little (e.g. 250
for the margins, 1 for depths). `a` is set from `r_end = a_N / c_N² = 0.008`
(fishtest's default 0.002 is meant for 50k+ games; we have 8k, so a larger
step is needed for the parameters to move at all). Integer parameters are
kept as reals in θ and rounded when given to the engine; θ is clamped to its
range.

Implementation: `tools/spsa/spsa.py`. It is asynchronous (7 workers play
pairs in parallel, each update uses the latest θ), saves its state after every
pair (`state.json`) and resumes from it.

Game settings: `nn=1, threads=1, nodes=100000` per move (fixed node budget:
results do not depend on machine load, which was shared with other jobs),
random 3–7 stone openings in the centre (the `--arena` generator, seed
`100000 + k`), subject rules (captures, double-three).

Run: N = 4000 pairs = 8000 games (~3990 counted: a server restart lost the pairs
in flight; the run resumed from its saved state), 168 minutes on 7 cores.
θ⁺ − θ⁻ totals: 4038 – 3950, no draws.

### Trajectory

| pairs | rfp | rfpd | rfpi | razor | fp | lmpd | lmr2 | lmrb | lmrh | asp | wmin | qdepth | iir |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1500 | 3 | 50 | 1500 | 1500 | 4 | 150 | 35 | 6000 | 400 | 12 | 6 | 4 |
| 500 | 1334 | 4 | 57 | 1570 | 1274 | 4 | 152 | 35 | 6085 | 371 | 15 | 5 | 4 |
| 1000 | 1239 | 4 | 68 | 1506 | 1370 | 4 | 145 | 35 | 5689 | 395 | 16 | 5 | 5 |
| 1500 | 1131 | 4 | 68 | 1423 | 1364 | 4 | 151 | 35 | 6008 | 401 | 16 | 5 | 5 |
| 2000 | 1015 | 5 | 71 | 1414 | 1275 | 4 | 148 | 43 | 6148 | 418 | 17 | 5 | 4 |
| 2500 | 928 | 5 | 72 | 1422 | 1312 | 3 | 147 | 44 | 6358 | 407 | 17 | 5 | 4 |
| 3000 | 907 | 5 | 69 | 1478 | 1359 | 3 | 144 | 42 | 6585 | 416 | 17 | 5 | 4 |
| 3500 | 856 | 5 | 68 | 1423 | 1296 | 3 | 137 | 45 | 6695 | 424 | 17 | 5 | 4 |
| 4000 | 797 | 6 | 69 | 1440 | 1321 | 3 | 141 | 47 | 6997 | 424 | 18 | 5 | 4 |

(`lmp` stayed at 2 throughout.)

Reading it: the clear, steady trends are `rfp` down (1500 → ~800, still
falling at the end), `rfpd` up (3 → 6) and `wmin` up (12 → 18). Together they
mean: cut earlier and more often with the static evaluation when it is already
well above beta, which the learned evaluation is accurate enough to allow, and
spend the saved nodes on a wider move list at deep plies. The other parameters
wander within about one perturbation step of their start, i.e. main's values
were already near-optimal for them (or the games can't tell the difference).

## 4. Validation

Tuned set:

```
rfp=797,rfpd=6,rfpi=69,razor=1440,fp=1321,lmp=2,lmpd=3,lmr2=141,lmrb=47,lmrh=6997,iir=4,asp=424,wmin=18,qdepth=5
```

Every candidate must beat current `main` (`23998de`) in a 600-game arena
(300 openings × both colours). Errors are 95% intervals from the per-opening
pair scores.

| test | settings | W–L–D (tuned) | score | Elo | speed / timing (tuned vs main) |
|---|---|---|---:|---:|---|
| fixed-node | 1 thread, 200k nodes/move, seed 901 | **333–267–0** | 55.5% | **+38 ±19** | avg nodes/move 137.6k vs 135.4k; depth ≥ 10 on 85.3% vs 85.9% of moves; 257 vs 251 kn/s (single thread on a loaded machine: compare only the ratio) |
| timed | 4 threads, 450 ms/move, seed 911 | **340–260–0** | 56.7% | **+47 ±19** | 1194 vs 1150 kn/s; avg 298 vs 287 ms, p90 520 vs 496 ms, p99 1001 vs 1001 ms; >500 ms on 10.3% vs 9.9% of moves; depth ≥ 10 on 95.2% vs 96.5% |

Fixed-node verdict: pass (lower bound +19 > 0). The tuned engine reaches the
same depths with the same node counts, so the gain is from better pruning
choices, not from searching more.

Timed verdict: pass (lower bound +28 > 0). The arena started on a free
machine (load < 4); unrelated builds from other projects raised the load in the
last part of the run, which slows both engines alike. The tuned engine is
slightly slower per move (+11 ms average, as the wider beam `wmin=18` costs a
little) and reaches depth 10 a little less often (95.2% vs 96.5%), but still
wins clearly.

Combined (1200 games): 673–527, **+42 ±13 Elo**.

The fixed-node test checks that the tuned parameters play better for the same
amount of search (and at 2× the tuning budget, closer to real play). The
timed test is the real-conditions check: it includes any speed cost (a wider
beam costs nodes per depth) and multi-threading.

## 5. Adopted

Approved by Lorenzo on 2026-12-09: the tuned set is the default in
`Params::default()` (`src/search.rs`), so the GUI and every CLI mode use it.
Checked: a fixed-depth `--bench` with the new defaults gives the same moves and
node counts as the previous binary given the tuned set explicitly;
`cargo test --release` passes (64 tests).

## 6. Reproduce

```sh
cargo build --release
mkdir -p run && cp target/release/Gomoku run/
SPSA_DIR=run SPSA_BIN=run/Gomoku SPSA_N=4000 SPSA_WORKERS=7 SPSA_NODES=100000 \
    python3 tools/spsa/spsa.py          # writes run/state.json, run/spsa.log

T="rfp=797,rfpd=6,rfpi=69,razor=1440,fp=1321,lmp=2,lmpd=3,lmr2=141,lmrb=47,lmrh=6997,iir=4,asp=424,wmin=18,qdepth=5"
./Gomoku --arena --a "nn=1,threads=1,nodes=200000,time=100000,hard=0,$T" \
                 --b "nn=1,threads=1,nodes=200000,time=100000,hard=0" --pairs 300 --jobs 7 --seed 901
./Gomoku --arena --a "nn=1,threads=4,$T" --b "nn=1,threads=4" --time 450 --pairs 300 --jobs 3 --seed <new>
```
