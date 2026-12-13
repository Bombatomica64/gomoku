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

## 7. Round 2 (branch `spsa-r2`)

The round-2 tooling (`tools/spsa/round2/`) and the parameters `wscale`,
`kill`, `hord`, `hbon` live on branch `spsa-r2` only; main has `extn`
(see §9).

Why: at the end of round 1 `rfp` was still falling and `wmin` still rising,
R5 may change the learned evaluation (the margins are in evaluation units),
and time management and move ordering were not tuned.

Five more constants were exposed as parameters (defaults unchanged, same
`--bench` moves and node counts): `wscale` (beam width table scale, %),
`kill` (killer move ordering bonus), `hord` (cap of the history ordering
bonus), `hbon` (history bonus per depth²), `extn` (max replies of a forced
defence that is extended by one ply).

`tools/spsa/round2/run.sh` runs unattended once R5 is finished (file
`~/scratch/gomoku/spsa2/GO` present and the machine idle):

| phase | what | games | settings |
|---|---|---|---|
| A | SPSA over `rfp rfpd razor fp wmin lmr2 lmrb asp wscale kill hord hbon extn` (`round2/search.json`) | 4000 pairs | 1 thread, 200k nodes, 14 workers |
| B | SPSA over `id_cut` (when to stop deepening), with A's values | 800 pairs | 4 threads, 450 ms, 3 workers |
| C | validation, A+B vs defaults (= main at that time) | 600 games | 4 threads, 450 ms |

`min_depth` stays 10 (depth ≥ 10 requirement) and `hard` stays 1000 (not
tuned, to avoid more moves over 0.5 s).

### Results (run 2026-12-11, base `8e9f9d2` = spsa-r2 merged with main `9afa048`)

Phase A (4000 pairs, 198 min), start → final:

| param | start | k=1000 | k=2000 | k=3000 | final | trend |
|---|---|---|---|---|---|---|
| `rfp` | 797 | 755 | 642 | 622 | **586** | falling all run, -26 % (round 1 already had it falling) |
| `rfpd` | 6 | 6 | 7 | 6 | **7** | oscillates 6/7 |
| `razor` | 1440 | 1340 | 1224 | 1245 | **1219** | fell in first half, flat after |
| `fp` | 1321 | 1364 | 1378 | 1410 | **1462** | rising, +11 % |
| `wmin` | 18 | 18 | 17 | 19 | **19** | flat |
| `lmr2` | 141 | 143 | 142 | 138 | **133** | falling late |
| `lmrb` | 47 | 46 | 44 | 44 | **40** | falling late |
| `asp` | 424 | 482 | 463 | 463 | **479** | up early, then flat |
| `wscale` | 100 | 101 | 94 | 96 | **95** | slightly down |
| `kill` | 300 | 300 | 321 | 337 | **325** | up |
| `hord` | 250 | 257 | 266 | 270 | **275** | steadily rising, +10 % |
| `hbon` | 16 | 16 | 14 | 14 | **14** | down |
| `extn` | 2 | 5 | 5 | 5 | **5** | jumped to 5 by k≈500 and stayed |

`rfp`, `fp` and `hord` were still moving at the end, as `rfp` was in round 1.

Phase B (800 pairs, 98 min): `id_cut` 42 → **40**, stable at 39–40 from k≈100.

Phase C, validation, A+B vs defaults (main), 600 games, 4 threads, 450 ms:

    A 341 - B 259 - D 0, score 56.8 %, Elo +48 ±18

| | candidate | defaults |
|---|---|---|
| moves | 9880 | 9839 |
| avg / p50 | 332 / 293 ms | 298 / 290 ms |
| p90 / p99 / max | 925 / 1003 / 1047 ms | 508 / 1002 / 1023 ms |
| moves over 500 ms | 16.3 % | 10.2 % |
| depth ≥ 10 | 90.0 % | 94.9 % |
| avg nodes, speed | 364k, 1096 kn/s | 327k, 1098 kn/s |

The gain is real but not free: the candidate thinks 11 % longer on average,
its p90 jumps from 508 to 925 ms (more moves run to the 1 s hard limit), and
fewer moves reach depth 10. Likely cause: `extn` 2 → 5 extends more forced
defences, so iterations take longer to complete (`id_cut` went *down*, so it
is not the stop rule). Not adopted yet; open questions before changing the
defaults: rerun the validation with `extn=2` (or the candidate at equal
average time), to see how much of the +48 is extra thinking time.


### Round 2 follow-up: is the gain from `extn`?

Same candidate with `extn=2` (main's value), 600 games, 4 threads, 450 ms,
seed 931, vs main 9afa048: **306–294–0, +7 ±17 Elo** (not significant).
Tuned side: avg 276 ms, p90 452 ms, >500 ms 7.95%, depth ≥ 10 96.2%, 1255 kn/s;
main: avg 285 ms, p90 453 ms, >500 ms 8.89%, depth ≥ 10 95.6%, 1252 kn/s.

So almost all of round 2's +48 comes from `extn=5` (extending forced
defences with up to 5 replies), which is also what costs the time (p90
925 ms, depth ≥ 10 on 90% of moves). The other round-2 changes are neutral.
Not adopted; next step is testing `extn` alone under the 0.5 s budget.

### `extn=5` at equal nodes

Main 9afa048 + `extn=5` vs main, 1 thread, 200k nodes/move, 600 games,
seed 941: **315–285–0, +17 ±17 Elo** (lower bound ≈ 0). Nominal depth ≥ 10 on
78.8% vs 88.6% of moves (the extensions spend nodes deeper in forced lines).

Reading: at equal search effort `extn=5` is at most a small gain (+17, not
significant); most of its +48 timed came from using more time per move
(p90 925 vs ~450 ms). Not adopted. Worth re-testing once the engine is faster,
when the extra time per move fits in the 0.5 s budget.

## 8. Round 3: round-2 candidates re-tested on the faster engine

Branch `spsa-r3-on-speedup` = `speedup` (0d32fcd: 16 pure-speedup commits, ~3x
faster, identical search trees) + the round-2 parameters (merge 39ed973). With
default values it plays exactly like `speedup` (same fixed-depth bench moves
and nodes at depth 9 and 11; `cargo test --release` green).

Every candidate vs the current defaults (= main's round-1 values) on the same
binary, 600 games each (300 openings × both colours), errors 95%.
Timed: 4 threads, 450 ms, `--jobs 3`, started on an idle machine.
Fixed nodes: 1 thread, 200k nodes/move, `--jobs 7`.
`R2` = `rfp=586,rfpd=7,razor=1219,fp=1462,wmin=19,lmr2=133,lmrb=40,asp=479,wscale=95,kill=325,hord=275,hbon=14,extn=5,id_cut=40`.

| candidate | mode | W–L | Elo | avg ms (A / B) | p90 | p99 (A / B) | >500 ms (A / B) | depth ≥ 10 (A / B) |
|---|---|---|---:|---|---|---|---|---|
| R2 (extn=5) | timed | 340–260 | **+47 ±17** | 241 / 234 | 450 / 450 | 1000 / 657 | 3.75% / 1.66% | 98.8% / 99.5% |
| R2 with extn=2 | timed | 308–292 | +9 ±16 | 230 / 235 | 450 / 450 | 648 / 741 | 1.59% / 1.89% | 99.6% / 99.4% |
| extn=5 alone | timed | 324–276 | **+28 ±19** | 249 / 238 | 450 / 450 | 1000 / 864 | 4.74% / 2.26% | 97.9% / 99.2% |
| extn=3 alone | timed | 305–295 | +6 ±16 | 235 / 236 | 450 / 450 | 812 / 721 | 2.31% / 1.87% | 99.3% / 99.4% |
| extn=5, both sides `hard=500` | timed | 328–272 | **+33 ±16** | 231 / 228 | 450 / 450 | 500 / 500 | 0.03% / 0.02% | 95.3% / 97.9% |
| R2 (extn=5) | fixed nodes | 334–266 | **+40 ±18** | 124 / 124 | 199 / 201 | 230 / 230 | 0 / 0 | 81.6% / 89.6% |
| extn=5 alone | fixed nodes | 332–268 | **+37 ±17** | 124 / 124 | 202 / 204 | 230 / 236 | 0 / 0 | 79.4% / 88.2% |
| extn=3 alone | fixed nodes | 324–276 | +28 ±17 | 124 / 124 | 203 / 204 | 238 / 240 | 0 / 0 | 86.6% / 88.6% |

Timed kn/s were equal on both sides (≈ 3,200 kn/s under the arena's 12-thread
load), so no candidate is slower per node; the time differences come from
`hard` (finishing `min_depth` on difficult moves).

Reading:

- **`extn=5` is a real search gain, not just more time.** At equal nodes it is
  +37 ±17 (the pre-speedup fixed-node test gave +17 ±17; same comparison,
  so pooled ≈ +27 ±12). Timed it is +28 ±19, and it keeps +33 ±16 when both
  sides are hard-capped at 500 ms (no move over 0.5 s on either side). The
  earlier reading ("mostly from thinking longer") does not hold on the faster
  engine: its extra time per move is now small (avg +11 ms) and capping it
  costs nothing measurable.
- **Its cost is depth ≥ 10**: 97.9% vs 99.2% of moves (timed, hard=1000),
  95.3% vs 97.9% with `hard=500`. The extensions spend nodes deeper in forced
  lines, so the nominal iteration depth is lower.
- **The rest of round 2 adds little**: R2 with extn=2 is +9 ±16; full R2 vs
  extn=5 alone is +47 vs +28 timed and +40 vs +37 fixed, differences well
  inside the error bars.
- **`extn=3`** is in between and not clearly useful (+6 ±16 timed, +28 ±17
  fixed).

## 9. Decision (13 Dec 2026)

Approved by Lorenzo: "Promuovi speedup e adotta extn=5 con hard=1000".

- **`speedup` promoted** (16 commits, ~3x faster search, identical fixed-depth
  moves, scores and node counts vs the previous main `af0cb63`).
- **`extn=5` adopted** as the default (new parameter `extn`, previously a
  fixed 2): forced defences (`Defend4` / `Break`) with up to 5 replies are
  extended by one ply. Evidence (§8): +28 ±19 timed, +33 ±16 with both sides
  capped at 500 ms, +37 ±17 at fixed nodes.
- **`hard` stays 1000.**
- **Not adopted**: the other round-2 values (`rfp=586`, `rfpd=7`, `razor`,
  `fp`, `wmin`, `lmr2`, `lmrb`, `asp`, `wscale`, `kill`, `hord`, `hbon`,
  `id_cut=40`). Measured without `extn=5` they were +9 ±16, i.e. no clear
  gain. Round-1 values stay.

Checks on the promoted code: with `extn=2` the engine plays exactly like
`speedup` (same fixed-depth bench moves and node counts at depth 9 and 11);
with the new defaults it plays exactly like the round-3 test binary given
`extn=5`; `cargo test --release` passes (74 tests).

Known side effect: deeper forced-defence extensions use depth that used to
go into proving wins. On bench position 3 the best move is unchanged (L8),
but the engine no longer proves "WIN in 15" within the 450 ms bench (score
+4445; `speedup` with `extn=2` proves it in 134 ms). The arenas above include
such positions and still show the gain, as does the depth ≥ 10 cost (97.9% vs
99.2% of moves, §8).
