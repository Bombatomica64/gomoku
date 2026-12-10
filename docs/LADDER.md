# Elo ladder against other engines

We searched GitHub for other implementations of the 42 Gomoku subject. About
75 repos turned up and none has more than 20 stars. We wrapped the six
strongest-looking ones in a Gomocup ("pbrain") adapter, each driving the
repo's own AI and board code unchanged, and played a round robin under the
subject rules.

## How games are played

- `./Gomoku --referee` runs one game between two pbrain processes. Our `Board`
  judges every move: double-three, captures, the endgame-capture rule and both
  win conditions. An illegal move, a crash or a move slower than 5 s loses.
- `tools/ladder/ladder.py` deals the openings and plays each one twice with
  colours swapped. It appends results to a JSONL file, so a run can be resumed,
  and fits Bradley-Terry Elo with bootstrap confidence intervals.
- Openings have 3 to 7 random stones in the 9x9 centre (`./Gomoku --openings`),
  with no capture on the board and none available to the side to move.
- Every engine gets 500 ms per move. Engines that can use several threads run
  with 4, and the referee plays 2 games at a time on a shared 16-core server.

## Result (2026-12-10, our engine at `5a62864` = main `32805f9` search)

420 games: 10 openings x 2 colours for each of the 21 pairs. Elo is relative
to our engine; the CI is the 95% bootstrap interval.

| # | Engine | Elo | 95% CI | Score | Lost by forfeit |
|---|---|---|---|---|---|
| 1 | ours | 0 | | 78.3% | 0 |
| 2 | [pierrelgol/gomoku](https://github.com/pierrelgol/gomoku) (Zig, alpha-beta + int8 NNUE, 4 threads) | 0 | [-104, 110] | 78.3% | 4 |
| 3 | [dogadinm/gomoku](https://github.com/dogadinm/gomoku) (C++, PVS + VCF, 4 threads) | -76 | [-160, 5] | 70.0% | 0 |
| 4 | [cepalle/gomoku-rs-v2](https://github.com/cepalle/gomoku-rs-v2) (Rust, PVS + VCF, 4 threads) | -178 | [-279, -80] | 58.3% | 0 |
| 5 | [keonwoo98/Gomoku](https://github.com/keonwoo98/Gomoku) (Rust, PVS + VCF/VCT, 4 threads) | -429 | [-567, -320] | 31.7% | 1 |
| 6 | [CodeWithCharles/42_gomoku](https://github.com/CodeWithCharles/42_gomoku) (C++, 1 thread) | -438 | [-571, -328] | 30.8% | 1 |
| 7 | [jaytakahashii/42_Gomoku](https://github.com/jaytakahashii/42_Gomoku) (C++, depth 10, 1 thread) | -888 | [-1189, -739] | 2.5% | 2 |

Head to head (20 games each), our engine scored: pierrelgol 10, dogadinm 12,
cepalle 15, keonwoo 19, charles 18, jaytakahashii 20.

### With the learned evaluation (`nn=1`)

The table above ran `--pbrain` with its defaults, which use the handcrafted
evaluation; the game itself plays with `nn=1`. A gauntlet of `ours-nn`
(`6dbbb84`, `--p threads=4,nn=1`) against the top four, 20 openings x 2
colours each (160 games, same conditions):

| Opponent | ours-nn score |
|---|---|
| ours (handcrafted) | 26/40 |
| pierrelgol | 18/40 (one win is a pierrelgol double-three forfeit) |
| dogadinm | 30/40 |
| cepalle | 30/40 |

Fitted over all 580 games, `ours-nn` is first at +65 [-16, 146] over the
handcrafted engine, pierrelgol +44 [-45, 141]. Its slowest move was 1411 ms
on the loaded server (still far under the 5 s forfeit).

### Forfeits and rule differences

- Our first run forfeited every four-three move. In it, 5 of the 8
  double-three forfeits were moves that make a broken four (`XXX.X`) and a free
  three at the same time. Our `is_free_three` counted the four as a three,
  which was too strict; see the next section. The table above comes from a
  rerun with `--allow-four-three`, which accepts those moves.
- The 7 forfeits that remain are real double-threes that the other engines
  don't detect: pierrelgol made two split threes (`.X.XX.` and `.XX.X.`), and
  jaytakahashii didn't count a three like `..XXX.O` as free. keonwoo made one
  such move too. charles lost one game by playing on an occupied point,
  apparently a capture bookkeeping mismatch.
- Time: our slowest move was 1088 ms. Until depth 10 is finished, the search
  may run up to `hard_ms = 1000` (`search.rs`); the server was heavily loaded
  during the run.

## Four-three is not a double-three (`6dbbb84`)

The subject defines a free three as "an alignment of three stones" that can
become an open four. A line that is already a four is not three stones, so
four-three is now legal: free threes require the line's pattern to be weaker
than `B4`. A/B against the previous rules, judged under the new rules,
120 games, 4 threads each, 500 ms per move:

| | Score | Elo |
|---|---|---|
| new rules vs old | 72/120 (60.0%) | +70, 95% CI [+16, +128] (paired over 60 openings) |

Part of the gain is the old engine's blind spot: it never plays four-three and
doesn't expect its opponent to.

## Freestyle, against Rapfi

Freestyle rules (five or more wins, no captures, no double-three ban),
against [Rapfi](https://github.com/dhbloo/rapfi), one of the top Gomocup
engines. 120 games: 20 openings x 2 colours for each pair. Every engine ran
with 4 threads at 500 ms per move, one game at a time on an i7-1165G7 laptop.

| # | Engine | Elo vs ours | 95% CI | Score |
|---|---|---|---|---|
| 1 | Rapfi, NNUE (mix9svq) | +100 | [9, 189] | 58.8% |
| 2 | Rapfi, classical eval | +76 | [-13, 155] | 53.8% |
| 3 | ours (`5a62864`, `--freestyle`) | 0 | | 37.5% |

Our engine scored 15/40 against each Rapfi version. Our search and
evaluation are built for capture rules, so this measures pattern play only.

This understates the gap. These random openings favour Black heavily:
Black won 30 of the 40 games between the two Rapfi versions, and we won 23
of our 40 games as Black but 7 of 40 as White. The two Rapfi versions also
come out only 22/40 apart. Balanced openings and longer time controls would
separate the engines more.

With the learned evaluation (`--p threads=4,nn=1`, same openings), our engine
scored worse: 13/40 against Rapfi NNUE and 12/40 against classical Rapfi
(31.2%, -48 [-171, 71] against the handcrafted run). The network was trained
only on capture-rule games.

## Reproducing

The adapters live outside the repo, in `~/scratch/gomoku-ladder/engines/<name>`,
with the shared spec in `BRIEF.md`. Engines are configured in a JSON list of
`{"name", "cmd", "cwd"}` entries.

```sh
cargo build --release && cp target/release/Gomoku ~/scratch/gomoku-ladder/bin/Gomoku-$(git rev-parse --short HEAD)
GOMOKU_REFEREE=~/scratch/gomoku-ladder/bin/Gomoku-<sha> tools/ladder/ladder.py run \
    --engines subject.json --results subject.jsonl --openings 10 --time 500 --jobs 2
tools/ladder/ladder.py table --results subject.jsonl --anchor ours
tools/ladder/forbidden.py subject.jsonl   # classify double-three forfeits
```

Freeze the referee binary outside `target/`: a long run must not see a rebuild
or a `cargo clean`.
