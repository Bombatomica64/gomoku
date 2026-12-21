<img src="assets/icon.svg" width="64" height="64" alt="">

# Gomoku

A Gomoku AI in Rust for the 42 subject: 19x19 board, five or more wins,
Pente-style captures (10 stones win), the endgame-capture rule and forbidden
double-threes. The AI is an alpha-beta Min-Max search that completes depth 10
or more in under half a second. The desktop interface is built with GPUI Kit.

## Build and run

```sh
make            # builds max-opt release ./Gomoku (cargo build --release); doesn't relink when nothing changed
./Gomoku        # opens the GUI (embedded neural nets work out of the box, offline)
cargo run       # also works directly on first run (engine compiled at opt-level 3)
make test       # unit + GUI smoke tests: rules, patterns, tactics
make re | clean | fclean
```

All default networks — **Kitsune** (`nets/small-nn.bin`, leaf evaluator),
**Spark** (`nets/policy.bin`, move-ordering policy), and **Tengu**
(`nets/transformer.bin`, root move guide) — are embedded in the binary, so
first-run works with zero extra downloads. To use **Raijin**, the stronger
109 MB `GMN7` evaluator (`+33 ±18 Elo` timed), download
`nn-gmn7-d64-k32-h128.bin` from the [`v0.6-r5-r6-nets`](https://github.com/Bombatomica64/gomoku/releases/tag/v0.6-r5-r6-nets)
release (which also hosts **Fujin** and **Kami**) and run with
`GOMOKU_NN=/path/to/nn-gmn7-d64-k32-h128.bin ./Gomoku`.

You need Rust 1.85 or newer. On Linux, GPUI also needs the xkbcommon, wayland,
xcb and fontconfig development packages. For headless/CLI-only builds without
GUI packages, run `cargo build --release --no-default-features`.

## Command-line modes

| Command | What it does |
|---|---|
| `./Gomoku --bench [--time 450] [--p threads=4]` | Searches 4 fixed positions and prints depth, nodes, time and the principal variation for each |
| `./Gomoku --selfplay --games 4 [-v]` | Plays the engine against itself |
| `./Gomoku --arena --a "<params>" --b "<params>" --pairs 100 --time 150 --jobs 8 [--book FILE]` | A/B match between two parameter sets under the subject rules. Each opening is played twice with colours swapped. Prints the score and an Elo estimate. |
| `./Gomoku --pbrain [--freestyle] [--p threads=4]` | Gomocup protocol, for playing other engines through `tools/match.py` or `tools/ladder` |
| `./Gomoku --referee --black "<cmd>" --white "<cmd>" --opening "9,9 10,10 8,9" --time 500` | Referees one game between two pbrain engines under the subject rules (or `--freestyle`) and prints the result |
| `./Gomoku --openings 20 [--seed 7]` | Prints random capture-free openings for `--referee` |
| `./Gomoku --makebook 300 --candidates 4000 [--p "nn=1,nodes=300000"] [--band 300] [--jobs 2]` | Scores random openings with a search and prints a balanced opening book (those with \|score\| <= band). `--arena --book FILE` and `ladder.py run --book FILE` play from it; the shipped one is `books/balanced.txt`. With `--from games.txt --plies 12-24 [--min-caps 2]` it samples midgame positions from self-play games instead (`books/midgame.txt`, arena only: the pbrain protocol cannot pass capture counts) |
| `./Gomoku --dumppol --data games.txt --out pol.bin` | Training data for the learned move ordering (`src/policy.rs`, trained by `tools/nn/policy.py`) |

Parameter strings override fields of `search::Params`, for example
`"cap_w.2=700,tempo=60,threads=4,lmr=0"`.

## Layout

- `src/pattern.rs`: precomputed line-pattern tables (threat shapes, free-three rule)
- `src/board.rs`: rules, captures, win detection, incremental pattern bookkeeping, make/unmake
- `src/search.rs`: iterative-deepening negamax (alpha-beta, PVS, TT, Lazy SMP), threat move generation, quiescence, evaluation
- `src/cli.rs`: bench, self-play, arena and pbrain modes
- `src/gui/`: GPUI Kit interface
- `docs/AI.md`: how the search and the heuristic work (the defense notes)
- `tools/match.py`: match runner for Gomocup engines (freestyle rules)
- `src/referee.rs`, `tools/ladder/`: Elo ladder against other engines under the subject rules, every move judged by our rules code (results in `docs/LADDER.md`; want to challenge us? see `docs/CHALLENGE.md`)

## Strength

- Under the subject rules, every heuristic change was A/B tested with `--arena`.
  A change was kept only when it won the match.
- Under freestyle rules (no captures), with one thread each at 500 ms per move,
  it scored 5 wins in 28 games against
  [Rapfi](https://github.com/dhbloo/rapfi), a top Gomocup engine, using
  Rapfi's classical evaluation. Rapfi can't play capture rules, so this only
  measures pattern play.
