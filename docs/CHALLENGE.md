# Challenge this Gomoku AI

Want to pit your 42 Gomoku engine against ours under the exact 42 subject rules
(19×19, five or more wins, Pente captures / 10 stones win, breakable-five endgame
rule, forbidden double-three with capture exception, four-three legal)?

You only need **3 steps** and zero GUI dependencies.

## 1. Clone and run `make challenge`

```sh
git clone https://github.com/Bombatomica64/gomoku.git
cd gomoku
make challenge
```

`make challenge` automatically builds the headless binary (no GUI packages
needed), asks for the path to your `pbrain` binary, plays 20 paired openings
(40 games) from `books/balanced.txt` at 500 ms/move, and saves the log to
`challenge-results.jsonl`.

You can also pass arguments directly without prompts:

```sh
make challenge OPPONENT="/path/to/your_pbrain" CHALLENGER="my-ai" PAIRS=20 TIME=500
```

All default neural networks (**Kitsune**, **Spark**, **Tengu**) are embedded in
the binary. To face **Raijin** (`+33 ±18 Elo` stronger), download
`nn-gmn7-d64-k32-h128.bin` from the
[`v0.6-r5-r6-nets`](https://github.com/Bombatomica64/gomoku/releases/tag/v0.6-r5-r6-nets)
release and run `GOMOKU_NN=/path/to/nn-gmn7-d64-k32-h128.bin make challenge`.

## 2. Add a minimal Gomocup (`pbrain`) stdin/stdout loop to your engine

Coordinates are `0 <= x,y < 19` (`x` = column, `y` = row). Our referee sends:

| Command from referee | What your engine should do |
|---|---|
| `START 19` | Reset board to 19×19, print `OK` |
| `INFO timeout_turn <ms>` | Set your per-move time budget (e.g. `500`), no reply |
| `INFO ...` | Ignore other `INFO` lines (`timeout_match`, `rule`, `max_memory`) |
| `BOARD` … `x,y,who` … `DONE` | Load opening stones (`who=1` own, `who=2` opponent, in play order), search and print `x,y` |
| `TURN x,y` | Apply opponent move `(x,y)`, search and print `x,y` |
| `END` | Exit cleanly |

Any `MESSAGE ...` or `DEBUG ...` lines you print are ignored by the referee.
Remember to flush stdout after every reply!

Minimal Python skeleton (same idea in C / C++ / Rust / Zig):

```python
import sys

board = None
timeout_ms = 500
for raw in sys.stdin:
    line = raw.strip()
    if line.startswith("START"):
        board = new_board(19)
        print("OK", flush=True)
    elif line.startswith("INFO timeout_turn"):
        timeout_ms = int(line.split()[-1])
    elif line == "BOARD":
        moves = []
        for l in sys.stdin:
            l = l.strip()
            if l == "DONE":
                break
            x, y, who = map(int, l.split(","))
            moves.append((x, y, who))
        board = load_opening(moves)
        mx, my = best_move(board, timeout_ms)
        apply_move(board, mx, my)
        print(f"{mx},{my}", flush=True)
    elif line.startswith("TURN"):
        x, y = map(int, line.split()[1].split(","))
        apply_move(board, x, y)
        mx, my = best_move(board, timeout_ms)
        apply_move(board, mx, my)
        print(f"{mx},{my}", flush=True)
    elif line == "END":
        break
```

## 3. Advanced options (`challenge.py`)

For custom flags (working directory, thread count, handcrafted eval, freestyle),
call `tools/ladder/challenge.py` directly:

```sh
python3 tools/ladder/challenge.py \
    --opponent "/path/to/your_pbrain" \
    --name "my-ai" \
    --pairs 20 \
    --time 500 \
    --jobs 2 \
    --out challenge-results.jsonl
```

Each opening in `books/balanced.txt` is played twice with colours swapped
(`--pairs 20` = 40 games). Every move is judged by `./Gomoku --referee`:
illegal moves (occupied cell, double-three), crashes, or moves slower than
`--forfeit` (default 5000 ms) lose the game.

### Useful flags
- `--ours-p nn=0` — play against our handcrafted heuristic instead of **Kitsune**
- `--threads 1` — match single-threaded against single-threaded
- `--freestyle` — play freestyle (5+ wins, no captures, no double-three)
- `--out results.jsonl` — save every game record for analysis
- `GOMOKU_NN=/path/to/nn-gmn7-d64-k32-h128.bin` — challenge **Raijin**

## 4. Submit your engine to the 42 Gomoku Ladder

See the current standings in [docs/LADDER.md](LADDER.md).

Want your engine added to the official leaderboard? Run a 20-pair (40-game)
match at `500 ms` with `--out results.jsonl` and **open a Pull Request**
against this repo with:

1. Your repo URL and how to build/run your `pbrain` binary (command, flags,
   threads).
2. The `=== SUMMARY ===` output and the `results.jsonl` log from
   `challenge.py` as evidence.

We'll reproduce your run against the rest of the ladder on the same hardware
and add your engine to [docs/LADDER.md](LADDER.md)!
