# How the AI works

This document is the defense script: it explains the search (Min-Max and its
improvements) and the heuristic, from scratch.

## 1. Rules implemented (`src/board.rs`)

- 19x19 board, 5 **or more** in a row wins.
- **Captures**: playing a stone that flanks exactly two opponent stones
  (`X O O X`) removes them. Only pairs, in any of the 8 directions. Moving
  *into* a flanked position is safe (`X O _ X` → O plays the gap, nothing happens).
- **10 captured stones (5 pairs) win.**
- **Endgame capture**: a five only wins if the opponent cannot break it by
  capturing a pair out of it on the next move, and cannot win by capturing a
  5th pair. Otherwise the five is "pending" (`Board::pending`): the opponent must
  answer with such a capture; if after their move the five still stands, it wins.
  This is decided exactly by trying every capture the opponent has
  (`five_breakable`).
- **No double-three**: a move that creates two *free threes* at once is
  forbidden, unless it captures. A free three is an alignment of three that can
  become an open four `.XXXX.` with one more stone (subject appendix). A line
  that is already a four (`XXX.X`, `XXXX.`) is not a three, so four-three is
  legal; only two threes at once are forbidden. This is
  precomputed for every possible line configuration (see §3), so the check is
  4 table lookups.

## 2. Search: Min-Max → Negamax with alpha-beta (`src/search.rs`)

**Min-Max.** The AI builds the tree of possible futures: our moves, the
opponent's replies, our answers, and so on, `depth` plies deep. At the leaves a
heuristic gives a score. Going back up, at our nodes we take the *maximum*
child, at the opponent's nodes the *minimum*: we assume the opponent plays its
best move too. The root move with the best backed-up value is played.

**Negamax** is the same algorithm written once: the score is always from the
point of view of the side to move, so `score(node) = max(-score(child))`.

**Alpha-beta pruning.** We carry a window `[alpha, beta]`: `alpha` is what we
are already guaranteed elsewhere, `beta` what the opponent is guaranteed
elsewhere. If a move gives a score `>= beta`, the opponent will never let us
reach this node, so the remaining moves are skipped (a "cut-off"). With good
move ordering this explores roughly the square root of the Min-Max tree, which
is why ordering matters so much.

Improvements on top, each one standard:

| Technique | What it does |
|---|---|
| **Iterative deepening** | Search depth 1, 2, 3, … until the time budget is used. Each iteration fills the transposition table and makes ordering better for the next one; when time runs out we always have a complete answer from the previous depth. |
| **Transposition table** (Zobrist hashing) | The same position is reached by different move orders. We store score, depth, bound type and best move per position hash, and reuse it. Hash includes stones, side to move, captured pairs and the pending-five state. |
| **Principal Variation Search** | After the first (presumably best) move, the others are searched with a null window `[alpha, alpha+1]` just to prove they are worse; only if one is not is it re-searched fully. |
| **Aspiration windows** | From depth 4 the root starts with a window around the previous score. |
| **Killer moves & history heuristic** | Moves that caused cut-offs elsewhere are tried early. |
| **Learned move ordering** (`pol`, `src/policy.rs`) | A linear policy made of table lookups (see below) re-sorts the candidates, so better moves are searched first and survive the beam. |
| **Late move reductions** | Quiet moves late in the ordered list are first searched one or two plies shallower. |
| **Threat-based move generation** | See below — this is what makes depth 10+ possible. |
| **Threat quiescence** | At depth 0 we don't stop in the middle of a fight; see below. |
| **Lazy SMP** | Several threads search the same tree and share the lock-free transposition table. |
| **Mate-distance scores** | A win in 3 is preferred to a win in 7; a loss is delayed as long as possible. |

### Move generation (which children a node has)

Only empty cells within distance 2 of a stone are candidates. Then:

1. **We can win now** (complete a five, or capture a 5th pair) → only those moves.
2. **The opponent has a five on the board that can still be broken** → only our
   captures.
3. **The opponent threatens five** (has a four) → block the five cell, or
   capture a stone out of the four, or create a capture threat (which can make
   the opponent's future five breakable). Nothing else can avoid losing. If
   there are at most five such replies (`extn = 5`) the node is **extended**
   (it doesn't consume depth): forced sequences are searched to the end.
4. **The opponent threatens an open four** (has an open three) → defend (every
   cell where the opponent would make a four), make our own four, or capture.
5. Otherwise all candidates, sorted by a fast score (patterns made for us +
   patterns blocked for the opponent + captures + killers/history), keeping the
   best N (30 at the root, then 18 at deeper plies).

Every move is checked for legality (double-three) before it is searched.

### Learned move ordering (`src/policy.rs`)

The idea comes from pierrelgol's engine (see `docs/LADDER.md`). For each
candidate cell, a score estimates the log-probability that the engine plays
it. The score is a sum of table lookups on data the board already keeps: one
entry per direction for the cell's 16-bit line key, seen from the side to
move; one for the pair (our combined pattern, the opponent's); and three for
captures (pairs this move captures, pairs the opponent could capture here,
capture threats made), each crossed with the pairs already captured.

It is trained as a softmax regression on 2.24M positions of self-play round 6
(`Gomoku --dumppol`, then `tools/nn/policy.py`, 80 s on a CPU). The target is
the move the engine played. Top-1 accuracy on held-out games is 36%. In Normal
and Defend3 nodes, each candidate gets `pol` = 160 ordering points per nat
below the best candidate. This changes only the order, and so which moves the
beam keeps: the tactical thresholds that LMR, LMP and futility read still use
the hand-made score.

| Test (`nn=1`) | Result |
|---|---|
| timed, 4 threads, 450 ms, 400 games | +38 ±25 Elo |
| fixed 200k nodes, 1 thread, 300 games, random openings | +33 ±28 (`pol=64`: +2, `pol=400`: +23) |
| same, from `books/balanced.txt` | +40 ±38 |

Two other ideas from the same engine did not help here and are off by
default. Null-move pruning (`nmp=3`) scored −16 ±22, timed. Extra LMR for
moves the policy ranks low (`polr=2`) scored ±0 ±25.

### Quiescence

When depth reaches 0, `qsearch` resolves tactics before trusting the
heuristic: win immediately if possible; if the opponent threatens five, try
the blocks (recursively); optionally continue our own fours (a "victory by
continuous fours" search); then add a tempo bonus if the side to move can make
an open four.

## 3. The heuristic (`src/pattern.rs`, `Board::refresh_cell`, `Searcher::evaluate`)

### Line patterns, precomputed

For every empty cell and each of the 4 directions we keep a 16-bit **line key**:
the 4 cells on each side, 2 bits each (empty / black / white / wall). At startup
we classify all 65 536 keys, for each player, as the pattern that player would
create *by playing that cell*:

| Pattern | Meaning | Defined as |
|---|---|---|
| F5 | five | 5+ in a row through the cell |
| F4 | open four | ≥ 2 different cells would complete a five |
| B4 | four | exactly 1 cell completes a five |
| F3 | open three | some cell makes an F4 |
| B3 | closed three | some cell makes a B4 |
| F2 / B2, F1 / B1 | twos and ones | same recursion one level down |

When a stone is placed or removed, only the 32 cells within 4 squares along
the 4 lines change their key, so the update is incremental and cheap (it is
undone the same way).

### Cell combination

The 4 directional patterns of a cell are combined into one code: FIVE, F4
(open four or double four: unstoppable), B4+F3 (four-three: wins), B4, F3+F3
(double three), F3, B3, F2+F2, …

### Evaluation

`eval = Σ value(me) − Σ value(opponent) + tempo + captures`

- `value(player)` is summed over all empty cells: a weight for each of the 4
  directional patterns plus a bonus for the combination (e.g. a cell where we
  would make a four-three is worth a lot). It measures *potential*: how many
  strong moves each side has available. It is kept up to date incrementally,
  so evaluating a leaf costs almost nothing.
- **Captures**: a growing value per captured pair (4 pairs is close to a win),
  plus a value per currently available capture (counted for both sides, the
  side to move's ones weighted 1.5x since it can execute them first).
- **Tempo**: the side to move gets a bonus, a large one if it can make an open
  four next move (which wins unless the opponent can break it by capture).

Exact wins/losses (five, 10 captures) are not heuristic: they come from the
rules engine and are scored `±(1 000 000 − distance)`.

The weights were tuned by playing the engine against modified versions of
itself (`Gomoku --arena`, see README).
