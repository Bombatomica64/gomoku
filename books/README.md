# Opening books

Starting positions for A/B matches (`./Gomoku --arena --book FILE`) and, for
`balanced.txt`, the ladder (`tools/ladder/ladder.py run --book FILE`). Both
were made with `./Gomoku --makebook`: it scores candidate positions with a
search (`nn=1`, 300k nodes, 1 thread) and keeps those near 0 for the side
to move. The commands are in each file's header.

| Book | Positions | Use |
|---|---|---|
| `balanced.txt` | 215 random capture-free openings, 3 to 7 stones, within ±300 | Default for A/Bs and the ladder |
| `midgame.txt` | 308 positions at plies 12 to 30 of round-6 self-play games, within ±500. 116 of them have at least 2 captured pairs on each side | Testing capture endgames, in `--arena` only |

## What they do to a match

The same match was played from each book: `pol=160` against `pol=0`,
`nn=1`, 200k nodes, 150 openings x 2 colours. A pair is *decided by colour*
when the same colour wins both games, so it says nothing about which engine
is stronger.

| Openings | Black wins | Pairs decided by colour | Won by capture | `pol=160` |
|---|---|---|---|---|
| random (`--seed 901`) | 66.0% | 112/150 | 33% | +33 ±28 |
| `balanced.txt` | 53.0% | 81/150 | 49% | +40 ±38 |
| `midgame.txt` | 46.3% | 109/150 | 73% | +16 ±29 |

- **Random openings with an even number of stones favour Black heavily.**
  They leave Black to move with the extra tempo, at a median of +3400 for the
  side to move. `balanced.txt` keeps mostly odd-stone openings (191 of 215),
  and it nearly doubles the informative pairs: 69 against 38.
- **Midgame positions are sharp.** Even within ±200, about 3 in 4 pairs are
  decided by which side you get, so the search score does not predict the
  result well there. The book is still the way to make capture endgames
  frequent: 73% of its games end by capture. The pbrain protocol cannot pass
  capture counts, so external engines cannot play from it.
