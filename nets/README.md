# Trained networks

These files are built into the `Gomoku` executable (`include_bytes!`), so
nothing is needed at run time. `policy.bin` is used by default (move
ordering); the networks are only parsed when their mode is on (`nn=1`, which
the game turns on, or `tf=<k>`). To try another file without rebuilding, set
`GOMOKU_NN`, `GOMOKU_TF` or `GOMOKU_POL` to its path.

| Name | File | Used by | Format | Trained on |
|---|---|---|---|---|
| **Kitsune** | `small-nn.bin` | learned evaluation (`nn=1`, on by default in the game), `src/nn.rs` | `GMN4` (D=32, H=64, 3×3 region pooling K=16), written by `tools/nn/train.py --regions 16` | distilled from the transformers (`α=0.8` teacher + `0.2` game result, 12 epochs): 2.47M quiet positions of self-play rounds 2-4 labelled with the averaged win probability of `tf-r234` and `tf-rl-best` (`tools/nn/distill.py`); validation BCE vs game result 0.450 (previous GMN2 1a net 0.459, teachers 0.417); +26 ±18 Elo vs the GMN2 1a net (600-game timed arena, 4 threads, 450 ms; +16 ±19 Elo at fixed 200k nodes) |
| **Spark** | `policy.bin` | learned move ordering (`pol=160`, on by default), `src/policy.rs` | `GPL1` (lookup tables: i16 line[65536], i32 combo/capture), written by `tools/nn/policy.py` | `Gomoku --dumppol` on self-play round 6 (`games-r6-p1.txt`, 100k games, 2.24M positions); held-out top-1 36%, NLL 2.11 |
| **Tengu** | `transformer.bin` | root move guide (`tf=<k>`), `src/tf.rs` | `GMT1`, written by `tools/nn/tf.py export` | self-play rounds 1-3: 80,022 games, 2.5M positions; 10 epochs on 2x T4; validation policy top-1 62.5%, value BCE 0.380 |

Larger optional networks live in the [`v0.6-r5-r6-nets`](https://github.com/Bombatomica64/gomoku/releases/tag/v0.6-r5-r6-nets) GitHub release: **Raijin** (`nn-gmn7-d64-k32-h128.bin`, `GMN7` champion), **Fujin** (`nn-gmn7-gen2-d64-k32-h128.bin`, `GMN7` Gen-2), and **Kami** (`tf62m-best.pt`, 61.64M `NetV2` teacher transformer).

Data comes from `Gomoku --gendata` (engine self-play, 50 ms per move) and
`Gomoku --dumpnn [--policy]`; the split between training and validation is by
opening, up to symmetry. The Rust inference is checked against PyTorch with
`train.py check` and `Gomoku --tfcheck`.
