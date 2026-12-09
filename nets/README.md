# Trained networks

Both files are built into the `Gomoku` executable (`include_bytes!`), so the
bonus modes need nothing at run time. They are only parsed when a bonus mode
is used; the default engine (handcrafted, Texel-tuned evaluation) never loads
them. To try another file without rebuilding, set `GOMOKU_NN` or `GOMOKU_TF`
to its path.

| File | Used by | Format | Trained on |
|---|---|---|---|
| `small-nn.bin` | learned evaluation (`nn=1`, on by default in the game), `src/nn.rs` | `GMN4` (D=32, H=64, 3×3 region pooling K=16), written by `tools/nn/train.py --regions 16` | distilled from the transformers (`α=0.8` teacher + `0.2` game result, 12 epochs): 2.47M quiet positions of self-play rounds 2-4 labelled with the averaged win probability of `tf-r234` and `tf-rl-best` (`tools/nn/distill.py`); validation BCE vs game result 0.450 (previous GMN2 1a net 0.459, teachers 0.417); +26 ±18 Elo vs the GMN2 1a net (600-game timed arena, 4 threads, 450 ms; +16 ±19 Elo at fixed 200k nodes) |
| `transformer.bin` | root move guide (`tf=<k>`), `src/tf.rs` | `GMT1`, written by `tools/nn/tf.py export` | self-play rounds 1-3: 80,022 games, 2.5M positions; 10 epochs on 2x T4; validation policy top-1 62.5%, value BCE 0.380 |

Data comes from `Gomoku --gendata` (engine self-play, 50 ms per move) and
`Gomoku --dumpnn [--policy]`; the split between training and validation is by
opening, up to symmetry. The Rust inference is checked against PyTorch with
`train.py check` and `Gomoku --tfcheck`.
