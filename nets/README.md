# Trained networks

Both files are built into the `Gomoku` executable (`include_bytes!`), so the
bonus modes need nothing at run time. They are only parsed when a bonus mode
is used; the default engine (handcrafted, Texel-tuned evaluation) never loads
them. To try another file without rebuilding, set `GOMOKU_NN` or `GOMOKU_TF`
to its path.

| File | Used by | Format | Trained on |
|---|---|---|---|
| `small-nn.bin` | learned evaluation (`nn=1`, on by default in the game), `src/nn.rs` | `GMN2` (D=32, H=64), written by `tools/nn/train.py` | distilled from the transformers: 2.47M quiet positions of self-play rounds 2-4 labelled with the averaged win probability of `tf-r234` and `tf-rl-best` (`tools/nn/distill.py`); validation BCE vs game result 0.459 (previous net 0.502, teachers 0.417); +70 ±30 Elo vs the previous net and vs the handcrafted evaluation (300-game arenas, 4 threads, 450 ms) |
| `transformer.bin` | root move guide (`tf=<k>`), `src/tf.rs` | `GMT1`, written by `tools/nn/tf.py export` | self-play rounds 1-3: 80,022 games, 2.5M positions; 10 epochs on 2x T4; validation policy top-1 62.5%, value BCE 0.380 |

Data comes from `Gomoku --gendata` (engine self-play, 50 ms per move) and
`Gomoku --dumpnn [--policy]`; the split between training and validation is by
opening, up to symmetry. The Rust inference is checked against PyTorch with
`train.py check` and `Gomoku --tfcheck`.
