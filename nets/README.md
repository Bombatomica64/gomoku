# Trained networks

Both files are built into the `Gomoku` executable (`include_bytes!`), so the
bonus modes need nothing at run time. They are only parsed when a bonus mode
is used; the default engine (handcrafted, Texel-tuned evaluation) never loads
them. To try another file without rebuilding, set `GOMOKU_NN` or `GOMOKU_TF`
to its path.

| File | Used by | Format | Trained on |
|---|---|---|---|
| `small-nn.bin` | learned evaluation (`nn=1`), `src/nn.rs` | `GMN2`, written by `tools/nn/train.py` | self-play rounds 1-2: 40,022 games, 918,163 quiet positions; validation BCE 0.488 |
| `transformer.bin` | root move guide (`tf=<k>`), `src/tf.rs` | `GMT1`, written by `tools/nn/tf.py export` | self-play rounds 1-3: 80,022 games, 2.5M positions; 10 epochs on 2x T4; validation policy top-1 62.5%, value BCE 0.380 |

Data comes from `Gomoku --gendata` (engine self-play, 50 ms per move) and
`Gomoku --dumpnn [--policy]`; the split between training and validation is by
opening, up to symmetry. The Rust inference is checked against PyTorch with
`train.py check` and `Gomoku --tfcheck`.
