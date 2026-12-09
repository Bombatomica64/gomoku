# GMN7: baked 11-cell line network

Engine side: `src/nn/gmn7.rs` (format, accumulator, head). Trainer: `tools/nn/train_gmn7.py`.
Loaded like the other nets: `GOMOKU_NN=net.bin` (`nn=1`) and `GOMOKU_NN_ALT=net.bin` (`nn_alt=1`).

- Per cell and direction, the 11-cell line (offsets -5..5, the cell included) as Rapfi's
  border-aware base-3 code (442503 codes, 397488 reachable). Two int16 tables (`Q` = 256):
  horizontal/vertical and diagonals, so 4 rows per cell.
- Trained through two 1D conv "mapping" nets over the 11 cells (only the distinct lines of each
  batch are evaluated: about 9k of 739k per 1024 positions), then baked on every reachable code.
- Cell = bias + 4 rows, clipped to [0, 1]; i16 sums per 3x3-grid region; global + region layer
  (K per region type) + capture one-hots -> H1 -> H2 -> logit (f32, AVX2+FMA).
- Incremental: each stone placed or captured is queued per perspective (a move and its undo
  cancel), applied to the codes at the next evaluation of that perspective (up to 44 codes per
  stone), and only cells whose codes changed are recomputed (old row out, new row in, AVX2).

File sizes: D=32 56.7 MB, D=64 113.5 MB (the tables dominate).

## Commands

```
# train on a GPU (writes net.bin, baked at each best epoch, and net.bin.pt)
python3 train_gmn7.py train quiet_all.bin gmn7-d64.bin --teacher teacher_all.npy --alpha 0.8 \
    --d 64 --regions 32 --hidden 128 --h2 32 --mid 128 --epochs 12 --batch 1024 --lr 1e-3
python3 train_gmn7.py score quiet_all.bin gmn7-d64.bin --teacher teacher_all.npy --alpha 0.8
python3 train_gmn7.py export gmn7-d64.bin.pt gmn7-d64.bin            # re-bake a checkpoint

# check the engine computes what Python does
GOMOKU_NN=gmn7-d64.bin Gomoku --dumpnn --data games.txt --out chk.bin
python3 train_gmn7.py check chk.bin gmn7-d64.bin                     # max |python - rust| < 1e-3
```

Untrained nets for tests and benchmarks: `train_gmn7.py init out.bin --d 32 --regions 32 --hidden 64 --h2 32`.

## Speed (random nets, `--evalbench --p nn=1`, best of 3, machine under load ~30-37)

| net | evals/s |
|---|---|
| main 32805f9, built-in GMN4 (D32 K16 H64) | 266k |
| GMN7 D32 K32 H64->32 | 186k |
| GMN7 D64 K16 H64->32 | 167k |
| GMN7 D64 K32 H128->32 | 128k |

make+unmake without evaluation is on par with main. Most of the D=64 cost is the head
(region layer and H1 over 9K+D+10 inputs), not the table updates.
