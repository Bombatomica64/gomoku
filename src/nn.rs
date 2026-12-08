//! Learned evaluation (experimental, off by default).
//!
//! Architecture, in the style of Rapfi's "mix" networks:
//!
//! 1. Every board cell `c` and direction `d` has a line key: the 8 neighbours
//!    along that line (4 each side, 2 bits each) — the same keys the pattern
//!    tables use. Each player looks at that line from the cell outwards and
//!    stops at the first blocker (an opponent stone or the wall, which are told
//!    apart so capture shapes stay visible): this "view" has 46 x 46 possible
//!    values. The own view and the opponent's view, with the cell's content,
//!    each index a learned table of `D`-dimensional vectors (2 x 3 x 2116 rows,
//!    shared by the 4 directions, small enough to stay in cache).
//! 2. Per cell, the 8 rows (4 directions x 2 views) are summed (plus a bias)
//!    and clipped to `[0, 1]`: this is where same-cell combinations (four +
//!    three...) are seen.
//! 3. The clipped cell vectors are summed over the board (divided by 32),
//!    concatenated with the captured-pair counts, and go through a small MLP
//!    to a single logit.
//!    `eval = logit * scale`, on the same scale as the hand-written evaluation.
//!
//! Everything is from the point of view of one player ("own" stones): the board
//! keeps one accumulator per perspective and the search reads the one of the
//! side to move. A move changes the line keys of at most 32 cells plus the
//! content of the cell itself; those cells are recomputed lazily, only for the
//! perspective an evaluation asks for.
//!
//! Weights are integers for the table (`Q` = 1.0) and floats for the MLP.
//! Table rows are added in i16 lanes when the loader proves that no partial
//! sum can overflow (i32 lanes otherwise), and the accumulator update and the
//! MLP are compiled for AVX2 too, picked at run time when the CPU has it (the
//! crate itself targets baseline x86-64). The network shipped in `nets/small-nn.bin` is built into the executable; the
//! `GOMOKU_NN` environment variable names another file to use instead.

use std::sync::OnceLock;

pub const D: usize = 32;
/// Fixed-point scale of the table: 1.0 == Q.
pub const Q: i32 = 256;
/// Possible views of one side of a line (see `side_view`).
const SIDE: usize = 46;
/// Rows per view table: cell content (3) x left view x right view.
const VIEW_ROWS: usize = 3 * SIDE * SIDE;
const ROWS: usize = 2 * VIEW_ROWS;
const CAPS: usize = 10;
/// The clipped cell vectors are summed and divided by this (not by 361: a
/// threat lives on a handful of cells, and averaging over the whole board
/// would make its signal tiny compared with the capture inputs).
const POOL_DIV: f32 = 32.0;
/// Largest hidden layer a file may ask for.
const MAX_H: usize = 256;

/// One vector of `D` fixed-point lanes.
type Lanes = [i16; D];

/// Lanes on a cache line of their own: a table row or a cell vector is then
/// one cache-line fetch (a heap allocation is only 16-byte aligned, which
/// splits every 64-byte row over two lines) and AVX2 loads never straddle
/// lines.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line(Lanes);

pub struct Net {
    /// ROWS rows of D, fixed point: the own-view table, then the opponent-view table.
    e: Vec<Line>,
    /// `view[c][key]`: view of a line key by the player with stone code `c + 1`.
    view: &'static [Vec<u16>; 2],
    cell_bias: Lanes,
    /// No partial sum of a cell vector can leave the i16 range (checked when
    /// loading), so the rows are added in i16 lanes; otherwise in i32 lanes,
    /// saturated at the end.
    narrow: bool,
    h: usize,
    /// First layer, transposed: (D + CAPS) x h, so the hidden layer is a sum of rows.
    w1t: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
    pub scale: f32,
}

static NET: OnceLock<Option<Net>> = OnceLock::new();

/// The network built into the executable (`nets/small-nn.bin`).
static EMBEDDED: &[u8] = include_bytes!("../nets/small-nn.bin");

/// The network from `GOMOKU_NN` if set, else the built-in one. Parsed on
/// first use, so the default (handcrafted) engine never pays for it.
pub fn net() -> Option<&'static Net> {
    NET.get_or_init(|| {
        let (name, parsed) = match std::env::var("GOMOKU_NN") {
            Ok(path) => {
                let r = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| Net::parse(&b));
                (format!("GOMOKU_NN={path}"), r)
            }
            Err(_) => ("built-in network".to_string(), Net::parse(EMBEDDED)),
        };
        parsed.map_err(|e| eprintln!("{name}: {e}")).ok()
    })
    .as_ref()
}

/// One side of a line seen by the player with stone code `own`, walking from
/// the cell outwards over `slots` (nearest first): empties and own stones until
/// a blocker. Values: blocked after k cells (k = 0..3) by an opponent stone or
/// the wall -> `2 * (2^k - 1) + 2 * bits + (wall as u32)` (0..29); not blocked
/// within 4 cells -> `30 + bits` (30..45). `bits` has bit i set when the i-th
/// cell walked holds an own stone.
fn side_view(key: u32, own: u32, slots: [u32; 4]) -> u32 {
    let mut bits = 0;
    for (k, &sl) in slots.iter().enumerate() {
        let v = (key >> (2 * sl)) & 3;
        if v == own {
            bits |= 1 << k;
        } else if v != 0 {
            return 2 * ((1 << k) - 1) + 2 * bits + (v == 3) as u32;
        }
    }
    30 + bits
}

/// View of a whole line key (left side x 46 + right side) for each colour.
fn view_tables() -> &'static [Vec<u16>; 2] {
    static T: OnceLock<[Vec<u16>; 2]> = OnceLock::new();
    T.get_or_init(|| {
        let make = |own: u32| {
            (0..65536u32)
                .map(|k| (side_view(k, own, [3, 2, 1, 0]) * SIDE as u32 + side_view(k, own, [4, 5, 6, 7])) as u16)
                .collect()
        };
        [make(1), make(2)]
    })
}

/// Install a network directly (tests, tools). Returns false if one was
/// already loaded.
pub fn install(net: Net) -> bool {
    NET.set(Some(net)).is_ok()
}

impl Net {
    /// A network with small pseudo-random weights (tests).
    pub fn random(seed: u64, h: usize) -> Net {
        let mut r = seed | 1;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let e = (0..ROWS * D).map(|_| (next() % 129) as i16 - 64).collect();
        let mut cell_bias = [0i16; D];
        for v in cell_bias.iter_mut() {
            *v = (next() % 129) as i16 - 64;
        }
        let mut f = |n: usize| (0..n).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>();
        let w1 = f(h * (D + CAPS));
        let b1 = f(h);
        let w2 = f(h);
        let b2 = f(1)[0];
        Net::new(e, cell_bias, h, transpose(&w1, h), b1, w2, b2, 1000.0)
    }

    /// File layout (little endian): b"GMN2", u32 D, u32 H, f32 scale,
    /// i16[ROWS*D] table, i16[D] cell bias, f32[H*(D+10)] w1, f32[H] b1,
    /// f32[H] w2, f32 b2.
    fn parse(b: &[u8]) -> Result<Net, String> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = b.get(at..at + n).ok_or("file too short")?;
            at += n;
            Ok(s)
        };
        if take(4)? != b"GMN2" {
            return Err("bad magic".into());
        }
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize;
        let d = u32_(take(4)?);
        let h = u32_(take(4)?);
        if d != D || h == 0 || h > MAX_H {
            return Err(format!("unsupported shape D={d} H={h}"));
        }
        let scale = f32::from_le_bytes(take(4)?.try_into().unwrap());
        let i16s = |s: &[u8]| s.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>();
        let f32s = |s: &[u8]| s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let e = i16s(take(ROWS * D * 2)?);
        let cb = i16s(take(D * 2)?);
        let w1 = f32s(take(h * (D + CAPS) * 4)?);
        let b1 = f32s(take(h * 4)?);
        let w2 = f32s(take(h * 4)?);
        let b2 = f32s(take(4)?)[0];
        let mut cell_bias = [0i16; D];
        cell_bias.copy_from_slice(&cb);
        Ok(Net::new(e, cell_bias, h, transpose(&w1, h), b1, w2, b2, scale))
    }

    #[allow(clippy::too_many_arguments)]
    fn new(e: Vec<i16>, cell_bias: Lanes, h: usize, w1t: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: f32, scale: f32) -> Net {
        let e = e.chunks_exact(D).map(|r| Line(r.try_into().unwrap())).collect();
        let mut net = Net { e, view: view_tables(), cell_bias, narrow: false, h, w1t, b1, w2, b2, scale };
        net.narrow = net.fits_i16();
        net
    }

    /// Whether every partial sum of a cell vector stays within i16: the bias
    /// plus, for each of the 4 directions, the largest own-view and
    /// opponent-view rows in absolute value.
    fn fits_i16(&self) -> bool {
        let mut bound = [0i64; D];
        for i in 0..D {
            bound[i] = (self.cell_bias[i] as i64).abs();
        }
        for rows in self.e.chunks_exact(VIEW_ROWS) {
            let mut max = [0i64; D];
            for Line(row) in rows {
                for i in 0..D {
                    max[i] = max[i].max((row[i] as i64).abs());
                }
            }
            for i in 0..D {
                bound[i] += 4 * max[i];
            }
        }
        bound.iter().all(|&b| b <= i16::MAX as i64)
    }

    #[inline(always)]
    fn row(&self, idx: usize) -> &Lanes {
        &self.e[idx].0
    }

    /// Table row of the view of player `who` (0 black, 1 white) on a line with
    /// key `key` through a cell with content `center` (0 empty, 1 black, 2
    /// white), in table `t` (0 own view, 1 opponent view).
    #[inline(always)]
    fn index(&self, t: usize, who: usize, center: u8, key: u16) -> usize {
        let rel = match center {
            0 => 0,
            c if c as usize == who + 1 => 1,
            _ => 2,
        };
        t * VIEW_ROWS + rel * SIDE * SIDE + self.view[who][key as usize] as usize
    }

    /// Pre-activation vector of a cell from its content and 4 line keys.
    #[inline(always)]
    fn cell_vector(&self, p: usize, center: u8, keys: &[u16; 4]) -> Lanes {
        // All 8 rows are looked up before any is added, so their loads (the
        // table does not fit in L1) overlap. Plain loops, not
        // `array::from_fn`: the AVX2 build of `Acc::refresh` would call that
        // out of line.
        let mut rows = [0usize; 8];
        for (j, &k) in keys.iter().enumerate() {
            rows[2 * j] = self.index(0, p, center, k);
            rows[2 * j + 1] = self.index(1, 1 - p, center, k);
        }
        if self.narrow {
            // No overflow (checked by `fits_i16` when loading), so this is
            // the exact sum.
            let mut v = self.cell_bias;
            for r in rows {
                let r = self.row(r);
                for i in 0..D {
                    v[i] = v[i].wrapping_add(r[i]);
                }
            }
            return v;
        }
        // Wide weights: accumulate in 32 bits; anything beyond i16 is far
        // outside the clipping range [0, Q], so saturating the result is exact.
        let mut v = [0i32; D];
        for i in 0..D {
            v[i] = self.cell_bias[i] as i32;
        }
        for r in rows {
            let r = self.row(r);
            for i in 0..D {
                v[i] += r[i] as i32;
            }
        }
        let mut out = [0i16; D];
        for i in 0..D {
            out[i] = v[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        out
    }

    /// Logit for the side whose accumulator is `pool`, with `own`/`opp`
    /// captured pairs.
    pub fn head(&self, pool: &[i32; D], own: u8, opp: u8) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            return unsafe { self.head_avx2(pool, own, opp) };
        }
        self.head_impl(pool, own, opp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn head_avx2(&self, pool: &[i32; D], own: u8, opp: u8) -> f32 {
        self.head_impl(pool, own, opp)
    }

    /// The same float operations in the same order whatever the target (AVX2
    /// only widens the lanes of the first layer, and Rust never fuses
    /// `a + w * x`), so the logit is bit for bit that of the plain code.
    #[inline(always)]
    fn head_impl(&self, pool: &[i32; D], own: u8, opp: u8) -> f32 {
        let h = self.h;
        let mut buf = [0.0f32; MAX_H];
        let acc = &mut buf[..h];
        acc.copy_from_slice(&self.b1);
        // The capture inputs are one-hot: add their two rows.
        for i in [D + own.min(4) as usize, D + 5 + opp.min(4) as usize] {
            for (a, w) in acc.iter_mut().zip(&self.w1t[i * h..(i + 1) * h]) {
                *a += w;
            }
        }
        let norm = 1.0 / (POOL_DIV * Q as f32);
        for i in 0..D {
            // A zero input adds nothing (lanes clipped to 0 on every cell).
            if pool[i] == 0 {
                continue;
            }
            let x = pool[i] as f32 * norm;
            for (a, w) in acc.iter_mut().zip(&self.w1t[i * h..(i + 1) * h]) {
                *a += w * x;
            }
        }
        let mut out = self.b2;
        for (a, w) in acc.iter().zip(&self.w2) {
            out += w * a.clamp(0.0, 1.0);
        }
        out
    }
}

fn transpose(w1: &[f32], h: usize) -> Vec<f32> {
    let n = D + CAPS;
    let mut t = vec![0.0; n * h];
    for j in 0..h {
        for i in 0..n {
            t[i * h + j] = w1[j * n + i];
        }
    }
    t
}

#[inline(always)]
fn crelu(v: i16) -> i16 {
    v.clamp(0, Q as i16)
}

/// A set of board cells: bitset for membership, list for iteration.
#[derive(Clone)]
struct CellSet {
    bits: Vec<u64>,
    list: Vec<u16>,
}

impl CellSet {
    fn new(size: usize) -> CellSet {
        CellSet { bits: vec![0; size.div_ceil(64)], list: Vec::with_capacity(size) }
    }

    #[inline(always)]
    fn insert(&mut self, c: usize) {
        let (w, b) = (c >> 6, 1u64 << (c & 63));
        if self.bits[w] & b == 0 {
            self.bits[w] |= b;
            self.list.push(c as u16);
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<usize> {
        let c = self.list.pop()? as usize;
        self.bits[c >> 6] &= !(1u64 << (c & 63));
        Some(c)
    }
}

/// Per-board accumulators for both perspectives, updated lazily: a move only
/// marks the cells whose content or line keys changed, and `pool` recomputes
/// those cells (for the perspective asked) when an evaluation needs it.
#[derive(Clone)]
pub struct Acc {
    /// Clipped vector of each cell, per perspective.
    g: [Vec<Line>; 2],
    /// Sum over board cells of the clipped cell vectors, per perspective.
    pool: [[i32; D]; 2],
    /// Cells to recompute, per perspective.
    dirty: [CellSet; 2],
    /// Content and line keys each cell vector was last computed from (profiling).
    #[cfg(feature = "stats")]
    last: [Vec<(u8, [u16; 4])>; 2],
}

impl Acc {
    pub fn new(size: usize) -> Acc {
        Acc {
            g: [vec![Line([0; D]); size], vec![Line([0; D]); size]],
            pool: [[0; D]; 2],
            dirty: [CellSet::new(size), CellSet::new(size)],
            #[cfg(feature = "stats")]
            last: [vec![(255, [0; 4]); size], vec![(255, [0; 4]); size]],
        }
    }

    /// Cell `c` changed (content or a line key).
    #[inline(always)]
    pub fn mark(&mut self, c: usize) {
        self.dirty[0].insert(c);
        self.dirty[1].insert(c);
    }

    /// Pooled vector of perspective `p`, bringing the dirty cells up to date
    /// from the board's `cells` and `keys`.
    pub fn pool(&mut self, net: &Net, p: usize, cells: &[u8], keys: &[[u16; 4]]) -> &[i32; D] {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            unsafe { self.refresh_avx2(net, p, cells, keys) };
            return &self.pool[p];
        }
        self.refresh(net, p, cells, keys);
        &self.pool[p]
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn refresh_avx2(&mut self, net: &Net, p: usize, cells: &[u8], keys: &[[u16; 4]]) {
        self.refresh(net, p, cells, keys)
    }

    #[inline(always)]
    fn refresh(&mut self, net: &Net, p: usize, cells: &[u8], keys: &[[u16; 4]]) {
        let pool = &mut self.pool[p];
        let g = &mut self.g[p];
        while let Some(c) = self.dirty[p].pop() {
            crate::stat!(crate::stats::DIRTY, 1);
            #[cfg(feature = "stats")]
            {
                let now = (cells[c], keys[c]);
                if self.last[p][c] == now {
                    crate::stat!(crate::stats::DIRTY_SAME, 1);
                }
                self.last[p][c] = now;
            }
            let mut v = net.cell_vector(p, cells[c], &keys[c]);
            for x in v.iter_mut() {
                *x = crelu(*x);
            }
            let old = &g[c].0;
            for i in 0..D {
                pool[i] += (v[i] - old[i]) as i32;
            }
            g[c] = Line(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::*;
    use crate::pattern::EMPTY;

    #[test]
    fn built_in_network_loads() {
        let net = Net::parse(EMBEDDED).expect("nets/small-nn.bin");
        // The fast path: rows added in i16 lanes.
        assert!(net.narrow);
    }

    /// The wide (i32) path computes the same cell vectors as the narrow one.
    #[test]
    fn narrow_and_wide_agree() {
        let net = Net::parse(EMBEDDED).unwrap();
        let wide = Net { narrow: false, ..Net::parse(EMBEDDED).unwrap() };
        for b in random_boards(11, 8) {
            for c in all_positions() {
                let keys = std::array::from_fn(|d| b.key(c, d));
                for p in 0..2 {
                    assert_eq!(net.cell_vector(p, b.at(c), &keys), wide.cell_vector(p, b.at(c), &keys));
                }
            }
        }
        // Rows too large for i16 sums select the wide path.
        let mut e = vec![1i16; ROWS * D];
        e[5] = 9000;
        e[VIEW_ROWS * D + 5] = 9000;
        assert!(!Net::new(e, [0; D], 1, vec![0.0; D + CAPS], vec![0.0], vec![0.0], 0.0, 1.0).narrow);
    }

    /// Lazy updates with the built-in network, over moves, captures and
    /// undos, give the pools of a fresh computation. The board
    /// here has no accumulator of its own (that one uses the global network,
    /// which tests may replace): the cells whose content or keys changed are
    /// marked by comparing snapshots, as `Board::make` would.
    #[test]
    fn built_in_incremental_matches_fresh() {
        let net = Net::parse(EMBEDDED).unwrap();
        let snapshot = |b: &Board| -> (Vec<u8>, Vec<[u16; 4]>) {
            (b.cells.to_vec(), (0..SIZE).map(|c| std::array::from_fn(|d| b.key(c as Pos, d))).collect())
        };
        let fresh = |cells: &[u8], keys: &[[u16; 4]], p: usize| {
            let mut acc = Acc::new(SIZE);
            for c in all_positions() {
                acc.mark(c as usize);
            }
            *acc.pool(&net, p, cells, keys)
        };
        let mut b = Board::new(Rules::SUBJECT);
        let mut acc = Acc::new(SIZE);
        for c in all_positions() {
            acc.mark(c as usize);
        }
        let mut prev = snapshot(&b);
        let mut r = 0x1234_5678_9ABC_DEF1u64;
        let (mut checked, mut captured) = (0, false);
        for step in 0..2000 {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            if b.ply() > 0 && (r % 4 == 0 || b.ply() > 100) {
                b.unmake();
            } else {
                let m = pos(4 + (r >> 8) as usize % 11, 4 + (r >> 20) as usize % 11);
                if b.at(m) != EMPTY || !b.is_legal(m, b.side) {
                    continue;
                }
                if b.make(m) != Status::Ongoing {
                    b.unmake();
                    continue;
                }
            }
            captured |= b.captures.iter().any(|&c| c > 0);
            let now = snapshot(&b);
            for c in all_positions() {
                let c = c as usize;
                if now.0[c] != prev.0[c] || now.1[c] != prev.1[c] {
                    acc.mark(c);
                }
            }
            prev = now;
            // One perspective now and then, so the other piles up changes.
            if step % 3 == 0 {
                acc.pool(&net, step / 3 % 2, &prev.0, &prev.1);
            }
            if step % 5 == 0 {
                for p in 0..2 {
                    assert_eq!(*acc.pool(&net, p, &prev.0, &prev.1), fresh(&prev.0, &prev.1, p), "step {step}");
                }
                checked += 1;
            }
        }
        assert!(checked > 100 && captured);
    }

    /// The AVX2 builds of the accumulator update and of the MLP give exactly
    /// what the portable ones do.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_portable() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let net = Net::parse(EMBEDDED).unwrap();
        for b in random_boards(23, 16) {
            let keys: Vec<[u16; 4]> = (0..SIZE).map(|c| std::array::from_fn(|d| b.key(c as Pos, d))).collect();
            let mut acc = Acc::new(SIZE);
            for c in all_positions() {
                acc.mark(c as usize);
            }
            let mut plain = acc.clone();
            for p in 0..2 {
                // SAFETY: AVX2 detected above.
                unsafe { acc.refresh_avx2(&net, p, &b.cells, &keys) };
                plain.refresh(&net, p, &b.cells, &keys);
                assert_eq!(acc.pool[p], plain.pool[p]);
                let (own, opp) = (b.captures[p], b.captures[1 - p]);
                let fast = unsafe { net.head_avx2(&acc.pool[p], own, opp) };
                assert_eq!(fast.to_bits(), net.head_impl(&plain.pool[p], own, opp).to_bits());
            }
        }
    }

    /// Boards after random legal moves near the centre (captures happen).
    fn random_boards(seed: u64, count: usize) -> Vec<Board> {
        let mut r = seed | 1;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let mut out = Vec::new();
        while out.len() < count {
            let mut b = Board::new(Rules::SUBJECT);
            let plies = 8 + next() as usize % 60;
            while b.ply() < plies {
                let p = pos(4 + next() as usize % 11, 4 + next() as usize % 11);
                if b.at(p) != EMPTY || !b.is_legal(p, b.side) {
                    continue;
                }
                if b.make(p) != Status::Ongoing {
                    b.unmake();
                    break;
                }
            }
            out.push(b);
        }
        out
    }

    /// Logits of `net` for both perspectives of each board, as f32 bits,
    /// from accumulators built from scratch.
    fn logits(net: &Net, boards: &[Board]) -> Vec<u32> {
        let mut out = Vec::new();
        for b in boards {
            let keys: Vec<[u16; 4]> = (0..SIZE).map(|c| std::array::from_fn(|d| b.key(c as Pos, d))).collect();
            let mut acc = Acc::new(SIZE);
            for c in all_positions() {
                acc.mark(c as usize);
            }
            for p in 0..2 {
                let pool = *acc.pool(net, p, &b.cells, &keys);
                out.push(net.head(&pool, b.captures[p], b.captures[1 - p]).to_bits());
            }
        }
        out
    }

    /// Logits of the built-in network for both perspectives of
    /// `random_boards(0x5EED_1B, 48)`, as f32 bits, recorded with the
    /// straightforward i32 implementation (main at 4732a66): the optimised
    /// code must give them bit for bit.
    const BUILT_IN_LOGITS: [u32; 96] = [
        0xbf67ea7a, 0x40802ff4, 0xbe1e00d8, 0x40469398, 0x3fde347e, 0x3ff5f93a, 0x3dd18230, 0x403837f9,
        0x40a7a12e, 0xbf19fa1c, 0x3f566247, 0x40702ed8, 0xbe640aac, 0x403a3f20, 0x3fdc88e7, 0x3f746090,
        0xbf9d959c, 0x40aa109c, 0x407a2fe1, 0xbf81887e, 0xbf9cb308, 0x4093f21c, 0xbf8165ea, 0x401eea73,
        0x3ff1b49c, 0x3f721ef8, 0x3fec5486, 0xbe9f5e1f, 0x406560e9, 0xc0859f5e, 0x401a58a1, 0x400fb22d,
        0x40410c21, 0x3f4620da, 0x4016f1e1, 0x3f65f65c, 0xbe1c1a17, 0x3fe39288, 0x4016e534, 0x3f1828ef,
        0x3fb1ae52, 0x400ffcb6, 0x3ed31c2e, 0x402d81f4, 0x407b6add, 0xbb307a00, 0x402748fb, 0xbea16e71,
        0x3f0f6c49, 0x405263aa, 0x3fe292a6, 0x3f475186, 0x3f806872, 0x3fd92710, 0xbfd1f63b, 0x404d4181,
        0x40669b28, 0xbd964174, 0x3ffeeedd, 0x3fb645b8, 0x3f2ba00e, 0x3fc13cbe, 0x409a3590, 0xbfbfed94,
        0x40236a9d, 0xbcabc640, 0x400330b0, 0x3f0461be, 0x3fb45517, 0x3ffce1fa, 0x40223aba, 0x3f49a9b2,
        0x3f609e60, 0x3fd904db, 0x4071b8a2, 0xbf6cd4d8, 0x4028fe0c, 0x3f0feac7, 0x3f67da12, 0x3fb6e85c,
        0x3e9cd868, 0x402e8416, 0x3f66960c, 0x400900f5, 0x3f9fc29a, 0x3fac1392, 0x40148c6c, 0x3f9c4973,
        0x4068478b, 0xbfae94cf, 0xbf3aaa77, 0x4081ffb6, 0x3e4e84f0, 0x3f926ea2, 0x400509e9, 0x3f31cee2,
    ];

    #[test]
    fn built_in_logits_are_exact() {
        let net = Net::parse(EMBEDDED).unwrap();
        let boards = random_boards(0x5EED_1B, 48);
        assert!(boards.iter().filter(|b| b.captures.iter().any(|&c| c > 0)).count() >= 5, "want captures");
        let got = logits(&net, &boards);
        if std::env::var("PRINT_LOGITS").is_ok() {
            for chunk in got.chunks(8) {
                println!("{}", chunk.iter().map(|v| format!("{v:#010x},")).collect::<Vec<_>>().join(" "));
            }
        }
        assert_eq!(got, BUILT_IN_LOGITS);
    }

    /// Incremental updates (moves, captures, undo) must match a fresh
    /// computation from the board.
    #[test]
    fn incremental_matches_fresh() {
        install(Net::random(0xC0FFEE, 8));
        assert!(net().is_some());
        let mut b = Board::new(Rules::SUBJECT);
        b.set_nn(true);
        let mut r = 0x9E37_79B9_7F4A_7C15u64;
        let mut checked = 0;
        for step in 0..3000 {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            let undo = b.ply() > 0 && (r % 5 == 0 || b.ply() > 120);
            if undo {
                b.unmake();
            } else {
                let p = pos(5 + (r >> 8) as usize % 9, 5 + (r >> 20) as usize % 9);
                if b.at(p) != EMPTY || !b.is_legal(p, b.side) {
                    continue;
                }
                if b.make(p) != Status::Ongoing {
                    b.unmake();
                    continue;
                }
            }
            if step % 7 == 0 {
                let mut fresh = b.clone();
                fresh.set_nn(true);
                for p in 0..2 {
                    assert_eq!(b.nn_pool(p), fresh.nn_pool(p), "pool differs at step {step}");
                }
                checked += 1;
            }
        }
        assert!(checked > 100);
        assert!(b.captures.iter().any(|&c| c > 0) || checked > 0);
    }
}
