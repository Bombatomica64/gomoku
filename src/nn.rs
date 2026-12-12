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
//!
//! `GOMOKU_NN` / `GOMOKU_NN_ALT` may also name a GMN7 file: a Rapfi-style
//! baked 11-cell line network with its own accumulator (`nn/gmn7.rs`,
//! trained by `tools/nn/train_gmn7.py`). `Model` and `NnState` dispatch
//! between the two kinds.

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
/// Largest region layer (GMN4) a file may ask for.
const MAX_K: usize = 32;
/// Type of each of the 9 board regions (row-major 3x3 grid): 0 corner, 1 edge, 2 centre.
const REGION_TYPE: [usize; 9] = [0, 1, 0, 1, 2, 1, 0, 1, 0];

/// Region (0..9) of every padded board cell index (precomputed at compile time
/// so `Acc::refresh` avoids division/modulo on every dirty cell).
const REGION_LUT: [u8; crate::board::SIZE] = {
    let mut lut = [0u8; crate::board::SIZE];
    let mut y = 0;
    while y < crate::board::N {
        let by = (y >= 6) as u8 + (y >= 13) as u8;
        let mut x = 0;
        while x < crate::board::N {
            let bx = (x >= 6) as u8 + (x >= 13) as u8;
            lut[(y + crate::board::PAD) * crate::board::W + x + crate::board::PAD] = by * 3 + bx;
            x += 1;
        }
        y += 1;
    }
    lut
};

const BS_WORDS: usize = (crate::board::SIZE + 63) / 64;

/// Bitmask of playable cells within distance 4 along the 4 lines of a cell `s`
/// (at most 33 cells, spanning at most 5 consecutive u64 words in a 12-word bitset).
#[derive(Clone, Copy)]
struct StarMask {
    w0: usize,
    bits: [u64; 5],
}

const STAR_MASKS: [StarMask; crate::board::SIZE] = {
    let mut out = [StarMask { w0: 0, bits: [0; 5] }; crate::board::SIZE];
    let mut playable = [false; crate::board::SIZE];
    let mut y = 0;
    while y < crate::board::N {
        let mut x = 0;
        while x < crate::board::N {
            playable[(y + crate::board::PAD) * crate::board::W + x + crate::board::PAD] = true;
            x += 1;
        }
        y += 1;
    }
    let mut s = 0;
    while s < crate::board::SIZE {
        if playable[s] {
            let mut full = [0u64; BS_WORDS];
            full[s >> 6] |= 1u64 << (s & 63);
            let mut d = 0;
            while d < 4 {
                let off = crate::board::DIR[d];
                let mut k = -4isize;
                while k <= 4 {
                    if k != 0 {
                        let c = (s as isize + k * off) as usize;
                        if playable[c] {
                            full[c >> 6] |= 1u64 << (c & 63);
                        }
                    }
                    k += 1;
                }
                d += 1;
            }
            let mut first = 0;
            while first < BS_WORDS && full[first] == 0 {
                first += 1;
            }
            let w0 = if first > BS_WORDS - 5 { BS_WORDS - 5 } else { first };
            let mut bits = [0u64; 5];
            let mut i = 0;
            while i < 5 {
                bits[i] = full[w0 + i];
                i += 1;
            }
            out[s] = StarMask { w0, bits };
        }
        s += 1;
    }
    out
};

/// Pooled clipped cell vectors of one perspective: over the whole board,
/// and per region (GMN4 networks; kept at zero otherwise).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pools {
    pub global: [i32; D],
    pub region: [[i32; D]; 9],
}

impl Default for Pools {
    fn default() -> Pools {
        Pools { global: [0; D], region: [[0; D]; 9] }
    }
}

/// One vector of `D` fixed-point lanes.
type Lanes = [i16; D];

/// Lanes on a cache line of their own: a table row or a cell vector is then
/// one cache-line fetch (a heap allocation is only 16-byte aligned, which
/// splits every 64-byte row over two lines) and AVX2 loads never straddle
/// lines.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line(Lanes);

/// 16 f32 lanes on a 64-byte cache line so AVX-512 loads never straddle lines.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct F32x16([f32; 16]);

fn aligned_f32s(src: &[f32]) -> Vec<F32x16> {
    let mut out = vec![F32x16([0.0; 16]); src.len().div_ceil(16)];
    let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut f32, out.len() * 16) };
    dst[..src.len()].copy_from_slice(src);
    out
}

pub struct Net {
    /// ROWS rows of D, fixed point: the own-view table, then the opponent-view table.
    e: Vec<Line>,
    cell_bias: Lanes,
    /// No partial sum of a cell vector can leave the i16 range (checked when
    /// loading), so the rows are added in i16 lanes; otherwise in i32 lanes,
    /// saturated at the end.
    narrow: bool,
    h: usize,
    /// Region layer width (GMN4; 0 = no region pooling).
    k: usize,
    /// Region layer weights, transposed to [type][D][k] (each input adds a
    /// row to the k outputs), and biases [type][k].
    rw: Vec<f32>,
    rb: Vec<f32>,
    /// First layer, transposed: (D + 9k + CAPS) x h, so the hidden layer is a sum of rows.
    w1t: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    /// 64-byte aligned copies of weights for cache-line-aligned AVX-512 loads.
    rw_al: Vec<F32x16>,
    rb_al: Vec<F32x16>,
    w1t_al: Vec<F32x16>,
    b1_al: Vec<F32x16>,
    w2_al: Vec<F32x16>,
    b2: f32,
    pub scale: f32,
    avx512: bool,
    avx2: bool,
    fma: bool,
}

pub mod gmn7;

pub use gmn7::{LineAcc, LineNet};

/// A loaded network: the GMN2/GMN4 view-table net, or a GMN7 baked line net.
pub enum Model {
    Mix(Net),
    Line(LineNet),
}

impl Model {
    /// Parse a network file of any supported format.
    pub fn parse(b: &[u8]) -> Result<Model, String> {
        if b.starts_with(gmn7::MAGIC) {
            return LineNet::parse(b).map(Model::Line);
        }
        Net::parse(b).map(Model::Mix)
    }

    /// Eval units per logit.
    pub fn scale(&self) -> f32 {
        match self {
            Model::Mix(n) => n.scale,
            Model::Line(n) => n.scale,
        }
    }

    /// Fresh per-board state for this network, on a board with padded contents `cells`.
    pub fn new_state(&self, cells: &[u8; crate::board::SIZE]) -> NnState {
        match self {
            Model::Mix(_) => {
                let mut acc = Acc::new(crate::board::SIZE);
                for p in crate::board::all_positions() {
                    acc.mark(p as usize);
                }
                NnState::Mix(acc)
            }
            Model::Line(n) => NnState::Line(Box::new(LineAcc::new(n.d(), cells))),
        }
    }
}

/// Per-board incremental state of the learned evaluation.
#[derive(Clone)]
pub enum NnState {
    Mix(Acc),
    Line(Box<LineAcc>),
}

static NET: OnceLock<Option<Model>> = OnceLock::new();
static ALT_NET: OnceLock<Option<Model>> = OnceLock::new();

/// The network built into the executable (`nets/small-nn.bin`).
static EMBEDDED: &[u8] = include_bytes!("../nets/small-nn.bin");

/// The network from `GOMOKU_NN` if set, else the built-in one. Parsed on
/// first use, so the default (handcrafted) engine never pays for it.
pub fn model() -> Option<&'static Model> {
    NET.get_or_init(|| {
        let (name, parsed) = match std::env::var("GOMOKU_NN") {
            Ok(path) => {
                let r = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| Model::parse(&b));
                (format!("GOMOKU_NN={path}"), r)
            }
            Err(_) => ("built-in network".to_string(), Net::parse(EMBEDDED).map(Model::Mix)),
        };
        parsed.map_err(|e| eprintln!("{name}: {e}")).ok()
    })
    .as_ref()
}

/// Alternate learned evaluation loaded from `GOMOKU_NN_ALT` (for head-to-head
/// arena comparisons of two networks in one process, `nn_alt=1`).
pub fn alt_model() -> Option<&'static Model> {
    ALT_NET
        .get_or_init(|| {
            let path = std::env::var("GOMOKU_NN_ALT").ok()?;
            std::fs::read(&path)
                .map_err(|e| e.to_string())
                .and_then(|b| Model::parse(&b))
                .map_err(|e| eprintln!("GOMOKU_NN_ALT={path}: {e}"))
                .ok()
        })
        .as_ref()
}

/// Primary (`alt = false`) or alternate (`alt = true`) learned evaluation.
#[inline(always)]
pub fn model_by(alt: bool) -> Option<&'static Model> {
    if alt {
        alt_model()
    } else {
        model()
    }
}

/// The primary network when it is a GMN2/GMN4 one.
pub fn net() -> Option<&'static Net> {
    match model()? {
        Model::Mix(n) => Some(n),
        Model::Line(_) => None,
    }
}

/// One side of a line seen by the player with stone code `own`, walking from
/// the cell outwards over `slots` (nearest first): empties and own stones until
/// a blocker. Values: blocked after k cells (k = 0..3) by an opponent stone or
/// the wall -> `2 * (2^k - 1) + 2 * bits + (wall as u32)` (0..29); not blocked
/// within 4 cells -> `30 + bits` (30..45). `bits` has bit i set when the i-th
/// cell walked holds an own stone.
const fn side_view(key: u32, own: u32, slots: [u32; 4]) -> u32 {
    let mut bits = 0;
    let mut k = 0;
    while k < 4 {
        let sl = slots[k];
        let v = (key >> (2 * sl)) & 3;
        if v == own {
            bits |= 1 << k;
        } else if v != 0 {
            return 2 * ((1 << k) - 1) + 2 * bits + (v == 3) as u32;
        }
        k += 1;
    }
    30 + bits
}

/// Packed view lookup split by low/high byte of the 16-bit line key:
/// `VIEW_LO[k & 0xFF] + VIEW_HI[k >> 8]` gives `(view[0][k] as u32) | ((view[1][k] as u32) << 16)`
/// with zero carry (max 2115 < 65536). Total size 2 KB (L1-resident) instead of 256 KB.
const VIEW_LO: [u32; 256] = {
    let mut a = [0u32; 256];
    let mut lo = 0u32;
    while lo < 256 {
        let v0 = side_view(lo, 1, [3, 2, 1, 0]) * SIDE as u32;
        let v1 = side_view(lo, 2, [3, 2, 1, 0]) * SIDE as u32;
        a[lo as usize] = v0 | (v1 << 16);
        lo += 1;
    }
    a
};

const VIEW_HI: [u32; 256] = {
    let mut a = [0u32; 256];
    let mut hi = 0u32;
    while hi < 256 {
        let v0 = side_view(hi, 1, [0, 1, 2, 3]);
        let v1 = side_view(hi, 2, [0, 1, 2, 3]);
        a[hi as usize] = v0 | (v1 << 16);
        hi += 1;
    }
    a
};

#[inline(always)]
unsafe fn view_pack(k: u16) -> u32 {
    *VIEW_LO.get_unchecked((k & 0xFF) as usize) + *VIEW_HI.get_unchecked((k >> 8) as usize)
}

/// Install a network directly (tests, tools). Returns false if one was
/// already loaded.
pub fn install(net: Net) -> bool {
    NET.set(Some(Model::Mix(net))).is_ok()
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
        Net::new(e, cell_bias, h, transpose(&w1, h, D + CAPS), b1, w2, b2, 1000.0)
    }

    /// File layout (little endian): b"GMN2", u32 D, u32 H, f32 scale,
    /// i16[ROWS*D] table, i16[D] cell bias, f32[H*(D+10)] w1, f32[H] b1,
    /// f32[H] w2, f32 b2. GMN4 (region pooling) adds u32 K after the scale,
    /// and f32[3*K*D] region weights and f32[3*K] region biases after the
    /// cell bias; w1 is then f32[H*(D+9K+10)].
    pub fn parse(b: &[u8]) -> Result<Net, String> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = b.get(at..at + n).ok_or("file too short")?;
            at += n;
            Ok(s)
        };
        let magic = take(4)?;
        if magic != b"GMN2" && magic != b"GMN4" {
            return Err("bad magic".into());
        }
        let regions = magic == b"GMN4";
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize;
        let d = u32_(take(4)?);
        let h = u32_(take(4)?);
        if d != D || h == 0 || h > MAX_H {
            return Err(format!("unsupported shape D={d} H={h}"));
        }
        let scale = f32::from_le_bytes(take(4)?.try_into().unwrap());
        let k = if regions { u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize } else { 0 };
        if regions && (k == 0 || k > MAX_K || k % 8 != 0) {
            return Err(format!("unsupported region width K={k}"));
        }
        let i16s = |s: &[u8]| s.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>();
        let f32s = |s: &[u8]| s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let e = i16s(take(ROWS * D * 2)?);
        let cb = i16s(take(D * 2)?);
        let rw = f32s(take(3 * k * D * 4)?);
        let rb = f32s(take(3 * k * 4)?);
        let n_in = D + 9 * k + CAPS;
        let w1 = f32s(take(h * n_in * 4)?);
        let b1 = f32s(take(h * 4)?);
        let w2 = f32s(take(h * 4)?);
        let b2 = f32s(take(4)?)[0];
        if at != b.len() {
            return Err(format!("{} trailing bytes", b.len() - at));
        }
        let mut cell_bias = [0i16; D];
        cell_bias.copy_from_slice(&cb);
        let mut net = Net::new(e, cell_bias, h, transpose(&w1, h, n_in), b1, w2, b2, scale);
        // File order [type][k][D] -> [type][D][k].
        let mut rwt = vec![0.0; rw.len()];
        for t in 0..3 {
            for j in 0..k {
                for i in 0..D {
                    rwt[(t * D + i) * k + j] = rw[(t * k + j) * D + i];
                }
            }
        }
        net.rw_al = aligned_f32s(&rwt);
        net.rb_al = aligned_f32s(&rb);
        (net.k, net.rw, net.rb) = (k, rwt, rb);
        Ok(net)
    }

    #[allow(clippy::too_many_arguments)]
    fn new(e: Vec<i16>, cell_bias: Lanes, h: usize, w1t: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: f32, scale: f32) -> Net {
        let e = e.chunks_exact(D).map(|r| Line(r.try_into().unwrap())).collect();
        #[cfg(target_arch = "x86_64")]
        let (avx512, avx2, fma) = (
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl"),
            is_x86_feature_detected!("avx2"),
            is_x86_feature_detected!("fma"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let (avx512, avx2, fma) = (false, false, false);
        let w1t_al = aligned_f32s(&w1t);
        let b1_al = aligned_f32s(&b1);
        let w2_al = aligned_f32s(&w2);
        let mut net = Net {
            e,
            cell_bias,
            narrow: false,
            h,
            k: 0,
            rw: Vec::new(),
            rb: Vec::new(),
            w1t,
            b1,
            w2,
            rw_al: Vec::new(),
            rb_al: Vec::new(),
            w1t_al,
            b1_al,
            w2_al,
            b2,
            scale,
            avx512,
            avx2,
            fma,
        };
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
        let v = (unsafe { view_pack(key) } >> (who * 16)) & 0xFFFF;
        t * VIEW_ROWS + rel * SIDE * SIDE + v as usize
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

    /// Logit from compact i16 region pools (GMN4 only: each region has at most
    /// 49 cells * 256 <= i16::MAX).
    #[inline]
    fn head_regions_i16(&self, regions: &[Line; 9], own: u8, opp: u8) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.k == 16 && self.h == 64 && self.avx512 {
            // SAFETY: AVX-512F+BW+VL detected in Net::new.
            return unsafe { self.head_gmn4_k16_h64_avx512_i16(regions, own, opp) };
        }
        let mut pools = Pools::default();
        for r in 0..9 {
            for i in 0..D {
                pools.region[r][i] = regions[r].0[i] as i32;
            }
        }
        self.head(&pools, own, opp)
    }

    /// AVX-512 specialized head for GMN4 K=16, H=64 reading compact i16 region
    /// pools directly (576 bytes = 9 zmm loads).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    unsafe fn head_gmn4_k16_h64_avx512_i16(&self, regions: &[Line; 9], own: u8, opp: u8) -> f32 {
        use std::arch::x86_64::*;
        const K: usize = 16;
        const H: usize = 64;
        debug_assert_eq!(self.k, K);
        debug_assert_eq!(self.h, H);
        debug_assert!(self.rw.len() >= 3 * D * K);
        debug_assert!(self.rb.len() >= 3 * K);
        debug_assert!(self.w1t.len() >= (D + 9 * K + CAPS) * H);
        debug_assert!(self.b1.len() >= H);
        debug_assert!(self.w2.len() >= H);

        let vnorm = _mm512_set1_ps(1.0 / (POOL_DIV * Q as f32));

        let mut rf = [[0.0f32; D]; 9];
        let mut g0 = _mm512_setzero_si512();
        let mut g1 = _mm512_setzero_si512();
        for r in 0..9 {
            let rp = regions.get_unchecked(r).0.as_ptr() as *const __m256i;
            let i0 = _mm512_cvtepi16_epi32(_mm256_load_si256(rp));
            let i1 = _mm512_cvtepi16_epi32(_mm256_load_si256(rp.add(1)));
            g0 = _mm512_add_epi32(g0, i0);
            g1 = _mm512_add_epi32(g1, i1);
            let fp = rf[r].as_mut_ptr();
            _mm512_storeu_ps(fp, _mm512_mul_ps(_mm512_cvtepi32_ps(i0), vnorm));
            _mm512_storeu_ps(fp.add(16), _mm512_mul_ps(_mm512_cvtepi32_ps(i1), vnorm));
        }
        self.head_gmn4_k16_h64_avx512_core(&rf, g0, g1, own, opp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    #[inline]
    unsafe fn head_gmn4_k16_h64_avx512_core(
        &self,
        rf: &[[f32; D]; 9],
        g0: std::arch::x86_64::__m512i,
        g1: std::arch::x86_64::__m512i,
        own: u8,
        opp: u8,
    ) -> f32 {
        use std::arch::x86_64::*;
        const K: usize = 16;
        const H: usize = 64;
        let vnorm = _mm512_set1_ps(1.0 / (POOL_DIV * Q as f32));
        let vzero = _mm512_setzero_ps();
        let vone = _mm512_set1_ps(1.0);
        let rw_ptr = self.rw_al.as_ptr() as *const f32;
        let rb_ptr = self.rb_al.as_ptr() as *const f32;
        let mut reg_out = [[0.0f32; K]; 9];

        // Type 0: 4 corner regions (0, 2, 6, 8) batched together.
        {
            let b = _mm512_load_ps(rb_ptr);
            let (mut y0, mut y2, mut y6, mut y8) = (b, b, b, b);
            let wbase = rw_ptr;
            for i in 0..D {
                let w = _mm512_load_ps(wbase.add(i * K));
                y0 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[0].get_unchecked(i)), y0);
                y2 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[2].get_unchecked(i)), y2);
                y6 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[6].get_unchecked(i)), y6);
                y8 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[8].get_unchecked(i)), y8);
            }
            _mm512_storeu_ps(reg_out[0].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y0, vzero), vone));
            _mm512_storeu_ps(reg_out[2].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y2, vzero), vone));
            _mm512_storeu_ps(reg_out[6].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y6, vzero), vone));
            _mm512_storeu_ps(reg_out[8].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y8, vzero), vone));
        }

        // Type 1: 4 edge regions (1, 3, 5, 7) batched together.
        {
            let b = _mm512_load_ps(rb_ptr.add(K));
            let (mut y1, mut y3, mut y5, mut y7) = (b, b, b, b);
            let wbase = rw_ptr.add(D * K);
            for i in 0..D {
                let w = _mm512_load_ps(wbase.add(i * K));
                y1 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[1].get_unchecked(i)), y1);
                y3 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[3].get_unchecked(i)), y3);
                y5 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[5].get_unchecked(i)), y5);
                y7 = _mm512_fmadd_ps(w, _mm512_set1_ps(*rf[7].get_unchecked(i)), y7);
            }
            _mm512_storeu_ps(reg_out[1].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y1, vzero), vone));
            _mm512_storeu_ps(reg_out[3].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y3, vzero), vone));
            _mm512_storeu_ps(reg_out[5].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y5, vzero), vone));
            _mm512_storeu_ps(reg_out[7].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y7, vzero), vone));
        }

        // Type 2: centre region (4), 4-way unrolled to hide FMA latency.
        {
            let wbase = rw_ptr.add(2 * D * K);
            let mut y4a = _mm512_load_ps(rb_ptr.add(2 * K));
            let mut y4b = vzero;
            let mut y4c = vzero;
            let mut y4d = vzero;
            for i in (0..D).step_by(4) {
                y4a = _mm512_fmadd_ps(_mm512_load_ps(wbase.add(i * K)), _mm512_set1_ps(*rf[4].get_unchecked(i)), y4a);
                y4b = _mm512_fmadd_ps(_mm512_load_ps(wbase.add((i + 1) * K)), _mm512_set1_ps(*rf[4].get_unchecked(i + 1)), y4b);
                y4c = _mm512_fmadd_ps(_mm512_load_ps(wbase.add((i + 2) * K)), _mm512_set1_ps(*rf[4].get_unchecked(i + 2)), y4c);
                y4d = _mm512_fmadd_ps(_mm512_load_ps(wbase.add((i + 3) * K)), _mm512_set1_ps(*rf[4].get_unchecked(i + 3)), y4d);
            }
            let y4 = _mm512_add_ps(_mm512_add_ps(y4a, y4b), _mm512_add_ps(y4c, y4d));
            _mm512_storeu_ps(reg_out[4].as_mut_ptr(), _mm512_min_ps(_mm512_max_ps(y4, vzero), vone));
        }

        let b1_ptr = self.b1_al.as_ptr() as *const f32;
        let w1t_ptr = self.w1t_al.as_ptr() as *const f32;
        let mut a0 = _mm512_load_ps(b1_ptr);
        let mut a1 = _mm512_load_ps(b1_ptr.add(16));
        let mut a2 = _mm512_load_ps(b1_ptr.add(32));
        let mut a3 = _mm512_load_ps(b1_ptr.add(48));

        let caps = D + 9 * K;
        for row in [caps + own.min(4) as usize, caps + 5 + opp.min(4) as usize] {
            let wp = w1t_ptr.add(row * H);
            a0 = _mm512_add_ps(_mm512_load_ps(wp), a0);
            a1 = _mm512_add_ps(_mm512_load_ps(wp.add(16)), a1);
            a2 = _mm512_add_ps(_mm512_load_ps(wp.add(32)), a2);
            a3 = _mm512_add_ps(_mm512_load_ps(wp.add(48)), a3);
        }

        for r in 0..9 {
            let rv = _mm512_loadu_ps(reg_out[r].as_ptr());
            let mut nz = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(rv, vzero);
            let base_row = D + r * K;
            while nz != 0 {
                let j = nz.trailing_zeros() as usize;
                nz &= nz - 1;
                let vx = _mm512_set1_ps(*reg_out[r].get_unchecked(j));
                let wp = w1t_ptr.add((base_row + j) * H);
                a0 = _mm512_fmadd_ps(_mm512_load_ps(wp), vx, a0);
                a1 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(16)), vx, a1);
                a2 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(32)), vx, a2);
                a3 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(48)), vx, a3);
            }
        }

        let mut global = [0.0f32; D];
        _mm512_storeu_ps(global.as_mut_ptr(), _mm512_mul_ps(_mm512_cvtepi32_ps(g0), vnorm));
        _mm512_storeu_ps(global.as_mut_ptr().add(16), _mm512_mul_ps(_mm512_cvtepi32_ps(g1), vnorm));
        let izero = _mm512_setzero_si512();
        let mut gnz0 = _mm512_cmpneq_epi32_mask(g0, izero);
        while gnz0 != 0 {
            let i = gnz0.trailing_zeros() as usize;
            gnz0 &= gnz0 - 1;
            let vx = _mm512_set1_ps(*global.get_unchecked(i));
            let wp = w1t_ptr.add(i * H);
            a0 = _mm512_fmadd_ps(_mm512_load_ps(wp), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(16)), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(32)), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(48)), vx, a3);
        }
        let mut gnz1 = _mm512_cmpneq_epi32_mask(g1, izero);
        while gnz1 != 0 {
            let i = 16 + gnz1.trailing_zeros() as usize;
            gnz1 &= gnz1 - 1;
            let vx = _mm512_set1_ps(*global.get_unchecked(i));
            let wp = w1t_ptr.add(i * H);
            a0 = _mm512_fmadd_ps(_mm512_load_ps(wp), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(16)), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(32)), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_load_ps(wp.add(48)), vx, a3);
        }

        a0 = _mm512_min_ps(_mm512_max_ps(a0, vzero), vone);
        a1 = _mm512_min_ps(_mm512_max_ps(a1, vzero), vone);
        a2 = _mm512_min_ps(_mm512_max_ps(a2, vzero), vone);
        a3 = _mm512_min_ps(_mm512_max_ps(a3, vzero), vone);
        let w2_ptr = self.w2_al.as_ptr() as *const f32;
        let mut sum = _mm512_mul_ps(a0, _mm512_load_ps(w2_ptr));
        sum = _mm512_fmadd_ps(a1, _mm512_load_ps(w2_ptr.add(16)), sum);
        sum = _mm512_fmadd_ps(a2, _mm512_load_ps(w2_ptr.add(32)), sum);
        sum = _mm512_fmadd_ps(a3, _mm512_load_ps(w2_ptr.add(48)), sum);
        self.b2 + _mm512_reduce_add_ps(sum)
    }

    /// Logit for the side whose accumulator is `pool`, with `own`/`opp`
    /// captured pairs.
    #[inline]
    pub fn head(&self, pool: &Pools, own: u8, opp: u8) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.k == 16 && self.h == 64 && self.avx512 {
            // SAFETY: AVX-512F+BW+VL detected in Net::new.
            return unsafe { self.head_gmn4_k16_h64_avx512(pool, own, opp) };
        }
        #[cfg(target_arch = "x86_64")]
        if self.k > 0 && self.avx2 && self.fma {
            // SAFETY: AVX2 and FMA detected in Net::new.
            return unsafe { self.head_gmn4_fma(pool, own, opp) };
        }
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: AVX2 detected in Net::new.
            return unsafe { self.head_avx2(pool, own, opp) };
        }
        self.head_impl(pool, own, opp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn head_avx2(&self, pool: &Pools, own: u8, opp: u8) -> f32 {
        self.head_impl(pool, own, opp)
    }

    /// AVX-512 specialized head for GMN4 K=16, H=64 (the built-in network):
    /// batches the 4 corner regions (type 0) and 4 edge regions (type 1) so
    /// FMA latency is fully hidden and weights are loaded once per 4 regions,
    /// then runs the 64-wide hidden layer in 4 zmm registers in a single pass.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    unsafe fn head_gmn4_k16_h64_avx512(&self, pools: &Pools, own: u8, opp: u8) -> f32 {
        use std::arch::x86_64::*;
        const K: usize = 16;
        const H: usize = 64;
        debug_assert_eq!(self.k, K);
        debug_assert_eq!(self.h, H);
        debug_assert!(self.rw.len() >= 3 * D * K);
        debug_assert!(self.rb.len() >= 3 * K);
        debug_assert!(self.w1t.len() >= (D + 9 * K + CAPS) * H);
        debug_assert!(self.b1.len() >= H);
        debug_assert!(self.w2.len() >= H);

        let vnorm = _mm512_set1_ps(1.0 / (POOL_DIV * Q as f32));

        // Convert all 9 region pools to f32 and accumulate global sum in i32.
        let mut rf = [[0.0f32; D]; 9];
        let mut g0 = _mm512_setzero_si512();
        let mut g1 = _mm512_setzero_si512();
        for r in 0..9 {
            let rp = pools.region[r].as_ptr() as *const __m512i;
            let i0 = _mm512_loadu_si512(rp);
            let i1 = _mm512_loadu_si512(rp.add(1));
            g0 = _mm512_add_epi32(g0, i0);
            g1 = _mm512_add_epi32(g1, i1);
            let fp = rf[r].as_mut_ptr();
            _mm512_storeu_ps(fp, _mm512_mul_ps(_mm512_cvtepi32_ps(i0), vnorm));
            _mm512_storeu_ps(fp.add(16), _mm512_mul_ps(_mm512_cvtepi32_ps(i1), vnorm));
        }
        self.head_gmn4_k16_h64_avx512_core(&rf, g0, g1, own, opp)
    }

    /// Fast AVX2+FMA head for GMN4 region-pooling networks. Derives the global
    /// pool by summing the 9 region pools (so `Acc::refresh` only updates one
    /// region per dirty cell), batches same-type regions to hide FMA latency,
    /// and uses 64-wide register tiles when `h % 64 == 0`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn head_gmn4_fma(&self, pools: &Pools, own: u8, opp: u8) -> f32 {
        let (h, k) = (self.h, self.k);
        let norm = 1.0 / (POOL_DIV * Q as f32);
        let mut active = [(0u32, 0.0f32); D + 9 * MAX_K + 2];
        let mut n = 0;
        let caps = D + 9 * k;
        active[n] = ((caps + own.min(4) as usize) as u32, 1.0);
        n += 1;
        active[n] = ((caps + 5 + opp.min(4) as usize) as u32, 1.0);
        n += 1;

        let mut global = [0i32; D];
        let mut rf = [[0.0f32; D]; 9];
        for r in 0..9 {
            let reg = &pools.region[r];
            for i in 0..D {
                global[i] += reg[i];
                rf[r][i] = reg[i] as f32 * norm;
            }
        }
        let mut reg_out = [[0.0f32; MAX_K]; 9];
        // Batch the 4 corner regions (type 0) and 4 edge regions (type 1) to hide FMA latency.
        for &(t, rs) in &[(0usize, [0usize, 2, 6, 8]), (1usize, [1usize, 3, 5, 7])] {
            let rw_base = t * D * k;
            let rb_base = t * k;
            for c in (0..k).step_by(8) {
                let b: [f32; 8] = self.rb[rb_base + c..rb_base + c + 8].try_into().unwrap();
                let (mut y0, mut y1, mut y2, mut y3) = (b, b, b, b);
                for i in 0..D {
                    let w: &[f32; 8] = self.rw[rw_base + i * k + c..rw_base + i * k + c + 8].try_into().unwrap();
                    let (x0, x1, x2, x3) = (rf[rs[0]][i], rf[rs[1]][i], rf[rs[2]][i], rf[rs[3]][i]);
                    for j in 0..8 {
                        y0[j] = w[j].mul_add(x0, y0[j]);
                        y1[j] = w[j].mul_add(x1, y1[j]);
                        y2[j] = w[j].mul_add(x2, y2[j]);
                        y3[j] = w[j].mul_add(x3, y3[j]);
                    }
                }
                for (ri, yv) in [(rs[0], y0), (rs[1], y1), (rs[2], y2), (rs[3], y3)] {
                    for j in 0..8 {
                        reg_out[ri][c + j] = yv[j].clamp(0.0, 1.0);
                    }
                }
            }
        }
        // Centre region (type 2).
        {
            let rw_base = 2 * D * k;
            let rb_base = 2 * k;
            for c in (0..k).step_by(8) {
                let mut yv: [f32; 8] = self.rb[rb_base + c..rb_base + c + 8].try_into().unwrap();
                for i in 0..D {
                    let x = rf[4][i];
                    let w: &[f32; 8] = self.rw[rw_base + i * k + c..rw_base + i * k + c + 8].try_into().unwrap();
                    for j in 0..8 {
                        yv[j] = w[j].mul_add(x, yv[j]);
                    }
                }
                for j in 0..8 {
                    reg_out[4][c + j] = yv[j].clamp(0.0, 1.0);
                }
            }
        }
        for r in 0..9 {
            for j in 0..k {
                let y = reg_out[r][j];
                if y != 0.0 {
                    active[n] = ((D + r * k + j) as u32, y);
                    n += 1;
                }
            }
        }
        for i in 0..D {
            if global[i] != 0 {
                active[n] = (i as u32, global[i] as f32 * norm);
                n += 1;
            }
        }
        let active = &active[..n];
        let mut buf = [0.0f32; MAX_H];
        let acc = &mut buf[..h];
        acc.copy_from_slice(&self.b1);
        if h % 64 == 0 {
            self.hidden_tiles_fma::<64>(acc, active);
        } else if h % 32 == 0 {
            self.hidden_tiles_fma::<32>(acc, active);
        } else if h % 8 == 0 {
            self.hidden_tiles_fma::<8>(acc, active);
        } else {
            for &(row, x) in active {
                let row = row as usize;
                for (a, w) in acc.iter_mut().zip(&self.w1t[row * h..(row + 1) * h]) {
                    *a = w.mul_add(x, *a);
                }
            }
        }
        let mut out = self.b2;
        for (a, w) in acc.iter().zip(&self.w2) {
            out = w.mul_add(a.clamp(0.0, 1.0), out);
        }
        out
    }

    #[inline(always)]
    fn hidden_tiles_fma<const T: usize>(&self, acc: &mut [f32], active: &[(u32, f32)]) {
        let h = self.h;
        for t0 in (0..h).step_by(T) {
            let mut a: [f32; T] = acc[t0..t0 + T].try_into().unwrap();
            for &(row, x) in active {
                let w: &[f32; T] = self.w1t[row as usize * h + t0..][..T].try_into().unwrap();
                for j in 0..T {
                    a[j] = w[j].mul_add(x, a[j]);
                }
            }
            acc[t0..t0 + T].copy_from_slice(&a);
        }
    }

    /// The same float operations in the same order whatever the target (AVX2
    /// only widens the lanes of the first layer, and Rust never fuses
    /// `a + w * x`), so the logit is bit for bit that of the plain code.
    #[inline(always)]
    fn head_impl(&self, pools: &Pools, own: u8, opp: u8) -> f32 {
        let (h, k) = (self.h, self.k);
        // The nonzero inputs of the hidden layer as (row of w1t, value), in a
        // fixed order: the one-hot capture inputs, the region outputs, the
        // global pool.
        let mut active = [(0u32, 0.0f32); D + 9 * MAX_K + 2];
        let mut n = 0;
        let caps = D + 9 * k;
        for i in [caps + own.min(4) as usize, caps + 5 + opp.min(4) as usize] {
            active[n] = (i as u32, 1.0);
            n += 1;
        }
        let norm = 1.0 / (POOL_DIV * Q as f32);
        // Region layer: per region, k clipped outputs from its pooled vector.
        for r in 0..9 * (k > 0) as usize {
            let t = REGION_TYPE[r];
            let mut ybuf = [0.0f32; MAX_K];
            let y = &mut ybuf[..k];
            y.copy_from_slice(&self.rb[t * k..(t + 1) * k]);
            let reg = &pools.region[r];
            // k is a multiple of 8 (checked when loading): 8 outputs at a time.
            for c in (0..k).step_by(8) {
                let mut yv: [f32; 8] = y[c..c + 8].try_into().unwrap();
                for i in 0..D {
                    if reg[i] == 0 {
                        continue;
                    }
                    let x = reg[i] as f32 * norm;
                    let w: &[f32; 8] = self.rw[(t * D + i) * k + c..][..8].try_into().unwrap();
                    for j in 0..8 {
                        yv[j] += w[j] * x;
                    }
                }
                y[c..c + 8].copy_from_slice(&yv);
            }
            for j in 0..k {
                let y = y[j].clamp(0.0, 1.0);
                if y != 0.0 {
                    active[n] = ((D + r * k + j) as u32, y);
                    n += 1;
                }
            }
        }
        let mut global_from_regions = [0i32; D];
        if k > 0 {
            for r in 0..9 {
                let reg = &pools.region[r];
                for i in 0..D {
                    global_from_regions[i] += reg[i];
                }
            }
        }
        let pool = if k > 0 { &global_from_regions } else { &pools.global };
        for i in 0..D {
            // A zero input adds nothing (lanes clipped to 0 on every cell).
            if pool[i] != 0 {
                active[n] = (i as u32, pool[i] as f32 * norm);
                n += 1;
            }
        }
        let active = &active[..n];
        let mut buf = [0.0f32; MAX_H];
        let acc = &mut buf[..h];
        acc.copy_from_slice(&self.b1);
        // Each lane adds its rows in the same order whatever the tiling, so
        // the result does not depend on it; tiles keep the sums in registers.
        if h % 32 == 0 {
            self.hidden_tiles::<32>(acc, active);
        } else if h % 8 == 0 {
            self.hidden_tiles::<8>(acc, active);
        } else {
            for &(row, x) in active {
                let row = row as usize;
                for (a, w) in acc.iter_mut().zip(&self.w1t[row * h..(row + 1) * h]) {
                    *a += w * x;
                }
            }
        }
        let mut out = self.b2;
        for (a, w) in acc.iter().zip(&self.w2) {
            out += w * a.clamp(0.0, 1.0);
        }
        out
    }

    #[inline(always)]
    fn hidden_tiles<const T: usize>(&self, acc: &mut [f32], active: &[(u32, f32)]) {
        let h = self.h;
        for t0 in (0..h).step_by(T) {
            let mut a: [f32; T] = acc[t0..t0 + T].try_into().unwrap();
            for &(row, x) in active {
                let w: &[f32; T] = self.w1t[row as usize * h + t0..][..T].try_into().unwrap();
                for j in 0..T {
                    a[j] += w[j] * x;
                }
            }
            acc[t0..t0 + T].copy_from_slice(&a);
        }
    }
}

fn transpose(w1: &[f32], h: usize, n: usize) -> Vec<f32> {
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

/// Per-board accumulators for both perspectives, updated lazily:
/// - `Board::set_cell` only queues `(pos, old, new, ply)` in `pending`, where
///   an immediate inverse cancels out in O(1).
/// - Each cell caches its pre-activation sum `pre` and `(center, keys)` so
///   updates only touch directions whose line view actually changed.
/// - Pure-leaf evaluations (`logit(..., is_leaf = true)`) commit any ancestor
///   changes once and apply the last move's star delta into a stack-local
///   576-byte `region_i16` copy without mutating `g`/`pre`/`region_i16`, so
///   unmaking a leaf move costs nothing and siblings never recompute undone
///   cells.
#[derive(Clone)]
pub struct Acc {
    /// Pre-activation sum of each cell, per perspective (`clamp(pre, 0, Q)` is the
    /// clipped cell vector; initialized to 0 so uninitialized cells clamp to 0).
    pre: [Vec<Line>; 2],
    /// Content and line keys each cell was last computed from (`255` = never).
    last_center: [Vec<u8>; 2],
    last_keys: [Vec<[u16; 4]>; 2],
    /// Compact i16 region sums (GMN4: max 49 * 256 = 12544 <= i16::MAX).
    region_i16: [[Line; 9]; 2],
    /// Sums of the clipped cell vectors, per perspective (GMN2 global & `pool()`).
    pool: [Pools; 2],
    /// Inline bitset of dirty cells, per perspective.
    dirty: [[u64; BS_WORDS]; 2],
    /// Queued stone changes `(pos, old, new, ply)`, per perspective.
    pending: [Vec<(u16, u8, u8, u16)>; 2],
}

impl Acc {
    pub fn new(size: usize) -> Acc {
        Acc {
            pre: [vec![Line([0; D]); size], vec![Line([0; D]); size]],
            last_center: [vec![255u8; size], vec![255u8; size]],
            last_keys: [vec![[0u16; 4]; size], vec![[0u16; 4]; size]],
            region_i16: [[Line([0; D]); 9]; 2],
            pool: [Pools::default(); 2],
            dirty: [[0u64; BS_WORDS]; 2],
            pending: [Vec::with_capacity(64), Vec::with_capacity(64)],
        }
    }

    /// Cell `c` changed (content or a line key).
    #[inline(always)]
    pub fn mark(&mut self, c: usize) {
        let (w, b) = (c >> 6, 1u64 << (c & 63));
        self.dirty[0][w] |= b;
        self.dirty[1][w] |= b;
    }

    /// Record a stone change `old -> new` at padded cell `s` at move ply `ply`.
    /// An immediate inverse cancels out in O(1), avoiding all dirty-bit work.
    #[inline(always)]
    pub fn stone(&mut self, s: usize, old: u8, new: u8, ply: u16) {
        let s = s as u16;
        for p in 0..2 {
            let q = &mut self.pending[p];
            if let Some(&(ps, po, pn, _)) = q.last() {
                if ps == s && pn == old && po == new {
                    q.pop();
                    continue;
                }
            }
            q.push((s, old, new, ply));
            if q.len() >= 64 {
                self.flush_pending(p);
            }
        }
    }

    #[inline(always)]
    fn or_star(dst: &mut [u64; BS_WORDS], s: usize) {
        let sm = unsafe { STAR_MASKS.get_unchecked(s) };
        let w0 = sm.w0;
        for i in 0..5 {
            unsafe {
                *dst.get_unchecked_mut(w0 + i) |= sm.bits[i];
            }
        }
    }

    #[inline]
    fn flush_pending(&mut self, p: usize) {
        for &(s, _, _, _) in &self.pending[p] {
            Self::or_star(&mut self.dirty[p], s as usize);
        }
        self.pending[p].clear();
    }

    /// Compute logit for perspective `p`. When `is_leaf` is true and the net is
    /// narrow GMN4, commits ancestor changes once and evaluates the current ply's
    /// move(s) into a stack-local region copy without mutating `g`/`pre`/`region_i16`.
    #[inline]
    pub fn logit(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        own: u8,
        opp: u8,
        cur_ply: u16,
        is_leaf: bool,
    ) -> f32 {
        if net.k > 0 && net.narrow {
            if is_leaf {
                let q = &self.pending[p];
                let mut split = q.len();
                while split > 0 && q[split - 1].3 == cur_ply {
                    split -= 1;
                }
                if split < q.len() {
                    let last_len = q.len() - split;
                    let dirty_empty = self.dirty[p].iter().all(|&w| w == 0);
                    if last_len == 1 && split == 0 && dirty_empty {
                        let (s, old_st, new_st, _) = q[0];
                        if old_st != new_st {
                            let mut tmp_regions = self.region_i16[p];
                            self.apply_gmn4_leaf_stone(
                                net,
                                p,
                                cells,
                                keys,
                                s as usize,
                                (old_st ^ new_st) as u16,
                                None,
                                &mut tmp_regions,
                            );
                            return net.head_regions_i16(&tmp_regions, own, opp);
                        }
                        return net.head_regions_i16(&self.region_i16[p], own, opp);
                    }
                    let mut m_last = [0u64; BS_WORDS];
                    for &(s, _, _, _) in &q[split..] {
                        Self::or_star(&mut m_last, s as usize);
                    }
                    let single_anc = if split == 1 && dirty_empty { Some(q[0]) } else { None };
                    let mut has_anc = false;
                    let mut has_rem = false;
                    let mut m_anc = self.dirty[p];
                    for &(s, _, _, _) in &q[..split] {
                        Self::or_star(&mut m_anc, s as usize);
                    }
                    let mut commit_mask = [0u64; BS_WORDS];
                    let mut remain_dirty = [0u64; BS_WORDS];
                    for w in 0..BS_WORDS {
                        commit_mask[w] = m_anc[w] & !m_last[w];
                        remain_dirty[w] = m_anc[w] & m_last[w];
                        has_anc |= commit_mask[w] != 0;
                        has_rem |= remain_dirty[w] != 0;
                    }
                    if split > 0 {
                        self.pending[p].drain(..split);
                    }
                    self.dirty[p] = remain_dirty;
                    if has_anc {
                        if let Some((sp, old_sp, new_sp, _)) = single_anc {
                            if old_sp != new_sp {
                                self.commit_gmn4_stone(
                                    net,
                                    p,
                                    cells,
                                    keys,
                                    sp as usize,
                                    (old_sp ^ new_sp) as u16,
                                    Some(&m_last),
                                );
                            }
                        } else {
                            self.commit_gmn4_mask(net, p, cells, keys, &commit_mask);
                        }
                    }
                    let mut tmp_regions = self.region_i16[p];
                    if last_len == 1 {
                        let (s, old_st, new_st, _) = self.pending[p][0];
                        if old_st != new_st {
                            let rem = if has_rem { Some(&remain_dirty) } else { None };
                            self.apply_gmn4_leaf_stone(
                                net,
                                p,
                                cells,
                                keys,
                                s as usize,
                                (old_st ^ new_st) as u16,
                                rem,
                                &mut tmp_regions,
                            );
                        } else if has_rem {
                            self.apply_gmn4_leaf_mask(net, p, cells, keys, &remain_dirty, &mut tmp_regions);
                        }
                    } else {
                        self.apply_gmn4_leaf_mask(net, p, cells, keys, &m_last, &mut tmp_regions);
                    }
                    return net.head_regions_i16(&tmp_regions, own, opp);
                }
            }
            if self.pending[p].len() == 1 && self.dirty[p].iter().all(|&w| w == 0) {
                let (sp, old_sp, new_sp, _) = self.pending[p].pop().unwrap();
                if old_sp != new_sp {
                    self.commit_gmn4_stone(net, p, cells, keys, sp as usize, (old_sp ^ new_sp) as u16, None);
                }
                return net.head_regions_i16(&self.region_i16[p], own, opp);
            }
            self.flush_pending(p);
            let mask = self.dirty[p];
            self.dirty[p] = [0u64; BS_WORDS];
            if mask.iter().any(|&w| w != 0) {
                self.commit_gmn4_mask(net, p, cells, keys, &mask);
            }
            return net.head_regions_i16(&self.region_i16[p], own, opp);
        }
        let pools = self.pool(net, p, cells, keys);
        net.head(pools, own, opp)
    }

    #[inline]
    fn commit_gmn4_stone(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        s: usize,
        diff: u16,
        skip: Option<&[u64; BS_WORDS]>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if net.avx512 {
            // SAFETY: AVX-512F+BW+VL detected in Net::new.
            match skip {
                None => unsafe { self.gmn4_commit_stone_avx512::<false>(net, p, cells, keys, s, diff, &[0; BS_WORDS]) },
                Some(sk) => unsafe { self.gmn4_commit_stone_avx512::<true>(net, p, cells, keys, s, diff, sk) },
            }
            return;
        }
        let mut mask = [0u64; BS_WORDS];
        Self::or_star(&mut mask, s);
        if let Some(sk) = skip {
            for w in 0..BS_WORDS {
                mask[w] &= !sk[w];
            }
        }
        self.commit_gmn4_mask(net, p, cells, keys, &mask);
    }

    /// Ray-walking single-stone commit (AVX-512): skips bitmask scan, `last_center`/`last_keys`
    /// loads, and blocked views (`seen_p && seen_op` only updates `last_keys[cu][d]`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn gmn4_commit_stone_avx512<const SKIP_MASK: bool>(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        s: usize,
        diff: u16,
        skip: &[u64; BS_WORDS],
    ) {
        use std::arch::x86_64::*;
        let regions = &mut self.region_i16[p];
        let pre = &mut self.pre[p];
        let last_center = &mut self.last_center[p];
        let last_keys = &mut self.last_keys[p];
        let sh0 = (p * 16) as u32;
        let sh1 = ((1 - p) * 16) as u32;
        let e_ptr = net.e.as_ptr();
        let zero = _mm512_setzero_si512();
        let qv = _mm512_set1_epi16(Q as i16);
        let bias = _mm512_loadu_si512(net.cell_bias.as_ptr() as *const __m512i);
        let p_stone = (p + 1) as u8;
        let op_stone = (2 - p) as u8;
        let base0_lut = if p == 0 {
            [0usize, SIDE * SIDE, 2 * SIDE * SIDE]
        } else {
            [0usize, 2 * SIDE * SIDE, SIDE * SIDE]
        };
        let base1_lut = if p == 0 {
            [VIEW_ROWS, VIEW_ROWS + 2 * SIDE * SIDE, VIEW_ROWS + SIDE * SIDE]
        } else {
            [VIEW_ROWS, VIEW_ROWS + SIDE * SIDE, VIEW_ROWS + 2 * SIDE * SIDE]
        };

        // 1. Center cell `s` itself (if not skipped).
        if !SKIP_MASK || ((*skip.get_unchecked(s >> 6) >> (s & 63)) & 1 == 0) {
            crate::stat!(crate::stats::DIRTY, 1);
            let center = *cells.get_unchecked(s);
            let cur_k = *keys.get_unchecked(s);
            let base0 = *base0_lut.get_unchecked(center as usize);
            let base1 = *base1_lut.get_unchecked(center as usize);
            let p0 = view_pack(cur_k[0]);
            let p1 = view_pack(cur_k[1]);
            let p2 = view_pack(cur_k[2]);
            let p3 = view_pack(cur_k[3]);
            let s01 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p0 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p0 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s23 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p1 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p1 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s45 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p2 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p2 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s67 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p3 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p3 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let v = _mm512_add_epi16(bias, _mm512_add_epi16(_mm512_add_epi16(s01, s23), _mm512_add_epi16(s45, s67)));
            let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
            let pre_ptr = pre.as_mut_ptr().add(s) as *mut __m512i;
            let old_g = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(pre_ptr), zero), qv);
            let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(s) as usize) as *mut __m512i;
            _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), _mm512_sub_epi16(clipped, old_g)));
            _mm512_store_si512(pre_ptr, v);
            *last_center.get_unchecked_mut(s) = center;
            *last_keys.get_unchecked_mut(s) = cur_k;
        }

        // 2. Walk the 8 rays outward from `s` (distances 1..=4).
        let si = s as isize;
        let dirs = crate::board::DIR;
        for d in 0..4usize {
            let off = *dirs.get_unchecked(d);
            // Negative ray: c = s - k*off, slot 2*(k+3)
            let mut c = si;
            let mut seen_p = false;
            let mut seen_op = false;
            for k in 1..=4isize {
                c -= off;
                let cu = c as usize;
                let center = *cells.get_unchecked(cu);
                if center == crate::pattern::WALL {
                    break;
                }
                if SKIP_MASK && ((*skip.get_unchecked(cu >> 6) >> (cu & 63)) & 1 != 0) {
                    seen_p |= center == p_stone;
                    seen_op |= center == op_stone;
                    continue;
                }
                let ck = *keys.get_unchecked(cu).get_unchecked(d);
                let ok = ck ^ (diff << (2 * (k + 3)));
                debug_assert_eq!(*last_center.get_unchecked(cu), center);
                debug_assert_eq!(*last_keys.get_unchecked(cu).get_unchecked(d), ok);
                *last_keys.get_unchecked_mut(cu).get_unchecked_mut(d) = ck;
                if !(seen_p && seen_op) {
                    crate::stat!(crate::stats::DIRTY, 1);
                    let base_lo = *VIEW_LO.get_unchecked((ck & 0xFF) as usize);
                    let cpack = base_lo + *VIEW_HI.get_unchecked((ck >> 8) as usize);
                    let opack = base_lo + *VIEW_HI.get_unchecked((ok >> 8) as usize);
                    let pre_ptr = pre.as_mut_ptr().add(cu) as *mut __m512i;
                    let old_pre = _mm512_load_si512(pre_ptr);
                    let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
                    let mut v = old_pre;
                    if !seen_op {
                        let base0 = *base0_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base0 + ((cpack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base0 + ((opack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    if !seen_p {
                        let base1 = *base1_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base1 + ((cpack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base1 + ((opack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(cu) as usize) as *mut __m512i;
                    _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), _mm512_sub_epi16(clipped, old_g)));
                    _mm512_store_si512(pre_ptr, v);
                }
                seen_p |= center == p_stone;
                seen_op |= center == op_stone;
            }
            // Positive ray: c = s + k*off, slot 2*(4-k)
            let mut c = si;
            let mut seen_p = false;
            let mut seen_op = false;
            for k in 1..=4isize {
                c += off;
                let cu = c as usize;
                let center = *cells.get_unchecked(cu);
                if center == crate::pattern::WALL {
                    break;
                }
                if SKIP_MASK && ((*skip.get_unchecked(cu >> 6) >> (cu & 63)) & 1 != 0) {
                    seen_p |= center == p_stone;
                    seen_op |= center == op_stone;
                    continue;
                }
                let ck = *keys.get_unchecked(cu).get_unchecked(d);
                let ok = ck ^ (diff << (2 * (4 - k)));
                debug_assert_eq!(*last_center.get_unchecked(cu), center);
                debug_assert_eq!(*last_keys.get_unchecked(cu).get_unchecked(d), ok);
                *last_keys.get_unchecked_mut(cu).get_unchecked_mut(d) = ck;
                if !(seen_p && seen_op) {
                    crate::stat!(crate::stats::DIRTY, 1);
                    let base_hi = *VIEW_HI.get_unchecked((ck >> 8) as usize);
                    let cpack = *VIEW_LO.get_unchecked((ck & 0xFF) as usize) + base_hi;
                    let opack = *VIEW_LO.get_unchecked((ok & 0xFF) as usize) + base_hi;
                    let pre_ptr = pre.as_mut_ptr().add(cu) as *mut __m512i;
                    let old_pre = _mm512_load_si512(pre_ptr);
                    let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
                    let mut v = old_pre;
                    if !seen_op {
                        let base0 = *base0_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base0 + ((cpack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base0 + ((opack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    if !seen_p {
                        let base1 = *base1_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base1 + ((cpack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base1 + ((opack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(cu) as usize) as *mut __m512i;
                    _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), _mm512_sub_epi16(clipped, old_g)));
                    _mm512_store_si512(pre_ptr, v);
                }
                seen_p |= center == p_stone;
                seen_op |= center == op_stone;
            }
        }
    }

    #[inline]
    fn commit_gmn4_mask(&mut self, net: &Net, p: usize, cells: &[u8], keys: &[[u16; 4]], mask: &[u64; BS_WORDS]) {
        #[cfg(target_arch = "x86_64")]
        if net.avx512 {
            // SAFETY: AVX-512F+BW+VL detected in Net::new.
            unsafe { self.gmn4_mask_avx512::<true>(net, p, cells, keys, mask, None) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if net.avx2 {
            // SAFETY: AVX2 detected in Net::new.
            unsafe { self.gmn4_mask_avx2::<true>(net, p, cells, keys, mask, None) };
            return;
        }
        self.gmn4_mask_scalar::<true>(net, p, cells, keys, mask, None);
    }

    #[inline]
    fn apply_gmn4_leaf_stone(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        s: usize,
        diff: u16,
        rem: Option<&[u64; BS_WORDS]>,
        out_regions: &mut [Line; 9],
    ) {
        #[cfg(target_arch = "x86_64")]
        if net.avx512 {
            // SAFETY: AVX-512F+BW+VL detected in Net::new.
            match rem {
                None => unsafe { self.gmn4_leaf_stone_avx512::<false>(net, p, cells, keys, s, diff, &[0; BS_WORDS], out_regions) },
                Some(rm) => unsafe { self.gmn4_leaf_stone_avx512::<true>(net, p, cells, keys, s, diff, rm, out_regions) },
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if net.avx2 && rem.is_none() {
            // SAFETY: AVX2 detected in Net::new.
            unsafe { self.gmn4_leaf_stone_avx2(net, p, cells, keys, s, diff, out_regions) };
            return;
        }
        let mut mask = [0u64; BS_WORDS];
        Self::or_star(&mut mask, s);
        if let Some(rm) = rem {
            for w in 0..BS_WORDS {
                mask[w] |= rm[w];
            }
        }
        self.apply_gmn4_leaf_mask(net, p, cells, keys, &mask, out_regions);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn gmn4_leaf_dirty_cell_avx512(
        &self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        c: usize,
        regions: &mut [Line; 9],
    ) {
        use std::arch::x86_64::*;
        let sh0 = (p * 16) as u32;
        let sh1 = ((1 - p) * 16) as u32;
        let e_ptr = net.e.as_ptr();
        let zero = _mm512_setzero_si512();
        let qv = _mm512_set1_epi16(Q as i16);
        let p_stone = (p + 1) as u8;
        let op_stone = (2 - p) as u8;

        let center = *cells.get_unchecked(c);
        let cur_k = *keys.get_unchecked(c);
        let old_center = *self.last_center[p].get_unchecked(c);
        let old_k = *self.last_keys[p].get_unchecked(c);
        let rel0 = if center == 0 { 0 } else if center == p_stone { 1 } else { 2 };
        let rel1 = if center == 0 { 0 } else if center == op_stone { 1 } else { 2 };
        let base0 = rel0 * SIDE * SIDE;
        let base1 = VIEW_ROWS + rel1 * SIDE * SIDE;

        if center == old_center {
            let mut dk = std::mem::transmute::<[u16; 4], u64>(cur_k)
                ^ std::mem::transmute::<[u16; 4], u64>(old_k);
            if dk == 0 {
                return;
            }
            let mut delta = zero;
            let mut changed = false;
            while dk != 0 {
                let d = (dk.trailing_zeros() >> 4) as usize;
                dk &= !(0xFFFFu64 << (d << 4));
                let cpack = view_pack(cur_k[d]);
                let opack = view_pack(old_k[d]);
                let nv0 = ((cpack >> sh0) & 0xFFFF) as usize;
                let ov0 = ((opack >> sh0) & 0xFFFF) as usize;
                if nv0 != ov0 {
                    let nr = _mm512_load_si512(e_ptr.add(base0 + nv0) as *const __m512i);
                    let or = _mm512_load_si512(e_ptr.add(base0 + ov0) as *const __m512i);
                    delta = _mm512_add_epi16(delta, _mm512_sub_epi16(nr, or));
                    changed = true;
                }
                let nv1 = ((cpack >> sh1) & 0xFFFF) as usize;
                let ov1 = ((opack >> sh1) & 0xFFFF) as usize;
                if nv1 != ov1 {
                    let nr = _mm512_load_si512(e_ptr.add(base1 + nv1) as *const __m512i);
                    let or = _mm512_load_si512(e_ptr.add(base1 + ov1) as *const __m512i);
                    delta = _mm512_add_epi16(delta, _mm512_sub_epi16(nr, or));
                    changed = true;
                }
            }
            if !changed {
                return;
            }
            let old_pre = _mm512_load_si512(self.pre[p].as_ptr().add(c) as *const __m512i);
            let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
            let v = _mm512_add_epi16(old_pre, delta);
            let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
            let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(c) as usize) as *mut __m512i;
            _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), _mm512_sub_epi16(clipped, old_g)));
        } else {
            let bias = _mm512_loadu_si512(net.cell_bias.as_ptr() as *const __m512i);
            let p0 = view_pack(cur_k[0]);
            let p1 = view_pack(cur_k[1]);
            let p2 = view_pack(cur_k[2]);
            let p3 = view_pack(cur_k[3]);
            let s01 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p0 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p0 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s23 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p1 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p1 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s45 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p2 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p2 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s67 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p3 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p3 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let v = _mm512_add_epi16(bias, _mm512_add_epi16(_mm512_add_epi16(s01, s23), _mm512_add_epi16(s45, s67)));
            let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
            let old_pre = _mm512_load_si512(self.pre[p].as_ptr().add(c) as *const __m512i);
            let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
            let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(c) as usize) as *mut __m512i;
            _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), _mm512_sub_epi16(clipped, old_g)));
        }
    }

    /// Ray-walking single-stone leaf update (AVX-512): skips bitmask iteration,
    /// `last_center`/`last_keys` loads, and blocked views via early ray termination.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn gmn4_leaf_stone_avx512<const HAS_REM: bool>(
        &self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        s: usize,
        diff: u16,
        rem: &[u64; BS_WORDS],
        regions: &mut [Line; 9],
    ) {
        use std::arch::x86_64::*;
        let pre = &self.pre[p];
        let sh0 = (p * 16) as u32;
        let sh1 = ((1 - p) * 16) as u32;
        let e_ptr = net.e.as_ptr();
        let zero = _mm512_setzero_si512();
        let qv = _mm512_set1_epi16(Q as i16);
        let bias = _mm512_loadu_si512(net.cell_bias.as_ptr() as *const __m512i);
        let p_stone = (p + 1) as u8;
        let op_stone = (2 - p) as u8;
        let base0_lut = if p == 0 {
            [0usize, SIDE * SIDE, 2 * SIDE * SIDE]
        } else {
            [0usize, 2 * SIDE * SIDE, SIDE * SIDE]
        };
        let base1_lut = if p == 0 {
            [VIEW_ROWS, VIEW_ROWS + 2 * SIDE * SIDE, VIEW_ROWS + SIDE * SIDE]
        } else {
            [VIEW_ROWS, VIEW_ROWS + SIDE * SIDE, VIEW_ROWS + 2 * SIDE * SIDE]
        };

        // 1. Center cell `s` itself changed content -> full 8-row recompute (always exact even if in `rem`).
        {
            crate::stat!(crate::stats::DIRTY, 1);
            let center = *cells.get_unchecked(s) as usize;
            let cur_k = *keys.get_unchecked(s);
            let base0 = *base0_lut.get_unchecked(center);
            let base1 = *base1_lut.get_unchecked(center);
            let p0 = view_pack(cur_k[0]);
            let p1 = view_pack(cur_k[1]);
            let p2 = view_pack(cur_k[2]);
            let p3 = view_pack(cur_k[3]);
            let s01 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p0 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p0 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s23 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p1 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p1 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s45 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p2 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p2 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let s67 = _mm512_add_epi16(
                _mm512_load_si512(e_ptr.add(base0 + ((p3 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                _mm512_load_si512(e_ptr.add(base1 + ((p3 >> sh1) & 0xFFFF) as usize) as *const __m512i),
            );
            let v = _mm512_add_epi16(bias, _mm512_add_epi16(_mm512_add_epi16(s01, s23), _mm512_add_epi16(s45, s67)));
            let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
            let old_pre = _mm512_load_si512(pre.as_ptr().add(s) as *const __m512i);
            let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
            let diff_g = _mm512_sub_epi16(clipped, old_g);
            let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(s) as usize) as *mut __m512i;
            _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), diff_g));
        }

        // 2. Walk the 8 rays outward from `s` (distances 1..=4). Only direction `d` changed
        // on clean cells, and any blocker stone stops the opponent's view.
        let si = s as isize;
        let dirs = crate::board::DIR;
        for d in 0..4usize {
            let off = *dirs.get_unchecked(d);
            // Negative ray: c = s - k*off, slot 2*(k+3)
            let mut c = si;
            let mut seen_p = false;
            let mut seen_op = false;
            for k in 1..=4isize {
                c -= off;
                let cu = c as usize;
                let center = *cells.get_unchecked(cu);
                if center == crate::pattern::WALL {
                    break;
                }
                if HAS_REM && ((*rem.get_unchecked(cu >> 6) >> (cu & 63)) & 1 != 0) {
                    self.gmn4_leaf_dirty_cell_avx512(net, p, cells, keys, cu, regions);
                    seen_p |= center == p_stone;
                    seen_op |= center == op_stone;
                    continue;
                }
                if !(seen_p && seen_op) {
                    crate::stat!(crate::stats::DIRTY, 1);
                    let ck = *keys.get_unchecked(cu).get_unchecked(d);
                    let ok = ck ^ (diff << (2 * (k + 3)));
                    debug_assert_eq!(*self.last_center[p].get_unchecked(cu), center);
                    debug_assert_eq!(*self.last_keys[p].get_unchecked(cu).get_unchecked(d), ok);
                    let base_lo = *VIEW_LO.get_unchecked((ck & 0xFF) as usize);
                    let cpack = base_lo + *VIEW_HI.get_unchecked((ck >> 8) as usize);
                    let opack = base_lo + *VIEW_HI.get_unchecked((ok >> 8) as usize);
                    let old_pre = _mm512_load_si512(pre.as_ptr().add(cu) as *const __m512i);
                    let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
                    let mut v = old_pre;
                    if !seen_op {
                        let base0 = *base0_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base0 + ((cpack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base0 + ((opack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    if !seen_p {
                        let base1 = *base1_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base1 + ((cpack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base1 + ((opack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
                    let diff_g = _mm512_sub_epi16(clipped, old_g);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(cu) as usize) as *mut __m512i;
                    _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), diff_g));
                }
                seen_p |= center == p_stone;
                seen_op |= center == op_stone;
                if !HAS_REM && seen_p && seen_op {
                    break;
                }
            }
            // Positive ray: c = s + k*off, slot 2*(4-k)
            let mut c = si;
            let mut seen_p = false;
            let mut seen_op = false;
            for k in 1..=4isize {
                c += off;
                let cu = c as usize;
                let center = *cells.get_unchecked(cu);
                if center == crate::pattern::WALL {
                    break;
                }
                if HAS_REM && ((*rem.get_unchecked(cu >> 6) >> (cu & 63)) & 1 != 0) {
                    self.gmn4_leaf_dirty_cell_avx512(net, p, cells, keys, cu, regions);
                    seen_p |= center == p_stone;
                    seen_op |= center == op_stone;
                    continue;
                }
                if !(seen_p && seen_op) {
                    crate::stat!(crate::stats::DIRTY, 1);
                    let ck = *keys.get_unchecked(cu).get_unchecked(d);
                    let ok = ck ^ (diff << (2 * (4 - k)));
                    debug_assert_eq!(*self.last_center[p].get_unchecked(cu), center);
                    debug_assert_eq!(*self.last_keys[p].get_unchecked(cu).get_unchecked(d), ok);
                    let base_hi = *VIEW_HI.get_unchecked((ck >> 8) as usize);
                    let cpack = *VIEW_LO.get_unchecked((ck & 0xFF) as usize) + base_hi;
                    let opack = *VIEW_LO.get_unchecked((ok & 0xFF) as usize) + base_hi;
                    let old_pre = _mm512_load_si512(pre.as_ptr().add(cu) as *const __m512i);
                    let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
                    let mut v = old_pre;
                    if !seen_op {
                        let base0 = *base0_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base0 + ((cpack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base0 + ((opack >> sh0) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    if !seen_p {
                        let base1 = *base1_lut.get_unchecked(center as usize);
                        let nr = _mm512_load_si512(e_ptr.add(base1 + ((cpack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        let or = _mm512_load_si512(e_ptr.add(base1 + ((opack >> sh1) & 0xFFFF) as usize) as *const __m512i);
                        v = _mm512_add_epi16(v, _mm512_sub_epi16(nr, or));
                    }
                    let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
                    let diff_g = _mm512_sub_epi16(clipped, old_g);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(cu) as usize) as *mut __m512i;
                    _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), diff_g));
                }
                seen_p |= center == p_stone;
                seen_op |= center == op_stone;
                if !HAS_REM && seen_p && seen_op {
                    break;
                }
            }
        }
    }

    /// Ray-walking single-stone leaf update (AVX2 fallback).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn gmn4_leaf_stone_avx2(
        &self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        s: usize,
        diff: u16,
        regions: &mut [Line; 9],
    ) {
        use std::arch::x86_64::*;
        let pre = &self.pre[p];
        let sh0 = (p * 16) as u32;
        let sh1 = ((1 - p) * 16) as u32;
        let e_ptr = net.e.as_ptr();
        let zero = _mm256_setzero_si256();
        let qv = _mm256_set1_epi16(Q as i16);
        let b0 = _mm256_loadu_si256(net.cell_bias.as_ptr() as *const __m256i);
        let b1 = _mm256_loadu_si256(net.cell_bias.as_ptr().add(16) as *const __m256i);
        let p_stone = (p + 1) as u8;
        let op_stone = (2 - p) as u8;
        let base0_lut = if p == 0 {
            [0usize, SIDE * SIDE, 2 * SIDE * SIDE]
        } else {
            [0usize, 2 * SIDE * SIDE, SIDE * SIDE]
        };
        let base1_lut = if p == 0 {
            [VIEW_ROWS, VIEW_ROWS + 2 * SIDE * SIDE, VIEW_ROWS + SIDE * SIDE]
        } else {
            [VIEW_ROWS, VIEW_ROWS + SIDE * SIDE, VIEW_ROWS + 2 * SIDE * SIDE]
        };

        {
            let center = *cells.get_unchecked(s) as usize;
            let cur_k = *keys.get_unchecked(s);
            let base0 = *base0_lut.get_unchecked(center);
            let base1 = *base1_lut.get_unchecked(center);
            let (mut v0, mut v1) = (b0, b1);
            for d in 0..4 {
                let pack = view_pack(cur_k[d]);
                let p0 = e_ptr.add(base0 + ((pack >> sh0) & 0xFFFF) as usize) as *const __m256i;
                let p1 = e_ptr.add(base1 + ((pack >> sh1) & 0xFFFF) as usize) as *const __m256i;
                v0 = _mm256_add_epi16(v0, _mm256_add_epi16(_mm256_load_si256(p0), _mm256_load_si256(p1)));
                v1 = _mm256_add_epi16(v1, _mm256_add_epi16(_mm256_load_si256(p0.add(1)), _mm256_load_si256(p1.add(1))));
            }
            let c0 = _mm256_min_epi16(_mm256_max_epi16(v0, zero), qv);
            let c1 = _mm256_min_epi16(_mm256_max_epi16(v1, zero), qv);
            let pp = pre.as_ptr().add(s) as *const __m256i;
            let og0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(pp), zero), qv);
            let og1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(pp.add(1)), zero), qv);
            let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(s) as usize) as *mut __m256i;
            _mm256_store_si256(rp, _mm256_add_epi16(_mm256_load_si256(rp), _mm256_sub_epi16(c0, og0)));
            _mm256_store_si256(
                rp.add(1),
                _mm256_add_epi16(_mm256_load_si256(rp.add(1)), _mm256_sub_epi16(c1, og1)),
            );
        }

        let si = s as isize;
        let dirs = crate::board::DIR;
        for d in 0..4usize {
            let off = *dirs.get_unchecked(d);
            for &(step, base_sh, dir_sign) in &[(-off, 6isize, 2isize), (off, 8isize, -2isize)] {
                let mut c = si;
                let mut seen_p = false;
                let mut seen_op = false;
                for k in 1..=4isize {
                    c += step;
                    let cu = c as usize;
                    let center = *cells.get_unchecked(cu);
                    if center == crate::pattern::WALL {
                        break;
                    }
                    let ck = *keys.get_unchecked(cu).get_unchecked(d);
                    let ok = ck ^ (diff << (base_sh + dir_sign * k));
                    let cpack = view_pack(ck);
                    let opack = view_pack(ok);
                    let pp = pre.as_ptr().add(cu) as *const __m256i;
                    let op0 = _mm256_load_si256(pp);
                    let op1 = _mm256_load_si256(pp.add(1));
                    let og0 = _mm256_min_epi16(_mm256_max_epi16(op0, zero), qv);
                    let og1 = _mm256_min_epi16(_mm256_max_epi16(op1, zero), qv);
                    let mut v0 = op0;
                    let mut v1 = op1;
                    if !seen_op {
                        let base0 = *base0_lut.get_unchecked(center as usize);
                        let np = e_ptr.add(base0 + ((cpack >> sh0) & 0xFFFF) as usize) as *const __m256i;
                        let op = e_ptr.add(base0 + ((opack >> sh0) & 0xFFFF) as usize) as *const __m256i;
                        v0 = _mm256_add_epi16(v0, _mm256_sub_epi16(_mm256_load_si256(np), _mm256_load_si256(op)));
                        v1 = _mm256_add_epi16(v1, _mm256_sub_epi16(_mm256_load_si256(np.add(1)), _mm256_load_si256(op.add(1))));
                    }
                    if !seen_p {
                        let base1 = *base1_lut.get_unchecked(center as usize);
                        let np = e_ptr.add(base1 + ((cpack >> sh1) & 0xFFFF) as usize) as *const __m256i;
                        let op = e_ptr.add(base1 + ((opack >> sh1) & 0xFFFF) as usize) as *const __m256i;
                        v0 = _mm256_add_epi16(v0, _mm256_sub_epi16(_mm256_load_si256(np), _mm256_load_si256(op)));
                        v1 = _mm256_add_epi16(v1, _mm256_sub_epi16(_mm256_load_si256(np.add(1)), _mm256_load_si256(op.add(1))));
                    }
                    let c0 = _mm256_min_epi16(_mm256_max_epi16(v0, zero), qv);
                    let c1 = _mm256_min_epi16(_mm256_max_epi16(v1, zero), qv);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(cu) as usize) as *mut __m256i;
                    _mm256_store_si256(rp, _mm256_add_epi16(_mm256_load_si256(rp), _mm256_sub_epi16(c0, og0)));
                    _mm256_store_si256(
                        rp.add(1),
                        _mm256_add_epi16(_mm256_load_si256(rp.add(1)), _mm256_sub_epi16(c1, og1)),
                    );
                    seen_p |= center == p_stone;
                    seen_op |= center == op_stone;
                    if seen_p && seen_op {
                        break;
                    }
                }
            }
        }
    }

    #[inline]
    fn apply_gmn4_leaf_mask(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        mask: &[u64; BS_WORDS],
        out_regions: &mut [Line; 9],
    ) {
        #[cfg(target_arch = "x86_64")]
        if net.avx512 {
            // SAFETY: AVX-512F+BW+VL detected in Net::new.
            unsafe { self.gmn4_mask_avx512::<false>(net, p, cells, keys, mask, Some(out_regions)) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if net.avx2 {
            // SAFETY: AVX2 detected in Net::new.
            unsafe { self.gmn4_mask_avx2::<false>(net, p, cells, keys, mask, Some(out_regions)) };
            return;
        }
        self.gmn4_mask_scalar::<false>(net, p, cells, keys, mask, Some(out_regions));
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn gmn4_mask_avx512<const COMMIT: bool>(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        mask: &[u64; BS_WORDS],
        out_regions: Option<&mut [Line; 9]>,
    ) {
        use std::arch::x86_64::*;
        let regions = match out_regions {
            Some(r) => r,
            None => &mut self.region_i16[p],
        };
        let pre = &mut self.pre[p];
        let last_center = &mut self.last_center[p];
        let last_keys = &mut self.last_keys[p];
        let sh0 = (p * 16) as u32;
        let sh1 = ((1 - p) * 16) as u32;
        let e_ptr = net.e.as_ptr();
        let zero = _mm512_setzero_si512();
        let qv = _mm512_set1_epi16(Q as i16);
        let bias = _mm512_loadu_si512(net.cell_bias.as_ptr() as *const __m512i);
        let p_stone = (p + 1) as u8;
        let op_stone = (2 - p) as u8;

        for w in 0..BS_WORDS {
            let mut bits = *mask.get_unchecked(w);
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let c = (w << 6) | b;
                crate::stat!(crate::stats::DIRTY, 1);

                let center = *cells.get_unchecked(c);
                let cur_k = *keys.get_unchecked(c);
                let old_center = *last_center.get_unchecked(c);
                let old_k = *last_keys.get_unchecked(c);

                if center == old_center {
                    let mut dk = std::mem::transmute::<[u16; 4], u64>(cur_k)
                        ^ std::mem::transmute::<[u16; 4], u64>(old_k);
                    if dk == 0 {
                        crate::stat!(crate::stats::DIRTY_SAME, 1);
                        continue;
                    }
                    let rel0 = if center == 0 { 0 } else if center == p_stone { 1 } else { 2 };
                    let rel1 = if center == 0 { 0 } else if center == op_stone { 1 } else { 2 };
                    let base0 = rel0 * SIDE * SIDE;
                    let base1 = VIEW_ROWS + rel1 * SIDE * SIDE;
                    let mut delta = zero;
                    let mut changed = false;
                    while dk != 0 {
                        let d = (dk.trailing_zeros() >> 4) as usize;
                        dk &= !(0xFFFFu64 << (d << 4));
                        let cpack = view_pack(cur_k[d]);
                        let opack = view_pack(old_k[d]);
                        let nv0 = ((cpack >> sh0) & 0xFFFF) as usize;
                        let ov0 = ((opack >> sh0) & 0xFFFF) as usize;
                        if nv0 != ov0 {
                            let nr = _mm512_load_si512(e_ptr.add(base0 + nv0) as *const __m512i);
                            let or = _mm512_load_si512(e_ptr.add(base0 + ov0) as *const __m512i);
                            delta = _mm512_add_epi16(delta, _mm512_sub_epi16(nr, or));
                            changed = true;
                        }
                        let nv1 = ((cpack >> sh1) & 0xFFFF) as usize;
                        let ov1 = ((opack >> sh1) & 0xFFFF) as usize;
                        if nv1 != ov1 {
                            let nr = _mm512_load_si512(e_ptr.add(base1 + nv1) as *const __m512i);
                            let or = _mm512_load_si512(e_ptr.add(base1 + ov1) as *const __m512i);
                            delta = _mm512_add_epi16(delta, _mm512_sub_epi16(nr, or));
                            changed = true;
                        }
                    }
                    if !changed {
                        if COMMIT {
                            *last_keys.get_unchecked_mut(c) = cur_k;
                        }
                        continue;
                    }
                    let pre_ptr = pre.as_mut_ptr().add(c) as *mut __m512i;
                    let old_pre = _mm512_load_si512(pre_ptr);
                    let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
                    let v = _mm512_add_epi16(old_pre, delta);
                    let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
                    let diff = _mm512_sub_epi16(clipped, old_g);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(c) as usize) as *mut __m512i;
                    _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), diff));
                    if COMMIT {
                        _mm512_store_si512(pre_ptr, v);
                        *last_keys.get_unchecked_mut(c) = cur_k;
                    }
                } else {
                    let rel0 = if center == 0 { 0 } else if center == p_stone { 1 } else { 2 };
                    let rel1 = if center == 0 { 0 } else if center == op_stone { 1 } else { 2 };
                    let base0 = rel0 * SIDE * SIDE;
                    let base1 = VIEW_ROWS + rel1 * SIDE * SIDE;
                    let p0 = view_pack(cur_k[0]);
                    let p1 = view_pack(cur_k[1]);
                    let p2 = view_pack(cur_k[2]);
                    let p3 = view_pack(cur_k[3]);
                    let s01 = _mm512_add_epi16(
                        _mm512_load_si512(e_ptr.add(base0 + ((p0 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                        _mm512_load_si512(e_ptr.add(base1 + ((p0 >> sh1) & 0xFFFF) as usize) as *const __m512i),
                    );
                    let s23 = _mm512_add_epi16(
                        _mm512_load_si512(e_ptr.add(base0 + ((p1 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                        _mm512_load_si512(e_ptr.add(base1 + ((p1 >> sh1) & 0xFFFF) as usize) as *const __m512i),
                    );
                    let s45 = _mm512_add_epi16(
                        _mm512_load_si512(e_ptr.add(base0 + ((p2 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                        _mm512_load_si512(e_ptr.add(base1 + ((p2 >> sh1) & 0xFFFF) as usize) as *const __m512i),
                    );
                    let s67 = _mm512_add_epi16(
                        _mm512_load_si512(e_ptr.add(base0 + ((p3 >> sh0) & 0xFFFF) as usize) as *const __m512i),
                        _mm512_load_si512(e_ptr.add(base1 + ((p3 >> sh1) & 0xFFFF) as usize) as *const __m512i),
                    );
                    let v = _mm512_add_epi16(
                        bias,
                        _mm512_add_epi16(_mm512_add_epi16(s01, s23), _mm512_add_epi16(s45, s67)),
                    );
                    let clipped = _mm512_min_epi16(_mm512_max_epi16(v, zero), qv);
                    let pre_ptr = pre.as_mut_ptr().add(c) as *mut __m512i;
                    let old_pre = _mm512_load_si512(pre_ptr);
                    let old_g = _mm512_min_epi16(_mm512_max_epi16(old_pre, zero), qv);
                    let diff = _mm512_sub_epi16(clipped, old_g);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(c) as usize) as *mut __m512i;
                    _mm512_store_si512(rp, _mm512_add_epi16(_mm512_load_si512(rp), diff));
                    if COMMIT {
                        _mm512_store_si512(pre_ptr, v);
                        *last_center.get_unchecked_mut(c) = center;
                        *last_keys.get_unchecked_mut(c) = cur_k;
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn gmn4_mask_avx2<const COMMIT: bool>(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        mask: &[u64; BS_WORDS],
        out_regions: Option<&mut [Line; 9]>,
    ) {
        use std::arch::x86_64::*;
        let regions = match out_regions {
            Some(r) => r,
            None => &mut self.region_i16[p],
        };
        let pre = &mut self.pre[p];
        let last_center = &mut self.last_center[p];
        let last_keys = &mut self.last_keys[p];
        let sh0 = (p * 16) as u32;
        let sh1 = ((1 - p) * 16) as u32;
        let e_ptr = net.e.as_ptr();
        let zero = _mm256_setzero_si256();
        let qv = _mm256_set1_epi16(Q as i16);
        let b0 = _mm256_loadu_si256(net.cell_bias.as_ptr() as *const __m256i);
        let b1 = _mm256_loadu_si256(net.cell_bias.as_ptr().add(16) as *const __m256i);
        let p_stone = (p + 1) as u8;
        let op_stone = (2 - p) as u8;

        for w in 0..BS_WORDS {
            let mut bits = *mask.get_unchecked(w);
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let c = (w << 6) | b;
                crate::stat!(crate::stats::DIRTY, 1);

                let center = *cells.get_unchecked(c);
                let cur_k = *keys.get_unchecked(c);
                let old_center = *last_center.get_unchecked(c);
                let old_k = *last_keys.get_unchecked(c);

                if center == old_center {
                    if cur_k == old_k {
                        crate::stat!(crate::stats::DIRTY_SAME, 1);
                        continue;
                    }
                    let rel0 = if center == 0 { 0 } else if center == p_stone { 1 } else { 2 };
                    let rel1 = if center == 0 { 0 } else if center == op_stone { 1 } else { 2 };
                    let base0 = rel0 * SIDE * SIDE;
                    let base1 = VIEW_ROWS + rel1 * SIDE * SIDE;
                    let (mut d0, mut d1) = (zero, zero);
                    let mut changed = false;
                    for d in 0..4 {
                        let ck = cur_k[d];
                        let ok = old_k[d];
                        if ck != ok {
                            let cpack = view_pack(ck);
                            let opack = view_pack(ok);
                            let nv0 = ((cpack >> sh0) & 0xFFFF) as usize;
                            let ov0 = ((opack >> sh0) & 0xFFFF) as usize;
                            if nv0 != ov0 {
                                let np = e_ptr.add(base0 + nv0) as *const __m256i;
                                let op = e_ptr.add(base0 + ov0) as *const __m256i;
                                d0 = _mm256_add_epi16(d0, _mm256_sub_epi16(_mm256_load_si256(np), _mm256_load_si256(op)));
                                d1 = _mm256_add_epi16(d1, _mm256_sub_epi16(_mm256_load_si256(np.add(1)), _mm256_load_si256(op.add(1))));
                                changed = true;
                            }
                            let nv1 = ((cpack >> sh1) & 0xFFFF) as usize;
                            let ov1 = ((opack >> sh1) & 0xFFFF) as usize;
                            if nv1 != ov1 {
                                let np = e_ptr.add(base1 + nv1) as *const __m256i;
                                let op = e_ptr.add(base1 + ov1) as *const __m256i;
                                d0 = _mm256_add_epi16(d0, _mm256_sub_epi16(_mm256_load_si256(np), _mm256_load_si256(op)));
                                d1 = _mm256_add_epi16(d1, _mm256_sub_epi16(_mm256_load_si256(np.add(1)), _mm256_load_si256(op.add(1))));
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        if COMMIT {
                            *last_keys.get_unchecked_mut(c) = cur_k;
                        }
                        continue;
                    }
                    let pre_ptr = pre.as_mut_ptr().add(c) as *mut __m256i;
                    let op0 = _mm256_load_si256(pre_ptr);
                    let op1 = _mm256_load_si256(pre_ptr.add(1));
                    let og0 = _mm256_min_epi16(_mm256_max_epi16(op0, zero), qv);
                    let og1 = _mm256_min_epi16(_mm256_max_epi16(op1, zero), qv);
                    let v0 = _mm256_add_epi16(op0, d0);
                    let v1 = _mm256_add_epi16(op1, d1);
                    let c0 = _mm256_min_epi16(_mm256_max_epi16(v0, zero), qv);
                    let c1 = _mm256_min_epi16(_mm256_max_epi16(v1, zero), qv);
                    let df0 = _mm256_sub_epi16(c0, og0);
                    let df1 = _mm256_sub_epi16(c1, og1);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(c) as usize) as *mut __m256i;
                    _mm256_store_si256(rp, _mm256_add_epi16(_mm256_load_si256(rp), df0));
                    _mm256_store_si256(rp.add(1), _mm256_add_epi16(_mm256_load_si256(rp.add(1)), df1));
                    if COMMIT {
                        _mm256_store_si256(pre_ptr, v0);
                        _mm256_store_si256(pre_ptr.add(1), v1);
                        *last_keys.get_unchecked_mut(c) = cur_k;
                    }
                } else {
                    let rel0 = if center == 0 { 0 } else if center == p_stone { 1 } else { 2 };
                    let rel1 = if center == 0 { 0 } else if center == op_stone { 1 } else { 2 };
                    let base0 = rel0 * SIDE * SIDE;
                    let base1 = VIEW_ROWS + rel1 * SIDE * SIDE;
                    let mut v0 = b0;
                    let mut v1 = b1;
                    for d in 0..4 {
                        let pack = view_pack(cur_k[d]);
                        let p0 = e_ptr.add(base0 + ((pack >> sh0) & 0xFFFF) as usize) as *const __m256i;
                        let p1 = e_ptr.add(base1 + ((pack >> sh1) & 0xFFFF) as usize) as *const __m256i;
                        v0 = _mm256_add_epi16(v0, _mm256_add_epi16(_mm256_load_si256(p0), _mm256_load_si256(p1)));
                        v1 = _mm256_add_epi16(
                            v1,
                            _mm256_add_epi16(_mm256_load_si256(p0.add(1)), _mm256_load_si256(p1.add(1))),
                        );
                    }
                    let c0 = _mm256_min_epi16(_mm256_max_epi16(v0, zero), qv);
                    let c1 = _mm256_min_epi16(_mm256_max_epi16(v1, zero), qv);
                    let pre_ptr = pre.as_mut_ptr().add(c) as *mut __m256i;
                    let og0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(pre_ptr), zero), qv);
                    let og1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(pre_ptr.add(1)), zero), qv);
                    let df0 = _mm256_sub_epi16(c0, og0);
                    let df1 = _mm256_sub_epi16(c1, og1);
                    let rp = regions.as_mut_ptr().add(*REGION_LUT.get_unchecked(c) as usize) as *mut __m256i;
                    _mm256_store_si256(rp, _mm256_add_epi16(_mm256_load_si256(rp), df0));
                    _mm256_store_si256(rp.add(1), _mm256_add_epi16(_mm256_load_si256(rp.add(1)), df1));
                    if COMMIT {
                        _mm256_store_si256(pre_ptr, v0);
                        _mm256_store_si256(pre_ptr.add(1), v1);
                        *last_center.get_unchecked_mut(c) = center;
                        *last_keys.get_unchecked_mut(c) = cur_k;
                    }
                }
            }
        }
    }

    fn gmn4_mask_scalar<const COMMIT: bool>(
        &mut self,
        net: &Net,
        p: usize,
        cells: &[u8],
        keys: &[[u16; 4]],
        mask: &[u64; BS_WORDS],
        out_regions: Option<&mut [Line; 9]>,
    ) {
        let regions = match out_regions {
            Some(r) => r,
            None => &mut self.region_i16[p],
        };
        let pre = &mut self.pre[p];
        let last_center = &mut self.last_center[p];
        let last_keys = &mut self.last_keys[p];
        for w in 0..BS_WORDS {
            let mut bits = mask[w];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let c = (w << 6) | b;
                let center = cells[c];
                let cur_k = keys[c];
                if center == last_center[c] && cur_k == last_keys[c] {
                    continue;
                }
                let v = net.cell_vector(p, center, &cur_k);
                let old_pre = &pre[c].0;
                let reg = &mut regions[REGION_LUT[c] as usize].0;
                for i in 0..D {
                    reg[i] = reg[i].wrapping_add(crelu(v[i]).wrapping_sub(crelu(old_pre[i])));
                }
                if COMMIT {
                    pre[c] = Line(v);
                    last_center[c] = center;
                    last_keys[c] = cur_k;
                }
            }
        }
    }

    /// Pooled vector of perspective `p`, bringing the dirty cells up to date
    /// from the board's `cells` and `keys`.
    pub fn pool(&mut self, net: &Net, p: usize, cells: &[u8], keys: &[[u16; 4]]) -> &Pools {
        self.flush_pending(p);
        if net.k > 0 && net.narrow {
            let mask = self.dirty[p];
            self.dirty[p] = [0u64; BS_WORDS];
            if mask.iter().any(|&w| w != 0) {
                self.commit_gmn4_mask(net, p, cells, keys, &mask);
            }
            for r in 0..9 {
                for i in 0..D {
                    self.pool[p].region[r][i] = self.region_i16[p][r].0[i] as i32;
                }
            }
            return &self.pool[p];
        }
        #[cfg(target_arch = "x86_64")]
        if net.avx2 {
            // SAFETY: AVX2 detected in Net::new.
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
        self.flush_pending(p);
        let mask = self.dirty[p];
        self.dirty[p] = [0u64; BS_WORDS];
        let pools = &mut self.pool[p];
        let regions = net.k > 0;
        for w in 0..BS_WORDS {
            let mut bits = mask[w];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let c = (w << 6) | b;
                crate::stat!(crate::stats::DIRTY, 1);
                if cells[c] == self.last_center[p][c] && keys[c] == self.last_keys[p][c] {
                    crate::stat!(crate::stats::DIRTY_SAME, 1);
                    continue;
                }
                let old_pre = self.pre[p][c].0;
                let mut v = net.cell_vector(p, cells[c], &keys[c]);
                self.pre[p][c] = Line(v);
                self.last_center[p][c] = cells[c];
                self.last_keys[p][c] = keys[c];
                for x in v.iter_mut() {
                    *x = crelu(*x);
                }
                if regions {
                    let reg = &mut pools.region[REGION_LUT[c] as usize];
                    for i in 0..D {
                        reg[i] += (v[i] - crelu(old_pre[i])) as i32;
                    }
                    let reg16 = &mut self.region_i16[p][REGION_LUT[c] as usize].0;
                    for i in 0..D {
                        reg16[i] = reg16[i].wrapping_add(v[i].wrapping_sub(crelu(old_pre[i])));
                    }
                } else {
                    for i in 0..D {
                        pools.global[i] += (v[i] - crelu(old_pre[i])) as i32;
                    }
                }
            }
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
        // The fast path: rows added in i16 lanes, GMN4 3x3 region pooling (K=16).
        assert!(net.narrow);
        assert_eq!(net.k, 16);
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

    /// For GMN4 (region pooling), the AVX2+FMA head agrees with the portable
    /// head to floating-point rounding (FMA vs mul+add), and incremental
    /// updates match a fresh board computation.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gmn4_fma_matches_portable() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let mut r = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        for k in [8usize, 16] {
            let h = 64usize;
            let e = (0..ROWS * D).map(|_| (next() % 129) as i16 - 64).collect();
            let mut cell_bias = [0i16; D];
            for v in cell_bias.iter_mut() {
                *v = (next() % 129) as i16 - 64;
            }
            let mut f = |n: usize| (0..n).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>();
            let n_in = D + 9 * k + CAPS;
            let rw = f(3 * D * k);
            let rb = f(3 * k);
            let w1 = f(h * n_in);
            let b1 = f(h);
            let w2 = f(h);
            let b2 = f(1)[0];
            let mut net = Net::new(e, cell_bias, h, transpose(&w1, h, n_in), b1, w2, b2, 1850.0);
            net.rw_al = aligned_f32s(&rw);
            net.rb_al = aligned_f32s(&rb);
            (net.k, net.rw, net.rb) = (k, rw, rb);
            for b in random_boards(97 + k as u64, 8) {
                let keys: Vec<[u16; 4]> = (0..SIZE).map(|c| std::array::from_fn(|d| b.key(c as Pos, d))).collect();
                let mut acc = Acc::new(SIZE);
                for c in all_positions() {
                    acc.mark(c as usize);
                }
                let mut plain = acc.clone();
                for p in 0..2 {
                    unsafe { acc.refresh_avx2(&net, p, &b.cells, &keys) };
                    plain.refresh(&net, p, &b.cells, &keys);
                    assert_eq!(acc.pool[p], plain.pool[p]);
                    let (own, opp) = (b.captures[p], b.captures[1 - p]);
                    let fast = unsafe { net.head_gmn4_fma(&acc.pool[p], own, opp) };
                    let slow = net.head_impl(&plain.pool[p], own, opp);
                    assert!((fast - slow).abs() < 1e-4, "k={k} fast={fast} slow={slow}");
                }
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

    /// Portable and runtime logits of `net` for both perspectives of each
    /// board, from accumulators built from scratch.
    fn logits(net: &Net, boards: &[Board]) -> (Vec<u32>, Vec<f32>) {
        let (mut portable, mut runtime) = (Vec::new(), Vec::new());
        for b in boards {
            let keys: Vec<[u16; 4]> = (0..SIZE).map(|c| std::array::from_fn(|d| b.key(c as Pos, d))).collect();
            let mut acc = Acc::new(SIZE);
            for c in all_positions() {
                acc.mark(c as usize);
            }
            for p in 0..2 {
                let pool = *acc.pool(net, p, &b.cells, &keys);
                let (own, opp) = (b.captures[p], b.captures[1 - p]);
                portable.push(net.head_impl(&pool, own, opp).to_bits());
                runtime.push(net.head(&pool, own, opp));
            }
        }
        (portable, runtime)
    }

    /// Portable logits of the built-in GMN4 network (`nn-r2-k16-a08.bin`) for
    /// both perspectives of `random_boards(0x5EED_1B, 48)`, as f32 bits: the
    /// portable head must match bit for bit, and the AVX2+FMA head within 1e-4.
    const BUILT_IN_LOGITS: [u32; 96] = [
        0xbea69087, 0x4080af82, 0xbf04b8dc, 0x4068d549, 0xbf7f70c7, 0xbb78ae00, 0x3da70858, 0x4028f0de,
        0x40b640a5, 0xbf744603, 0xbf5fb9de, 0x404326fe, 0xbfaee6af, 0x40038179, 0x3f087c22, 0x3fed5d42,
        0x3e5ae9fa, 0x3f986e68, 0x400f4a7f, 0x3fe3817d, 0x3e2d8c2a, 0x40394a65, 0x4095d914, 0xc0563bec,
        0x3f8673f7, 0x3f6e7ece, 0x40748063, 0xbf7ea6de, 0xbf9a2eb4, 0x40a29949, 0x3f3e3390, 0x4057bf89,
        0x3f1c48aa, 0x3ff0d549, 0x40186a85, 0x405ce56f, 0xbf5bbea9, 0x400b0f99, 0x40174a08, 0xbd61fe94,
        0x40178f31, 0x3f573919, 0x4013f951, 0xbde8d16c, 0x4056243c, 0xbfdcae99, 0xbf1d950e, 0x407c4c23,
        0x40b150c4, 0xc033299e, 0x3f883f73, 0x3fc1f502, 0xbe985f93, 0x40957c7e, 0x403d780a, 0xbfc020d3,
        0x4006430a, 0x40154525, 0x4086d1cc, 0xc06e1260, 0x3facdd0a, 0x3fffa722, 0x3fc0a012, 0x3ffa80b5,
        0x3e843857, 0x3fe65fac, 0x3f9332eb, 0x3fe3dfd2, 0x4039ba74, 0xc01503a0, 0xbe2add2b, 0x4045cd2e,
        0x3e691941, 0x3ff20eb9, 0x3f823640, 0xbf6518d7, 0x3f9c6b66, 0x3f9be131, 0x3fcb5ff0, 0x3fdc15fb,
        0x3fb8bfe8, 0x3fa6fac3, 0x3f8eaf1f, 0xbfb1cffe, 0x4083c0d9, 0xbf423dfa, 0x40370e08, 0x3f90294c,
        0x3f9497fb, 0x405a4223, 0x3ff6bfe4, 0x3f40aa4a, 0x408fafc7, 0xbfa811e7, 0x3e4b31ba, 0x40556efa,
    ];

    #[test]
    fn built_in_logits_are_exact() {
        let net = Net::parse(EMBEDDED).unwrap();
        let boards = random_boards(0x5EED_1B, 48);
        assert!(boards.iter().filter(|b| b.captures.iter().any(|&c| c > 0)).count() >= 5, "want captures");
        let (got, runtime) = logits(&net, &boards);
        if std::env::var("PRINT_LOGITS").is_ok() {
            for chunk in got.chunks(8) {
                println!("        {}", chunk.iter().map(|v| format!("{v:#010x},")).collect::<Vec<_>>().join(" "));
            }
        }
        assert_eq!(got, BUILT_IN_LOGITS);
        for (i, (&exp_bits, &rt)) in BUILT_IN_LOGITS.iter().zip(&runtime).enumerate() {
            let exp = f32::from_bits(exp_bits);
            assert!((rt - exp).abs() < 1e-4, "logit {i}: runtime {rt} vs portable {exp}");
        }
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

    /// `STAR_MASKS` covers every playable cell within distance 4 along the 4
    /// lines (and no others), and `Acc::logit` with `is_leaf = true` matches a
    /// fresh computation over random moves, captures, sibling leaves and undos.
    #[test]
    fn star_masks_and_leaf_logit_match_fresh() {
        let mut playable = [false; SIZE];
        for p in all_positions() {
            playable[p as usize] = true;
        }
        for s in all_positions() {
            let s = s as usize;
            let mut want = [0u64; BS_WORDS];
            want[s >> 6] |= 1u64 << (s & 63);
            for d in 0..4 {
                for k in -4isize..=4 {
                    if k != 0 {
                        let c = (s as isize + k * DIR[d]) as usize;
                        if playable[c] {
                            want[c >> 6] |= 1u64 << (c & 63);
                        }
                    }
                }
            }
            let mut got = [0u64; BS_WORDS];
            Acc::or_star(&mut got, s);
            assert_eq!(got, want, "STAR_MASKS mismatch for cell {s}");
        }

        let net = Model::Mix(Net::parse(EMBEDDED).unwrap());
        let mut b = Board::new(Rules::SUBJECT);
        b.nn = Some(net.new_state(&b.cells));
        let mut r = 0xCAFE_BABE_1234_5679u64;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let mut checked = 0;
        for step in 0..1500 {
            if b.ply() > 0 && (next() % 4 == 0 || b.ply() > 80) {
                b.unmake();
            } else {
                let p = pos(4 + (next() >> 8) as usize % 11, 4 + (next() >> 20) as usize % 11);
                if b.at(p) != EMPTY || !b.is_legal(p, b.side) {
                    continue;
                }
                if b.make(p) != Status::Ongoing {
                    b.unmake();
                    continue;
                }
                // Simulate leaf sibling probes (make -> leaf eval -> unmake).
                if step % 3 == 0 {
                    for _ in 0..4 {
                        let m = pos(4 + (next() >> 8) as usize % 11, 4 + (next() >> 20) as usize % 11);
                        if b.at(m) != EMPTY || !b.is_legal(m, b.side) {
                            continue;
                        }
                        if b.make(m) == Status::Ongoing {
                            let side = b.side as usize;
                            let got = b.nn_logit_with_leaf(&net, side, true).unwrap();
                            let mut fresh = b.clone();
                            fresh.nn = Some(net.new_state(&fresh.cells));
                            let exp = fresh.nn_logit_with_leaf(&net, side, false).unwrap();
                            assert_eq!(got.to_bits(), exp.to_bits(), "leaf mismatch at step {step}");
                            checked += 1;
                        }
                        b.unmake();
                    }
                }
            }
            if step % 9 == 0 {
                let side = b.side as usize;
                let got = b.nn_logit_with_leaf(&net, side, false).unwrap();
                let mut fresh = b.clone();
                fresh.nn = Some(net.new_state(&fresh.cells));
                let exp = fresh.nn_logit_with_leaf(&net, side, false).unwrap();
                assert_eq!(got.to_bits(), exp.to_bits(), "interior mismatch at step {step}");
                checked += 1;
            }
        }
        assert!(checked > 200);
    }
}

#[cfg(test)]
mod head_speed {
    use super::*;

    /// `GOMOKU_NN=net.bin cargo test --release head_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn head_speed() {
        let path = std::env::var("GOMOKU_NN").unwrap();
        let net = Net::parse(&std::fs::read(path).unwrap()).unwrap();
        let mut p = Pools::default();
        for i in 0..D {
            p.global[i] = (i as i32 * 37) % 900;
            for r in 0..9 {
                p.region[r][i] = ((i + r) as i32 * 53) % 400;
            }
        }
        let t = std::time::Instant::now();
        let mut s = 0.0;
        for n in 0..1_000_000 {
            p.global[n % D] ^= 1;
            s += net.head(std::hint::black_box(&p), 1, 2);
        }
        println!("head {:.0} ns ({s})", t.elapsed().as_nanos() as f64 / 1e6);
    }
}
