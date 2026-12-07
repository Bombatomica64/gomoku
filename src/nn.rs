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
//!    three...) are seen. Call the clipped vector `g[c]`.
//! 3. Optional spatial mix: `m[c] = clip(sum over the 3x3 neighbours n of c of
//!    w[n - c] * g[n] + b)`, a depthwise 3x3 convolution (per lane, cells off
//!    the board count as 0). It lets a cell see the shapes next to it (two
//!    threats sharing a stone, a capture that breaks a line). Without the mix,
//!    `m[c] = g[c]`. In fixed point each product is rounded to `1 / Q` and the
//!    sum stays in i16 (`mix_product`), so 16 lanes go through one AVX2
//!    multiply.
//! 4. The cell vectors `m[c]` are summed over the board (divided by 32),
//!    concatenated with the captured-pair counts, and go through a small MLP
//!    to a single logit.
//!    `eval = logit * scale`, on the same scale as the hand-written evaluation.
//! 5. Optional policy head, for move ordering: the logit of playing the empty
//!    cell `c` is `dot(wp, m[c]) + bp`, from the side to move's vectors. It
//!    reads the same per-cell vector the value head pools, so it costs one dot
//!    product per candidate on top of an accumulator that is already up to
//!    date, and with the mix it sees the neighbourhood too.
//!
//! Everything is from the point of view of one player ("own" stones): the board
//! keeps one accumulator per perspective and the search reads the one of the
//! side to move. A move changes the line keys of at most 32 cells plus the
//! content of the cell itself; those cells are recomputed lazily, only for the
//! perspective an evaluation asks for, and with the mix the 3x3 neighbourhoods
//! of the cells whose `g` changed are recomputed too.
//!
//! Weights are integers for the table and the mix (`Q` = 1.0 for values,
//! `MIX_ONE` = 1.0 for mix weights) and floats for the MLP and the
//! policy head. Lanes are `i16`, laid out for SIMD (AVX2 when the CPU has it;
//! the crate itself targets baseline x86-64). The network shipped in
//! `nets/small-nn.bin` is built into the executable; the `GOMOKU_NN`
//! environment variable names another file to use instead.
//!
//! File formats (little endian). Narrower files (`d < D`) are zero-padded:
//! the extra table columns, biases and first-layer inputs are 0, so the extra
//! lanes stay at 0 and the logit is exactly that of the narrow network.
//!
//! - GMN2: b"GMN2", u32 d, u32 H, f32 scale, i16[ROWS*d] table, i16[d] cell
//!   bias, f32[H*(d+10)] w1 (row-major, input `j` of hidden unit `k` at
//!   `k*(d+10)+j`), f32[H] b1, f32[H] w2, f32 b2.
//! - GMN3: b"GMN3", u32 d, u32 H, f32 scale, u32 flags (bit 0 mix, bit 1
//!   policy), i16[ROWS*d] table, i16[d] cell bias; with the mix i16[9*d] mix
//!   weights (neighbour `(dy, dx)` at `((dy+1)*3 + dx+1)*d`, 1.0 = 512) and
//!   i16[d] mix bias (1.0 = Q); f32 w1, b1, w2, b2 as in GMN2; with the policy
//!   f32[d] wp and f32 bp.

use crate::board::W;
use crate::pattern::WALL;
use std::sync::OnceLock;

/// Lanes of a cell vector.
pub const D: usize = 64;
/// Fixed-point scale of the table and of all cell vectors: 1.0 == Q.
pub const Q: i32 = 256;
/// Fixed-point scale of the mix weights: 1.0 == MIX_ONE.
const MIX_ONE: i32 = 512;
/// Possible views of one side of a line (see `side_view`).
const SIDE: usize = 46;
/// Rows per view table: cell content (3) x left view x right view.
const VIEW_ROWS: usize = 3 * SIDE * SIDE;
const ROWS: usize = 2 * VIEW_ROWS;
const CAPS: usize = 10;
/// Largest hidden layer a file may ask for.
const MAX_H: usize = 256;
/// The cell vectors are summed and divided by this (not by 361: a threat
/// lives on a handful of cells, and averaging over the whole board would make
/// its signal tiny compared with the capture inputs).
const POOL_DIV: f32 = 32.0;
const FLAG_MIX: u32 = 1;
const FLAG_POLICY: u32 = 2;
/// Offsets of the 3x3 neighbours in the padded board, in mix-weight order
/// `(dy + 1) * 3 + (dx + 1)`.
const MIX_OFFSETS: [isize; 9] = {
    let w = W as isize;
    [-w - 1, -w, -w + 1, -1, 0, 1, w - 1, w, w + 1]
};

/// One vector of `D` fixed-point lanes.
pub type Lanes = [i16; D];

pub struct Net {
    /// ROWS x D, fixed point: the own-view table, then the opponent-view table.
    e: Vec<i16>,
    /// `view[c][key]`: view of a line key by the player with stone code `c + 1`.
    view: &'static [Vec<u16>; 2],
    cell_bias: Lanes,
    /// No partial sum of a cell vector can leave the i16 range (checked when
    /// loading), so the rows are added in i16 lanes; otherwise in i32 lanes,
    /// saturated at the end.
    narrow: bool,
    mix: Option<Box<Mix>>,
    policy: Option<Policy>,
    h: usize,
    /// First layer, transposed: (D + CAPS) x h, so the hidden layer is a sum of rows.
    w1t: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
    pub scale: f32,
}

/// The depthwise 3x3 spatial mix.
struct Mix {
    /// Weights per neighbour (`MIX_OFFSETS` order) and lane, 1.0 == MIX_ONE.
    w: [Lanes; 9],
    /// Bias per lane, 1.0 == Q.
    b: Lanes,
}

/// The per-cell policy head.
struct Policy {
    w: [f32; D],
    b: f32,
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

/// The built-in network, whatever `GOMOKU_NN` says (tests).
#[cfg(test)]
pub(crate) fn built_in() -> &'static Net {
    static B: OnceLock<Net> = OnceLock::new();
    B.get_or_init(|| Net::parse(EMBEDDED).expect("nets/small-nn.bin"))
}

static ALT: OnceLock<Option<Net>> = OnceLock::new();

/// A second network from `GOMOKU_NN_ALT`, for arena matches between two
/// networks (`nnalt=1`).
pub fn alt_net() -> Option<&'static Net> {
    ALT.get_or_init(|| {
        let path = std::env::var("GOMOKU_NN_ALT").map_err(|_| eprintln!("nnalt=1 needs GOMOKU_NN_ALT")).ok()?;
        std::fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|b| Net::parse(&b))
            .map_err(|e| eprintln!("GOMOKU_NN_ALT={path}: {e}"))
            .ok()
    })
    .as_ref()
}

/// The built-in (or `GOMOKU_NN`) network, or the alternate one.
pub fn net_for(alt: bool) -> Option<&'static Net> {
    if alt { alt_net() } else { net() }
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

/// Sequential little-endian reader over a network file.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let s = self.b.get(self.at..self.at + n).ok_or("file too short")?;
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        Ok(self.take(4 * n)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn i16s(&mut self, n: usize) -> Result<Vec<i16>, String> {
        Ok(self.take(2 * n)?.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
    }
    /// `d` values, zero-padded to `D` lanes.
    fn lanes(&mut self, d: usize) -> Result<Lanes, String> {
        let mut out = [0; D];
        out[..d].copy_from_slice(&self.i16s(d)?);
        Ok(out)
    }
}

/// Pseudo-random numbers for test networks.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform integer in `[-r, r]`.
    fn int(&mut self, r: i64) -> i64 {
        (self.next() % (2 * r as u64 + 1)) as i64 - r
    }
    /// Uniform float in `[-1, 1]`.
    fn float(&mut self) -> f32 {
        self.int(1000) as f32 / 1000.0
    }
}

impl Net {
    /// A network with small pseudo-random weights (tests, benchmarks), with or
    /// without the spatial mix and the policy head.
    pub fn random(seed: u64, h: usize, mix: bool, policy: bool) -> Net {
        let mut r = XorShift(seed | 1);
        let e = (0..ROWS * D).map(|_| r.int(64) as i16).collect();
        let cell_bias = std::array::from_fn(|_| r.int(64) as i16);
        let w1t = (0..(D + CAPS) * h).map(|_| r.float()).collect();
        let b1 = (0..h).map(|_| r.float()).collect();
        let w2 = (0..h).map(|_| r.float()).collect();
        let b2 = r.float();
        let mix = mix.then(|| {
            // Around the identity: the cell itself near 1.0, its neighbours near 0.
            let w = std::array::from_fn(|o| {
                std::array::from_fn(|_| (r.int(200) + if o == 4 { MIX_ONE as i64 } else { 0 }) as i16)
            });
            Box::new(Mix { w, b: std::array::from_fn(|_| r.int(32) as i16) })
        });
        let policy = policy.then(|| Policy { w: std::array::from_fn(|_| r.float()), b: r.float() });
        let mut net = Net {
            e,
            view: view_tables(),
            cell_bias,
            narrow: false,
            mix,
            policy,
            h,
            w1t,
            b1,
            w2,
            b2,
            scale: 1000.0,
        };
        net.narrow = net.fits_i16();
        net
    }

    /// A GMN2 or GMN3 file (layouts in the module comment).
    pub fn parse(b: &[u8]) -> Result<Net, String> {
        let mut r = Reader { b, at: 0 };
        let flags = match r.take(4)? {
            b"GMN2" => None,
            b"GMN3" => Some(()),
            _ => return Err("bad magic".into()),
        };
        let d = r.u32()? as usize;
        let h = r.u32()? as usize;
        let scale = f32::from_le_bytes(r.take(4)?.try_into().unwrap());
        let flags = match flags {
            Some(()) => r.u32()?,
            None => 0,
        };
        if d == 0 || d > D || h == 0 || h > MAX_H {
            return Err(format!("unsupported shape D={d} H={h}"));
        }
        if flags & !(FLAG_MIX | FLAG_POLICY) != 0 {
            return Err(format!("unknown flags {flags:#x}"));
        }
        let mut e = vec![0i16; ROWS * D];
        for (row, src) in e.chunks_exact_mut(D).zip(r.i16s(ROWS * d)?.chunks_exact(d)) {
            row[..d].copy_from_slice(src);
        }
        let cell_bias = r.lanes(d)?;
        let mix = if flags & FLAG_MIX != 0 {
            let mut w = [[0; D]; 9];
            for wo in w.iter_mut() {
                *wo = r.lanes(d)?;
            }
            let mix = Mix { w, b: r.lanes(d)? };
            if !mix.fits_i16() {
                return Err("mix weights too large for i16 sums".into());
            }
            Some(Box::new(mix))
        } else {
            None
        };
        let w1 = r.f32s(h * (d + CAPS))?;
        let b1 = r.f32s(h)?;
        let w2 = r.f32s(h)?;
        let b2 = r.f32s(1)?[0];
        let policy = if flags & FLAG_POLICY != 0 {
            let mut w = [0.0; D];
            w[..d].copy_from_slice(&r.f32s(d)?);
            Some(Policy { w, b: r.f32s(1)?[0] })
        } else {
            None
        };
        if r.at != b.len() {
            return Err(format!("{} trailing bytes", b.len() - r.at));
        }
        // Transpose w1 to (D + CAPS) x h: inputs 0..d are the cell lanes (the
        // padded lanes D..d keep zero rows), then the capture one-hots.
        let mut w1t = vec![0.0; (D + CAPS) * h];
        for k in 0..h {
            for j in 0..d + CAPS {
                let i = if j < d { j } else { D + j - d };
                w1t[i * h + k] = w1[k * (d + CAPS) + j];
            }
        }
        let mut net = Net { e, view: view_tables(), cell_bias, narrow: false, mix, policy, h, w1t, b1, w2, b2, scale };
        net.narrow = net.fits_i16();
        Ok(net)
    }

    /// Whether every partial sum of a cell vector stays within i16: the bias
    /// plus, for each of the 4 directions, the largest own-view and
    /// opponent-view rows in absolute value.
    fn fits_i16(&self) -> bool {
        let mut bound = [0i64; D];
        for (t, rows) in self.e.chunks_exact(VIEW_ROWS * D).enumerate() {
            let mut max = [0i64; D];
            for row in rows.chunks_exact(D) {
                for i in 0..D {
                    max[i] = max[i].max((row[i] as i64).abs());
                }
            }
            for i in 0..D {
                bound[i] += 4 * max[i] + if t == 0 { (self.cell_bias[i] as i64).abs() } else { 0 };
            }
        }
        bound.iter().all(|&b| b <= i16::MAX as i64)
    }

    pub fn has_mix(&self) -> bool {
        self.mix.is_some()
    }

    pub fn has_policy(&self) -> bool {
        self.policy.is_some()
    }

    /// The same network without its policy head (tests).
    #[cfg(test)]
    pub(crate) fn without_policy(mut self) -> Net {
        self.policy = None;
        self
    }

    #[inline(always)]
    fn row(&self, idx: usize) -> &Lanes {
        self.e[idx * D..idx * D + D].try_into().unwrap()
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
        let rows: [&Lanes; 8] = std::array::from_fn(|j| {
            let (t, who) = if j % 2 == 0 { (0, p) } else { (1, 1 - p) };
            self.row(self.index(t, who, center, keys[j / 2]))
        });
        if self.narrow {
            let mut v = self.cell_bias;
            for r in rows {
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
            for i in 0..D {
                v[i] += r[i] as i32;
            }
        }
        std::array::from_fn(|i| v[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16)
    }

    /// Logit for the side whose pooled vector is `pool`, with `own`/`opp`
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
            // A zero input adds nothing (padded lanes of a narrower network,
            // lanes that are clipped to 0 on every cell).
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

    /// Policy logit of the empty cell `c` for perspective `p` (the side to
    /// move), from an accumulator brought up to date for `p` (`Acc::refresh`).
    /// The network must have a policy head (`has_policy`).
    pub fn cell_policy(&self, acc: &Acc, p: usize, c: usize) -> f32 {
        let pol = self.policy.as_ref().expect("network without a policy head");
        let v = acc.cell(p, c);
        // Eight partial sums, so the dot product vectorises.
        let mut part = [0.0f32; 8];
        for (w, x) in pol.w.chunks_exact(8).zip(v.chunks_exact(8)) {
            for j in 0..8 {
                part[j] += w[j] * x[j] as f32;
            }
        }
        part.iter().sum::<f32>() / Q as f32 + pol.b
    }
}

/// `g * w` in `Q` units, rounded half up, for `g` in `[0, Q]` (`Q` units) and
/// `w` with 1.0 == MIX_ONE: `(g * 64 * w + 2^14) >> 15`, which is x86's
/// `pmulhrsw` (one instruction per 16 lanes in `Mix::apply_avx2`).
#[inline(always)]
fn mix_product(g: i16, w: i16) -> i16 {
    const _: () = assert!(Q * 64 * MIX_ONE == 1 << 23);
    (((g as i32 * 64) * w as i32 + (1 << 14)) >> 15) as i16
}

impl Mix {
    /// Whether no partial sum of `apply` can leave i16: each product is at
    /// most `|w| / 2 + 1` in absolute value (`g <= Q`).
    fn fits_i16(&self) -> bool {
        (0..D).all(|i| {
            let sum: i32 = self.w.iter().map(|w| (w[i] as i32).abs() / 2 + 1).sum();
            sum + (self.b[i] as i32).abs() <= i16::MAX as i32
        })
    }

    /// Mixed vector of cell `c` from the clipped vectors `g` of its 3x3
    /// neighbourhood (cells off the board keep `g = 0`, so they add nothing).
    #[inline(always)]
    fn apply(&self, g: &[Lanes], c: usize) -> Lanes {
        let mut s = [0i16; D];
        for (w, &off) in self.w.iter().zip(&MIX_OFFSETS) {
            let n = &g[(c as isize + off) as usize];
            for i in 0..D {
                // No overflow: checked by `fits_i16` when loading.
                s[i] = s[i].wrapping_add(mix_product(n[i], w[i]));
            }
        }
        std::array::from_fn(|i| (s[i] as i32 + self.b[i] as i32).clamp(0, Q) as i16)
    }

    /// `apply` with AVX2 intrinsics (LLVM does not find `pmulhrsw` itself).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_avx2(&self, g: &[Lanes], c: usize) -> Lanes {
        use std::arch::x86_64::*;
        let load = |v: &Lanes, k: usize| _mm256_loadu_si256(v.as_ptr().add(16 * k) as *const __m256i);
        let mut s = [_mm256_setzero_si256(); D / 16];
        for (w, &off) in self.w.iter().zip(&MIX_OFFSETS) {
            let n = &g[(c as isize + off) as usize];
            for (k, sk) in s.iter_mut().enumerate() {
                let p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(load(n, k)), load(w, k));
                *sk = _mm256_add_epi16(*sk, p);
            }
        }
        let mut out = [0i16; D];
        for (k, sk) in s.iter().enumerate() {
            // s + b fits in i16 (`fits_i16`).
            let v = _mm256_add_epi16(*sk, load(&self.b, k));
            let v = _mm256_min_epi16(_mm256_max_epi16(v, _mm256_setzero_si256()), _mm256_set1_epi16(Q as i16));
            _mm256_storeu_si256(out.as_mut_ptr().add(16 * k) as *mut __m256i, v);
        }
        out
    }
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
/// marks the cells whose content or line keys changed, and `refresh`
/// recomputes those cells (for the perspective asked) when an evaluation
/// needs it.
#[derive(Clone)]
pub struct Acc {
    net: &'static Net,
    /// Clipped vector `g` of each cell, per perspective (0 off the board).
    g: [Vec<Lanes>; 2],
    /// Mixed vector of each cell, per perspective (empty without the mix).
    m: [Vec<Lanes>; 2],
    /// Sum over board cells of the cell vectors (`m`, or `g` without the
    /// mix), per perspective.
    pool: [[i32; D]; 2],
    /// Cells whose `g` is stale, per perspective.
    dirty: [CellSet; 2],
    /// Cells whose `m` is stale, per perspective (filled while refreshing `g`).
    mix_dirty: [CellSet; 2],
}

impl Acc {
    /// Accumulators of `net` for a board of `size` cells, all zero: the board
    /// then marks every playable cell.
    pub fn new(net: &'static Net, size: usize) -> Acc {
        let m_size = if net.mix.is_some() { size } else { 0 };
        Acc {
            net,
            g: [vec![[0; D]; size], vec![[0; D]; size]],
            m: [vec![[0; D]; m_size], vec![[0; D]; m_size]],
            pool: [[0; D]; 2],
            dirty: [CellSet::new(size), CellSet::new(size)],
            mix_dirty: [CellSet::new(size), CellSet::new(size)],
        }
    }

    pub fn net(&self) -> &'static Net {
        self.net
    }

    /// Cell `c` changed (content or a line key).
    #[inline(always)]
    pub fn mark(&mut self, c: usize) {
        self.dirty[0].insert(c);
        self.dirty[1].insert(c);
    }

    /// Pooled vector of perspective `p`, as of the last `refresh(p, ..)`.
    pub fn pool(&self, p: usize) -> &[i32; D] {
        &self.pool[p]
    }

    /// Cell vector of `c` for perspective `p` (what the value head pools and
    /// the policy head reads), as of the last `refresh(p, ..)`.
    pub fn cell(&self, p: usize, c: usize) -> Lanes {
        if self.net.mix.is_some() { self.m[p][c] } else { self.g[p][c] }
    }

    /// Bring perspective `p` up to date from the board's `cells` and `keys`.
    pub fn refresh(&mut self, p: usize, cells: &[u8], keys: &[[u16; 4]]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2.
            return unsafe { self.refresh_avx2(p, cells, keys) };
        }
        self.refresh_impl::<false>(p, cells, keys)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn refresh_avx2(&mut self, p: usize, cells: &[u8], keys: &[[u16; 4]]) {
        self.refresh_impl::<true>(p, cells, keys)
    }

    /// `AVX2`: called from an AVX2 context, the mix may use its intrinsics.
    #[inline(always)]
    fn refresh_impl<const AVX2: bool>(&mut self, p: usize, cells: &[u8], keys: &[[u16; 4]]) {
        let net = self.net;
        let pool = &mut self.pool[p];
        let g = &mut self.g[p];
        while let Some(c) = self.dirty[p].pop() {
            let v = net.cell_vector(p, cells[c], &keys[c]).map(crelu);
            let old = &g[c];
            if net.mix.is_some() {
                // The m of the 3x3 neighbourhood is stale only if g changed.
                let mut changed = 0;
                for i in 0..D {
                    changed |= v[i] ^ old[i];
                }
                if changed != 0 {
                    for off in MIX_OFFSETS {
                        let n = (c as isize + off) as usize;
                        if cells[n] != WALL {
                            self.mix_dirty[p].insert(n);
                        }
                    }
                }
            } else {
                for i in 0..D {
                    pool[i] += (v[i] - old[i]) as i32;
                }
            }
            g[c] = v;
        }
        if let Some(mix) = &net.mix {
            let m = &mut self.m[p];
            while let Some(c) = self.mix_dirty[p].pop() {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: AVX2 is set only from `refresh_avx2`.
                let v = if AVX2 { unsafe { mix.apply_avx2(g, c) } } else { mix.apply(g, c) };
                #[cfg(not(target_arch = "x86_64"))]
                let v = mix.apply(g, c);
                for i in 0..D {
                    pool[i] += (v[i] - m[c][i]) as i32;
                }
                m[c] = v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::*;
    use crate::pattern::EMPTY;

    /// Logits of the built-in network (GMN2, D = 32) for both perspectives of
    /// `random_boards(0x5EED_1B, 48)`, as f32 bits, computed by the D = 32
    /// implementation before the network was widened to D = 64.
    const BUILT_IN_LOGITS: [u32; 96] = [
        0xbf8e4bb2, 0x4085132c, 0xbdb07590, 0x4039d46f, 0x403d3757, 0x3fccf369, 0x3e61851e, 0x3f6a33ce, 0x4032f793,
        0xbf8fca3a, 0x4030367e, 0x404489fd, 0xc005439e, 0x4089c52f, 0x400cc9ef, 0x3fe54f82, 0xc0222303, 0x4091ad3a,
        0x408d8ec2, 0xc019782d, 0xbffcf77a, 0x40879f4e, 0x405095ba, 0x3fb107ca, 0x3fe1105a, 0x400273ee, 0x3f91d907,
        0xbd860298, 0x409296de, 0xc05776e2, 0x3fe2e509, 0x3f857ac0, 0x40591a77, 0xbedbe830, 0x4031aeec, 0x3f8a0a15,
        0x3ec92f44, 0x3ef1841e, 0x406fcf0a, 0xbe0f0e80, 0x3e5768f0, 0x40879c69, 0x401b1a3a, 0x40402075, 0x405f1db7,
        0xbf64642a, 0x406b0c6e, 0xbfb27f70, 0xbecce9fc, 0x4091d774, 0x40399132, 0x3e2d9148, 0xbe3fbfd0, 0x3fa97020,
        0xbf1dccf0, 0x4039a445, 0x40660798, 0xbf9e30aa, 0x407766ba, 0x3f7d744c, 0x3fce9994, 0x3f96bb24, 0x408dbccc,
        0xc0556cde, 0x3ff76362, 0x3e4f7e10, 0x3f4eb656, 0x3f880833, 0x3f8a9b40, 0x3fe04b43, 0x401820df, 0xbd8f5f30,
        0x3f0f6c59, 0x403a0332, 0x4091aad9, 0xc009010b, 0x4036ddb7, 0xbf350d86, 0x3f35fd7d, 0x3f4b891c, 0x3e6141e4,
        0x40112c50, 0x4024e0f0, 0x3d427740, 0x3f8e8bb7, 0x3f9ec229, 0x3f736c06, 0x3ffad320, 0x4090b523, 0xbf9f9fc3,
        0x3ee74776, 0x4040c1f2, 0x3f25cd10, 0x3f38d2ff, 0x3feed129, 0x3faa977b,
    ];

    /// Boards after random legal moves near the centre (captures happen).
    fn random_boards(seed: u64, count: usize) -> Vec<Board> {
        let mut r = XorShift(seed);
        let mut out = Vec::new();
        while out.len() < count {
            let mut b = Board::new(Rules::SUBJECT);
            let plies = 8 + r.next() as usize % 60;
            while b.ply() < plies {
                let p = pos(4 + r.next() as usize % 11, 4 + r.next() as usize % 11);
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

    fn leak(net: Net) -> &'static Net {
        Box::leak(Box::new(net))
    }

    #[test]
    fn built_in_network_loads() {
        let net = built_in();
        assert!(net.narrow && !net.has_mix() && !net.has_policy());
    }

    /// The GMN2 network, zero-padded from D = 32 to 64, gives bit for bit the
    /// logits of the D = 32 implementation.
    #[test]
    fn gmn2_padding_is_exact() {
        let net = built_in();
        let mut got = Vec::new();
        for mut b in random_boards(0x5EED_1B, 48) {
            b.set_nn_net(Some(net));
            for p in 0..2 {
                got.push(b.nn_logit(p).unwrap().to_bits());
            }
        }
        assert_eq!(got, BUILT_IN_LOGITS);
    }

    /// Writes a network in GMN3 (tests of the loader).
    fn gmn3_bytes(net: &Net) -> Vec<u8> {
        let mut out = b"GMN3".to_vec();
        let flags = if net.has_mix() { FLAG_MIX } else { 0 } | if net.has_policy() { FLAG_POLICY } else { 0 };
        for v in [D as u32, net.h as u32] {
            out.extend(v.to_le_bytes());
        }
        out.extend(net.scale.to_le_bytes());
        out.extend(flags.to_le_bytes());
        let i16s = |out: &mut Vec<u8>, v: &[i16]| v.iter().for_each(|x| out.extend(x.to_le_bytes()));
        let f32s = |out: &mut Vec<u8>, v: &[f32]| v.iter().for_each(|x| out.extend(x.to_le_bytes()));
        i16s(&mut out, &net.e);
        i16s(&mut out, &net.cell_bias);
        if let Some(mix) = &net.mix {
            for w in &mix.w {
                i16s(&mut out, w);
            }
            i16s(&mut out, &mix.b);
        }
        let h = net.h;
        let w1: Vec<f32> = (0..h).flat_map(|k| (0..D + CAPS).map(move |i| net.w1t[i * h + k])).collect();
        f32s(&mut out, &w1);
        f32s(&mut out, &net.b1);
        f32s(&mut out, &net.w2);
        f32s(&mut out, &[net.b2]);
        if let Some(pol) = &net.policy {
            f32s(&mut out, &pol.w);
            f32s(&mut out, &[pol.b]);
        }
        out
    }

    #[test]
    fn gmn3_round_trip() {
        for (mix, policy) in [(false, false), (true, false), (false, true), (true, true)] {
            let net = Net::random(7, 16, mix, policy);
            let bytes = gmn3_bytes(&net);
            let back = Net::parse(&bytes).unwrap();
            assert_eq!(gmn3_bytes(&back), bytes);
            assert!(Net::parse(&bytes[..bytes.len() - 1]).is_err());
        }
        // A mix whose i16 sums could overflow is refused.
        let mut net = Net::random(7, 16, true, false);
        let mix = net.mix.as_mut().unwrap();
        (mix.w[0][5], mix.w[1][5]) = (i16::MAX, i16::MAX);
        assert!(Net::parse(&gmn3_bytes(&net)).is_err());
    }

    /// The AVX2 mix computes exactly the portable one, up to the largest
    /// weights the loader accepts.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mix_avx2_matches_portable() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut r = XorShift(77);
        for round in 0..200 {
            // Up to ~7000 in absolute value: 9 * 7000 / 2 stays within i16.
            let big = if round % 2 == 0 { 7000 } else { 600 };
            let mix = Mix {
                w: std::array::from_fn(|_| std::array::from_fn(|_| r.int(big) as i16)),
                b: std::array::from_fn(|_| r.int(Q as i64) as i16),
            };
            assert!(mix.fits_i16());
            let g: Vec<Lanes> = (0..3 * W).map(|_| std::array::from_fn(|_| r.int(Q as i64).abs() as i16)).collect();
            let c = W + 1 + r.next() as usize % (W - 2);
            // SAFETY: AVX2 detected above.
            assert_eq!(unsafe { mix.apply_avx2(&g, c) }, mix.apply(&g, c));
        }
    }

    /// The wide (i32) path computes the same cell vectors as the narrow one.
    #[test]
    fn narrow_and_wide_agree() {
        let net = Net::random(3, 8, false, false);
        assert!(net.narrow);
        let wide = Net { narrow: false, ..Net::random(3, 8, false, false) };
        for b in random_boards(11, 8) {
            for c in all_positions() {
                for p in 0..2 {
                    let keys = std::array::from_fn(|d| b.key(c, d));
                    let cell = b.at(c);
                    assert_eq!(net.cell_vector(p, cell, &keys), wide.cell_vector(p, cell, &keys));
                }
            }
        }
    }

    /// Incremental updates (moves, captures, undo) must match a fresh
    /// computation from the board: pooled vectors, logits and policy logits,
    /// with and without the mix.
    #[test]
    fn incremental_matches_fresh() {
        for mix in [false, true] {
            let net = leak(Net::random(0xC0FFEE, 8, mix, true));
            let mut b = Board::new(Rules::SUBJECT);
            b.set_nn_net(Some(net));
            let mut r = XorShift(0x9E37_79B9_7F4A_7C15);
            let mut checked = 0;
            let mut captured = false;
            for step in 0..3000 {
                let undo = b.ply() > 0 && (r.next() % 5 == 0 || b.ply() > 120);
                if undo {
                    b.unmake();
                } else {
                    let rv = r.next();
                    let p = pos(5 + (rv >> 8) as usize % 9, 5 + (rv >> 20) as usize % 9);
                    if b.at(p) != EMPTY || !b.is_legal(p, b.side) {
                        continue;
                    }
                    if b.make(p) != Status::Ongoing {
                        b.unmake();
                        continue;
                    }
                }
                captured |= b.captures.iter().any(|&c| c > 0);
                // Refresh one perspective only now and then, so the other
                // accumulates several moves of dirty cells.
                if step % 3 == 0 {
                    b.nn_logit(step / 3 % 2);
                }
                if step % 7 == 0 {
                    let mut fresh = b.clone();
                    fresh.set_nn_net(Some(net));
                    for p in 0..2 {
                        assert_eq!(b.nn_logit(p), fresh.nn_logit(p), "logit differs at step {step}");
                        let (inc, new) = (b.nn_acc(p).unwrap().clone(), fresh.nn_acc(p).unwrap());
                        assert_eq!(inc.pool(p), new.pool(p), "pool differs at step {step}");
                        for c in all_positions() {
                            if b.at(c) == EMPTY {
                                let c = c as usize;
                                assert_eq!(inc.cell(p, c), new.cell(p, c));
                                assert_eq!(net.cell_policy(&inc, p, c), net.cell_policy(new, p, c));
                            }
                        }
                    }
                    checked += 1;
                }
            }
            assert!(checked > 100 && captured);
        }
    }

    /// The mix with identity weights (centre 1.0, neighbours and bias 0) is
    /// the network without the mix.
    #[test]
    fn identity_mix_is_no_mix() {
        let plain = leak(Net::random(5, 8, false, true));
        let mut w = [[0; D]; 9];
        w[4] = [MIX_ONE as i16; D];
        let mixed = leak(Net { mix: Some(Box::new(Mix { w, b: [0; D] })), ..Net::random(5, 8, false, true) });
        for mut b in random_boards(99, 8) {
            let mut c = b.clone();
            b.set_nn_net(Some(plain));
            c.set_nn_net(Some(mixed));
            for p in 0..2 {
                assert_eq!(b.nn_logit(p), c.nn_logit(p));
            }
        }
    }
}
