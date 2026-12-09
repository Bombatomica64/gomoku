//! GMN7: Rapfi-style baked line network (experimental, loaded from a file).
//!
//! 1. Every board cell `c` and direction `d` has a line code: the 11 cells
//!    `c + o * DIR[d]`, `o = -5..=5` (the cell itself included), as base-3
//!    digits (0 empty, 1 own stone, 2 opponent stone; the stone at offset `o`
//!    is digit `5 - o`), plus a border part that says how many of the 11 cells
//!    are off the board on each side. This is Rapfi's encoding (`ShapeNum` =
//!    442503 codes, 397488 of them reachable): the border part is the code of
//!    the empty line through that cell, and a stone of relative colour `v`
//!    placed or removed at offset `o` adds or subtracts `v * 3^(5 - o)`.
//! 2. Two baked tables of `D` i16 lanes (`Q` = 1.0): one for the horizontal and
//!    vertical lines, one for the diagonals. The trainer computes each row with
//!    a 1D convolutional net over the 11 cells and evaluates it once on every
//!    reachable code (`tools/nn/train_gmn7.py`).
//! 3. Per cell, the 4 rows plus a bias are summed and clipped to `[0, 1]`. The
//!    clipped vectors are summed per 3x3-grid region (i16 lanes: at most 49
//!    cells of at most `Q` each) and over the board.
//! 4. Head, in f32: global sum / 32 and the 9 region sums / 32, each region
//!    through a `K`-wide layer shared by regions of the same type (corner, edge,
//!    centre) clipped to `[0, 1]`, plus the captured-pair one-hots, then
//!    `H1` (clipped) -> optional `H2` (clipped) -> 1 logit.
//!
//! Incremental update: the board calls `LineAcc::stone` for every stone placed
//! or removed (captured pairs included). It updates the codes of both
//! perspectives (at most 44 per stone) and marks the cells. An evaluation
//! brings the marked cells of the side to move up to date: per changed
//! direction, the old row is subtracted from the kept pre-activation sum and
//! the new one added; the region sums take the difference of the clipped
//! vectors. A cell whose codes went back to what they were (a move and its
//! undo) costs nothing. All integer sums are exact: the loader checks that
//! no cell sum can leave the i16 range.

use std::sync::OnceLock;

use super::CellSet;
use crate::board::{N, PAD, SIZE, W};

/// Number of line codes of one table (Rapfi's `ShapeNum`).
pub const SHAPES: usize = 442_503;
/// Codes that some line on a 19x19 board can have.
pub const REACHABLE: usize = 397_488;
/// Fixed-point scale of the tables: 1.0 == Q.
pub const Q: i32 = 256;
const POOL_DIV: f32 = 32.0;
const CAPS: usize = 10;
const CELLS: usize = N * N;
const MAX_D: usize = 128;
const MAX_K: usize = 64;
const MAX_H1: usize = 512;
const MAX_H2: usize = 256;
const MAX_IN: usize = MAX_D + 9 * MAX_K + CAPS;
/// Type of each of the 9 board regions (row-major 3x3 grid): 0 corner, 1 edge, 2 centre.
const REGION_TYPE: [usize; 9] = [0, 1, 0, 1, 2, 1, 0, 1, 0];
/// Codes of a cell that was never computed.
const INVALID: [u32; 4] = [u32::MAX; 4];
/// Pending stone changes of a perspective are applied once this many pile up.
const PENDING_MAX: usize = 64;
/// Step of each direction in row-major 19x19 indices (same order as `board::DIR`).
const STEP: [isize; 4] = [1, N as isize, N as isize + 1, N as isize - 1];
/// (dx, dy) of each direction.
const DXY: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];

const fn pow3(i: usize) -> u32 {
    let mut p = 1;
    let mut j = 0;
    while j < i {
        p *= 3;
        j += 1;
    }
    p
}

/// Rapfi's code of an empty 11-cell line with `left` cells on the board before
/// the centre (direction `-DIR`) and `right` after it, both capped at 5
/// (`mixcommon.h`, `initIndexTable`).
pub const fn border_code(left: usize, right: usize) -> u32 {
    const HALF: usize = 5;
    const LEN: usize = 11;
    if left == HALF && right == HALF {
        return 0;
    }
    if right == HALF {
        let mut code = 2 * pow3(LEN);
        let left_dist = HALF - left;
        let mut i = 1;
        while i < left_dist {
            code += pow3(LEN - i);
            i += 1;
        }
        return code;
    }
    let mut code = pow3(LEN);
    let left_dist = HALF - left;
    let right_dist = HALF - right;
    let right_twos = if left_dist < right_dist { left_dist } else { right_dist };
    let left_twos = if left_dist < right_dist - 1 { left_dist } else { right_dist - 1 };
    let mut i = 0;
    while i < right_twos {
        code += 2 * pow3(i);
        i += 1;
    }
    i = 0;
    while i < left_twos {
        code += 2 * pow3(LEN - 1 - i);
        i += 1;
    }
    i = right_twos;
    while i + 1 < right_dist {
        code += pow3(i);
        i += 1;
    }
    i = left_twos;
    while i + 1 < left_dist {
        code += pow3(LEN - 1 - i);
        i += 1;
    }
    code
}

/// Per 19x19 cell and direction: cells on the board before and after it on
/// the line (capped at 5), and the border code.
struct Geometry {
    left: [[u8; 4]; CELLS],
    right: [[u8; 4]; CELLS],
    base: [[u32; 4]; CELLS],
    region: [u8; CELLS],
}

fn geometry() -> &'static Geometry {
    static G: OnceLock<Box<Geometry>> = OnceLock::new();
    G.get_or_init(|| {
        let mut g = Box::new(Geometry { left: [[0; 4]; CELLS], right: [[0; 4]; CELLS], base: [[0; 4]; CELLS], region: [0; CELLS] });
        let band = |v: usize| (v >= 6) as u8 + (v >= 13) as u8;
        for y in 0..N {
            for x in 0..N {
                let i = y * N + x;
                g.region[i] = band(y) * 3 + band(x);
                for (d, &(dx, dy)) in DXY.iter().enumerate() {
                    let steps = |sx: isize, sy: isize| {
                        let mut k = 0;
                        while k < 5 {
                            let (nx, ny) = (x as isize + (k + 1) * sx, y as isize + (k + 1) * sy);
                            if nx < 0 || ny < 0 || nx >= N as isize || ny >= N as isize {
                                break;
                            }
                            k += 1;
                        }
                        k as usize
                    };
                    let (l, r) = (steps(-dx, -dy), steps(dx, dy));
                    g.left[i][d] = l as u8;
                    g.right[i][d] = r as u8;
                    g.base[i][d] = border_code(l, r);
                }
            }
        }
        g
    })
}

/// 19x19 index of a padded board index.
#[inline(always)]
fn inner(s: usize) -> usize {
    (s / W - PAD) * N + (s % W - PAD)
}

/// Stone code (0 empty, 1 black, 2 white) as a digit for perspective `p`
/// (0 black, 1 white): 0 empty, 1 own, 2 opponent.
#[inline(always)]
fn rel(code: u8, p: usize) -> i32 {
    match code {
        0 => 0,
        c if c as usize == p + 1 => 1,
        _ => 2,
    }
}

/// Line code of 19x19 cell `i` in direction `d` for perspective `p`, from
/// scratch (`cells` in 19x19 order).
pub fn encode(cells: &[u8], i: usize, d: usize, p: usize) -> u32 {
    let g = geometry();
    let mut code = g.base[i][d];
    for o in -(g.left[i][d] as isize)..=g.right[i][d] as isize {
        let c = cells[(i as isize + o * STEP[d]) as usize];
        code += rel(c, p) as u32 * pow3((5 - o) as usize);
    }
    code
}

/// 64 bytes of i16 lanes on a cache line of their own.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Blk([i16; 32]);

fn blocks(n: usize) -> Vec<Blk> {
    vec![Blk([0; 32]); n.div_ceil(32)]
}

#[inline(always)]
fn lanes(v: &[Blk]) -> &[i16] {
    // SAFETY: `Blk` is 32 i16 with no padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const i16, v.len() * 32) }
}

#[inline(always)]
fn lanes_mut(v: &mut [Blk]) -> &mut [i16] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut i16, v.len() * 32) }
}

#[inline(always)]
fn fixed<const D: usize>(s: &[i16], at: usize) -> &[i16; D] {
    s[at..at + D].try_into().unwrap()
}

#[inline(always)]
fn fixed_mut<const D: usize>(s: &mut [i16], at: usize) -> &mut [i16; D] {
    (&mut s[at..at + D]).try_into().unwrap()
}

pub struct LineNet {
    d: usize,
    k: usize,
    h1: usize,
    h2: usize,
    /// [table (0 horizontal/vertical, 1 diagonals)][code][D].
    table: Vec<Blk>,
    cell_bias: Vec<i16>,
    /// Region layer, transposed to [type][D][K], and biases [type][K].
    rw: Vec<f32>,
    rb: Vec<f32>,
    /// First hidden layer, transposed: (D + 9K + 10) x H1.
    w1t: Vec<f32>,
    b1: Vec<f32>,
    /// Second hidden layer, transposed: H1 x H2 (empty when H2 = 0).
    w2t: Vec<f32>,
    b2: Vec<f32>,
    /// Output layer over the last hidden layer.
    w3: Vec<f32>,
    b3: f32,
    pub scale: f32,
    avx2: bool,
    fma: bool,
}

/// Header: b"GMN7", then u32 D, K, H1, H2, f32 scale, u32 shapes (442503),
/// u32 Q (256). Then, little endian: i16[2][shapes][D] tables (horizontal and
/// vertical, then diagonals), i16[D] cell bias, f32[3][K][D] region weights,
/// f32[3][K] region biases, f32[H1][D+9K+10] w1, f32[H1] b1, (when H2 > 0:
/// f32[H2][H1] w2, f32[H2] b2,) f32[H2 or H1] w3, f32 b3.
pub const MAGIC: &[u8; 4] = b"GMN7";

impl LineNet {
    pub fn d(&self) -> usize {
        self.d
    }

    pub fn parse(b: &[u8]) -> Result<LineNet, String> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = b.get(at..at + n).ok_or("file too short")?;
            at += n;
            Ok(s)
        };
        if take(4)? != MAGIC {
            return Err("bad magic".into());
        }
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize;
        let (d, k, h1, h2) = (u32_(take(4)?), u32_(take(4)?), u32_(take(4)?), u32_(take(4)?));
        let scale = f32::from_le_bytes(take(4)?.try_into().unwrap());
        let (shapes, q) = (u32_(take(4)?), u32_(take(4)?));
        if !matches!(d, 32 | 64 | 128) {
            return Err(format!("GMN7: unsupported D={d} (32, 64 or 128)"));
        }
        if k > MAX_K || k % 8 != 0 || h1 == 0 || h1 > MAX_H1 || h1 % 8 != 0 || h2 > MAX_H2 || h2 % 8 != 0 {
            return Err(format!("GMN7: unsupported K={k} H1={h1} H2={h2} (multiples of 8, K<=64, H1<=512, H2<=256)"));
        }
        if shapes != SHAPES || q != Q as usize {
            return Err(format!("GMN7: shapes {shapes} / Q {q}, expected {SHAPES} / {Q}"));
        }
        let f32s = |s: &[u8]| s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let raw = take(2 * SHAPES * d * 2)?;
        let mut table = blocks(2 * SHAPES * d);
        for (o, c) in lanes_mut(&mut table).iter_mut().zip(raw.chunks_exact(2)) {
            *o = i16::from_le_bytes([c[0], c[1]]);
        }
        let cell_bias = take(d * 2)?.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let rw = f32s(take(3 * k * d * 4)?);
        let rb = f32s(take(3 * k * 4)?);
        let n_in = d + 9 * k + CAPS;
        let w1 = f32s(take(h1 * n_in * 4)?);
        let b1 = f32s(take(h1 * 4)?);
        let (w2, b2) = if h2 > 0 { (f32s(take(h2 * h1 * 4)?), f32s(take(h2 * 4)?)) } else { (Vec::new(), Vec::new()) };
        let w3 = f32s(take(if h2 > 0 { h2 } else { h1 } * 4)?);
        let b3 = f32s(take(4)?)[0];
        if at != b.len() {
            return Err(format!("GMN7: {} trailing bytes", b.len() - at));
        }
        let net = LineNet::new(d, k, h1, h2, table, cell_bias, rw, rb, w1, b1, w2, b2, w3, b3, scale);
        net.check_range()?;
        Ok(net)
    }

    /// Weights in file order (`rw` [type][K][D], `w1` [H1][in], `w2` [H2][H1]).
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: usize,
        k: usize,
        h1: usize,
        h2: usize,
        table: Vec<Blk>,
        cell_bias: Vec<i16>,
        rw: Vec<f32>,
        rb: Vec<f32>,
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        w3: Vec<f32>,
        b3: f32,
        scale: f32,
    ) -> LineNet {
        let mut rwt = vec![0.0; rw.len()];
        for t in 0..3 {
            for j in 0..k {
                for i in 0..d {
                    rwt[(t * d + i) * k + j] = rw[(t * k + j) * d + i];
                }
            }
        }
        let n_in = d + 9 * k + CAPS;
        let w1t = super::transpose(&w1, h1, n_in);
        let w2t = if h2 > 0 { super::transpose(&w2, h2, h1) } else { Vec::new() };
        #[cfg(target_arch = "x86_64")]
        let (avx2, fma) = (is_x86_feature_detected!("avx2"), is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
        #[cfg(not(target_arch = "x86_64"))]
        let (avx2, fma) = (false, false);
        LineNet { d, k, h1, h2, table, cell_bias, rw: rwt, rb, w1t, b1, w2t, b2, w3, b3, scale, avx2, fma }
    }

    /// Every cell sum (bias + 2 rows of each table) must stay within i16, so
    /// that the incremental i16 updates are exact.
    fn check_range(&self) -> Result<(), String> {
        let d = self.d;
        let t = lanes(&self.table);
        let mut bound: Vec<i64> = self.cell_bias.iter().map(|&b| (b as i64).abs()).collect();
        for tab in 0..2 {
            let mut max = vec![0i64; d];
            for row in t[tab * SHAPES * d..(tab + 1) * SHAPES * d].chunks_exact(d) {
                for i in 0..d {
                    max[i] = max[i].max((row[i] as i64).abs());
                }
            }
            for i in 0..d {
                bound[i] += 2 * max[i];
            }
        }
        match bound.iter().position(|&b| b > i16::MAX as i64) {
            Some(i) => Err(format!("GMN7: lane {i} can reach {} (> 32767): re-export with clamping", bound[i])),
            None => Ok(()),
        }
    }

    /// A network with pseudo-random weights (tests, benchmarks).
    pub fn random(seed: u64, d: usize, k: usize, h1: usize, h2: usize) -> LineNet {
        let mut r = seed | 1;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let mut table = blocks(2 * SHAPES * d);
        for v in lanes_mut(&mut table).iter_mut() {
            *v = (next() % 161) as i16 - 80;
        }
        let cell_bias = (0..d).map(|_| (next() % 129) as i16 - 32).collect();
        let mut f = |n: usize, s: f32| (0..n).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * s).collect::<Vec<f32>>();
        let n_in = d + 9 * k + CAPS;
        let rw = f(3 * k * d, 1.0);
        let rb = f(3 * k, 0.5);
        let w1 = f(h1 * n_in, 0.5);
        let b1 = f(h1, 0.5);
        let (w2, b2) = (f(h2 * h1, 0.5), f(h2, 0.5));
        let w3 = f(if h2 > 0 { h2 } else { h1 }, 1.0);
        let b3 = f(1, 1.0)[0];
        LineNet::new(d, k, h1, h2, table, cell_bias, rw, rb, w1, b1, w2, b2, w3, b3, 1850.0)
    }

    /// The file bytes of this network.
    pub fn to_bytes(&self) -> Vec<u8> {
        let (d, k, h1, h2) = (self.d, self.k, self.h1, self.h2);
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for v in [d, k, h1, h2] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.extend_from_slice(&self.scale.to_le_bytes());
        out.extend_from_slice(&(SHAPES as u32).to_le_bytes());
        out.extend_from_slice(&(Q as u32).to_le_bytes());
        for v in &lanes(&self.table)[..2 * SHAPES * d] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.cell_bias {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let mut f = |v: f32| out.extend_from_slice(&v.to_le_bytes());
        for t in 0..3 {
            for j in 0..k {
                for i in 0..d {
                    f(self.rw[(t * d + i) * k + j]);
                }
            }
        }
        self.rb.iter().for_each(|&v| f(v));
        let n_in = d + 9 * k + CAPS;
        for j in 0..h1 {
            for i in 0..n_in {
                f(self.w1t[i * h1 + j]);
            }
        }
        self.b1.iter().for_each(|&v| f(v));
        for j in 0..h2 {
            for i in 0..h1 {
                f(self.w2t[i * h2 + j]);
            }
        }
        self.b2.iter().for_each(|&v| f(v));
        self.w3.iter().for_each(|&v| f(v));
        f(self.b3);
        out
    }

    #[inline(always)]
    fn prefetch<const D: usize>(&self, tab: usize, code: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            let at = (tab * SHAPES + code as usize) * D;
            let t = lanes(&self.table);
            if at + D <= t.len() {
                for line in 0..(D * 2).div_ceil(64) {
                    // SAFETY: in bounds (checked above); prefetching never faults.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                            t.as_ptr().add(at + line * 32) as *const i8,
                        )
                    };
                }
            }
        }
    }

    #[inline(always)]
    fn row<const D: usize>(&self, tab: usize, code: u32) -> &[i16; D] {
        fixed::<D>(lanes(&self.table), (tab * SHAPES + code as usize) * D)
    }

    /// Logit for the side whose region sums (9 x D, see `LineAcc::pools`) are
    /// `pools`, with `own` / `opp` captured pairs.
    pub fn head(&self, pools: &[i16], own: u8, opp: u8) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.fma {
            // SAFETY: the CPU supports AVX2 and FMA.
            return unsafe { self.head_fma(pools, own, opp) };
        }
        self.head_impl::<false>(pools, own, opp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn head_fma(&self, pools: &[i16], own: u8, opp: u8) -> f32 {
        self.head_impl::<true>(pools, own, opp)
    }

    #[inline(always)]
    fn head_impl<const FMA: bool>(&self, pools: &[i16], own: u8, opp: u8) -> f32 {
        #[inline(always)]
        fn madd<const FMA: bool>(a: f32, w: f32, x: f32) -> f32 {
            if FMA {
                w.mul_add(x, a)
            } else {
                a + w * x
            }
        }
        let (d, k, h1, h2) = (self.d, self.k, self.h1, self.h2);
        let norm = 1.0 / (POOL_DIV * Q as f32);
        // Nonzero inputs of the first hidden layer as (row of w1t, value).
        let mut active = [(0u32, 0.0f32); MAX_IN];
        let caps = d + 9 * k;
        active[0] = ((caps + own.min(4) as usize) as u32, 1.0);
        active[1] = ((caps + 5 + opp.min(4) as usize) as u32, 1.0);
        let mut n = 2;
        let mut global = [0i32; MAX_D];
        for r in 0..9 {
            let reg = &pools[r * d..(r + 1) * d];
            for i in 0..d {
                global[i] += reg[i] as i32;
            }
            if k == 0 {
                continue;
            }
            let t = REGION_TYPE[r];
            let mut ybuf = [0.0f32; MAX_K];
            let y = &mut ybuf[..k];
            y.copy_from_slice(&self.rb[t * k..(t + 1) * k]);
            let mut xs = [(0u32, 0.0f32); MAX_D];
            let mut m = 0;
            for i in 0..d {
                if reg[i] != 0 {
                    xs[m] = (i as u32, reg[i] as f32 * norm);
                    m += 1;
                }
            }
            dense::<FMA>(y, &self.rw[t * d * k..(t + 1) * d * k], &xs[..m]);
            for j in 0..k {
                let v = y[j].clamp(0.0, 1.0);
                if v != 0.0 {
                    active[n] = ((d + r * k + j) as u32, v);
                    n += 1;
                }
            }
        }
        for i in 0..d {
            if global[i] != 0 {
                active[n] = (i as u32, global[i] as f32 * norm);
                n += 1;
            }
        }
        let mut a1buf = [0.0f32; MAX_H1];
        let a1 = &mut a1buf[..h1];
        a1.copy_from_slice(&self.b1);
        dense::<FMA>(a1, &self.w1t, &active[..n]);
        for v in a1.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
        let last: &[f32] = if h2 > 0 {
            let mut act2 = [(0u32, 0.0f32); MAX_H1];
            let mut m = 0;
            for (j, &v) in a1.iter().enumerate() {
                if v != 0.0 {
                    act2[m] = (j as u32, v);
                    m += 1;
                }
            }
            let mut a2buf = [0.0f32; MAX_H2];
            a2buf[..h2].copy_from_slice(&self.b2);
            dense::<FMA>(&mut a2buf[..h2], &self.w2t, &act2[..m]);
            let mut out = self.b3;
            for (a, w) in a2buf[..h2].iter().zip(&self.w3) {
                out = madd::<FMA>(out, *w, a.clamp(0.0, 1.0));
            }
            return out;
        } else {
            a1
        };
        let mut out = self.b3;
        for (a, w) in last.iter().zip(&self.w3) {
            out = madd::<FMA>(out, *w, *a);
        }
        out
    }
}

/// `acc += sum over active (row, x) of x * wt[row]` (rows of `acc.len()`),
/// in register tiles of 32 or 8 outputs.
#[inline(always)]
fn dense<const FMA: bool>(acc: &mut [f32], wt: &[f32], active: &[(u32, f32)]) {
    #[inline(always)]
    fn tiles<const T: usize, const FMA: bool>(acc: &mut [f32], wt: &[f32], active: &[(u32, f32)]) {
        let h = acc.len();
        for t0 in (0..h).step_by(T) {
            let mut a: [f32; T] = acc[t0..t0 + T].try_into().unwrap();
            for &(row, x) in active {
                let w: &[f32; T] = wt[row as usize * h + t0..][..T].try_into().unwrap();
                for j in 0..T {
                    a[j] = if FMA { w[j].mul_add(x, a[j]) } else { a[j] + w[j] * x };
                }
            }
            acc[t0..t0 + T].copy_from_slice(&a);
        }
    }
    if acc.len() % 64 == 0 {
        tiles::<64, FMA>(acc, wt, active);
    } else if acc.len() % 32 == 0 {
        tiles::<32, FMA>(acc, wt, active);
    } else if acc.len() % 16 == 0 {
        tiles::<16, FMA>(acc, wt, active);
    } else {
        tiles::<8, FMA>(acc, wt, active);
    }
}

/// Line codes of both perspectives and, per perspective, the lazily updated
/// cell sums and region sums of one board.
#[derive(Clone)]
pub struct LineAcc {
    d: usize,
    /// codes[perspective][cell][direction], current up to the pending stones.
    codes: [Vec<[u32; 4]>; 2],
    /// Stone changes (19x19 cell, old, new) not yet applied to the codes of
    /// each perspective. A change followed by its inverse cancels out, so a
    /// move and its undo with no evaluation in between cost two pushes and
    /// two pops.
    pending: [Vec<(u16, u8, u8)>; 2],
    /// Codes the sum of each cell was last computed from, per perspective.
    last: [Vec<[u32; 4]>; 2],
    /// Pre-activation sum of each cell (CELLS x D), per perspective.
    sums: [Vec<Blk>; 2],
    /// Sums of the clipped cell vectors per region (9 x D), per perspective.
    pools: [Vec<Blk>; 2],
    /// Cells whose codes changed since their last computation, per perspective.
    dirty: [CellSet; 2],
}

impl LineAcc {
    /// Accumulators for a network of width `d` on a board with padded
    /// contents `cells`.
    pub fn new(d: usize, cells: &[u8; SIZE]) -> LineAcc {
        let mut c19 = [0u8; CELLS];
        for y in 0..N {
            for x in 0..N {
                c19[y * N + x] = cells[(y + PAD) * W + x + PAD];
            }
        }
        let codes =
            std::array::from_fn(|p| (0..CELLS).map(|i| std::array::from_fn(|dir| encode(&c19, i, dir, p))).collect());
        let mut acc = LineAcc {
            d,
            codes,
            pending: [Vec::with_capacity(PENDING_MAX), Vec::with_capacity(PENDING_MAX)],
            last: [vec![INVALID; CELLS], vec![INVALID; CELLS]],
            sums: [blocks(CELLS * d), blocks(CELLS * d)],
            pools: [blocks(9 * d), blocks(9 * d)],
            dirty: [CellSet::new(CELLS), CellSet::new(CELLS)],
        };
        for i in 0..CELLS {
            acc.dirty[0].insert(i);
            acc.dirty[1].insert(i);
        }
        acc
    }

    pub fn d(&self) -> usize {
        self.d
    }

    /// Current codes of 19x19 cell `i` for perspective `p` (tests).
    pub fn codes(&mut self, i: usize, p: usize) -> [u32; 4] {
        self.apply(p);
        self.codes[p][i]
    }

    /// The content of padded cell `s` changed from `old` to `new` (stone
    /// codes: 0 empty, 1 black, 2 white). Only queued: see `pending`.
    #[inline(always)]
    pub fn stone(&mut self, s: usize, old: u8, new: u8) {
        let i = inner(s) as u16;
        for p in 0..2 {
            let q = &mut self.pending[p];
            if q.last() == Some(&(i, new, old)) {
                q.pop();
            } else {
                q.push((i, old, new));
                if q.len() >= PENDING_MAX {
                    self.apply(p);
                }
            }
        }
    }

    /// Apply the pending stone changes of perspective `p` to its codes and
    /// mark the cells whose codes changed (at most 44 per stone).
    fn apply(&mut self, p: usize) {
        let g = geometry();
        let codes = &mut self.codes[p];
        let dirty = &mut self.dirty[p];
        for &(i, old, new) in &self.pending[p] {
            let i = i as usize;
            let delta = (rel(new, p) - rel(old, p)) as u32;
            for d in 0..4 {
                let (lo, hi) = (-(g.left[i][d] as isize), g.right[i][d] as isize);
                for dist in lo..=hi {
                    let t = (i as isize + dist * STEP[d]) as usize;
                    codes[t][d] = codes[t][d].wrapping_add(delta.wrapping_mul(pow3((dist + 5) as usize)));
                    dirty.insert(t);
                }
            }
        }
        self.pending[p].clear();
    }

    /// Region sums (9 x D) of perspective `p`, bringing the marked cells up to date.
    pub fn pools(&mut self, net: &LineNet, p: usize) -> &[i16] {
        assert_eq!(net.d, self.d, "GMN7 accumulator built for another network width");
        #[cfg(target_arch = "x86_64")]
        if net.avx2 {
            // SAFETY: the CPU supports AVX2.
            unsafe { self.refresh_avx2(net, p) };
            return &lanes(&self.pools[p])[..9 * self.d];
        }
        self.refresh(net, p);
        &lanes(&self.pools[p])[..9 * self.d]
    }

    /// Logit of perspective `p` with `own` / `opp` captured pairs.
    pub fn logit(&mut self, net: &LineNet, p: usize, own: u8, opp: u8) -> f32 {
        self.pools(net, p);
        net.head(&lanes(&self.pools[p])[..9 * self.d], own, opp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn refresh_avx2(&mut self, net: &LineNet, p: usize) {
        match self.d {
            32 => self.refresh_avx2_d::<32>(net, p),
            64 => self.refresh_avx2_d::<64>(net, p),
            128 => self.refresh_avx2_d::<128>(net, p),
            _ => unreachable!(),
        }
    }

    /// Pops the marked cells of perspective `p` whose codes really changed
    /// into `todo` (returns how many), prefetching their table rows so the
    /// cache misses overlap.
    #[inline(always)]
    fn collect<const D: usize>(&mut self, net: &LineNet, p: usize, todo: &mut [u16; CELLS]) -> usize {
        self.apply(p);
        let mut n = 0;
        while let Some(i) = self.dirty[p].pop() {
            let (cur, old) = (self.codes[p][i], self.last[p][i]);
            if cur == old {
                continue;
            }
            todo[n] = i as u16;
            n += 1;
            for dir in 0..4 {
                if cur[dir] != old[dir] {
                    net.prefetch::<D>(dir >> 1, cur[dir]);
                    if old[dir] != u32::MAX {
                        net.prefetch::<D>(dir >> 1, old[dir]);
                    }
                }
            }
        }
        n
    }

    /// `refresh_d` with explicit AVX2 (16 i16 lanes per register): the same
    /// integer operations, so the same result bit for bit.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn refresh_avx2_d<const D: usize>(&mut self, net: &LineNet, p: usize) {
        use std::arch::x86_64::*;
        let g = geometry();
        let mut todo = [0u16; CELLS];
        let n = self.collect::<D>(net, p, &mut todo);
        let regs = D / 16;
        let zero = _mm256_setzero_si256();
        let q = _mm256_set1_epi16(Q as i16);
        let sums = lanes_mut(&mut self.sums[p]).as_mut_ptr();
        let pools = lanes_mut(&mut self.pools[p]).as_mut_ptr();
        let table = lanes(&net.table);
        let row = |tab: usize, code: u32| -> *const __m256i {
            let at = (tab * SHAPES + code as usize) * D;
            table[at..at + D].as_ptr() as *const __m256i
        };
        for &i in &todo[..n] {
            let i = i as usize;
            let (cur, old) = (self.codes[p][i], self.last[p][i]);
            let sp = sums.add(i * D) as *mut __m256i;
            let pp = pools.add(g.region[i] as usize * D) as *mut __m256i;
            let mut v = [zero; 8];
            let mut before = [zero; 8];
            if old == INVALID {
                let bias = net.cell_bias.as_ptr() as *const __m256i;
                for r in 0..regs {
                    v[r] = _mm256_loadu_si256(bias.add(r));
                }
                for dir in 0..4 {
                    let rp = row(dir >> 1, cur[dir]);
                    for r in 0..regs {
                        v[r] = _mm256_add_epi16(v[r], _mm256_loadu_si256(rp.add(r)));
                    }
                }
            } else {
                for r in 0..regs {
                    v[r] = _mm256_loadu_si256(sp.add(r));
                    before[r] = _mm256_min_epi16(_mm256_max_epi16(v[r], zero), q);
                }
                for dir in 0..4 {
                    if cur[dir] != old[dir] {
                        let (ro, rn) = (row(dir >> 1, old[dir]), row(dir >> 1, cur[dir]));
                        for r in 0..regs {
                            let x = _mm256_sub_epi16(v[r], _mm256_loadu_si256(ro.add(r)));
                            v[r] = _mm256_add_epi16(x, _mm256_loadu_si256(rn.add(r)));
                        }
                    }
                }
            }
            for r in 0..regs {
                _mm256_storeu_si256(sp.add(r), v[r]);
                let after = _mm256_min_epi16(_mm256_max_epi16(v[r], zero), q);
                let pool = _mm256_loadu_si256(pp.add(r));
                _mm256_storeu_si256(pp.add(r), _mm256_add_epi16(pool, _mm256_sub_epi16(after, before[r])));
            }
            self.last[p][i] = cur;
        }
    }

    #[inline(always)]
    fn refresh(&mut self, net: &LineNet, p: usize) {
        match self.d {
            32 => self.refresh_d::<32>(net, p),
            64 => self.refresh_d::<64>(net, p),
            128 => self.refresh_d::<128>(net, p),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn refresh_d<const D: usize>(&mut self, net: &LineNet, p: usize) {
        let g = geometry();
        let mut todo = [0u16; CELLS];
        let n = self.collect::<D>(net, p, &mut todo);
        let sums = lanes_mut(&mut self.sums[p]);
        let pools = lanes_mut(&mut self.pools[p]);
        let q = Q as i16;
        for &i in &todo[..n] {
            let i = i as usize;
            let (cur, old) = (self.codes[p][i], self.last[p][i]);
            let s = fixed_mut::<D>(sums, i * D);
            let mut v = *s;
            let mut before = [0i16; D];
            if old == INVALID {
                v.copy_from_slice(&net.cell_bias);
                for dir in 0..4 {
                    let r = net.row::<D>(dir >> 1, cur[dir]);
                    for j in 0..D {
                        v[j] = v[j].wrapping_add(r[j]);
                    }
                }
            } else {
                for j in 0..D {
                    before[j] = v[j].clamp(0, q);
                }
                for dir in 0..4 {
                    if cur[dir] != old[dir] {
                        let (ro, rn) = (net.row::<D>(dir >> 1, old[dir]), net.row::<D>(dir >> 1, cur[dir]));
                        for j in 0..D {
                            v[j] = v[j].wrapping_sub(ro[j]).wrapping_add(rn[j]);
                        }
                    }
                }
            }
            *s = v;
            let pool = fixed_mut::<D>(pools, g.region[i] as usize * D);
            for j in 0..D {
                pool[j] = pool[j].wrapping_add(v[j].clamp(0, q) - before[j]);
            }
            self.last[p][i] = cur;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::*;
    use crate::pattern::EMPTY;

    fn next(r: &mut u64) -> u64 {
        *r ^= *r << 13;
        *r ^= *r >> 7;
        *r ^= *r << 17;
        *r
    }

    /// Every reachable line (border configuration and on-board digits) has its
    /// own code below `SHAPES`, and there are `REACHABLE` of them.
    #[test]
    fn codes_are_unique_and_dense() {
        let mut seen = vec![false; SHAPES];
        let mut count = 0;
        for left in 0..=5usize {
            for right in 0..=5usize {
                let base = border_code(left, right);
                let free: Vec<usize> = ((5 - left)..=(5 + right)).map(|o| 10 - o).collect();
                let combos = 3usize.pow(free.len() as u32);
                for mut m in 0..combos {
                    let mut code = base;
                    for &digit in &free {
                        code += (m % 3) as u32 * pow3(digit);
                        m /= 3;
                    }
                    assert!((code as usize) < SHAPES);
                    assert!(!seen[code as usize], "code {code} twice");
                    seen[code as usize] = true;
                    count += 1;
                }
            }
        }
        assert_eq!(count, REACHABLE);
        assert!(seen[SHAPES - 1]);
    }

    /// A board's codes, from scratch, in 19x19 order.
    fn fresh_codes(b: &Board) -> [Vec<[u32; 4]>; 2] {
        LineAcc::new(8, &b.cells).codes
    }

    /// Codes of both perspectives with the pending changes applied.
    fn current_codes(acc: &mut LineAcc) -> [Vec<[u32; 4]>; 2] {
        acc.apply(0);
        acc.apply(1);
        acc.codes.clone()
    }

    /// Random legal games with undos: the codes and the lazily updated sums of
    /// a board's accumulator match a fresh computation bit for bit, for both
    /// perspectives, through moves, single and multiple captures and undos.
    #[test]
    fn incremental_matches_fresh() {
        for (seed, d) in [(0xA5A5_1234u64, 32usize), (0x0BAD_F00D, 64), (0x7777_0001, 128)] {
            let net = LineNet::random(seed, d, 16, 32, 16);
            let mut b = Board::new(Rules::SUBJECT);
            b.nn = Some(crate::nn::NnState::Line(Box::new(LineAcc::new(d, &b.cells))));
            let mut r = seed;
            let (mut checked, mut max_caps) = (0, 0);
            for step in 0..4000 {
                let x = next(&mut r);
                let undo = b.ply() > 0 && (x % 5 == 0 || b.ply() > 140);
                if undo {
                    b.unmake();
                } else {
                    // Mostly near the centre (captures), sometimes on the edges.
                    let (cx, cy) = if x % 7 == 0 {
                        ((x >> 8) as usize % N, (x >> 20) as usize % N)
                    } else {
                        (5 + (x >> 8) as usize % 9, 5 + (x >> 20) as usize % 9)
                    };
                    let m = pos(cx, cy);
                    if b.at(m) != EMPTY || !b.is_legal(m, b.side) {
                        continue;
                    }
                    if b.make(m) != Status::Ongoing {
                        b.unmake();
                        continue;
                    }
                    max_caps = max_caps.max(b.last_captures().len());
                }
                let (fc, cells, caps) = (fresh_codes(&b), b.cells, b.captures);
                let Some(crate::nn::NnState::Line(acc)) = b.nn.as_mut() else { unreachable!() };
                if step % 3 == 0 {
                    acc.pools(&net, step / 3 % 2);
                }
                if step % 7 == 0 {
                    assert!(current_codes(acc) == fc, "codes differ at step {step}");
                    let mut fresh = LineAcc::new(d, &cells);
                    for p in 0..2 {
                        let got = acc.pools(&net, p).to_vec();
                        assert_eq!(got, fresh.pools(&net, p).to_vec(), "pools differ at step {step}, d={d}");
                        let (own, opp) = (caps[p], caps[1 - p]);
                        let (l1, l2) = (acc.logit(&net, p, own, opp), fresh.logit(&net, p, own, opp));
                        assert_eq!(l1.to_bits(), l2.to_bits());
                    }
                    checked += 1;
                }
            }
            assert!(checked > 200, "checked {checked}");
            assert!(max_caps >= 2, "want captures, saw at most {max_caps} stones");
        }
    }

    /// Captures of 2, 3 and 4 pairs at once (up to 8 stones removed by one
    /// move), with the codes and sums checked after the move and after its undo.
    #[test]
    fn multi_captures_match_fresh() {
        let net = LineNet::random(99, 32, 8, 16, 0);
        for nrays in 1..=4 {
            let mut b = Board::new(Rules::SUBJECT);
            b.nn = Some(crate::nn::NnState::Line(Box::new(LineAcc::new(32, &b.cells))));
            // Black stones 3 away on `nrays` rays from the centre, White pairs
            // between: Black at the centre captures 2 * nrays stones.
            let (cx, cy) = (9isize, 9isize);
            let rays = [(1, 0), (-1, -1), (0, 1), (1, -1)];
            let mut setup = Vec::new();
            for &(dx, dy) in &rays[..nrays] {
                setup.push((cx + 3 * dx, cy + 3 * dy, BLACK));
                setup.push((cx + dx, cy + dy, WHITE));
                setup.push((cx + 2 * dx, cy + 2 * dy, WHITE));
            }
            // Alternate colours: play setup stones in order Black, White, ... with
            // filler moves far away when the colour does not match.
            let mut fillers = (0..N).flat_map(|x| [(x as isize, 0isize), (x as isize, 18)]).collect::<Vec<_>>().into_iter();
            for &(x, y, c) in &setup {
                while b.side != c {
                    let (fx, fy) = fillers.next().unwrap();
                    assert_eq!(b.make(pos(fx as usize, fy as usize)), Status::Ongoing);
                }
                assert_eq!(b.make(pos(x as usize, y as usize)), Status::Ongoing);
            }
            while b.side != BLACK {
                let (fx, fy) = fillers.next().unwrap();
                b.make(pos(fx as usize, fy as usize));
            }
            let check = |b: &mut Board| {
                let fresh_c = fresh_codes(b);
                let cells = b.cells;
                let caps = b.captures;
                let Some(crate::nn::NnState::Line(acc)) = b.nn.as_mut() else { unreachable!() };
                assert!(current_codes(acc) == fresh_c);
                let mut fresh = LineAcc::new(32, &cells);
                for p in 0..2 {
                    assert_eq!(acc.pools(&net, p).to_vec(), fresh.pools(&net, p).to_vec());
                    let _ = acc.logit(&net, p, caps[p], caps[1 - p]);
                }
            };
            check(&mut b);
            b.make(pos(cx as usize, cy as usize));
            assert_eq!(b.last_captures().len(), 2 * nrays, "one move captures {nrays} pairs");
            check(&mut b);
            b.unmake();
            check(&mut b);
        }
    }

    /// Serialising and parsing gives the same network.
    #[test]
    fn file_roundtrip() {
        let net = LineNet::random(5, 32, 8, 16, 8);
        let bytes = net.to_bytes();
        assert_eq!(bytes.len(), 32 + 2 * SHAPES * 32 * 2 + 32 * 2 + (3 * 8 * 32 + 3 * 8 + 16 * (32 + 72 + 10) + 16 + 8 * 16 + 8 + 8 + 1) * 4);
        let back = LineNet::parse(&bytes).unwrap();
        assert_eq!(back.to_bytes(), bytes);
        // Rows too large for exact i16 sums are refused.
        let mut big = LineNet::random(5, 32, 0, 8, 0);
        lanes_mut(&mut big.table)[3] = 16500;
        assert!(LineNet::parse(&big.to_bytes()).is_err());
    }

    /// The AVX2+FMA head agrees with the portable one to rounding, and the
    /// AVX2 accumulator update is the portable one bit for bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fma_matches_portable() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        for (d, k, h1, h2) in [(32, 32, 64, 32), (64, 16, 128, 0), (128, 0, 32, 8)] {
            let net = LineNet::random(d as u64 * 31 + k as u64, d, k, h1, h2);
            let mut r = 0x1357u64;
            for _ in 0..20 {
                let mut b = Board::new(Rules::SUBJECT);
                for _ in 0..40 {
                    let m = pos(next(&mut r) as usize % N, next(&mut r) as usize % N);
                    if b.at(m) == EMPTY && b.is_legal(m, b.side) && b.make(m) != Status::Ongoing {
                        b.unmake();
                    }
                }
                let mut fast = LineAcc::new(d, &b.cells);
                let mut plain = fast.clone();
                for p in 0..2 {
                    unsafe { fast.refresh_avx2(&net, p) };
                    plain.refresh(&net, p);
                    let (a, c) = (lanes(&fast.pools[p])[..9 * d].to_vec(), lanes(&plain.pools[p])[..9 * d].to_vec());
                    assert_eq!(a, c);
                    let (own, opp) = (b.captures[p], b.captures[1 - p]);
                    let x = unsafe { net.head_fma(&a, own, opp) };
                    let y = net.head_impl::<false>(&a, own, opp);
                    assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "d={d}: fma {x} vs portable {y}");
                }
            }
        }
    }
}

#[cfg(test)]
mod speed {
    use super::*;
    use crate::board::*;
    use crate::pattern::EMPTY;

    /// Cost split of a GMN7 evaluation at a search leaf (random nets):
    /// `cargo test --release --lib gmn7_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gmn7_speed() {
        for (d, k, h1, h2) in [(32, 32, 64, 32), (64, 32, 128, 32), (64, 16, 64, 32)] {
            let net = LineNet::random(3, d, k, h1, h2);
            let mut r = 0x2545F491u64;
            let mut b = Board::new(Rules::SUBJECT);
            while b.ply() < 40 {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                let m = pos(4 + r as usize % 11, 4 + (r >> 16) as usize % 11);
                if b.at(m) == EMPTY && b.is_legal(m, b.side) && b.make(m) != Status::Ongoing {
                    b.unmake();
                }
            }
            b.nn = Some(crate::nn::NnState::Line(Box::new(LineAcc::new(d, &b.cells))));
            let moves: Vec<Pos> = all_positions().filter(|&p| b.at(p) == EMPTY && b.near[p as usize] > 0).collect();
            let mut time = |mode: u8| {
                let t = std::time::Instant::now();
                let mut n = 0u64;
                let mut s = 0.0f32;
                while t.elapsed().as_millis() < 150 {
                    for &m in &moves {
                        b.make(m);
                        let p = b.side as usize;
                        let caps = b.captures;
                        if let Some(crate::nn::NnState::Line(acc)) = b.nn.as_mut() {
                            if mode >= 1 {
                                let pools = acc.pools(&net, p).to_vec();
                                if mode >= 2 {
                                    s += net.head(&pools, caps[p], caps[1 - p]);
                                }
                            }
                        }
                        b.unmake();
                        n += 1;
                    }
                }
                std::hint::black_box(s);
                t.elapsed().as_nanos() as f64 / n as f64
            };
            let (mut t0, mut t1, mut t2) = (f64::MAX, f64::MAX, f64::MAX);
            for _ in 0..5 {
                t0 = t0.min(time(0));
                t1 = t1.min(time(1));
                t2 = t2.min(time(2));
            }
            // Head alone on fixed pools.
            let pools = {
                let Some(crate::nn::NnState::Line(acc)) = b.nn.as_mut() else { unreachable!() };
                acc.pools(&net, 0).to_vec()
            };
            let mut th = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let mut s = 0.0;
                for _ in 0..20000 {
                    s += net.head(std::hint::black_box(&pools), 1, 0);
                }
                std::hint::black_box(s);
                th = th.min(t.elapsed().as_nanos() as f64 / 20000.0);
            }
            println!(
                "D={d} K={k} H={h1}->{h2}: make+unmake {t0:.0} ns, refresh {:.0} ns, head {:.0} ns (alone {th:.0} ns)",
                t1 - t0,
                t2 - t1
            );
        }
    }
}

