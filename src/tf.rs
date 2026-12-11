//! CPU inference of the policy/value transformer trained by `tools/nn/tf.py`.
//!
//! The network is used once per move, at the root: its policy becomes a
//! move-ordering bonus for the alpha-beta search (the search itself, and the
//! evaluation at the leaves, do not change). It is a bonus mode; the engine
//! plays without it.
//!
//! Architecture (see tf.py): one token per cell; embedding = cell state
//! (empty / own / opponent) + edge distance along x and y + a capture-count
//! vector; `layers` pre-norm blocks (RMSNorm, multi-head attention with 2D
//! rotary positions, SwiGLU); a final RMSNorm; policy = one logit per cell,
//! value = MLP on the mean token.
//!
//! File format (`tf.py export`), little endian:
//!   b"GMT1", u32 layers, u32 d, u32 heads, u32 ffn, f32 scale, then f32 arrays
//!   in the order read by `parse` (PyTorch layout, `[out][in]` for linears).
//!
//! Speed: every matrix product goes through one register-tiled GEMM (`gemm`)
//! whose right operand is read in panels of `NR` columns, `k` rows apart. The
//! linear layers are packed into such panels at parse time; attention reads
//! the keys from a transposed copy and the values in place. The kernel is
//! picked at run time (AVX-512, AVX2+FMA, or portable code). Each output is
//! one multiply-add chain over k in a fixed order, whatever the tiling or the
//! number of threads, so the result does not depend on the thread count.

use crate::board::{all_positions, Board, N, SIZE};
use crate::pattern::EMPTY;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

const CELLS: usize = N * N;
const CAPS: usize = 10;
const ROPE_BASE: f32 = 100.0;
const EPS: f32 = 1e-6;

/// Columns per panel of a packed right-hand matrix (one AVX-512 register).
const NR: usize = 16;
/// Row stride of the transposed keys: CELLS rounded up to whole panels.
const KT_LD: usize = CELLS.div_ceil(NR) * NR;
/// Tokens per work unit of the row-wise phases (norms, linears, SwiGLU).
const ROW_BLOCK: usize = 48;
/// Queries per work unit of attention (one head each).
const QUERY_BLOCK: usize = 48;

/// A linear layer `[m][n]` (out x in) packed for `gemm`: panel p holds
/// columns p*NR.. as n rows of NR values, zero past m.
struct Linear {
    n: usize,
    m: usize,
    w: Vec<Line>,
}

/// One cache line of floats, so packed panels start on a line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; NR]);

impl Linear {
    fn pack(w: &[f32], m: usize, n: usize) -> Linear {
        let panels = m.div_ceil(NR);
        let mut p = vec![Line([0.0; NR]); panels * n];
        for o in 0..m {
            for k in 0..n {
                p[(o / NR) * n + k].0[o % NR] = w[o * n + k];
            }
        }
        Linear { n, m, w: p }
    }
    fn b(&self) -> Rhs {
        Rhs { p: self.w.as_ptr() as *const f32, ldk: NR, lpanel: NR * self.n }
    }
}

struct Block {
    n1: Vec<f32>,
    qkv: Linear, // 3d x d
    proj: Linear, // d x d
    n2: Vec<f32>,
    gate_up: Linear, // 2ffn x d
    down: Linear,    // d x ffn
}

pub struct Tf {
    pub layers: usize,
    pub d: usize,
    pub heads: usize,
    pub ffn: usize,
    /// Eval units per value logit (the Texel K of the data).
    pub scale: f32,
    cell: Vec<f32>, // 3 x d
    edge: Vec<f32>, // 10 x d
    glob: Vec<f32>, // d x CAPS
    blocks: Vec<Block>,
    norm: Vec<f32>,
    pol_w: Vec<f32>,
    pol_b: f32,
    v1_w: Vec<f32>, // d x d
    v1_b: Vec<f32>,
    v2_w: Vec<f32>,
    v2_b: f32,
    /// cos/sin of the rotary angles, CELLS x head_dim/2.
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Network outputs for one position.
pub struct TfOut {
    /// Policy logit per cell (index y * N + x), very negative on occupied cells.
    pub policy: Vec<f32>,
    /// Logit of the probability that the side to move wins.
    pub value: f32,
}

static NET: OnceLock<Option<Tf>> = OnceLock::new();

/// The network built into the executable (`nets/transformer.bin`).
static EMBEDDED: &[u8] = include_bytes!("../nets/transformer.bin");

/// The network from `GOMOKU_TF` if set, else the built-in one. Parsed on
/// first use, so the default engine never pays for it.
pub fn net() -> Option<&'static Tf> {
    NET.get_or_init(|| {
        let (name, parsed) = match std::env::var("GOMOKU_TF") {
            Ok(path) => {
                let r = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| Tf::parse(&b));
                (format!("GOMOKU_TF={path}"), r)
            }
            Err(_) => ("built-in transformer".to_string(), Tf::parse(EMBEDDED)),
        };
        parsed.map_err(|e| eprintln!("{name}: {e}")).ok()
    })
    .as_ref()
}

static ALT: OnceLock<Option<Tf>> = OnceLock::new();

/// A second network from `GOMOKU_TF_ALT`, for arena matches between two
/// networks (`tfalt=1`).
pub fn alt_net() -> Option<&'static Tf> {
    ALT.get_or_init(|| {
        let path = std::env::var("GOMOKU_TF_ALT").map_err(|_| eprintln!("tfalt=1 needs GOMOKU_TF_ALT")).ok()?;
        std::fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|b| Tf::parse(&b))
            .map_err(|e| eprintln!("GOMOKU_TF_ALT={path}: {e}"))
            .ok()
    })
    .as_ref()
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> Result<&[u8], String> {
        let s = self.b.get(self.at..self.at + n).ok_or("file too short")?;
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as usize)
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        Ok(self.bytes(4 * n)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight independent accumulators so the compiler can vectorize.
    let mut acc = [0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

/// y = W x for a row-major `[out][in]` matrix.
#[inline]
fn matvec(w: &[f32], x: &[f32], y: &mut [f32]) {
    let n = x.len();
    for (o, yo) in y.iter_mut().enumerate() {
        *yo = dot(&w[o * n..(o + 1) * n], x);
    }
}

fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let ms = dot(x, x) / x.len() as f32;
    let r = 1.0 / (ms + EPS).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * r * w[i];
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// GEMM

/// The kernel set, picked once at run time. `GOMOKU_TF_ISA=generic|avx2`
/// forces a lesser one (to test the fallbacks).
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
enum Isa {
    Generic,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[allow(unused_mut)]
        let mut best = Isa::Generic;
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                best = Isa::Avx2;
                if is_x86_feature_detected!("avx512f") {
                    best = Isa::Avx512;
                }
            }
        }
        match std::env::var("GOMOKU_TF_ISA").as_deref() {
            Ok("generic") => Isa::Generic,
            #[cfg(target_arch = "x86_64")]
            Ok("avx2") if best >= Isa::Avx2 => Isa::Avx2,
            _ => best,
        }
    })
}

/// A right-hand matrix `[k][cols]` read in panels of NR columns: element
/// (i, q*NR + j) is at `p + q*lpanel + i*ldk + j`. Whole panels must be
/// readable; columns past `cols` are computed and dropped.
#[derive(Clone, Copy)]
struct Rhs {
    p: *const f32,
    ldk: usize,
    lpanel: usize,
}

impl Rhs {
    fn at(self, off: usize) -> Rhs {
        // SAFETY (callers): the offset stays inside the matrix.
        Rhs { p: self.p.wrapping_add(off), ..self }
    }
}

/// C[r][j] = sum over i < k of A[r][i] * B[i][j], or C += that sum if `add`,
/// for r < rows and j < cols. A and C are row-major with strides lda, ldc.
#[derive(Clone, Copy)]
struct Gemm {
    a: *const f32,
    lda: usize,
    rows: usize,
    k: usize,
    b: Rhs,
    cols: usize,
    c: *mut f32,
    ldc: usize,
    add: bool,
}

/// Runs `g`. The caller guarantees the pointers cover the stated shapes.
unsafe fn gemm(isa: Isa, g: Gemm) {
    if g.rows == 0 || g.cols == 0 {
        return;
    }
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => x86::gemm_avx512(&g),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => x86::gemm_avx2(&g),
        Isa::Generic => gemm_generic(&g),
    }
}

/// Walk the column panels (`np` at a time while they last, then one) and
/// within each the row tiles of `mr` rows, calling `tile(g, np, rows, cols)`
/// with `g` moved to the tile.
#[inline(always)]
unsafe fn tiles(g: &Gemm, np: usize, mr: usize, mut tile: impl FnMut(&Gemm, usize, usize, usize)) {
    let panels = g.cols.div_ceil(NR);
    let mut p = 0;
    while p < panels {
        let n = if panels - p >= np { np } else { 1 };
        let cols = (g.cols - p * NR).min(n * NR);
        let mut r = 0;
        while r < g.rows {
            let t = Gemm {
                a: g.a.add(r * g.lda),
                b: g.b.at(p * g.b.lpanel),
                c: g.c.add(r * g.ldc + p * NR),
                ..*g
            };
            tile(&t, n, (g.rows - r).min(mr), cols);
            r += mr;
        }
        p += n;
    }
}

/// Row pointers of an A tile; rows past `rows` repeat the last one (their
/// results are dropped), so the kernels always run `MR` rows.
#[inline(always)]
unsafe fn row_ptrs<const MR: usize>(g: &Gemm, rows: usize) -> [*const f32; MR] {
    std::array::from_fn(|r| g.a.add(r.min(rows - 1) * g.lda))
}

/// Portable kernel: FMA where it is a single instruction (aarch64), else
/// separate multiply and add as plain Rust does.
const GENERIC_FMA: bool = cfg!(target_arch = "aarch64");
const GENERIC_MR: usize = if cfg!(target_arch = "aarch64") { 4 } else { 2 };

unsafe fn gemm_generic(g: &Gemm) {
    tiles(g, 1, GENERIC_MR, |t, _, rows, cols| tile_generic::<GENERIC_MR>(t, rows, cols));
}

#[inline(always)]
unsafe fn tile_generic<const MR: usize>(g: &Gemm, rows: usize, cols: usize) {
    let a = row_ptrs::<MR>(g, rows);
    let mut acc = [[0f32; NR]; MR];
    let mut bp = g.b.p;
    for i in 0..g.k {
        let b: [f32; NR] = std::ptr::read_unaligned(bp as *const [f32; NR]);
        for r in 0..MR {
            let av = *a[r].add(i);
            for j in 0..NR {
                acc[r][j] = if GENERIC_FMA { av.mul_add(b[j], acc[r][j]) } else { acc[r][j] + av * b[j] };
            }
        }
        bp = bp.add(g.b.ldk);
    }
    for (r, acc) in acc.iter().enumerate().take(rows) {
        let c = std::slice::from_raw_parts_mut(g.c.add(r * g.ldc), cols);
        for (cj, &v) in c.iter_mut().zip(acc) {
            *cj = if g.add { *cj + v } else { v };
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{row_ptrs, tiles, Gemm, NR};
    use std::arch::x86_64::*;

    const MR2: usize = 6;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gemm_avx2(g: &Gemm) {
        tiles(g, 1, MR2, |t, _, rows, cols| tile_avx2(t, rows, cols));
    }

    /// MR2 rows x 16 columns, 12 accumulators.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile_avx2(g: &Gemm, rows: usize, cols: usize) {
        let a = row_ptrs::<MR2>(g, rows);
        let mut acc = [[_mm256_setzero_ps(); 2]; MR2];
        let mut bp = g.b.p;
        for i in 0..g.k {
            let b0 = _mm256_loadu_ps(bp);
            let b1 = _mm256_loadu_ps(bp.add(8));
            for r in 0..MR2 {
                let av = _mm256_broadcast_ss(&*a[r].add(i));
                acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
            }
            bp = bp.add(g.b.ldk);
        }
        for (r, acc) in acc.iter().enumerate().take(rows) {
            let c = g.c.add(r * g.ldc);
            if cols == NR {
                for (h, &v) in acc.iter().enumerate() {
                    let p = c.add(8 * h);
                    _mm256_storeu_ps(p, if g.add { _mm256_add_ps(_mm256_loadu_ps(p), v) } else { v });
                }
            } else {
                let mut tmp = [0f32; NR];
                _mm256_storeu_ps(tmp.as_mut_ptr(), acc[0]);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc[1]);
                for (j, &v) in tmp.iter().enumerate().take(cols) {
                    *c.add(j) = if g.add { *c.add(j) + v } else { v };
                }
            }
        }
    }

    /// e^x for 8 lanes (Cephes expf: range reduction by ln 2, degree-6
    /// polynomial; within 2 ulp of the libm result). Inputs below -87.3
    /// give 0, inputs above 88 are taken as 88.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp8(x: __m256) -> __m256 {
        const LO: f32 = -87.336_55;
        let live = _mm256_cmp_ps::<_CMP_GE_OQ>(x, _mm256_set1_ps(LO));
        let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(LO)), _mm256_set1_ps(88.0));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm256_set1_ps(1.987_569_1e-4);
        for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        }
        let y = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0));
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127))));
        _mm256_and_ps(_mm256_mul_ps(y, scale), live)
    }

    /// p = exp(p*scale - max(p*scale)), returns the sum; p.len() is a
    /// multiple of 16. The max is taken before scaling (the same value, as
    /// rounding is monotonic), and the scaling is fused into the subtraction.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn softmax(p: &mut [f32], scale: f32) -> f32 {
        let (mut m0, mut m1) = (_mm256_set1_ps(f32::NEG_INFINITY), _mm256_set1_ps(f32::NEG_INFINITY));
        for c in p.chunks_exact(16) {
            m0 = _mm256_max_ps(m0, _mm256_loadu_ps(c.as_ptr()));
            m1 = _mm256_max_ps(m1, _mm256_loadu_ps(c.as_ptr().add(8)));
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_max_ps(m0, m1));
        let m = _mm256_set1_ps(-(lanes.iter().cloned().fold(f32::NEG_INFINITY, f32::max) * scale));
        let s = _mm256_set1_ps(scale);
        let (mut z0, mut z1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for c in p.chunks_exact_mut(16) {
            let e0 = exp8(_mm256_fmadd_ps(_mm256_loadu_ps(c.as_ptr()), s, m));
            let e1 = exp8(_mm256_fmadd_ps(_mm256_loadu_ps(c.as_ptr().add(8)), s, m));
            _mm256_storeu_ps(c.as_mut_ptr(), e0);
            _mm256_storeu_ps(c.as_mut_ptr().add(8), e1);
            z0 = _mm256_add_ps(z0, e0);
            z1 = _mm256_add_ps(z1, e1);
        }
        _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(z0, z1));
        lanes.iter().sum()
    }

    /// m = silu(g) * up.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn swiglu(g: &[f32], up: &[f32], m: &mut [f32]) {
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn eight(g: *const f32, up: *const f32, m: *mut f32) {
            let vg = _mm256_loadu_ps(g);
            let e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), vg));
            let v = _mm256_div_ps(vg, _mm256_add_ps(_mm256_set1_ps(1.0), e));
            _mm256_storeu_ps(m, _mm256_mul_ps(v, _mm256_loadu_ps(up)));
        }
        let n8 = m.len() / 8 * 8;
        for i in (0..n8).step_by(8) {
            eight(g.as_ptr().add(i), up.as_ptr().add(i), m.as_mut_ptr().add(i));
        }
        if n8 < m.len() {
            let k = m.len() - n8;
            let (mut tg, mut tu, mut tm) = ([0f32; 8], [0f32; 8], [0f32; 8]);
            tg[..k].copy_from_slice(&g[n8..]);
            tu[..k].copy_from_slice(&up[n8..]);
            eight(tg.as_ptr(), tu.as_ptr(), tm.as_mut_ptr());
            m[n8..].copy_from_slice(&tm[..k]);
        }
    }

    /// exp8 on 16 lanes, the same operations.
    #[inline]
    #[target_feature(enable = "avx512f,avx2,fma")]
    unsafe fn exp16(x: __m512) -> __m512 {
        const LO: f32 = -87.336_55;
        let live = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, _mm512_set1_ps(LO));
        let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(LO)), _mm512_set1_ps(88.0));
        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)));
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_359_4), x);
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm512_set1_ps(1.987_569_1e-4);
        for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
        }
        let y = _mm512_add_ps(_mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.0));
        let scale = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127))));
        _mm512_maskz_mov_ps(live, _mm512_mul_ps(y, scale))
    }

    #[cfg(test)]
    pub(super) unsafe fn exp8_for_test(x: __m256) -> __m256 {
        exp8(x)
    }

    /// `softmax` on 16 lanes; p.len() is a multiple of 16.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn softmax512(p: &mut [f32], scale: f32) -> f32 {
        let mut m = _mm512_set1_ps(f32::NEG_INFINITY);
        for c in p.chunks_exact(16) {
            m = _mm512_max_ps(m, _mm512_loadu_ps(c.as_ptr()));
        }
        let m = _mm512_set1_ps(-(_mm512_reduce_max_ps(m) * scale));
        let s = _mm512_set1_ps(scale);
        let (mut z0, mut z1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let mut pairs = p.chunks_exact_mut(32);
        for c in &mut pairs {
            let e0 = exp16(_mm512_fmadd_ps(_mm512_loadu_ps(c.as_ptr()), s, m));
            let e1 = exp16(_mm512_fmadd_ps(_mm512_loadu_ps(c.as_ptr().add(16)), s, m));
            _mm512_storeu_ps(c.as_mut_ptr(), e0);
            _mm512_storeu_ps(c.as_mut_ptr().add(16), e1);
            z0 = _mm512_add_ps(z0, e0);
            z1 = _mm512_add_ps(z1, e1);
        }
        let c = pairs.into_remainder();
        if !c.is_empty() {
            let e = exp16(_mm512_fmadd_ps(_mm512_loadu_ps(c.as_ptr()), s, m));
            _mm512_storeu_ps(c.as_mut_ptr(), e);
            z0 = _mm512_add_ps(z0, e);
        }
        let mut lanes = [0f32; 16];
        _mm512_storeu_ps(lanes.as_mut_ptr(), _mm512_add_ps(z0, z1));
        lanes.iter().sum()
    }

    /// `swiglu` on 16 lanes.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn swiglu512(g: &[f32], up: &[f32], m: &mut [f32]) {
        let mut i = 0;
        while i < m.len() {
            let k = (m.len() - i).min(16);
            let mask: __mmask16 = if k == 16 { 0xffff } else { (1u16 << k) - 1 };
            let vg = _mm512_maskz_loadu_ps(mask, g.as_ptr().add(i));
            let e = exp16(_mm512_sub_ps(_mm512_setzero_ps(), vg));
            let v = _mm512_div_ps(vg, _mm512_add_ps(_mm512_set1_ps(1.0), e));
            let v = _mm512_mul_ps(v, _mm512_maskz_loadu_ps(mask, up.as_ptr().add(i)));
            _mm512_mask_storeu_ps(m.as_mut_ptr().add(i), mask, v);
            i += 16;
        }
    }

    const MR512: usize = 8;
    const MR512_1: usize = 12;

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn gemm_avx512(g: &Gemm) {
        tiles(g, 2, MR512, |t, np, rows, cols| {
            if np == 2 {
                tile_avx512::<MR512, 2>(t, rows, cols)
            } else {
                // A lone last panel: run it with taller tiles.
                let mut r = 0;
                while r < rows {
                    let u = Gemm { a: t.a.add(r * t.lda), c: t.c.add(r * t.ldc), ..*t };
                    tile_avx512::<MR512_1, 1>(&u, (rows - r).min(MR512_1), cols);
                    r += MR512_1;
                }
            }
        });
    }

    /// MR rows x NP*16 columns.
    #[inline]
    #[target_feature(enable = "avx512f,avx2,fma")]
    unsafe fn tile_avx512<const MR: usize, const NP: usize>(g: &Gemm, rows: usize, cols: usize) {
        let a = row_ptrs::<MR>(g, rows);
        let mut acc = [[_mm512_setzero_ps(); NP]; MR];
        let mut bp = g.b.p;
        for i in 0..g.k {
            let b: [__m512; NP] = std::array::from_fn(|p| _mm512_loadu_ps(bp.add(p * g.b.lpanel)));
            for r in 0..MR {
                let av = _mm512_set1_ps(*a[r].add(i));
                for p in 0..NP {
                    acc[r][p] = _mm512_fmadd_ps(av, b[p], acc[r][p]);
                }
            }
            bp = bp.add(g.b.ldk);
        }
        for (r, acc) in acc.iter().enumerate().take(rows) {
            let c = g.c.add(r * g.ldc);
            for (p, &v) in acc.iter().enumerate() {
                let left = cols.saturating_sub(p * NR).min(NR);
                if left == 0 {
                    break;
                }
                let m: __mmask16 = if left == NR { 0xffff } else { (1u16 << left) - 1 };
                let q = c.add(p * NR);
                let v = if g.add { _mm512_add_ps(_mm512_maskz_loadu_ps(m, q), v) } else { v };
                _mm512_mask_storeu_ps(q, m, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Threads

/// Barrier for the worker threads of one forward pass: spins briefly (the
/// phases are short), then yields.
struct Barrier {
    n: usize,
    count: AtomicUsize,
    gen: AtomicUsize,
}

impl Barrier {
    fn wait(&self) {
        if self.n <= 1 {
            return;
        }
        let g = self.gen.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Relaxed);
            self.gen.fetch_add(1, Ordering::Release);
            return;
        }
        let mut spins = 0u32;
        while self.gen.load(Ordering::Acquire) == g {
            if spins < 4000 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// The activations shared by the workers; each work unit writes a disjoint
/// part, and the barrier between phases orders the writes and the reads.
struct Shared {
    x: *mut f32,   // CELLS x d, residual stream
    qkv: *mut f32, // CELLS x 3d (+ NR so panel reads past the last head stay inside)
    kt: *mut f32,  // heads x hd x KT_LD, keys transposed, zero past CELLS
    att: *mut f32, // CELLS x d, attention output (heads concatenated)
}
unsafe impl Sync for Shared {}

/// Per-worker scratch.
struct Scratch {
    h: Vec<f32>,  // ROW_BLOCK x d
    gu: Vec<f32>, // ROW_BLOCK x 2ffn
    m: Vec<f32>,  // ROW_BLOCK x ffn
    s: Vec<f32>,  // QUERY_BLOCK x KT_LD
    z: Vec<f32>,  // QUERY_BLOCK
}

impl Tf {
    pub fn parse(b: &[u8]) -> Result<Tf, String> {
        if b.len() < 4 || &b[..4] != b"GMT1" {
            return Err("not a GMT1 transformer file".into());
        }
        let mut r = Reader { b, at: 4 };
        let (layers, d, heads, ffn) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        if layers == 0 || layers > 64 || d == 0 || d > 4096 || heads == 0 || d % heads != 0 || (d / heads) % 4 != 0 || ffn > 16384 {
            return Err(format!("bad shape: layers {layers} d {d} heads {heads} ffn {ffn}"));
        }
        let scale = r.f32s(1)?[0];
        let cell = r.f32s(3 * d)?;
        let edge = r.f32s(10 * d)?;
        let glob = r.f32s(d * CAPS)?;
        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            blocks.push(Block {
                n1: r.f32s(d)?,
                qkv: Linear::pack(&r.f32s(3 * d * d)?, 3 * d, d),
                proj: Linear::pack(&r.f32s(d * d)?, d, d),
                n2: r.f32s(d)?,
                gate_up: Linear::pack(&r.f32s(2 * ffn * d)?, 2 * ffn, d),
                down: Linear::pack(&r.f32s(d * ffn)?, d, ffn),
            });
        }
        let norm = r.f32s(d)?;
        let pol_w = r.f32s(d)?;
        let pol_b = r.f32s(1)?[0];
        let v1_w = r.f32s(d * d)?;
        let v1_b = r.f32s(d)?;
        let v2_w = r.f32s(d)?;
        let v2_b = r.f32s(1)?[0];
        if r.at != b.len() {
            return Err(format!("{} trailing bytes", b.len() - r.at));
        }
        // Rotary tables, as rope_tables() in tf.py.
        let hd = d / heads;
        let q = hd / 4;
        let mut cos = vec![0f32; CELLS * hd / 2];
        let mut sin = vec![0f32; CELLS * hd / 2];
        for t in 0..CELLS {
            let (x, y) = ((t % N) as f32, (t / N) as f32);
            for i in 0..hd / 2 {
                let (coord, k) = if i < q { (x, i) } else { (y, i - q) };
                let freq = ROPE_BASE.powf(-(k as f32) / q as f32);
                let a = coord * freq;
                cos[t * hd / 2 + i] = a.cos();
                sin[t * hd / 2 + i] = a.sin();
            }
        }
        Ok(Tf { layers, d, heads, ffn, scale, cell, edge, glob, blocks, norm, pol_w, pol_b, v1_w, v1_b, v2_w, v2_b, cos, sin })
    }

    /// Evaluate a position given as cells (0 empty, 1 side to move, 2
    /// opponent; index y * N + x) and captured pairs (side to move, opponent).
    pub fn forward(&self, cells: &[u8], caps: [u8; 2], threads: usize) -> TfOut {
        self.forward_with(isa(), cells, caps, threads)
    }

    fn forward_with(&self, isa: Isa, cells: &[u8], caps: [u8; 2], threads: usize) -> TfOut {
        let d = self.d;
        let hd = d / self.heads;
        // Embedding.
        let (own, opp) = (caps[0].min(4) as usize, caps[1].min(4) as usize + 5);
        let mut x = vec![0f32; CELLS * d];
        for t in 0..CELLS {
            let (cx, cy) = (t % N, t / N);
            let (ex, ey) = (cx.min(N - 1 - cx), cy.min(N - 1 - cy));
            let c = cells[t] as usize;
            let row = &mut x[t * d..(t + 1) * d];
            for o in 0..d {
                row[o] = self.cell[c * d + o]
                    + self.edge[ex * d + o]
                    + self.edge[ey * d + o]
                    + self.glob[o * CAPS + own]
                    + self.glob[o * CAPS + opp];
            }
        }
        let mut qkv = vec![0f32; CELLS * 3 * d + NR];
        let mut kt = vec![0f32; self.heads * hd * KT_LD];
        let mut att = vec![0f32; CELLS * d];
        let sh = Shared { x: x.as_mut_ptr(), qkv: qkv.as_mut_ptr(), kt: kt.as_mut_ptr(), att: att.as_mut_ptr() };

        // Phases: rows(0), attention(0), rows(1), ..., attention(L-1), rows(L);
        // rows(l) finishes block l-1 (projection, SwiGLU) and starts block l
        // (norm, q/k/v). Workers take units from a counter per phase.
        let phases = 2 * self.layers + 1;
        let row_units = CELLS.div_ceil(ROW_BLOCK);
        let att_units = self.heads * CELLS.div_ceil(QUERY_BLOCK);
        let next: Vec<AtomicUsize> = (0..phases).map(|_| AtomicUsize::new(0)).collect();
        let threads = threads.clamp(1, row_units);
        let barrier = Barrier { n: threads, count: AtomicUsize::new(0), gen: AtomicUsize::new(0) };
        let work = || {
            let mut s = Scratch {
                h: vec![0.0; ROW_BLOCK * d],
                gu: vec![0.0; ROW_BLOCK * 2 * self.ffn],
                m: vec![0.0; ROW_BLOCK * self.ffn],
                s: vec![0.0; QUERY_BLOCK * KT_LD],
                z: vec![0.0; QUERY_BLOCK],
            };
            for (ph, next) in next.iter().enumerate() {
                let units = if ph % 2 == 0 { row_units } else { att_units };
                loop {
                    let u = next.fetch_add(1, Ordering::Relaxed);
                    if u >= units {
                        break;
                    }
                    // SAFETY: units write disjoint rows (or heads) of the
                    // shared buffers and read what earlier phases wrote.
                    unsafe {
                        if ph % 2 == 0 {
                            self.rows_unit(isa, ph / 2, u, &sh, &mut s);
                        } else {
                            self.attention_unit(isa, ph / 2, u, &sh, &mut s);
                        }
                    }
                }
                if ph + 1 < phases {
                    barrier.wait();
                }
            }
        };
        if threads == 1 {
            work();
        } else {
            std::thread::scope(|sc| {
                for _ in 1..threads {
                    sc.spawn(work);
                }
                work();
            });
        }
        drop((qkv, kt, att));

        // Heads.
        let mut h = vec![0f32; d];
        let mut mean = vec![0f32; d];
        let mut policy = vec![0f32; CELLS];
        for t in 0..CELLS {
            rms_norm(&x[t * d..(t + 1) * d], &self.norm, &mut h);
            policy[t] = if cells[t] != 0 { -1e4 } else { dot(&self.pol_w, &h) + self.pol_b };
            for k in 0..d {
                mean[k] += h[k] / CELLS as f32;
            }
        }
        let mut v1 = vec![0f32; d];
        matvec(&self.v1_w, &mean, &mut v1);
        for k in 0..d {
            v1[k] = silu(v1[k] + self.v1_b[k]);
        }
        let value = dot(&self.v2_w, &v1) + self.v2_b;
        TfOut { policy, value }
    }

    /// Tokens `u*ROW_BLOCK..`: the end of block l-1 (attention projection
    /// and SwiGLU, both residual), then the start of block l (norm, q/k/v,
    /// rotary positions, transposed keys).
    unsafe fn rows_unit(&self, isa: Isa, l: usize, u: usize, sh: &Shared, s: &mut Scratch) {
        let (d, ffn) = (self.d, self.ffn);
        let t0 = u * ROW_BLOCK;
        let n = (CELLS - t0).min(ROW_BLOCK);
        let x = std::slice::from_raw_parts_mut(sh.x.add(t0 * d), n * d);
        if l > 0 {
            let blk = &self.blocks[l - 1];
            gemm(isa, Gemm { a: sh.att.add(t0 * d), lda: d, rows: n, k: d, b: blk.proj.b(), cols: d, c: x.as_mut_ptr(), ldc: d, add: true });
            for i in 0..n {
                rms_norm(&x[i * d..(i + 1) * d], &blk.n2, &mut s.h[i * d..(i + 1) * d]);
            }
            let w = &blk.gate_up;
            gemm(isa, Gemm { a: s.h.as_ptr(), lda: d, rows: n, k: d, b: w.b(), cols: w.m, c: s.gu.as_mut_ptr(), ldc: 2 * ffn, add: false });
            for i in 0..n {
                let (g, up) = s.gu[i * 2 * ffn..(i + 1) * 2 * ffn].split_at(ffn);
                let m = &mut s.m[i * ffn..(i + 1) * ffn];
                match isa {
                    #[cfg(target_arch = "x86_64")]
                    Isa::Avx2 => x86::swiglu(g, up, m),
                    #[cfg(target_arch = "x86_64")]
                    Isa::Avx512 => x86::swiglu512(g, up, m),
                    Isa::Generic => {
                        for ((m, &g), &up) in m.iter_mut().zip(g).zip(up) {
                            *m = silu(g) * up;
                        }
                    }
                }
            }
            let w = &blk.down;
            gemm(isa, Gemm { a: s.m.as_ptr(), lda: w.n, rows: n, k: w.n, b: w.b(), cols: d, c: x.as_mut_ptr(), ldc: d, add: true });
        }
        if l == self.layers {
            return;
        }
        let blk = &self.blocks[l];
        for i in 0..n {
            rms_norm(&x[i * d..(i + 1) * d], &blk.n1, &mut s.h[i * d..(i + 1) * d]);
        }
        let qkv = std::slice::from_raw_parts_mut(sh.qkv.add(t0 * 3 * d), n * 3 * d);
        gemm(isa, Gemm { a: s.h.as_ptr(), lda: d, rows: n, k: d, b: blk.qkv.b(), cols: 3 * d, c: qkv.as_mut_ptr(), ldc: 3 * d, add: false });
        let hd = d / self.heads;
        let half = hd / 2;
        for (i, row) in qkv.chunks_exact_mut(3 * d).enumerate() {
            let t = t0 + i;
            let (cs, sn) = (&self.cos[t * half..(t + 1) * half], &self.sin[t * half..(t + 1) * half]);
            for part in 0..2 {
                for hh in 0..self.heads {
                    let v = &mut row[part * d + hh * hd..part * d + (hh + 1) * hd];
                    for j in 0..half {
                        let (a, b) = (v[j], v[j + half]);
                        v[j] = a * cs[j] - b * sn[j];
                        v[j + half] = a * sn[j] + b * cs[j];
                    }
                }
            }
        }
        // Keys transposed, one contiguous run of tokens per key component.
        for c in 0..d {
            let kt = std::slice::from_raw_parts_mut(sh.kt.add(c * KT_LD + t0), n);
            for (i, v) in kt.iter_mut().enumerate() {
                *v = qkv[i * 3 * d + d + c];
            }
        }
    }

    /// Head `u / blocks`, queries `(u % blocks)*QUERY_BLOCK..` of block l:
    /// scores against all keys, softmax, weighted sum of the values.
    unsafe fn attention_unit(&self, isa: Isa, _l: usize, u: usize, sh: &Shared, s: &mut Scratch) {
        let d = self.d;
        let hd = d / self.heads;
        let blocks = CELLS.div_ceil(QUERY_BLOCK);
        let (hh, t0) = (u / blocks, (u % blocks) * QUERY_BLOCK);
        let n = (CELLS - t0).min(QUERY_BLOCK);
        let inv_sqrt = 1.0 / (hd as f32).sqrt();
        let kt = Rhs { p: sh.kt.add(hh * hd * KT_LD), ldk: KT_LD, lpanel: NR };
        let q = sh.qkv.add(t0 * 3 * d + hh * hd);
        gemm(isa, Gemm { a: q, lda: 3 * d, rows: n, k: hd, b: kt, cols: KT_LD, c: s.s.as_mut_ptr(), ldc: KT_LD, add: false });
        for i in 0..n {
            let row = &mut s.s[i * KT_LD..(i + 1) * KT_LD];
            s.z[i] = match isa {
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => {
                    // Padding columns become exp(-inf) = 0.
                    row[CELLS..].fill(f32::NEG_INFINITY);
                    x86::softmax(row, inv_sqrt)
                }
                #[cfg(target_arch = "x86_64")]
                Isa::Avx512 => {
                    row[CELLS..].fill(f32::NEG_INFINITY);
                    x86::softmax512(row, inv_sqrt)
                }
                Isa::Generic => {
                    let p = &mut row[..CELLS];
                    let mut m = f32::NEG_INFINITY;
                    for pj in p.iter_mut() {
                        *pj *= inv_sqrt;
                        m = m.max(*pj);
                    }
                    let mut z = 0.0;
                    for pj in p.iter_mut() {
                        *pj = (*pj - m).exp();
                        z += *pj;
                    }
                    z
                }
            };
        }
        let v = Rhs { p: sh.qkv.add(2 * d + hh * hd), ldk: 3 * d, lpanel: NR };
        let o = sh.att.add(t0 * d + hh * hd);
        gemm(isa, Gemm { a: s.s.as_ptr(), lda: KT_LD, rows: n, k: CELLS, b: v, cols: hd, c: o, ldc: d, add: false });
        for (i, &z) in s.z[..n].iter().enumerate() {
            for k in 0..hd {
                *o.add(i * d + k) /= z;
            }
        }
    }

    /// Evaluate a board position from the side to move's point of view.
    pub fn eval_board(&self, b: &Board, threads: usize) -> TfOut {
        let me = b.side + 1;
        let cells: Vec<u8> = all_positions()
            .map(|p| {
                let v = b.at(p);
                if v == EMPTY {
                    0
                } else if v == me {
                    1
                } else {
                    2
                }
            })
            .collect();
        let me = b.side as usize;
        self.forward(&cells, [b.captures[me], b.captures[1 - me]], threads)
    }

    /// Policy probabilities indexed by board position (`Pos`), zero elsewhere.
    pub fn root_prior(&self, b: &Board, threads: usize) -> Vec<f32> {
        let out = self.eval_board(b, threads);
        let m = out.policy.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut prior = vec![0f32; SIZE];
        let mut z = 0.0;
        for (t, p) in all_positions().enumerate() {
            let e = (out.policy[t] - m).exp();
            prior[p as usize] = e;
            z += e;
        }
        for v in prior.iter_mut() {
            *v /= z;
        }
        prior
    }
}

/// Persistent GPU/CPU root-prior sidecar (`tools/nn/tf_server.py`, GTF1/GTR1 protocol).
/// Active only when `GOMOKU_TF_GPU_CMD` or `GOMOKU_TF_GPU_NET` is set.
struct GpuSidecar {
    child: std::process::Child,
    stdin: std::io::BufWriter<std::process::ChildStdin>,
    stdout: std::io::BufReader<std::process::ChildStdout>,
}

impl Drop for GpuSidecar {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl GpuSidecar {
    fn spawn() -> Option<Self> {
        use std::process::{Command, Stdio};
        let parts: Vec<String> = if let Ok(cmd) = std::env::var("GOMOKU_TF_GPU_CMD") {
            let p: Vec<String> = cmd.split_whitespace().map(str::to_string).collect();
            if p.is_empty() { return None; }
            p
        } else if let Ok(net) = std::env::var("GOMOKU_TF_GPU_NET") {
            if net.is_empty() { return None; }
            let py = std::env::var("GOMOKU_TF_PYTHON").unwrap_or_else(|_| "python3".to_string());
            let script = std::env::var("GOMOKU_TF_SERVER").unwrap_or_else(|_| "tools/nn/tf_server.py".to_string());
            vec![py, script, net]
        } else {
            return None;
        };
        let mut child = Command::new(&parts[0])
            .args(&parts[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| eprintln!("GOMOKU_TF_GPU spawn failed: {e}"))
            .ok()?;
        let stdin = std::io::BufWriter::new(child.stdin.take()?);
        let stdout = std::io::BufReader::new(child.stdout.take()?);
        Some(GpuSidecar { child, stdin, stdout })
    }

    fn eval(&mut self, b: &Board) -> Option<Vec<f32>> {
        use crate::board::{PAD, W};
        use std::io::{Read, Write};
        let mut req = [0u8; 376];
        req[..4].copy_from_slice(b"GTF1");
        let me = b.side + 1;
        for (t, p) in all_positions().enumerate() {
            let v = b.at(p);
            req[4 + t] = if v == EMPTY { 0 } else if v == me { 1 } else { 2 };
        }
        let s = b.side as usize;
        req[365] = b.captures[s];
        req[366] = b.captures[1 - s];
        req[367] = u8::from(b.pending == b.side + 1);
        req[368] = u8::from(b.pending == (1 - b.side) + 1);
        let hist = b.history();
        let pos_idx = |m: crate::board::Pos| -> u16 {
            let (x, y) = (m as usize % W - PAD, m as usize / W - PAD);
            (y * N + x) as u16
        };
        let l1 = hist.last().map_or(u16::MAX, |&m| pos_idx(m));
        let l2 = if hist.len() >= 2 { pos_idx(hist[hist.len() - 2]) } else { u16::MAX };
        req[369..371].copy_from_slice(&l1.to_le_bytes());
        req[371..373].copy_from_slice(&l2.to_le_bytes());

        self.stdin.write_all(&req).ok()?;
        self.stdin.flush().ok()?;

        let mut res = [0u8; 4 + (CELLS + 1) * 4];
        self.stdout.read_exact(&mut res).ok()?;
        if &res[..4] != b"GTR1" {
            return None;
        }
        let mut prior = vec![0f32; SIZE];
        for (t, p) in all_positions().enumerate() {
            let off = 4 + t * 4;
            prior[p as usize] = f32::from_le_bytes(res[off..off + 4].try_into().unwrap());
        }
        Some(prior)
    }
}

static GPU_SIDECAR: OnceLock<Option<std::sync::Mutex<GpuSidecar>>> = OnceLock::new();
static GPU_ALT_ONLY: OnceLock<bool> = OnceLock::new();

fn gpu_alt_only() -> bool {
    *GPU_ALT_ONLY.get_or_init(|| {
        std::env::var("GOMOKU_TF_GPU_ALT_ONLY").ok().is_some_and(|v| v == "1" || v == "true")
    })
}

/// Pre-spawn and warm up the optional GPU sidecar before the first move's clock starts.
pub fn warm_gpu_sidecar(tf_alt: bool) {
    if gpu_alt_only() && !tf_alt {
        return;
    }
    if std::env::var_os("GOMOKU_TF_GPU_CMD").is_none() && std::env::var_os("GOMOKU_TF_GPU_NET").is_none() {
        return;
    }
    static WARMED: OnceLock<()> = OnceLock::new();
    WARMED.get_or_init(|| {
        if let Some(sc) = GPU_SIDECAR.get_or_init(|| GpuSidecar::spawn().map(std::sync::Mutex::new)).as_ref() {
            if let Ok(mut guard) = sc.lock() {
                let dummy = Board::new(crate::board::Rules::SUBJECT);
                let _ = guard.eval(&dummy);
            }
        }
    });
}

/// Probe the optional persistent GPU/CPU transformer sidecar when `GOMOKU_TF_GPU_CMD`
/// or `GOMOKU_TF_GPU_NET` is set. Set `GOMOKU_TF_GPU_ALT_ONLY=1` to restrict it to
/// `tf_alt=1` (for head-to-head arenas against the built-in CPU transformer).
pub fn gpu_root_prior(b: &Board, tf_alt: bool) -> Option<Vec<f32>> {
    if gpu_alt_only() && !tf_alt {
        return None;
    }
    let sc = GPU_SIDECAR.get_or_init(|| GpuSidecar::spawn().map(std::sync::Mutex::new)).as_ref()?;
    let mut guard = sc.lock().ok()?;
    guard.eval(b)
}

/// Compare with the reference outputs written by `tf.py export --samples`:
/// prints the largest differences and returns whether they are within tolerance.
pub fn check(net: &Tf, samples: &str, reference: &str) -> bool {
    const REC: usize = crate::tune::TF_RECORD;
    let data = std::fs::read(samples).expect("samples");
    let rf: Vec<f32> = std::fs::read(reference)
        .expect("reference")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n = rf.len() / (CELLS + 1);
    let threads = std::env::var("TF_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let (mut dp, mut dv) = (0f32, 0f32);
    let start = std::time::Instant::now();
    for i in 0..n {
        let r = &data[i * REC..(i + 1) * REC];
        let out = net.forward(&r[..CELLS], [r[CELLS], r[CELLS + 1]], threads);
        let want = &rf[i * (CELLS + 1)..(i + 1) * (CELLS + 1)];
        for t in 0..CELLS {
            if r[t] == 0 {
                dp = dp.max((out.policy[t] - want[t]).abs());
            }
        }
        dv = dv.max((out.value - want[CELLS]).abs());
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / n.max(1) as f64;
    println!("{n} positions: max |policy diff| {dp:.2e}, max |value diff| {dv:.2e}, {ms:.1} ms per position ({threads} threads, {:?})", isa());
    dp < 2e-3 && dv < 2e-3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Tf {
        // layers 1, d 8, heads 2, ffn 8, deterministic weights.
        let (layers, d, heads, ffn) = (1u32, 8u32, 2u32, 8u32);
        let mut b = b"GMT1".to_vec();
        for v in [layers, d, heads, ffn] {
            b.extend(v.to_le_bytes());
        }
        let (d, ffn) = (d as usize, ffn as usize);
        let n = 1 + 3 * d + 10 * d + d * CAPS + (2 * d + 3 * d * d + d * d + 2 * ffn * d + d * ffn) + d + d + 1 + d * d + d + d + 1;
        let mut s = 12345u32;
        for _ in 0..n {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            b.extend((((s >> 16) as f32 / 65536.0) - 0.5).to_le_bytes());
        }
        Tf::parse(&b).unwrap()
    }

    #[test]
    fn threads_do_not_change_the_output() {
        let net = tiny();
        let mut cells = vec![0u8; CELLS];
        cells[9 * N + 9] = 1;
        cells[9 * N + 10] = 2;
        let a = net.forward(&cells, [1, 0], 1);
        let b = net.forward(&cells, [1, 0], 5);
        assert_eq!(a.policy, b.policy);
        assert_eq!(a.value, b.value);
        assert!(a.policy[9 * N + 9] < -1e3);
    }

    #[test]
    fn built_in_network_loads() {
        let net = Tf::parse(EMBEDDED).expect("nets/transformer.bin");
        let mut cells = vec![0u8; CELLS];
        cells[9 * N + 9] = 2;
        let out = net.forward(&cells, [0, 0], 2);
        assert!(out.policy.iter().all(|p| p.is_finite()) && out.value.is_finite());
    }

    /// The kernel sets this CPU can run.
    fn isas() -> Vec<Isa> {
        #[allow(unused_mut)]
        let mut v = vec![Isa::Generic];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                v.push(Isa::Avx2);
            }
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
                v.push(Isa::Avx512);
            }
        }
        v
    }

    #[test]
    fn gemm_matches_naive_product() {
        let mut s = 7u32;
        let mut rnd = || {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            ((s >> 16) as f32 / 65536.0) - 0.5
        };
        for isa in isas() {
            for &(rows, k, m) in &[(1, 1, 1), (5, 3, 17), (13, 8, 40), (9, 33, 16), (26, 20, 50), (7, 5, 96)] {
                let a: Vec<f32> = (0..rows * k).map(|_| rnd()).collect();
                let w: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
                let lin = Linear::pack(&w, m, k);
                for add in [false, true] {
                    // Output rows wider than m, to see that nothing past m is written.
                    let ldc = m + 3;
                    let c0: Vec<f32> = (0..rows * ldc).map(|_| rnd()).collect();
                    let mut c = c0.clone();
                    let g = Gemm { a: a.as_ptr(), lda: k, rows, k, b: lin.b(), cols: m, c: c.as_mut_ptr(), ldc, add };
                    unsafe { gemm(isa, g) };
                    for r in 0..rows {
                        for j in 0..ldc {
                            let want = if j >= m {
                                c0[r * ldc + j]
                            } else {
                                let p: f32 = (0..k).map(|i| a[r * k + i] * w[j * k + i]).sum();
                                if add { c0[r * ldc + j] + p } else { p }
                            };
                            assert!((c[r * ldc + j] - want).abs() < 1e-5, "{isa:?} {rows}x{k}x{m} add {add} at {r},{j}");
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vector_exp_is_accurate() {
        use std::arch::x86_64::*;
        if !isas().contains(&Isa::Avx2) {
            return;
        }
        let mut worst = 0f32;
        let mut x = -87.3f32;
        while x < 88.0 {
            let mut v = [0f32; 8];
            unsafe { _mm256_storeu_ps(v.as_mut_ptr(), x86::exp8_for_test(_mm256_set1_ps(x))) };
            let want = x.exp();
            worst = worst.max(((v[0] - want) / want).abs());
            x += 0.0137;
        }
        assert!(worst < 4.0 * f32::EPSILON, "relative error {worst}");
        let mut v = [1f32; 8];
        unsafe { _mm256_storeu_ps(v.as_mut_ptr(), x86::exp8_for_test(_mm256_set1_ps(f32::NEG_INFINITY))) };
        assert_eq!(v[0], 0.0);
    }

    #[test]
    fn kernel_sets_agree() {
        let net = Tf::parse(EMBEDDED).expect("nets/transformer.bin");
        let mut cells = vec![0u8; CELLS];
        for (i, t) in [180, 181, 199, 162, 200, 220].iter().enumerate() {
            cells[*t] = 1 + (i % 2) as u8;
        }
        let base = net.forward_with(Isa::Generic, &cells, [1, 2], 3);
        for isa in isas() {
            let out = net.forward_with(isa, &cells, [1, 2], 3);
            let dp = out.policy.iter().zip(&base.policy).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(dp < 1e-4 && (out.value - base.value).abs() < 1e-4, "{isa:?}: policy {dp}, value {} vs {}", out.value, base.value);
            assert_eq!(out.policy, net.forward_with(isa, &cells, [1, 2], 1).policy, "{isa:?}");
        }
    }

    #[test]
    fn rejects_truncated_files() {
        assert!(Tf::parse(b"GMT1\x01\0\0\0").is_err());
        assert!(Tf::parse(b"XXXX").is_err());
    }
}
