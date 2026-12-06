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

use crate::board::{all_positions, Board, N, SIZE};
use crate::pattern::EMPTY;
use std::sync::OnceLock;

const CELLS: usize = N * N;
const CAPS: usize = 10;
const ROPE_BASE: f32 = 100.0;
const EPS: f32 = 1e-6;

struct Block {
    n1: Vec<f32>,
    qkv: Vec<f32>,  // 3d x d
    proj: Vec<f32>, // d x d
    n2: Vec<f32>,
    gate_up: Vec<f32>, // 2ffn x d
    down: Vec<f32>,    // d x ffn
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

/// out = inp W^T for `rows` input rows of length n and a row-major
/// `[m][n]` matrix; four rows share each pass over a weight row.
fn matmul(w: &[f32], inp: &[f32], out: &mut [f32], n: usize, m: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU supports the features the function is compiled for.
        unsafe { matmul_avx2(w, inp, out, n, m) };
        return;
    }
    matmul_generic::<false>(w, inp, out, n, m);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_avx2(w: &[f32], inp: &[f32], out: &mut [f32], n: usize, m: usize) {
    matmul_generic::<true>(w, inp, out, n, m);
}

/// FMA: fused multiply-add (only where the CPU has it; elsewhere `mul_add`
/// would be a slow library call).
#[inline(always)]
fn matmul_generic<const FMA: bool>(w: &[f32], inp: &[f32], out: &mut [f32], n: usize, m: usize) {
    let rows = inp.len() / n;
    let n8 = n / 8 * 8;
    let mut r = 0;
    while r + 4 <= rows {
        let xs: [&[f32]; 4] = std::array::from_fn(|j| &inp[(r + j) * n..(r + j + 1) * n]);
        for o in 0..m {
            let wr = &w[o * n..(o + 1) * n];
            let mut acc = [[0f32; 8]; 4];
            for k in (0..n8).step_by(8) {
                let wv: &[f32; 8] = wr[k..k + 8].try_into().unwrap();
                for j in 0..4 {
                    let xv: &[f32; 8] = xs[j][k..k + 8].try_into().unwrap();
                    for i in 0..8 {
                        acc[j][i] = if FMA { xv[i].mul_add(wv[i], acc[j][i]) } else { acc[j][i] + xv[i] * wv[i] };
                    }
                }
            }
            for j in 0..4 {
                let mut s = acc[j].iter().sum::<f32>();
                for kk in n8..n {
                    s += xs[j][kk] * wr[kk];
                }
                out[(r + j) * m + o] = s;
            }
        }
        r += 4;
    }
    for rr in r..rows {
        matvec(w, &inp[rr * n..(rr + 1) * n], &mut out[rr * m..(rr + 1) * m]);
    }
}

fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + EPS).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * r * w[i];
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Run `f(first_row, rows)` over `rows` (a buffer of `n` rows of `width`
/// values) split into contiguous chunks, one per thread.
fn par_rows<F>(buf: &mut [f32], width: usize, threads: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let n = buf.len() / width;
    let per = n.div_ceil(threads.max(1)).max(1);
    if threads <= 1 {
        f(0, buf);
        return;
    }
    std::thread::scope(|sc| {
        for (i, chunk) in buf.chunks_mut(per * width).enumerate() {
            let f = &f;
            sc.spawn(move || f(i * per, chunk));
        }
    });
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
                qkv: r.f32s(3 * d * d)?,
                proj: r.f32s(d * d)?,
                n2: r.f32s(d)?,
                gate_up: r.f32s(2 * ffn * d)?,
                down: r.f32s(d * ffn)?,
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
        let d = self.d;
        let hd = d / self.heads;
        let half = hd / 2;
        let ffn = self.ffn;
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
        let mut qkv = vec![0f32; CELLS * 3 * d];
        let mut att = vec![0f32; CELLS * d];
        let inv_sqrt = 1.0 / (hd as f32).sqrt();
        for blk in &self.blocks {
            // q, k, v with rotary positions on q and k.
            par_rows(&mut qkv, 3 * d, threads, |t0, out| {
                let rows = out.len() / (3 * d);
                let mut h = vec![0f32; rows * d];
                for i in 0..rows {
                    rms_norm(&x[(t0 + i) * d..(t0 + i + 1) * d], &blk.n1, &mut h[i * d..(i + 1) * d]);
                }
                matmul(&blk.qkv, &h, out, d, 3 * d);
                for (i, row) in out.chunks_exact_mut(3 * d).enumerate() {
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
            });
            // Attention over all cells.
            let qkv_ref = &qkv;
            par_rows(&mut att, d, threads, |t0, out| {
                let mut p = vec![0f32; CELLS];
                for (i, row) in out.chunks_exact_mut(d).enumerate() {
                    let t = t0 + i;
                    for hh in 0..self.heads {
                        let q = &qkv_ref[t * 3 * d + hh * hd..t * 3 * d + (hh + 1) * hd];
                        let mut m = f32::NEG_INFINITY;
                        for (j, pj) in p.iter_mut().enumerate() {
                            let k = &qkv_ref[j * 3 * d + d + hh * hd..j * 3 * d + d + (hh + 1) * hd];
                            *pj = dot(q, k) * inv_sqrt;
                            m = m.max(*pj);
                        }
                        let mut z = 0.0;
                        for pj in p.iter_mut() {
                            *pj = (*pj - m).exp();
                            z += *pj;
                        }
                        let o = &mut row[hh * hd..(hh + 1) * hd];
                        o.fill(0.0);
                        for (j, &pj) in p.iter().enumerate() {
                            let v = &qkv_ref[j * 3 * d + 2 * d + hh * hd..j * 3 * d + 2 * d + (hh + 1) * hd];
                            for k in 0..hd {
                                o[k] += pj * v[k];
                            }
                        }
                        for v in o.iter_mut() {
                            *v /= z;
                        }
                    }
                }
            });
            // Output projection and SwiGLU feed-forward, both residual.
            let att_ref = &att;
            par_rows(&mut x, d, threads, |t0, xs| {
                let n = xs.len() / d;
                let mut tmp = vec![0f32; n * d];
                matmul(&blk.proj, &att_ref[t0 * d..(t0 + n) * d], &mut tmp, d, d);
                for (v, t) in xs.iter_mut().zip(&tmp) {
                    *v += t;
                }
                let mut h = vec![0f32; n * d];
                for i in 0..n {
                    rms_norm(&xs[i * d..(i + 1) * d], &blk.n2, &mut h[i * d..(i + 1) * d]);
                }
                let mut gu = vec![0f32; n * 2 * ffn];
                matmul(&blk.gate_up, &h, &mut gu, d, 2 * ffn);
                let mut m = vec![0f32; n * ffn];
                for i in 0..n {
                    for k in 0..ffn {
                        m[i * ffn + k] = silu(gu[i * 2 * ffn + k]) * gu[i * 2 * ffn + ffn + k];
                    }
                }
                matmul(&blk.down, &m, &mut tmp, ffn, d);
                for (v, t) in xs.iter_mut().zip(&tmp) {
                    *v += t;
                }
            });
        }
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
    println!("{n} positions: max |policy diff| {dp:.2e}, max |value diff| {dv:.2e}, {ms:.1} ms per position ({threads} threads)");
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

    #[test]
    fn rejects_truncated_files() {
        assert!(Tf::parse(b"GMT1\x01\0\0\0").is_err());
        assert!(Tf::parse(b"XXXX").is_err());
    }
}
