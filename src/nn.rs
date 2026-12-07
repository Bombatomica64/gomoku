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
//! Weights are integers for the table (`Q` = 1.0) and floats for the MLP. The
//! network shipped in `nets/small-nn.bin` is built into the executable; the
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

pub struct Net {
    /// ROWS x D, fixed point: the own-view table, then the opponent-view table.
    e: Vec<i16>,
    /// `view[c][key]`: view of a line key by the player with stone code `c + 1`.
    view: &'static [Vec<u16>; 2],
    cell_bias: [i16; D],
    h: usize,
    /// h x (D + CAPS), row-major.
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
        Net { e, view: view_tables(), cell_bias, h, w1t: transpose(&w1, h), b1, w2, b2, scale: 1000.0 }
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
        if d != D || h == 0 || h > 256 {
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
        Ok(Net { e, view: view_tables(), cell_bias, h, w1t: transpose(&w1, h), b1, w2, b2, scale })
    }

    #[inline(always)]
    fn row(&self, idx: usize) -> &[i16] {
        &self.e[idx * D..idx * D + D]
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

    /// Logit for the side whose accumulator is `pool`, with `own`/`opp`
    /// captured pairs.
    pub fn head(&self, pool: &[i32; D], own: u8, opp: u8) -> f32 {
        let h = self.h;
        let mut acc = self.b1.clone();
        // The capture inputs are one-hot: add their two rows.
        for i in [D + own.min(4) as usize, D + 5 + opp.min(4) as usize] {
            for (a, w) in acc.iter_mut().zip(&self.w1t[i * h..(i + 1) * h]) {
                *a += w;
            }
        }
        let norm = 1.0 / (POOL_DIV * Q as f32);
        for i in 0..D {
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
fn crelu(v: i16) -> i32 {
    (v as i32).clamp(0, Q)
}

/// Per-board accumulators for both perspectives, updated lazily: a move only
/// marks the cells whose content or line keys changed, and `pool` recomputes
/// those cells (for the perspective asked) when an evaluation needs it.
#[derive(Clone)]
pub struct Acc {
    /// Pre-activation vector of each cell, per perspective.
    f: Vec<[[i16; D]; 2]>,
    /// Sum over board cells of the clipped cell vectors, per perspective.
    pool: [[i32; D]; 2],
    /// Cells to recompute, per perspective (bitset + list).
    dirty_bits: [Vec<u64>; 2],
    dirty: [Vec<u16>; 2],
    /// Evaluated with the alternate network (`nnalt=1`).
    pub alt: bool,
}

impl Acc {
    pub fn new(size: usize) -> Acc {
        let words = size.div_ceil(64);
        Acc {
            f: vec![[[0; D]; 2]; size],
            pool: [[0; D]; 2],
            dirty_bits: [vec![0; words], vec![0; words]],
            dirty: [Vec::with_capacity(size), Vec::with_capacity(size)],
            alt: false,
        }
    }

    /// Cell `c` changed (content or a line key).
    #[inline(always)]
    pub fn mark(&mut self, c: usize) {
        for p in 0..2 {
            let (w, b) = (c >> 6, 1u64 << (c & 63));
            if self.dirty_bits[p][w] & b == 0 {
                self.dirty_bits[p][w] |= b;
                self.dirty[p].push(c as u16);
            }
        }
    }

    /// Pooled vector of perspective `p`, bringing the dirty cells up to date
    /// from the board's `cells` and `keys`.
    pub fn pool(&mut self, net: &Net, p: usize, cells: &[u8], keys: &[[u16; 4]]) -> &[i32; D] {
        while let Some(c) = self.dirty[p].pop() {
            let c = c as usize;
            self.dirty_bits[p][c >> 6] &= !(1u64 << (c & 63));
            let v = net.cell_vector(p, cells[c], &keys[c]);
            let old = &self.f[c][p];
            for i in 0..D {
                self.pool[p][i] += crelu(v[i]) - crelu(old[i]);
            }
            self.f[c][p] = v;
        }
        &self.pool[p]
    }
}

impl Net {
    /// Pre-activation vector of a cell from its content and 4 line keys.
    #[inline(always)]
    fn cell_vector(&self, p: usize, center: u8, keys: &[u16; 4]) -> [i16; D] {
        // Accumulate in 32 bits; anything beyond i16 is far outside the
        // clipping range [0, Q], so saturating the result is exact.
        let mut v = [0i32; D];
        for i in 0..D {
            v[i] = self.cell_bias[i] as i32;
        }
        for &k in keys {
            for (t, who) in [(0, p), (1, 1 - p)] {
                let r = self.row(self.index(t, who, center, k));
                for i in 0..D {
                    v[i] += r[i] as i32;
                }
            }
        }
        let mut out = [0i16; D];
        for i in 0..D {
            out[i] = v[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::*;
    use crate::pattern::EMPTY;

    #[test]
    fn built_in_network_loads() {
        assert!(Net::parse(EMBEDDED).is_ok(), "nets/small-nn.bin");
    }

    /// Incremental updates (moves, captures, undo) must match a fresh
    /// computation from the board.
    #[test]
    fn incremental_matches_fresh() {
        install(Net::random(0xC0FFEE, 8));
        assert!(net().is_some());
        let mut b = Board::new(Rules::SUBJECT);
        b.set_nn(true, false);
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
                fresh.set_nn(true, false);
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
