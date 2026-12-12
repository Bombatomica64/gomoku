//! Learned move ordering (`pol=K`): a linear policy made only of table lookups,
//! after pierrelgol's Zig engine.
//!
//! A candidate cell's score approximates, in 1/256 nats, the log-probability
//! that the engine plays it. It is the sum of:
//! - one entry per direction for the cell's line key (the 8 neighbours, the
//!   same keys the pattern tables use), seen from the side to move and folded
//!   with its mirror image, so `XX.` and `.XX` share a weight;
//! - one entry for the pair (our combined pattern, the opponent's) at the cell;
//! - three entries for captures: pairs this move captures, pairs the opponent
//!   could capture by playing here, and capture threats it makes, each crossed
//!   with the pairs already captured.
//!
//! Features come from [`features`], which `--dumppol` also writes for the
//! trainer (`tools/nn/policy.py`), so training and search see the same thing.

use std::sync::OnceLock;

use crate::board::{Board, Pos};
use crate::pattern::NP4;

pub const LINE: usize = 1 << 16;
pub const COMBO: usize = NP4 * NP4;
pub const CAP: usize = 4 * 6;

#[derive(Clone, Copy, Debug, Default)]
pub struct Feat {
    pub keys: [u16; 4],
    pub combo: u16,
    pub mycap: u8,
    pub opcap: u8,
    pub thr: u8,
}

/// Line key from the side to move's point of view (own stones = 1, opponent's
/// = 2), folded with its mirror image.
#[inline]
fn rel_key(key: u16, white: bool) -> u16 {
    let mut k = key;
    if white {
        // Swap 1 and 2 in every 2-bit slot; 0 (empty) and 3 (wall) stay.
        let lo = k & 0x5555;
        let hi = (k >> 1) & 0x5555;
        let swap = lo ^ hi; // slots holding 1 or 2
        k ^= swap | (swap << 1);
    }
    let mut m = 0u16;
    for s in 0..8 {
        m |= ((k >> (2 * s)) & 3) << (2 * (7 - s));
    }
    k.min(m)
}

#[inline]
fn cap_index(count: usize, captured: u8) -> u8 {
    (count.min(3) * 6 + (captured as usize).min(5)) as u8
}

/// Features of empty cell `c` for the side to move. `my_caps` / `op_caps`
/// list the cells where each side captures (once per pair), `my_threats` the
/// cells where the side to move makes a capture threat (`Board::capture_scan`).
pub fn features(b: &Board, c: Pos, my_caps: &[Pos], op_caps: &[Pos], my_threats: &[Pos]) -> Feat {
    let me = b.side as usize;
    let op = 1 - me;
    let white = me == 1;
    let ci = c as usize;
    let mut keys = [0u16; 4];
    for (d, k) in keys.iter_mut().enumerate() {
        *k = rel_key(b.key(c, d), white);
    }
    let n_my = my_caps.iter().filter(|&&x| x == c).count();
    let n_op = op_caps.iter().filter(|&&x| x == c).count();
    let n_thr = my_threats.iter().filter(|&&x| x == c).count();
    Feat {
        keys,
        combo: (b.p4[me][ci] as usize * NP4 + b.p4[op][ci] as usize) as u16,
        mycap: cap_index(n_my, b.captures[me]),
        opcap: cap_index(n_op, b.captures[op]),
        thr: cap_index(n_thr, b.captures[me]),
    }
}

pub struct Policy {
    line: Vec<i16>,
    /// `line` expanded over raw board keys, per side to move (no colour swap
    /// or mirror folding at search time).
    raw: [Vec<i16>; 2],
    /// Packed `(raw[me][key] as u16) | ((cap_info_rel[me][key] as u32) << 16)`:
    /// high 16 bits hold 4-bit counts `(my_caps) | (op_caps << 4) | (my_threats << 8)`
    /// for one line key from `me`'s perspective, so 4 loads give both the policy
    /// line score and exact capture/threat counts with zero extra cache misses.
    raw_packed: [Vec<u32>; 2],
    combo: [i32; COMBO],
    mycap: [i32; CAP],
    opcap: [i32; CAP],
    thr: [i32; CAP],
}

impl Policy {
    #[inline]
    pub fn score(&self, f: &Feat) -> i32 {
        let mut s = self.combo[f.combo as usize]
            + self.mycap[f.mycap as usize]
            + self.opcap[f.opcap as usize]
            + self.thr[f.thr as usize];
        for &k in &f.keys {
            s += self.line[k as usize] as i32;
        }
        s
    }

    /// Score of empty cell `c` for the side to move, from the board alone
    /// (same value as `score(&features(..))`).
    #[inline]
    pub fn score_at(&self, b: &Board, c: Pos, my_caps: &[Pos], op_caps: &[Pos], my_threats: &[Pos]) -> i32 {
        let me = b.side as usize;
        let op = 1 - me;
        let ci = c as usize;
        let raw = &self.raw[me];
        let mut s = self.combo[b.p4[me][ci] as usize * NP4 + b.p4[op][ci] as usize];
        for d in 0..4 {
            s += raw[b.key(c, d) as usize] as i32;
        }
        if b.rules.captures {
            let n_my = my_caps.iter().filter(|&&x| x == c).count();
            let n_op = op_caps.iter().filter(|&&x| x == c).count();
            let n_thr = my_threats.iter().filter(|&&x| x == c).count();
            s += self.mycap[cap_index(n_my, b.captures[me]) as usize]
                + self.opcap[cap_index(n_op, b.captures[op]) as usize]
                + self.thr[cap_index(n_thr, b.captures[me]) as usize];
        }
        s
    }

    /// Precomputed capture score when `(n_my, n_op, n_thr) == (0, 0, 0)`.
    #[inline(always)]
    pub fn zero_cap_score(&self, my_captured: u8, op_captured: u8) -> i32 {
        self.mycap[cap_index(0, my_captured) as usize]
            + self.opcap[cap_index(0, op_captured) as usize]
            + self.thr[cap_index(0, my_captured) as usize]
    }

    /// Combined policy score AND capture/threat counts `(pol_score, n_my, n_op, n_thr)`
    /// from the cell's 4 line keys alone (zero `capture_scan`, zero extra cache misses).
    #[inline(always)]
    pub fn score_and_caps(&self, b: &Board, ci: usize, me: usize, op: usize, cap0: i32) -> (i32, usize, usize, usize) {
        let rp = &self.raw_packed[me];
        let k = b.keys_at(ci);
        let (p0, p1, p2, p3) = unsafe {
            (
                *rp.get_unchecked(k[0] as usize),
                *rp.get_unchecked(k[1] as usize),
                *rp.get_unchecked(k[2] as usize),
                *rp.get_unchecked(k[3] as usize),
            )
        };
        let mut s = unsafe {
            *self.combo.get_unchecked(*b.p4[me].get_unchecked(ci) as usize * NP4 + *b.p4[op].get_unchecked(ci) as usize)
        } + (p0 as i16 as i32)
            + (p1 as i16 as i32)
            + (p2 as i16 as i32)
            + (p3 as i16 as i32);
        let csum = (p0 >> 16) + (p1 >> 16) + (p2 >> 16) + (p3 >> 16);
        let n_my = (csum & 0xF) as usize;
        let n_op = ((csum >> 4) & 0xF) as usize;
        let n_thr = ((csum >> 8) & 0xF) as usize;
        if b.rules.captures {
            if csum == 0 {
                s += cap0;
            } else {
                s += unsafe {
                    *self.mycap.get_unchecked(cap_index(n_my, b.captures[me]) as usize)
                        + *self.opcap.get_unchecked(cap_index(n_op, b.captures[op]) as usize)
                        + *self.thr.get_unchecked(cap_index(n_thr, b.captures[me]) as usize)
                };
            }
        }
        (s, n_my, n_op, n_thr)
    }

    /// File format: `GPL1`, then little-endian i16 line[LINE], i32 combo[COMBO],
    /// i32 mycap[CAP], i32 opcap[CAP], i32 thr[CAP].
    pub fn parse(data: &[u8]) -> Option<Policy> {
        let want = 4 + 2 * LINE + 4 * (COMBO + 3 * CAP);
        if data.len() != want || &data[..4] != b"GPL1" {
            return None;
        }
        let mut off = 4;
        let line: Vec<i16> = (0..LINE)
            .map(|i| i16::from_le_bytes([data[off + 2 * i], data[off + 2 * i + 1]]))
            .collect();
        let raw: [Vec<i16>; 2] =
            [false, true].map(|white| (0..LINE).map(|k| line[rel_key(k as u16, white) as usize]).collect());
        let cap_tab = &crate::pattern::tables().cap_info;
        let raw_packed: [Vec<u32>; 2] = [0usize, 1usize].map(|me| {
            (0..LINE)
                .map(|k| {
                    let ci = cap_tab[k];
                    let (my_c, op_c, my_t) = if me == 0 {
                        ((ci & 3) as u32, ((ci >> 2) & 3) as u32, ((ci >> 4) & 3) as u32)
                    } else {
                        (((ci >> 2) & 3) as u32, (ci & 3) as u32, ((ci >> 6) & 3) as u32)
                    };
                    let caps = my_c | (op_c << 4) | (my_t << 8);
                    (raw[me][k] as u16 as u32) | (caps << 16)
                })
                .collect()
        });
        off += 2 * LINE;
        let mut rd = |out: &mut [i32]| {
            for v in out.iter_mut() {
                *v = i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                off += 4;
            }
        };
        let mut p = Policy { line, raw, raw_packed, combo: [0; COMBO], mycap: [0; CAP], opcap: [0; CAP], thr: [0; CAP] };
        rd(&mut p.combo);
        rd(&mut p.mycap);
        rd(&mut p.opcap);
        rd(&mut p.thr);
        Some(p)
    }
}

static EMBEDDED: &[u8] = include_bytes!("../nets/policy.bin");
static POLICY: OnceLock<Option<Policy>> = OnceLock::new();

/// The policy from `GOMOKU_POL` if set, else the built-in one.
pub fn policy() -> Option<&'static Policy> {
    POLICY
        .get_or_init(|| match std::env::var_os("GOMOKU_POL") {
            Some(path) => std::fs::read(&path).ok().and_then(|d| Policy::parse(&d)),
            None => Policy::parse(EMBEDDED),
        })
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_at_matches_features() {
        let mut data = b"GPL1".to_vec();
        for i in 0..LINE {
            data.extend_from_slice(&((i as i64 * 7919 % 2001 - 1000) as i16).to_le_bytes());
        }
        for i in 0..COMBO + 3 * CAP {
            data.extend_from_slice(&((i as i32 * 37) % 500).to_le_bytes());
        }
        let p = Policy::parse(&data).unwrap();
        let mut b = Board::new(crate::board::Rules::SUBJECT);
        for &(x, y) in &[(9, 9), (10, 10), (9, 10), (11, 11), (8, 10), (10, 9), (12, 12)] {
            b.make(crate::board::pos(x, y));
        }
        let (mut mc, mut oc, mut th) = (Vec::new(), Vec::new(), Vec::new());
        b.capture_scan(b.side, Some(&mut mc), Some(&mut th));
        b.capture_scan(1 - b.side, Some(&mut oc), None);
        for c in crate::board::all_positions() {
            if b.at(c) == crate::pattern::EMPTY {
                let want = p.score(&features(&b, c, &mc, &oc, &th));
                assert_eq!(p.score_at(&b, c, &mc, &oc, &th), want);
                let me = b.side as usize;
                let op = 1 - me;
                let cap0 = p.zero_cap_score(b.captures[me], b.captures[op]);
                let (got, nm, no, nt) = p.score_and_caps(&b, c as usize, me, op, cap0);
                assert_eq!(got, want);
                assert_eq!(nm, mc.iter().filter(|&&x| x == c).count());
                assert_eq!(no, oc.iter().filter(|&&x| x == c).count());
                assert_eq!(nt, th.iter().filter(|&&x| x == c).count());
            }
        }
    }

    #[test]
    fn rel_key_swaps_colours_and_folds_mirror() {
        // own stone at slot 0, opponent at slot 7
        let k: u16 = 1 | (2 << 14);
        assert_eq!(rel_key(k, false), rel_key(2 | (1 << 14), true));
        // mirror of (1 at slot 0) is (1 at slot 7)
        assert_eq!(rel_key(1, false), rel_key(1 << 14, false));
        // walls and empties untouched by the colour swap
        assert_eq!(rel_key(3, true), rel_key(3, false));
    }
}
