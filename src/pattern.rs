//! Line-pattern lookup tables.
//!
//! For every empty cell and each of the 4 line directions we keep a 16-bit
//! "line key": the contents (2 bits each) of the 4 cells on each side of it.
//! A precomputed table maps (player, key) to the pattern that player would
//! create on that line by playing the cell. Everything the engine knows about
//! shapes (threat detection, move ordering, evaluation, the free-three rule)
//! comes from these tables, so the hot path is a handful of array lookups.

use std::sync::OnceLock;

pub const EMPTY: u8 = 0;
pub const WALL: u8 = 3;

/// Single-line pattern, ordered by strength.
pub const NONE: u8 = 0;
pub const B1: u8 = 1; // blocked one
pub const F1: u8 = 2; // free one
pub const B2: u8 = 3; // blocked two (can only become a blocked three)
pub const F2: u8 = 4; // free two (can become a free three)
pub const B3: u8 = 5; // blocked three (can become a four)
pub const F3: u8 = 6; // free three (can become an open four)
pub const B4: u8 = 7; // four with a single completion point
pub const F4: u8 = 8; // open four (or a double four on one line)
pub const F5: u8 = 9; // five or more
pub const NPAT: usize = 10;

pub const PAT_NAMES: [&str; NPAT] = ["-", "B1", "F1", "B2", "F2", "B3", "F3", "B4", "F4", "F5"];

/// Combined (4-direction) cell pattern, ordered by strength.
pub const P4_NONE: u8 = 0;
pub const P4_F2: u8 = 1;
pub const P4_B3: u8 = 2;
pub const P4_F2X2: u8 = 3;
pub const P4_B3_PLUS: u8 = 4;
pub const P4_F3: u8 = 5;
pub const P4_F3_PLUS: u8 = 6;
pub const P4_F3X2: u8 = 7;
pub const P4_B4: u8 = 8;
pub const P4_B4_PLUS: u8 = 9;
pub const P4_B4_F3: u8 = 10;
pub const P4_F4: u8 = 11; // open four or double four: unstoppable without captures
pub const P4_FIVE: u8 = 12;
pub const NP4: usize = 13;

pub const P4_NAMES: [&str; NP4] = [
    "none", "F2", "B3", "F2x2", "B3+", "F3", "F3+", "F3x2", "B4", "B4+", "B4F3", "F4", "FIVE",
];

pub const ORD_PAT: [i32; NPAT] = [0, 1, 2, 3, 6, 6, 14, 14, 30, 40];

pub struct Tables {
    /// pattern[player][key]
    pub pattern: [Vec<u8>; 2],
    /// Packed patterns: `pattern[0][key] | (pattern[1][key] << 4)` (64 KB, 1 lookup for both players).
    pub pattern_packed: Vec<u8>,
    /// Packed P4-relevant patterns: `PAT_R[pattern[0][key]] | (PAT_R[pattern[1][key]] << 4)` (64 KB).
    pub pat_r_packed: Vec<u8>,
    /// Packed threat-only patterns (`>= F3`): `PAT_T[pattern[0][key]] | (PAT_T[pattern[1][key]] << 4)` (64 KB).
    /// Collapses `NONE..=B3` to 0 so NN-mode `Board::make`/`unmake` only touches `F3/B4/F4/F5` cells.
    pub pat_t_packed: Vec<u8>,
    /// 8 KB L1-resident bitset: bit `k` is set iff `pat_t_packed[k] != 0` (`>= F3` for either player).
    pub has_threat_pat: Box<[u64; 1024]>,
    /// Precomputed `ORD_PAT[pat_me] + ORD_PAT[pat_op] / 2` per `[me][key]` (values `0..=60`).
    pub ord_pat_key: [Vec<u8>; 2],
    /// free_three[player][key]: playing the centre forms a free three
    /// (an alignment that can become `.XXXX.` with one more stone), exactly as
    /// the subject's double-three rule defines it.
    pub free_three: [Vec<bool>; 2],
    /// combo[index of 4 patterns] -> P4 code
    pub combo: Vec<u8>,
    /// Compact 4 KB combo table indexed by `((r0<<9)|(r1<<6)|(r2<<3)|r3)` where `r = pat.saturating_sub(3)`.
    pub combo_fast: Vec<u8>,
    /// Compact 4 KB threat-only combo table indexed by `PAT_T` nibbles (`0=<F3, 1=F3, 2=B4, 3=F4, 4=F5`).
    /// Exact for `P4_FIVE`, `P4_F4`, `P4_B4_F3`, `four_set` (`>= P4_B4`), and `is_double_three` (`>= P4_F3X2`).
    pub combo_fast_t: Vec<u8>,
    /// Packed capture counts along one line key:
    /// bits 0..2: black captures (0..=2), bits 2..4: white captures (0..=2),
    /// bits 4..6: black capture threats (0..=2), bits 6..8: white capture threats (0..=2).
    pub cap_info: Vec<u8>,
}

impl Tables {
    #[inline(always)]
    pub fn has_threat(&self, key: u16) -> bool {
        unsafe { (*self.has_threat_pat.get_unchecked((key >> 6) as usize) >> (key & 63)) & 1 != 0 }
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub fn tables() -> &'static Tables {
    TABLES.get_or_init(build)
}

#[inline(always)]
pub fn combo_index(p: [u8; 4]) -> usize {
    p[0] as usize * 1000 + p[1] as usize * 100 + p[2] as usize * 10 + p[3] as usize
}

const PAT_R: [usize; 16] = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0];
const PAT_T: [u8; 16] = [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0];

/// Fast combined P4 lookup from a cell's 4 packed directional patterns (`u32` of 4 bytes,
/// each byte `pat_black | (pat_white << 4)`), for player `shift / 4` (`0` black, `4` white).
#[inline(always)]
pub fn combo_fast_u32(t: &Tables, cell_pat: u32, shift: u32) -> u8 {
    let v = (cell_pat >> shift) & 0x0F0F_0F0F;
    let idx = (PAT_R[(v & 0xF) as usize] << 9)
        | (PAT_R[((v >> 8) & 0xF) as usize] << 6)
        | (PAT_R[((v >> 16) & 0xF) as usize] << 3)
        | PAT_R[(v >> 24) as usize];
    // SAFETY: each PAT_R entry is in 0..=6 < 8, so idx < 4096 == combo_fast.len().
    unsafe { *t.combo_fast.get_unchecked(idx) }
}

/// Fast combined P4 lookup when `cell_pat_r` already stores `PAT_R` nibbles (`0..=6`).
#[inline(always)]
pub fn combo_fast_r(t: &Tables, cell_pat_r: u32, shift: u32) -> u8 {
    let v = (cell_pat_r >> shift) & 0x0707_0707;
    let idx = (((v & 7) << 9) | (((v >> 8) & 7) << 6) | (((v >> 16) & 7) << 3) | (v >> 24)) as usize;
    // SAFETY: each nibble is in 0..=6 < 8, so idx < 4096 == combo_fast.len().
    unsafe { *t.combo_fast.get_unchecked(idx) }
}

/// Fast threat-only P4 lookup when `cell_pat_t` stores `PAT_T` nibbles (`0..=4`).
#[inline(always)]
pub fn combo_fast_t(t: &Tables, cell_pat_t: u32, shift: u32) -> u8 {
    let v = (cell_pat_t >> shift) & 0x0707_0707;
    let idx = (((v & 7) << 9) | (((v >> 8) & 7) << 6) | (((v >> 16) & 7) << 3) | (v >> 24)) as usize;
    // SAFETY: each nibble is in 0..=4 < 8, so idx < 4096 == combo_fast_t.len().
    unsafe { *t.combo_fast_t.get_unchecked(idx) }
}

/// Slot (0..8) of the neighbour at signed distance `i` (-4..=4, i != 0).
#[inline(always)]
pub const fn slot(i: isize) -> u32 {
    if i < 0 {
        (i + 4) as u32
    } else {
        (i + 3) as u32
    }
}

fn decode(key: u16, me: u8) -> [u8; 9] {
    let mut line = [0u8; 9];
    for i in -4isize..=4 {
        let idx = (i + 4) as usize;
        if i == 0 {
            line[idx] = me;
        } else {
            line[idx] = ((key >> (2 * slot(i))) & 3) as u8;
        }
    }
    line
}

fn encode(line: &[u8; 9]) -> u16 {
    let mut key = 0u16;
    for i in -4isize..=4 {
        if i != 0 {
            key |= (line[(i + 4) as usize] as u16) << (2 * slot(i));
        }
    }
    key
}

fn run_through_center(line: &[u8; 9], me: u8) -> usize {
    let mut n = 1;
    let mut i = 3;
    while i >= 0 && line[i as usize] == me {
        n += 1;
        i -= 1;
    }
    let mut j = 5;
    while j < 9 && line[j] == me {
        n += 1;
        j += 1;
    }
    n
}

fn classify(key: u16, me: u8, memo: &mut [u8]) -> u8 {
    if memo[key as usize] != 255 {
        return memo[key as usize];
    }
    let mut line = decode(key, me);
    let res = if run_through_center(&line, me) >= 5 {
        F5
    } else {
        let mut completions = 0;
        for e in 0..9 {
            if e != 4 && line[e] == EMPTY {
                line[e] = me;
                if run_through_center(&line, me) >= 5 {
                    completions += 1;
                }
                line[e] = EMPTY;
            }
        }
        if completions >= 2 {
            F4
        } else if completions == 1 {
            B4
        } else {
            let mut best = NONE;
            for e in 0..9 {
                if e != 4 && line[e] == EMPTY {
                    line[e] = me;
                    let sub = classify(encode(&line), me, memo);
                    line[e] = EMPTY;
                    let down = match sub {
                        F4 => F3,
                        B4 => B3,
                        F3 => F2,
                        B3 => B2,
                        F2 => F1,
                        B2 => B1,
                        _ => NONE,
                    };
                    best = best.max(down);
                }
            }
            best
        }
    };
    memo[key as usize] = res;
    res
}

/// Subject definition: a free three is three aligned stones that, if not
/// blocked, can become a four with two unobstructed extremities (`.XXXX.`).
fn is_free_three(key: u16, me: u8) -> bool {
    let mut line = decode(key, me);
    for e in 0..9 {
        if e == 4 || line[e] != EMPTY {
            continue;
        }
        line[e] = me;
        // window a..=a+5 with stones at a+1..=a+4 (must include centre 4)
        for a in 0..=3usize {
            if line[a] == EMPTY
                && line[a + 5] == EMPTY
                && (a + 1..=a + 4).all(|k| line[k] == me)
                && (a + 1..=a + 4).contains(&e)
            {
                return true;
            }
        }
        line[e] = EMPTY;
    }
    false
}

fn combine(p: [u8; 4]) -> u8 {
    let mut n = [0u8; NPAT];
    for &x in &p {
        n[x as usize] += 1;
    }
    if n[F5 as usize] > 0 {
        P4_FIVE
    } else if n[F4 as usize] > 0 || n[B4 as usize] >= 2 {
        P4_F4
    } else if n[B4 as usize] > 0 && n[F3 as usize] > 0 {
        P4_B4_F3
    } else if n[B4 as usize] > 0 && (n[B3 as usize] + n[F2 as usize]) > 0 {
        P4_B4_PLUS
    } else if n[B4 as usize] > 0 {
        P4_B4
    } else if n[F3 as usize] >= 2 {
        P4_F3X2
    } else if n[F3 as usize] > 0 && (n[B3 as usize] + n[F2 as usize]) > 0 {
        P4_F3_PLUS
    } else if n[F3 as usize] > 0 {
        P4_F3
    } else if n[B3 as usize] > 0 && (n[B3 as usize] + n[F2 as usize]) >= 2 {
        P4_B3_PLUS
    } else if n[F2 as usize] >= 2 {
        P4_F2X2
    } else if n[B3 as usize] > 0 {
        P4_B3
    } else if n[F2 as usize] > 0 {
        P4_F2
    } else {
        P4_NONE
    }
}

fn build() -> Tables {
    let mut pattern = [vec![0u8; 65536], vec![0u8; 65536]];
    let mut free_three = [vec![false; 65536], vec![false; 65536]];
    for p in 0..2 {
        let me = p as u8 + 1;
        let mut memo = vec![255u8; 65536];
        for key in 0..=u16::MAX {
            let pat = classify(key, me, &mut memo);
            pattern[p][key as usize] = pat;
            // A line that is already a four (`XXX.X`, `XXXX.`) is not "an
            // alignment of three stones", even when one more stone would make
            // `.XXXX.`: four-three is not a double-three.
            free_three[p][key as usize] = pat < B4 && is_free_three(key, me);
        }
    }
    let mut pattern_packed = vec![0u8; 65536];
    let mut pat_r_packed = vec![0u8; 65536];
    let mut pat_t_packed = vec![0u8; 65536];
    let mut has_threat_pat = Box::new([0u64; 1024]);
    let mut ord_pat_key = [vec![0u8; 65536], vec![0u8; 65536]];
    let mut cap_info = vec![0u8; 65536];
    for key in 0..65536usize {
        let p0 = pattern[0][key];
        let p1 = pattern[1][key];
        pattern_packed[key] = p0 | (p1 << 4);
        pat_r_packed[key] = (PAT_R[p0 as usize] as u8) | ((PAT_R[p1 as usize] as u8) << 4);
        let pt = PAT_T[p0 as usize] | (PAT_T[p1 as usize] << 4);
        pat_t_packed[key] = pt;
        if pt != 0 {
            has_threat_pat[key >> 6] |= 1u64 << (key & 63);
        }
        ord_pat_key[0][key] = (ORD_PAT[p0 as usize] + ORD_PAT[p1 as usize] / 2) as u8;
        ord_pat_key[1][key] = (ORD_PAT[p1 as usize] + ORD_PAT[p0 as usize] / 2) as u8;
        // Slots along a line: left (-1,-2,-3) are slots (3,2,1); right (+1,+2,+3) are slots (4,5,6).
        let sl = |s: u32| ((key >> (2 * s)) & 3) as u8;
        let (l1, l2, l3) = (sl(3), sl(2), sl(1));
        let (r1, r2, r3) = (sl(4), sl(5), sl(6));
        let mut info = 0u8;
        for p in 0..2u8 {
            let me = p + 1;
            let op = 2 - p;
            let mut caps = 0u8;
            let mut thrs = 0u8;
            if l1 == op && l2 == op {
                if l3 == me {
                    caps += 1;
                } else if l3 == EMPTY {
                    thrs += 1;
                }
            }
            if r1 == op && r2 == op {
                if r3 == me {
                    caps += 1;
                } else if r3 == EMPTY {
                    thrs += 1;
                }
            }
            info |= caps << (2 * p);
            info |= thrs << (4 + 2 * p);
        }
        cap_info[key] = info;
    }
    let mut combo = vec![0u8; 10000];
    let mut combo_fast = vec![0u8; 4096];
    let mut combo_fast_t = vec![0u8; 4096];
    for a in 0..NPAT as u8 {
        for b in 0..NPAT as u8 {
            for c in 0..NPAT as u8 {
                for d in 0..NPAT as u8 {
                    let v = combine([a, b, c, d]);
                    combo[combo_index([a, b, c, d])] = v;
                    let idx = ((a.saturating_sub(3) as usize) << 9)
                        | ((b.saturating_sub(3) as usize) << 6)
                        | ((c.saturating_sub(3) as usize) << 3)
                        | (d.saturating_sub(3) as usize);
                    combo_fast[idx] = v;
                }
            }
        }
    }
    for a in 0..5usize {
        for b in 0..5usize {
            for c in 0..5usize {
                for d in 0..5usize {
                    let mut n = [0u8; 5];
                    n[a] += 1;
                    n[b] += 1;
                    n[c] += 1;
                    n[d] += 1;
                    let v = if n[4] > 0 {
                        P4_FIVE
                    } else if n[3] > 0 || n[2] >= 2 {
                        P4_F4
                    } else if n[2] > 0 && n[1] > 0 {
                        P4_B4_F3
                    } else if n[2] > 0 {
                        P4_B4
                    } else if n[1] >= 2 {
                        P4_F3X2
                    } else {
                        P4_NONE
                    };
                    combo_fast_t[(a << 9) | (b << 6) | (c << 3) | d] = v;
                }
            }
        }
    }
    Tables {
        pattern,
        pattern_packed,
        pat_r_packed,
        pat_t_packed,
        has_threat_pat,
        ord_pat_key,
        free_three,
        combo,
        combo_fast,
        combo_fast_t,
        cap_info,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_of(s: &str) -> u16 {
        // s is 9 chars, centre (index 4) is where we play; 'x' me, 'o' opp, '#' wall, '.' empty
        let mut line = [0u8; 9];
        for (i, ch) in s.chars().enumerate() {
            line[i] = match ch {
                'x' | '*' => 1,
                'o' => 2,
                '#' => 3,
                _ => 0,
            };
        }
        encode(&line)
    }

    #[test]
    fn shapes() {
        let t = tables();
        let pat = |s: &str| t.pattern[0][key_of(s) as usize];
        assert_eq!(pat("..xx*xx.."), F5);
        assert_eq!(pat("...x*xx.."), F4);
        assert_eq!(pat("..ox*xx.."), B4);
        assert_eq!(pat("x.xx*..o."), B4);
        assert_eq!(pat("x.x.*.x.x"), F3);
        assert_eq!(pat("...x*x..."), F3);
        assert_eq!(pat("..ox*x..."), B3);
        assert_eq!(pat("....*x..."), F2);
        assert_eq!(pat("o...*x..o"), F2);
        assert_eq!(pat("#o..*x.o#"), B2);
        assert_eq!(pat("##o.*x.o#"), NONE);
    }

    #[test]
    fn free_three_rule() {
        let t = tables();
        let ft = |s: &str| t.free_three[0][key_of(s) as usize];
        assert!(ft("...x*x..."));
        assert!(ft("..x.*x..."));
        assert!(ft("o..x*x..o"));
        assert!(!ft("..ox*x.o."));
        assert!(!ft("##.x*x.##"));
        assert!(!ft("...x*xx..")); // already a four
        assert!(!ft("..xx*.x..")); // broken four XXX.X: one more stone at the left makes .XXXX., but it's a four
        assert!(!ft(".x.x*x...")); // broken four X.XXX
        assert!(!ft("....*x..."));
    }

    #[test]
    fn packed_tables_and_free_three_invariant() {
        let t = tables();
        for k in 0..65536usize {
            assert_eq!(t.pattern_packed[k], t.pattern[0][k] | (t.pattern[1][k] << 4));
            for p in 0..2 {
                if t.free_three[p][k] {
                    assert_eq!(t.pattern[p][k], F3, "free_three without F3 at key {k:#x} p={p}");
                }
            }
        }
    }
}
