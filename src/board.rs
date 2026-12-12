//! Board state, game rules and incremental pattern bookkeeping.
//!
//! The 19x19 board is stored in a 27x27 array with a 4-cell wall border so that
//! any lookup up to 4 cells away from a playable cell stays inside the array.

use crate::pattern::*;

pub const N: usize = 19;
pub const PAD: usize = 4;
pub const W: usize = N + 2 * PAD;
pub const SIZE: usize = W * W;
/// The 4 line directions: horizontal, vertical, diagonal, anti-diagonal.
pub const DIR: [isize; 4] = [1, W as isize, W as isize + 1, W as isize - 1];
/// All 8 rays (used for captures).
pub const RAYS: [isize; 8] = [
    1,
    -1,
    W as isize,
    -(W as isize),
    W as isize + 1,
    -(W as isize + 1),
    W as isize - 1,
    -(W as isize - 1),
];

pub type Pos = u16;

const BS_WORDS: usize = (SIZE + 63) / 64;

/// Set of board cells (bit per padded index).
#[derive(Clone, Copy, Default)]
pub struct Bitset([u64; BS_WORDS]);

impl Bitset {
    #[inline(always)]
    pub fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1 << (i & 63);
    }
    #[inline(always)]
    pub fn clear(&mut self, i: usize) {
        self.0[i >> 6] &= !(1 << (i & 63));
    }
    #[inline(always)]
    pub fn get(&self, i: usize) -> bool {
        self.0[i >> 6] >> (i & 63) & 1 != 0
    }
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }
    /// Iterate set cells in increasing order.
    pub fn iter(&self) -> impl Iterator<Item = Pos> + '_ {
        self.0.iter().enumerate().flat_map(|(wi, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                Some((wi * 64 + b) as Pos)
            })
        })
    }
}
pub const NO_POS: Pos = 0;

pub const BLACK: u8 = 0;
pub const WHITE: u8 = 1;

#[inline(always)]
pub fn stone(p: u8) -> u8 {
    p + 1
}

#[inline(always)]
pub fn pos(x: usize, y: usize) -> Pos {
    ((y + PAD) * W + x + PAD) as Pos
}

#[inline(always)]
pub fn xy(p: Pos) -> (usize, usize) {
    let p = p as usize;
    (p % W - PAD, p / W - PAD)
}

pub fn pos_name(p: Pos) -> String {
    if p == NO_POS {
        return "--".into();
    }
    let (x, y) = xy(p);
    // Go-style column letters skip 'I'
    let col = b"ABCDEFGHJKLMNOPQRST"[x] as char;
    format!("{}{}", col, N - y)
}

/// All 361 playable positions.
pub fn all_positions() -> impl Iterator<Item = Pos> {
    (0..N).flat_map(|y| (0..N).map(move |x| pos(x, y)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// Pente/Ninuki captures, 10 captured stones win, endgame-capture rule.
    pub captures: bool,
    /// Moves creating two free threes are forbidden (unless they capture).
    pub no_double_three: bool,
    /// Pro opening restriction (0 = none): Black's first stone goes on the
    /// centre and Black's second stone at least this many intersections from
    /// it (3 = Pro, 4 = Long Pro).
    pub pro: u8,
}

impl Rules {
    /// The rule set required by the subject.
    pub const SUBJECT: Rules = Rules { captures: true, no_double_three: true, pro: 0 };
    /// Plain freestyle gomoku (5 or more wins), for testing against other engines.
    pub const FREESTYLE: Rules = Rules { captures: false, no_double_three: false, pro: 0 };

    /// The same rules with a Pro opening restriction of `radius` (0 = none).
    pub const fn with_pro(self, radius: u8) -> Rules {
        Rules { pro: radius, ..self }
    }
}

/// The centre intersection.
pub fn center() -> Pos {
    pos(N / 2, N / 2)
}

/// Distance between two intersections in king moves (the larger of the
/// horizontal and vertical distances).
pub fn king_distance(a: Pos, b: Pos) -> usize {
    let ((ax, ay), (bx, by)) = (xy(a), xy(b));
    ax.abs_diff(bx).max(ay.abs_diff(by))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinKind {
    Five,
    Capture,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ongoing,
    Win(u8, WinKind),
    Draw,
}

/// Evaluation weights that are maintained incrementally per cell.
#[derive(Clone, Copy, Debug)]
pub struct CellWeights {
    pub pat: [i32; NPAT],
    pub p4: [i32; NP4],
}

impl Default for CellWeights {
    fn default() -> Self {
        CellWeights {
            // Fitted by Texel tuning on self-play games (`Gomoku --tune`,
            // round 1; see docs/AI.md). Fives are not tuned.
            //   -  B1  F1  B2  F2 B3 F3   B4   F4   F5
            pat: [0, 18, 20, 16, 0, 0, 0, 293, 505, 300],
            //   none F2  B3 F2x2 B3+  F3 F3+ F3x2  B4 B4+ B4F3  F4  FIVE
            p4: [0, 0, 113, 90, 179, 121, 206, 0, 262, 446, 61, 281, 300],
        }
    }
}

#[derive(Clone, Copy)]
struct Undo {
    pos: Pos,
    ncap: u8,
    prev_pending: u8,
    old_p4_s: [u8; 2],
    old_pat_s: u32,
    pat_undo_len: u32,
    p4_undo_len: u32,
    val_undo_len: u32,
    prev_hash: u64,
    old_val_s: [i32; 2],
    old_eval_sum: [i32; 2],
}

const ZOBRIST_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

struct Zobrist {
    stone: [[u64; SIZE]; 2],
    caps: [[u64; 8]; 2],
    side: u64,
    pending: [u64; 3],
}

const ZOBRIST: Zobrist = {
    let mut s = ZOBRIST_SEED;
    let mut z = Zobrist { stone: [[0; SIZE]; 2], caps: [[0; 8]; 2], side: 0, pending: [0; 3] };
    let mut p = 0;
    while p < 2 {
        let mut i = 0;
        while i < SIZE {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            z.stone[p][i] = s;
            i += 1;
        }
        let mut c = 0;
        while c < 8 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            z.caps[p][c] = s;
            c += 1;
        }
        p += 1;
    }
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    z.side = s;
    let mut i = 1;
    while i < 3 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        z.pending[i] = s;
        i += 1;
    }
    z
};

#[inline(always)]
fn zobrist() -> &'static Zobrist {
    &ZOBRIST
}

#[derive(Clone)]
pub struct Board {
    pub rules: Rules,
    pub cells: [u8; SIZE],
    keys: [[u16; 4]; SIZE],
    /// Packed line patterns per cell: 4 bytes in a u32 (`byte d = pat_black | (pat_white << 4)`).
    pub pat_packed: [u32; SIZE],
    /// Combined pattern code for each player and empty cell.
    pub p4: [[u8; SIZE]; 2],
    /// Number of empty cells holding each P4 code, per player.
    pub p4count: [[u16; NP4]; 2],
    val: [[i32; SIZE]; 2],
    /// Sum of per-cell values per player (positional potential).
    pub eval_sum: [i32; 2],
    /// When true (learned NN active), `val` and `eval_sum` are not maintained
    /// incrementally and are recomputed on demand if `ensure_eval_sum` is called.
    eval_dirty: bool,
    /// Number of stones within Chebyshev distance 2 of each cell.
    pub near: [u8; SIZE],
    /// Empty cells with `near[c] > 0` (candidate moves in Normal positions).
    pub cand_set: Bitset,
    pub captures: [u8; 2],
    pub side: u8,
    pub hash: u64,
    /// 0, or 1 + player whose five on the board can still be broken by capture.
    pub pending: u8,
    pub stones: u16,
    /// Stones of each colour.
    pub stone_set: [Bitset; 2],
    /// Empty cells where the player would make a four or better (P4 >= B4).
    pub four_set: [Bitset; 2],
    /// Empty cells where the player would make five.
    pub five_set: [Bitset; 2],
    stack: Vec<Undo>,
    cap_undo: Vec<Pos>,
    pat_undo: Vec<(u16, u32)>,
    p4_undo: Vec<(u16, u8, u8)>,
    val_undo: Vec<(u16, u8, i32)>,
    weights: CellWeights,
    /// Learned-evaluation accumulators, when enabled (see `nn.rs`).
    pub nn: Option<crate::nn::NnState>,
}

impl Board {
    pub fn new(rules: Rules) -> Board {
        Self::with_weights(rules, CellWeights::default())
    }

    pub fn with_weights(rules: Rules, weights: CellWeights) -> Board {
        let _ = tables();
        let mut b = Board {
            rules,
            cells: [WALL; SIZE],
            keys: [[0; 4]; SIZE],
            pat_packed: [0; SIZE],
            p4: [[0; SIZE]; 2],
            p4count: [[0; NP4]; 2],
            val: [[0; SIZE]; 2],
            eval_sum: [0; 2],
            eval_dirty: false,
            near: [0; SIZE],
            cand_set: Bitset::default(),
            captures: [0; 2],
            side: BLACK,
            hash: 0,
            pending: 0,
            stones: 0,
            stone_set: [Bitset::default(); 2],
            four_set: [Bitset::default(); 2],
            five_set: [Bitset::default(); 2],
            stack: Vec::with_capacity(512),
            cap_undo: Vec::with_capacity(256),
            pat_undo: Vec::with_capacity(4096),
            p4_undo: Vec::with_capacity(2048),
            val_undo: Vec::with_capacity(2048),
            weights,
            nn: None,
        };
        for p in all_positions() {
            b.cells[p as usize] = EMPTY;
        }
        for c in 0..SIZE {
            for d in 0..4 {
                let mut key = 0u16;
                for i in -4isize..=4 {
                    if i == 0 {
                        continue;
                    }
                    let n = c as isize + i * DIR[d];
                    let v = if n < 0 || n >= SIZE as isize { WALL } else { b.cells[n as usize] };
                    key |= (v as u16) << (2 * slot(i));
                }
                b.keys[c][d] = key;
            }
        }
        b.p4count = [[0; NP4]; 2];
        for p in all_positions() {
            b.p4count[0][0] += 1;
            b.p4count[1][0] += 1;
            for d in 0..4 {
                b.refresh_pat(p as usize, d);
            }
            b.refresh_cell(p as usize);
        }
        b
    }

    pub fn weights(&self) -> CellWeights {
        self.weights
    }

    /// Change the evaluation weights, recomputing all per-cell values.
    /// Turn the learned evaluation on (if a network is loaded) or off.
    pub fn set_nn(&mut self, on: bool) {
        self.set_nn_alt(on, false);
    }

    /// Pattern of `player` (0 black, 1 white) at cell `c` in direction `d`.
    #[inline(always)]
    pub fn pat_at(&self, player: usize, c: usize, d: usize) -> u8 {
        if self.cells[c] != EMPTY {
            return 0;
        }
        unsafe { *tables().pattern[player].get_unchecked(*self.keys.get_unchecked(c).get_unchecked(d) as usize) }
    }

    /// Precomputed `sum_d (ORD_PAT[pat_me] + ORD_PAT[pat_op] / 2)` for empty cell `ci`
    /// directly from its 4 line keys (fallback when `Policy::score_and_caps` is not used).
    #[inline(always)]
    pub fn ord_pat_sum(&self, ci: usize, me: usize) -> i32 {
        let tab = &tables().ord_pat_key[me];
        let k = self.keys_at(ci);
        unsafe {
            *tab.get_unchecked(k[0] as usize) as i32
                + *tab.get_unchecked(k[1] as usize) as i32
                + *tab.get_unchecked(k[2] as usize) as i32
                + *tab.get_unchecked(k[3] as usize) as i32
        }
    }

    /// Full 13-class `(p4_black, p4_white)` at empty cell `ci`.
    /// In NN mode (`eval_dirty`), `self.p4` only tracks threats (`>= P4_F3X2`) so this
    /// computes exact `p4` on the fly from the 4 line keys via `pat_r_packed` + `combo_fast_r`.
    #[inline(always)]
    pub fn p4_pair_full(&self, ci: usize) -> (u8, u8) {
        if !self.eval_dirty {
            return unsafe { (*self.p4[0].get_unchecked(ci), *self.p4[1].get_unchecked(ci)) };
        }
        let t = tables();
        let tab = t.pat_r_packed.as_ptr();
        let k = self.keys_at(ci);
        let cp = unsafe {
            (*tab.add(k[0] as usize) as u32)
                | ((*tab.add(k[1] as usize) as u32) << 8)
                | ((*tab.add(k[2] as usize) as u32) << 16)
                | ((*tab.add(k[3] as usize) as u32) << 24)
        };
        if cp == 0 {
            return (0, 0);
        }
        let p0 = if cp & 0x0F0F_0F0F == 0 { 0 } else { combo_fast_r(t, cp, 0) };
        let p1 = if cp & 0xF0F0_F0F0 == 0 { 0 } else { combo_fast_r(t, cp, 4) };
        (p0, p1)
    }

    /// Full 13-class `p4` for `player` at empty cell `ci`.
    #[inline(always)]
    pub fn p4_full(&self, player: usize, ci: usize) -> u8 {
        if !self.eval_dirty {
            return unsafe { *self.p4[player].get_unchecked(ci) };
        }
        let (p0, p1) = self.p4_pair_full(ci);
        if player == 0 { p0 } else { p1 }
    }

    /// Turn the learned evaluation on or off, selecting primary (`alt = false`)
    /// or alternate (`alt = true`, `GOMOKU_NN_ALT`).
    pub fn set_nn_alt(&mut self, on: bool, alt: bool) {
        self.nn = None;
        if !on {
            if self.eval_dirty {
                self.ensure_eval_sum();
            }
            return;
        }
        if let Some(m) = crate::nn::model_by(alt) {
            self.nn = Some(m.new_state(&self.cells));
            if !self.eval_dirty {
                self.eval_dirty = true;
                self.recompute_pat_t();
            }
        } else if self.eval_dirty {
            self.ensure_eval_sum();
        }
    }

    fn recompute_pat_t(&mut self) {
        let t = tables();
        let tab = t.pat_t_packed.as_ptr();
        self.p4 = [[0; SIZE]; 2];
        self.p4count = [[0; NP4]; 2];
        self.four_set = [Bitset::default(); 2];
        self.five_set = [Bitset::default(); 2];
        for p in all_positions() {
            let c = p as usize;
            if self.cells[c] == EMPTY {
                let k = self.keys[c];
                let cp = unsafe {
                    (*tab.add(k[0] as usize) as u32)
                        | ((*tab.add(k[1] as usize) as u32) << 8)
                        | ((*tab.add(k[2] as usize) as u32) << 16)
                        | ((*tab.add(k[3] as usize) as u32) << 24)
                };
                self.pat_packed[c] = cp;
                for pl in 0..2 {
                    let code = if cp == 0 { 0 } else { combo_fast_t(t, cp, (pl * 4) as u32) };
                    self.p4[pl][c] = code;
                    self.p4count[pl][code as usize] += 1;
                    if code >= P4_B4 {
                        self.four_set[pl].set(c);
                        if code == P4_FIVE {
                            self.five_set[pl].set(c);
                        }
                    }
                }
            } else {
                self.pat_packed[c] = 0;
            }
        }
    }

    /// Recompute `val` and `eval_sum` if they were skipped while `nn` was active.
    #[inline]
    pub fn ensure_eval_sum(&mut self) {
        if !self.eval_dirty {
            return;
        }
        self.recompute_eval_sum();
    }

    fn recompute_eval_sum(&mut self) {
        let t = tables();
        let tab = t.pattern_packed.as_ptr();
        self.eval_sum = [0; 2];
        self.val = [[0; SIZE]; 2];
        self.p4 = [[0; SIZE]; 2];
        self.p4count = [[0; NP4]; 2];
        self.four_set = [Bitset::default(); 2];
        self.five_set = [Bitset::default(); 2];
        for p in all_positions() {
            let c = p as usize;
            if self.cells[c] == EMPTY {
                let k = self.keys[c];
                let cp = unsafe {
                    (*tab.add(k[0] as usize) as u32)
                        | ((*tab.add(k[1] as usize) as u32) << 8)
                        | ((*tab.add(k[2] as usize) as u32) << 16)
                        | ((*tab.add(k[3] as usize) as u32) << 24)
                };
                self.pat_packed[c] = cp;
                for pl in 0..2 {
                    let sh = (pl * 4) as u32;
                    let v = (cp >> sh) & 0x0F0F_0F0F;
                    let code = combo_fast_u32(t, cp, sh);
                    self.p4[pl][c] = code;
                    self.p4count[pl][code as usize] += 1;
                    if code >= P4_B4 {
                        self.four_set[pl].set(c);
                        if code == P4_FIVE {
                            self.five_set[pl].set(c);
                        }
                    }
                    let val = self.weights.p4[code as usize]
                        + self.weights.pat[(v & 0xF) as usize]
                        + self.weights.pat[((v >> 8) & 0xF) as usize]
                        + self.weights.pat[((v >> 16) & 0xF) as usize]
                        + self.weights.pat[(v >> 24) as usize];
                    self.val[pl][c] = val;
                    self.eval_sum[pl] += val;
                }
            } else {
                self.pat_packed[c] = 0;
            }
        }
        self.eval_dirty = false;
    }

    /// Learned-evaluation pooled vector for perspective `p` (0 black, 1
    /// white), for a GMN2/GMN4 network.
    pub fn nn_pool(&mut self, p: usize) -> Option<crate::nn::Pools> {
        let net = crate::nn::net()?;
        let Some(crate::nn::NnState::Mix(acc)) = self.nn.as_mut() else { return None };
        Some(*acc.pool(net, p, &self.cells, &self.keys))
    }

    /// Learned-evaluation logit for perspective `p` (0 black, 1 white).
    pub fn nn_logit(&mut self, p: usize) -> Option<f32> {
        let m = crate::nn::model()?;
        self.nn_logit_with(m, p)
    }

    /// Learned-evaluation logit using an explicit network (the state must
    /// have been built for it, see `set_nn_alt`).
    pub fn nn_logit_with(&mut self, m: &crate::nn::Model, p: usize) -> Option<f32> {
        self.nn_logit_with_leaf(m, p, false)
    }

    /// Learned-evaluation logit, hinting whether the current position is a
    /// search leaf (so GMN4 can skip committing the last move's delta).
    #[inline]
    pub fn nn_logit_with_leaf(&mut self, m: &crate::nn::Model, p: usize, is_leaf: bool) -> Option<f32> {
        let (own, opp) = (self.captures[p], self.captures[1 - p]);
        let cur_ply = self.stack.len() as u16;
        match (m, self.nn.as_mut()?) {
            (crate::nn::Model::Mix(net), crate::nn::NnState::Mix(acc)) => {
                Some(acc.logit(net, p, &self.cells, &self.keys, own, opp, cur_ply, is_leaf))
            }
            (crate::nn::Model::Line(net), crate::nn::NnState::Line(acc)) => Some(acc.logit(net, p, own, opp)),
            _ => None,
        }
    }

    pub fn set_weights(&mut self, w: CellWeights) {
        if w.pat == self.weights.pat && w.p4 == self.weights.p4 {
            return;
        }
        self.weights = w;
        if self.eval_dirty {
            return;
        }
        for p in all_positions() {
            if self.cells[p as usize] == EMPTY {
                self.refresh_cell(p as usize);
            }
        }
    }

    #[inline(always)]
    fn refresh_pat(&mut self, c: usize, d: usize) -> u8 {
        let t = tables();
        let k = self.keys[c][d] as usize;
        let packed = if self.eval_dirty {
            unsafe { *t.pat_t_packed.get_unchecked(k) }
        } else {
            unsafe { *t.pattern_packed.get_unchecked(k) }
        };
        let sh = (d * 8) as u32;
        let cp = self.pat_packed[c];
        let old = ((cp >> sh) & 0xFF) as u8;
        self.pat_packed[c] = (cp & !(0xFFu32 << sh)) | ((packed as u32) << sh);
        packed ^ old
    }

    #[inline(always)]
    fn refresh_cell_player(&mut self, c: usize, p: usize, t: &Tables) {
        let cp = self.pat_packed[c];
        let sh = (p * 4) as u32;
        let code = if self.eval_dirty {
            combo_fast_t(t, cp, sh)
        } else {
            combo_fast_u32(t, cp, sh)
        };
        let old = self.p4[p][c];
        if old != code {
            self.p4count[p][old as usize] -= 1;
            self.p4count[p][code as usize] += 1;
            self.p4[p][c] = code;
            if ((code | old) & P4_B4) != 0 {
                if code >= P4_B4 {
                    self.four_set[p].set(c);
                } else {
                    self.four_set[p].clear(c);
                }
                if code == P4_FIVE {
                    self.five_set[p].set(c);
                } else if old == P4_FIVE {
                    self.five_set[p].clear(c);
                }
            }
        }
        if !self.eval_dirty {
            let v = (cp >> sh) & 0x0F0F_0F0F;
            let val = self.weights.p4[code as usize]
                + self.weights.pat[(v & 0xF) as usize]
                + self.weights.pat[((v >> 8) & 0xF) as usize]
                + self.weights.pat[((v >> 16) & 0xF) as usize]
                + self.weights.pat[(v >> 24) as usize];
            self.eval_sum[p] += val - self.val[p][c];
            self.val[p][c] = val;
        }
    }

    #[inline(always)]
    unsafe fn refresh_cell_player_logged<const TRACK_EVAL: bool>(
        &mut self,
        c: usize,
        p: usize,
        cell_pat: u32,
        t: &Tables,
        p4_ptr: &mut *mut (u16, u8, u8),
    ) {
        let sh = (p * 4) as u32;
        let code = if TRACK_EVAL {
            combo_fast_u32(t, cell_pat, sh)
        } else {
            combo_fast_t(t, cell_pat, sh)
        };
        let old = *self.p4[p].get_unchecked(c);
        if old != code {
            (*p4_ptr).write((c as u16, p as u8, old));
            *p4_ptr = (*p4_ptr).add(1);
            *self.p4count[p].get_unchecked_mut(old as usize) -= 1;
            *self.p4count[p].get_unchecked_mut(code as usize) += 1;
            *self.p4[p].get_unchecked_mut(c) = code;
            if ((code | old) & P4_B4) != 0 {
                if code >= P4_B4 {
                    self.four_set[p].set(c);
                } else {
                    self.four_set[p].clear(c);
                }
                if code == P4_FIVE {
                    self.five_set[p].set(c);
                } else if old == P4_FIVE {
                    self.five_set[p].clear(c);
                }
            }
        }
        if TRACK_EVAL {
            let v = (cell_pat >> sh) & 0x0F0F_0F0F;
            let val = self.weights.p4[code as usize]
                + self.weights.pat[(v & 0xF) as usize]
                + self.weights.pat[((v >> 8) & 0xF) as usize]
                + self.weights.pat[((v >> 16) & 0xF) as usize]
                + self.weights.pat[(v >> 24) as usize];
            let old_v = self.val[p][c];
            if val != old_v {
                self.val_undo.push((c as u16, p as u8, old_v));
                self.eval_sum[p] += val - old_v;
                self.val[p][c] = val;
            }
        }
    }

    #[inline(always)]
    fn refresh_cell(&mut self, c: usize) {
        let t = tables();
        self.refresh_cell_player(c, 0, t);
        self.refresh_cell_player(c, 1, t);
    }

    #[inline(always)]
    fn clear_cell(&mut self, c: usize) {
        for p in 0..2 {
            let old = self.p4[p][c];
            self.p4count[p][old as usize] -= 1;
            self.p4[p][c] = 0;
            if old >= P4_B4 {
                self.four_set[p].clear(c);
                if old == P4_FIVE {
                    self.five_set[p].clear(c);
                }
            }
            if !self.eval_dirty {
                self.eval_sum[p] -= self.val[p][c];
                self.val[p][c] = 0;
            }
        }
        self.pat_packed[c] = 0;
        self.cand_set.clear(c);
    }

    /// Fast logged placement of a stone `code` (`!= EMPTY`) onto an `EMPTY` cell `s`.
    /// Records every neighbor `pat`/`p4` change so `unmake` can restore without table lookups.
    fn place_stone_logged<const TRACK_EVAL: bool>(&mut self, s: usize, code: u8, nn_ply: u16) {
        let z = zobrist();
        self.hash ^= z.stone[(code - 1) as usize][s];
        self.clear_cell(s);
        self.stones += 1;
        self.cells[s] = code;
        self.stone_set[(code - 1) as usize].set(s);
        match self.nn.as_mut() {
            Some(crate::nn::NnState::Line(acc)) => acc.stone(s, EMPTY, code),
            Some(crate::nn::NnState::Mix(acc)) => acc.stone(s, EMPTY, code, nn_ply),
            None => {}
        }

        let diff = code as u16;
        let t = tables();
        let pat_tab = if TRACK_EVAL { t.pattern_packed.as_ptr() } else { t.pat_t_packed.as_ptr() };
        let mut empties = [(0u16, 0u8, 0u16); 32];
        let mut ne = 0usize;

        let si = s as isize;
        self.pat_undo.reserve(32);
        self.p4_undo.reserve(64);
        unsafe {
            // PAD = 4 guarantees all `si ± k*off` are in `0..SIZE`; WALL != EMPTY so no WALL check needed.
            macro_rules! step_key_place {
                ($cu:expr, $d:expr, $sh:expr) => {{
                    let cu = $cu as usize;
                    let kp = self.keys.get_unchecked_mut(cu).get_unchecked_mut($d);
                    let ok = *kp;
                    let nk = ok ^ (diff << $sh);
                    *kp = nk;
                    if *self.cells.get_unchecked(cu) == EMPTY && (TRACK_EVAL || t.has_threat(ok) || t.has_threat(nk)) {
                        *empties.get_unchecked_mut(ne) = (cu as u16, $d as u8, nk);
                        ne += 1;
                    }
                }};
            }
            for d in 0..4usize {
                let off = *DIR.get_unchecked(d);
                step_key_place!(si - off, d, 8);
                step_key_place!(si - 2 * off, d, 10);
                step_key_place!(si - 3 * off, d, 12);
                step_key_place!(si - 4 * off, d, 14);
                step_key_place!(si + off, d, 6);
                step_key_place!(si + 2 * off, d, 4);
                step_key_place!(si + 3 * off, d, 2);
                step_key_place!(si + 4 * off, d, 0);
            }
            let pat_base = self.pat_undo.as_mut_ptr();
            let mut pat_ptr = pat_base.add(self.pat_undo.len());
            let p4_base = self.p4_undo.as_mut_ptr();
            let mut p4_ptr = p4_base.add(self.p4_undo.len());
            for i in 0..ne {
                let (c, d, nk) = *empties.get_unchecked(i);
                let cu = c as usize;
                let sh = (d as u32) << 3;
                let packed = *pat_tab.add(nk as usize);
                let old_cp = *self.pat_packed.get_unchecked(cu);
                let old_packed = ((old_cp >> sh) & 0xFF) as u8;
                if packed != old_packed {
                    pat_ptr.write((c, old_cp));
                    pat_ptr = pat_ptr.add(1);
                    let new_cp = (old_cp & !(0xFFu32 << sh)) | ((packed as u32) << sh);
                    *self.pat_packed.get_unchecked_mut(cu) = new_cp;
                    let dp = packed ^ old_packed;
                    if dp & 0x0F != 0 {
                        self.refresh_cell_player_logged::<TRACK_EVAL>(cu, 0, new_cp, t, &mut p4_ptr);
                    }
                    if dp & 0xF0 != 0 {
                        self.refresh_cell_player_logged::<TRACK_EVAL>(cu, 1, new_cp, t, &mut p4_ptr);
                    }
                }
            }
            self.pat_undo.set_len(pat_ptr.offset_from(pat_base) as usize);
            self.p4_undo.set_len(p4_ptr.offset_from(p4_base) as usize);
            // SWAR 5-byte-at-a-time near increment + cand_set update in the 5x5 box around `s`.
            // All near bytes are in 0..=25 (< 128), so `!(v + 0x7F..7F) & 0x80..80` detects exact zeros.
            const ONE5: u64 = 0x0000_0001_0101_0101;
            const ADD7F5: u64 = 0x0000_007F_7F7F_7F7F;
            const HI5: u64 = 0x0000_0080_8080_8080;
            let mut row = (si - 2 * W as isize - 2) as usize;
            for _ in 0..5 {
                let ptr = self.near.as_mut_ptr().add(row) as *mut u64;
                let v = ptr.read_unaligned();
                ptr.write_unaligned(v.wrapping_add(ONE5));
                let mut z = (!v.wrapping_add(ADD7F5)) & HI5;
                while z != 0 {
                    let dx = (z.trailing_zeros() >> 3) as usize;
                    z &= z - 1;
                    let cu = row + dx;
                    if *self.cells.get_unchecked(cu) == EMPTY {
                        self.cand_set.set(cu);
                    }
                }
                row += W;
            }
        }
    }

    /// Fast logged removal of an occupied stone `old_code` (`!= EMPTY`) at cell `s` -> `EMPTY`.
    /// Records every `pat`/`p4` change (including `s` itself) so `unmake` needs zero table lookups.
    fn remove_stone_logged<const TRACK_EVAL: bool>(&mut self, s: usize, old_code: u8, nn_ply: u16) {
        let z = zobrist();
        self.hash ^= z.stone[(old_code - 1) as usize][s];
        self.cells[s] = EMPTY;
        self.stone_set[(old_code - 1) as usize].clear(s);
        self.stones -= 1;
        match self.nn.as_mut() {
            Some(crate::nn::NnState::Line(acc)) => acc.stone(s, old_code, EMPTY),
            Some(crate::nn::NnState::Mix(acc)) => acc.stone(s, old_code, EMPTY, nn_ply),
            None => {}
        }

        let diff = old_code as u16;
        let t = tables();
        let pat_tab = if TRACK_EVAL { t.pattern_packed.as_ptr() } else { t.pat_t_packed.as_ptr() };
        let mut empties = [(0u16, 0u8, 0u16); 32];
        let mut ne = 0usize;

        let si = s as isize;
        self.pat_undo.reserve(33);
        self.p4_undo.reserve(66);
        unsafe {
            macro_rules! step_key_rem {
                ($cu:expr, $d:expr, $sh:expr) => {{
                    let cu = $cu as usize;
                    let kp = self.keys.get_unchecked_mut(cu).get_unchecked_mut($d);
                    let ok = *kp;
                    let nk = ok ^ (diff << $sh);
                    *kp = nk;
                    if *self.cells.get_unchecked(cu) == EMPTY && (TRACK_EVAL || t.has_threat(ok) || t.has_threat(nk)) {
                        *empties.get_unchecked_mut(ne) = (cu as u16, $d as u8, nk);
                        ne += 1;
                    }
                }};
            }
            for d in 0..4usize {
                let off = *DIR.get_unchecked(d);
                step_key_rem!(si - off, d, 8);
                step_key_rem!(si - 2 * off, d, 10);
                step_key_rem!(si - 3 * off, d, 12);
                step_key_rem!(si - 4 * off, d, 14);
                step_key_rem!(si + off, d, 6);
                step_key_rem!(si + 2 * off, d, 4);
                step_key_rem!(si + 3 * off, d, 2);
                step_key_rem!(si + 4 * off, d, 0);
            }
            let pat_base = self.pat_undo.as_mut_ptr();
            let mut pat_ptr = pat_base.add(self.pat_undo.len());
            let p4_base = self.p4_undo.as_mut_ptr();
            let mut p4_ptr = p4_base.add(self.p4_undo.len());
            for i in 0..ne {
                let (c, d, nk) = *empties.get_unchecked(i);
                let cu = c as usize;
                let sh = (d as u32) << 3;
                let packed = *pat_tab.add(nk as usize);
                let old_cp = *self.pat_packed.get_unchecked(cu);
                let old_packed = ((old_cp >> sh) & 0xFF) as u8;
                if packed != old_packed {
                    pat_ptr.write((c, old_cp));
                    pat_ptr = pat_ptr.add(1);
                    let new_cp = (old_cp & !(0xFFu32 << sh)) | ((packed as u32) << sh);
                    *self.pat_packed.get_unchecked_mut(cu) = new_cp;
                    let dp = packed ^ old_packed;
                    if dp & 0x0F != 0 {
                        self.refresh_cell_player_logged::<TRACK_EVAL>(cu, 0, new_cp, t, &mut p4_ptr);
                    }
                    if dp & 0xF0 != 0 {
                        self.refresh_cell_player_logged::<TRACK_EVAL>(cu, 1, new_cp, t, &mut p4_ptr);
                    }
                }
            }
            // Cell `s` itself just became EMPTY: compute its patterns and p4, logging from 0.
            self.p4count[0][0] += 1;
            self.p4count[1][0] += 1;
            let ks = *self.keys.get_unchecked(s);
            let p0 = *pat_tab.add(ks[0] as usize) as u32;
            let p1 = *pat_tab.add(ks[1] as usize) as u32;
            let p2 = *pat_tab.add(ks[2] as usize) as u32;
            let p3 = *pat_tab.add(ks[3] as usize) as u32;
            let new_cp = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
            if new_cp != 0 {
                pat_ptr.write((s as u16, 0));
                pat_ptr = pat_ptr.add(1);
                *self.pat_packed.get_unchecked_mut(s) = new_cp;
                if TRACK_EVAL || (new_cp & 0x0F0F_0F0F) != 0 {
                    self.refresh_cell_player_logged::<TRACK_EVAL>(s, 0, new_cp, t, &mut p4_ptr);
                }
                if TRACK_EVAL || (new_cp & 0xF0F0_F0F0) != 0 {
                    self.refresh_cell_player_logged::<TRACK_EVAL>(s, 1, new_cp, t, &mut p4_ptr);
                }
            }
            self.pat_undo.set_len(pat_ptr.offset_from(pat_base) as usize);
            self.p4_undo.set_len(p4_ptr.offset_from(p4_base) as usize);

            // Decrement near counts and update cand_set in the 5x5 box around `s`.
            const ONE5: u64 = 0x0000_0001_0101_0101;
            const ADD7F5: u64 = 0x0000_007F_7F7F_7F7F;
            const HI5: u64 = 0x0000_0080_8080_8080;
            let mut row = (si - 2 * W as isize - 2) as usize;
            for _ in 0..5 {
                let ptr = self.near.as_mut_ptr().add(row) as *mut u64;
                let nv = ptr.read_unaligned().wrapping_sub(ONE5);
                ptr.write_unaligned(nv);
                let mut z = (!nv.wrapping_add(ADD7F5)) & HI5;
                while z != 0 {
                    let dx = (z.trailing_zeros() >> 3) as usize;
                    z &= z - 1;
                    self.cand_set.clear(row + dx);
                }
                row += W;
            }
            if *self.near.get_unchecked(s) > 0 {
                self.cand_set.set(s);
            }
        }
    }

    /// Change one cell (stone placed or removed) and update everything derived (tests).
    #[cfg(test)]
    fn set_cell(&mut self, s: usize, code: u8, nn_ply: u16) {
        let old = self.cells[s];
        debug_assert!(old != WALL);
        if old == code {
            return;
        }
        let z = zobrist();
        if old != EMPTY {
            self.hash ^= z.stone[(old - 1) as usize][s];
        }
        if code != EMPTY {
            self.hash ^= z.stone[(code - 1) as usize][s];
        }
        if old == EMPTY {
            self.clear_cell(s);
            self.stones += 1;
        }
        self.cells[s] = code;
        if old != EMPTY {
            self.stone_set[(old - 1) as usize].clear(s);
        }
        if code != EMPTY {
            self.stone_set[(code - 1) as usize].set(s);
        }
        let diff = (old ^ code) as u16;
        match self.nn.as_mut() {
            Some(crate::nn::NnState::Line(acc)) => acc.stone(s, old, code),
            Some(crate::nn::NnState::Mix(acc)) => acc.stone(s, old, code, nn_ply),
            None => {}
        }
        let t = tables();
        let si = s as isize;
        for d in 0..4 {
            let off = DIR[d];
            let mut c = si;
            for k in 1..=4isize {
                c -= off;
                let cu = c as usize;
                let content = self.cells[cu];
                if content == WALL {
                    break;
                }
                self.keys[cu][d] ^= diff << (2 * slot(k));
                if content == EMPTY {
                    let dp = self.refresh_pat(cu, d);
                    if dp & 0x0F != 0 {
                        self.refresh_cell_player(cu, 0, t);
                    }
                    if dp & 0xF0 != 0 {
                        self.refresh_cell_player(cu, 1, t);
                    }
                }
            }
            let mut c = si;
            for k in 1..=4isize {
                c += off;
                let cu = c as usize;
                let content = self.cells[cu];
                if content == WALL {
                    break;
                }
                self.keys[cu][d] ^= diff << (2 * slot(-k));
                if content == EMPTY {
                    let dp = self.refresh_pat(cu, d);
                    if dp & 0x0F != 0 {
                        self.refresh_cell_player(cu, 0, t);
                    }
                    if dp & 0xF0 != 0 {
                        self.refresh_cell_player(cu, 1, t);
                    }
                }
            }
        }
        if code == EMPTY {
            self.stones -= 1;
            self.p4count[0][0] += 1;
            self.p4count[1][0] += 1;
            for d in 0..4 {
                self.refresh_pat(s, d);
            }
            self.refresh_cell(s);
        }
        if (old == EMPTY) != (code == EMPTY) {
            let mut row = si - 2 * W as isize - 2;
            if code == EMPTY {
                for _ in 0..5 {
                    for dx in 0..5isize {
                        let cu = (row + dx) as usize;
                        let n = self.near[cu] - 1;
                        self.near[cu] = n;
                        if n == 0 {
                            self.cand_set.clear(cu);
                        }
                    }
                    row += W as isize;
                }
                if self.near[s] > 0 {
                    self.cand_set.set(s);
                }
            } else {
                for _ in 0..5 {
                    for dx in 0..5isize {
                        let cu = (row + dx) as usize;
                        let n = self.near[cu];
                        self.near[cu] = n + 1;
                        if n == 0 && self.cells[cu] == EMPTY {
                            self.cand_set.set(cu);
                        }
                    }
                    row += W as isize;
                }
            }
        }
    }

    #[inline(always)]
    pub fn at(&self, p: Pos) -> u8 {
        self.cells[p as usize]
    }

    #[inline(always)]
    pub fn key(&self, p: Pos, d: usize) -> u16 {
        self.keys[p as usize][d]
    }

    #[inline(always)]
    pub fn keys_at(&self, ci: usize) -> &[u16; 4] {
        unsafe { self.keys.get_unchecked(ci) }
    }

    /// SWAR 64-bit capture ray mask at `su` for `player`: returns `(pos_hit, neg_hit)`
    /// where bit `16*d + 7` is set iff ray `+DIR[d]` / `-DIR[d]` captures a pair.
    #[inline(always)]
    fn capture_ray_hits(&self, su: usize, player: u8) -> (u64, u64) {
        let k64: u64 = unsafe { std::mem::transmute(*self.keys.get_unchecked(su)) };
        const LANE_6: u64 = 0x003F_003F_003F_003F;
        const ADD_7F: u64 = 0x007F_007F_007F_007F;
        const BIT_80: u64 = 0x0080_0080_0080_0080;
        let (pos_pat, neg_pat) = if player == 0 {
            (0x001A_001A_001A_001Au64, 0x0029_0029_0029_0029u64)
        } else {
            (0x0025_0025_0025_0025u64, 0x0016_0016_0016_0016u64)
        };
        let pos_hit = !(((k64 >> 8) & LANE_6) ^ pos_pat).wrapping_add(ADD_7F) & BIT_80;
        let neg_hit = !(((k64 >> 2) & LANE_6) ^ neg_pat).wrapping_add(ADD_7F) & BIT_80;
        (pos_hit, neg_hit)
    }

    /// Would `player` playing at `s` capture at least one pair?
    #[inline(always)]
    pub fn captures_at(&self, s: Pos, player: u8) -> bool {
        if !self.rules.captures {
            return false;
        }
        let (pos_hit, neg_hit) = self.capture_ray_hits(s as usize, player);
        (pos_hit | neg_hit) != 0
    }

    /// Number of line directions in which playing `s` forms a free three.
    #[inline]
    pub fn free_three_count(&self, s: Pos, player: u8) -> u32 {
        let t = tables();
        let k = &self.keys[s as usize];
        let f = &t.free_three[player as usize];
        f[k[0] as usize] as u32 + f[k[1] as usize] as u32 + f[k[2] as usize] as u32 + f[k[3] as usize] as u32
    }

    #[inline]
    pub fn is_double_three(&self, s: Pos, player: u8) -> bool {
        self.rules.no_double_three
            && self.p4[player as usize][s as usize] >= P4_F3X2
            && self.free_three_count(s, player) >= 2
            && !self.captures_at(s, player)
    }

    #[inline]
    pub fn is_legal(&self, s: Pos, player: u8) -> bool {
        self.cells[s as usize] == EMPTY && self.opening_allows(s) && !self.is_double_three(s, player)
    }

    /// The Pro opening restriction on this move (always true without it).
    #[inline]
    pub fn opening_allows(&self, s: Pos) -> bool {
        if self.rules.pro == 0 {
            return true;
        }
        match self.ply() {
            0 => s == center(),
            2 => king_distance(s, center()) >= self.rules.pro as usize,
            _ => true,
        }
    }

    fn run_len(&self, s: usize, d: isize, code: u8) -> usize {
        let mut n = 1;
        let mut c = s as isize + d;
        while self.cells[c as usize] == code {
            n += 1;
            c += d;
        }
        let mut c = s as isize - d;
        while self.cells[c as usize] == code {
            n += 1;
            c -= d;
        }
        n
    }

    fn makes_five(&self, s: usize, code: u8) -> bool {
        DIR.iter().any(|&d| self.run_len(s, d, code) >= 5)
    }

    pub fn has_five(&self, player: u8) -> bool {
        let code = stone(player);
        for p in self.stone_set[player as usize].iter() {
            let s = p as usize;
            for &d in &DIR {
                if unsafe { *self.cells.get_unchecked((s as isize - d) as usize) } != code
                    && self.run_len(s, d, code) >= 5
                {
                    return true;
                }
            }
        }
        false
    }

    /// Exact `(my_caps, op_caps, my_threats)` counts at empty cell `ci` for `me`
    /// directly from its 4 line keys via `pattern::tables().cap_info` (zero board scan).
    #[inline(always)]
    pub fn cell_cap_counts(&self, ci: usize, me: usize) -> (usize, usize, usize) {
        let tab = &tables().cap_info;
        let k = self.keys_at(ci);
        let (mut n_my, mut n_op, mut n_thr) = (0usize, 0usize, 0usize);
        for d in 0..4 {
            let info = unsafe { *tab.get_unchecked(k[d] as usize) };
            if me == 0 {
                n_my += (info & 3) as usize;
                n_op += ((info >> 2) & 3) as usize;
                n_thr += ((info >> 4) & 3) as usize;
            } else {
                n_my += ((info >> 2) & 3) as usize;
                n_op += (info & 3) as usize;
                n_thr += ((info >> 6) & 3) as usize;
            }
        }
        (n_my, n_op, n_thr)
    }

    /// Visit every adjacent same-color pair `(s, s + d)` of `victim` in exact ascending `(s, DIR)`
    /// order using bitboard shifts (`stone_set & (stone_set >> d)`). Stops early if `f` returns true.
    #[inline(always)]
    fn for_each_pair(&self, victim: usize, mut f: impl FnMut(isize, isize) -> bool) -> bool {
        let words = &self.stone_set[victim].0;
        // Playable cells span indices 112..=616 -> words 1..=9 (word 10 is always 0).
        for i in 1..=9 {
            let w = unsafe { *words.get_unchecked(i) };
            if w == 0 {
                continue;
            }
            let wn = unsafe { *words.get_unchecked(i + 1) };
            let p0 = w & ((w >> 1) | (wn << 63));
            let p1 = w & ((w >> 27) | (wn << 37));
            let p2 = w & ((w >> 28) | (wn << 36));
            let p3 = w & ((w >> 26) | (wn << 38));
            let mut any = p0 | p1 | p2 | p3;
            while any != 0 {
                let b = any.trailing_zeros();
                any &= any - 1;
                let bit = 1u64 << b;
                let s = ((i << 6) | b as usize) as isize;
                if (p0 & bit) != 0 && f(s, 1) {
                    return true;
                }
                if (p1 & bit) != 0 && f(s, 27) {
                    return true;
                }
                if (p2 & bit) != 0 && f(s, 28) {
                    return true;
                }
                if (p3 & bit) != 0 && f(s, 26) {
                    return true;
                }
            }
        }
        false
    }

    /// Scan only `attacker`'s captures (and optionally capture threats) into stack
    /// slices (zero heap allocations). Used only in tactical `gen_moves` branches
    /// (`Break`, `Win`, `Defend4`, `Defend3`); `Normal` nodes never call this.
    #[inline]
    pub fn capture_scan_me(&self, attacker: u8, my_caps: &mut [Pos], mut my_threats: Option<&mut [Pos]>) -> (usize, usize) {
        if !self.rules.captures {
            return (0, 0);
        }
        let me = stone(attacker);
        let mut n_mc = 0usize;
        let mut n_mt = 0usize;
        let cells = &self.cells;
        self.for_each_pair((1 - attacker) as usize, |s, d| {
            unsafe {
                let a = (s - d) as usize;
                let b = (s + 2 * d) as usize;
                let ca = *cells.get_unchecked(a);
                let cb = *cells.get_unchecked(b);
                if ca == me && cb == EMPTY {
                    if n_mc < my_caps.len() {
                        *my_caps.get_unchecked_mut(n_mc) = b as Pos;
                        n_mc += 1;
                    }
                } else if cb == me && ca == EMPTY {
                    if n_mc < my_caps.len() {
                        *my_caps.get_unchecked_mut(n_mc) = a as Pos;
                        n_mc += 1;
                    }
                } else if ca == EMPTY && cb == EMPTY {
                    if let Some(th) = my_threats.as_deref_mut() {
                        if n_mt + 1 < th.len() {
                            *th.get_unchecked_mut(n_mt) = a as Pos;
                            *th.get_unchecked_mut(n_mt + 1) = b as Pos;
                            n_mt += 2;
                        }
                    }
                }
            }
            false
        });
        (n_mc, n_mt)
    }

    /// Does `attacker` have at least one capture move right now? (Zero allocations, early exit.)
    #[inline]
    pub fn has_capture_move(&self, attacker: u8) -> bool {
        if !self.rules.captures {
            return false;
        }
        let me = stone(attacker);
        let cells = &self.cells;
        self.for_each_pair((1 - attacker) as usize, |s, d| unsafe {
            let ca = *cells.get_unchecked((s - d) as usize);
            let cb = *cells.get_unchecked((s + 2 * d) as usize);
            (ca == me && cb == EMPTY) || (cb == me && ca == EMPTY)
        })
    }

    /// Positions where `attacker` can capture a pair right now.
    pub fn capture_moves(&self, attacker: u8, out: &mut Vec<Pos>) {
        self.capture_scan(attacker, Some(out), None);
    }

    /// Scan pairs of the victim's stones. Fills capture moves (`X O O _` ends) and
    /// capture threat moves (`_ O O _` ends: playing one threatens the other).
    pub fn capture_scan(&self, attacker: u8, mut caps: Option<&mut Vec<Pos>>, mut threats: Option<&mut Vec<Pos>>) {
        if !self.rules.captures {
            return;
        }
        let me = stone(attacker);
        let op = stone(1 - attacker);
        for p in self.stone_set[(1 - attacker) as usize].iter() {
            let s = p as isize;
            for &d in &DIR {
                if self.cells[(s + d) as usize] != op {
                    continue;
                }
                let a = (s - d) as usize;
                let b = (s + 2 * d) as usize;
                let (ca, cb) = (self.cells[a], self.cells[b]);
                if ca == me && cb == EMPTY {
                    if let Some(v) = caps.as_deref_mut() {
                        v.push(b as Pos)
                    }
                } else if cb == me && ca == EMPTY {
                    if let Some(v) = caps.as_deref_mut() {
                        v.push(a as Pos)
                    }
                } else if ca == EMPTY && cb == EMPTY {
                    if let Some(v) = threats.as_deref_mut() {
                        v.push(a as Pos);
                        v.push(b as Pos);
                    }
                }
            }
        }
    }

    /// Fast check whether `breaker = 1 - owner` can answer the five of `owner`
    /// passing through `last_s` with a capture that either breaks every five
    /// through `last_s` or wins by reaching 5 captured pairs.
    /// Zero heap allocations, zero 729-byte board copies, checks only the 4 lines through `last_s`.
    fn five_breakable(&self, owner: u8, last_s: usize) -> bool {
        let breaker = 1 - owner;
        let me = stone(breaker);
        let op = stone(owner);
        let base_caps = self.captures[breaker as usize];

        // Find all lines through `last_s` that currently have >= 5 `op` stones in a row,
        // and store their exact cell bounds `(d_idx, lo, hi)` relative to `last_s`.
        let mut five_lines = [(0usize, 0isize, 0isize); 4];
        let mut n_fives = 0usize;
        let ls = last_s as isize;
        let cells = &self.cells;
        unsafe {
            for d in 0..4usize {
                let step = *DIR.get_unchecked(d);
                let mut lo = 0isize;
                while *cells.get_unchecked((ls + (lo - 1) * step) as usize) == op {
                    lo -= 1;
                }
                let mut hi = 0isize;
                while *cells.get_unchecked((ls + (hi + 1) * step) as usize) == op {
                    hi += 1;
                }
                if hi - lo + 1 >= 5 {
                    five_lines[n_fives] = (d, lo, hi);
                    n_fives += 1;
                }
            }
        }
        if n_fives == 0 {
            return true;
        }

        // Scan capture moves of `breaker` (pairs of `owner` stones flanked by `me` and `EMPTY`).
        let mut tested = [0u16; 64];
        let mut n_tested = 0usize;
        self.for_each_pair(owner as usize, |s, d| unsafe {
            let a = (s - d) as usize;
            let b = (s + 2 * d) as usize;
            let ca = *cells.get_unchecked(a);
            let cb = *cells.get_unchecked(b);
            let cap_sq = if ca == me && cb == EMPTY {
                b
            } else if cb == me && ca == EMPTY {
                a
            } else {
                return false;
            };
            if base_caps >= 4 {
                return true;
            }
            // Deduplicate capture square (rarely more than 1-4 total).
            let cq16 = cap_sq as u16;
            if tested[..n_tested].contains(&cq16) {
                return false;
            }
            if n_tested < tested.len() {
                tested[n_tested] = cq16;
                n_tested += 1;
            }
            // Collect all opponent stones captured if `breaker` plays at `cap_sq`.
            let mut removed = [0usize; 16];
            let mut nrem = 0usize;
            let mut pairs = 0u8;
            let cs = cap_sq as isize;
            for &rd in &RAYS {
                let r1 = (cs + rd) as usize;
                let r2 = (cs + 2 * rd) as usize;
                if *cells.get_unchecked(r1) == op
                    && *cells.get_unchecked(r2) == op
                    && *cells.get_unchecked((cs + 3 * rd) as usize) == me
                {
                    removed[nrem] = r1;
                    removed[nrem + 1] = r2;
                    nrem += 2;
                    pairs += 1;
                }
            }
            if base_caps + pairs >= 5 {
                return true;
            }
            // Check whether EVERY five through `last_s` is broken once `removed[..nrem]` are cleared.
            let mut all_broken = true;
            for fi in 0..n_fives {
                let (d, lo, hi) = five_lines[fi];
                let step = *DIR.get_unchecked(d);
                let mut run = 0isize;
                let mut still_five = false;
                for k in lo..=hi {
                    let sq = (ls + k * step) as usize;
                    let mut is_rem = false;
                    for ri in 0..nrem {
                        if removed[ri] == sq {
                            is_rem = true;
                            break;
                        }
                    }
                    if is_rem {
                        run = 0;
                    } else {
                        run += 1;
                        if run >= 5 {
                            still_five = true;
                            break;
                        }
                    }
                }
                if still_five {
                    all_broken = false;
                    break;
                }
            }
            all_broken
        })
    }

    /// Fast check whether legal move `s` (known to be in `five_set[player]` with
    /// `self.pending != (1 - player) + 1`) wins immediately without modifying
    /// keys/patterns/p4/NN (replaces `make(s); unmake()` in qsearch).
    #[inline]
    pub fn is_winning_five(&mut self, s: Pos, player: u8) -> bool {
        debug_assert_eq!(self.cells[s as usize], EMPTY);
        debug_assert_ne!(self.pending, (1 - player) + 1);
        if !self.rules.captures {
            return true;
        }
        let me = stone(player);
        let op = stone(1 - player);
        let su = s as usize;
        let si = s as isize;
        let mut caps = [0usize; 16];
        let mut ncap = 0usize;
        for &d in &RAYS {
            let a = (si + d) as usize;
            let b = (si + 2 * d) as usize;
            if self.cells[a] == op && self.cells[b] == op && self.cells[(si + 3 * d) as usize] == me {
                caps[ncap] = a;
                caps[ncap + 1] = b;
                ncap += 2;
            }
        }
        if self.captures[player as usize] + (ncap / 2) as u8 >= 5 {
            return true;
        }
        // Temporarily flip `cells` and `stone_set` for `s` and any captured pairs,
        // run `five_breakable`, and immediately restore.
        self.cells[su] = me;
        self.stone_set[player as usize].set(su);
        let op_idx = (1 - player) as usize;
        for i in 0..ncap {
            let c = caps[i];
            self.cells[c] = EMPTY;
            self.stone_set[op_idx].clear(c);
        }
        let breakable = self.five_breakable(player, su);
        for i in 0..ncap {
            let c = caps[i];
            self.cells[c] = op;
            self.stone_set[op_idx].set(c);
        }
        self.cells[su] = EMPTY;
        self.stone_set[player as usize].clear(su);
        !breakable
    }

    /// Fast approximate child Zobrist hash for a move `s` (exact for non-capture,
    /// non-pending moves; used to prefetch the child's TT slot before `make(s)`).
    #[inline(always)]
    pub fn child_hash_hint(&self, s: Pos) -> u64 {
        let z = zobrist();
        unsafe { self.hash ^ *z.stone[self.side as usize].get_unchecked(s as usize) ^ z.side }
    }

    /// Play a move for the side to move. The move must be legal.
    pub fn make(&mut self, s: Pos) -> Status {
        let p = self.side;
        let q = 1 - p;
        let me = stone(p);
        let op = stone(q);
        let su = s as usize;
        let makes_five_fast = self.p4[p as usize][su] == P4_FIVE;
        let mut u = Undo {
            pos: s,
            ncap: 0,
            prev_pending: self.pending,
            old_p4_s: [self.p4[0][su], self.p4[1][su]],
            old_pat_s: self.pat_packed[su],
            pat_undo_len: self.pat_undo.len() as u32,
            p4_undo_len: self.p4_undo.len() as u32,
            val_undo_len: self.val_undo.len() as u32,
            prev_hash: self.hash,
            old_val_s: [self.val[0][su], self.val[1][su]],
            old_eval_sum: self.eval_sum,
        };
        let z = zobrist();
        let nn_ply = self.stack.len() as u16 + 1;
        let track_eval = !self.eval_dirty;
        if track_eval {
            self.place_stone_logged::<true>(su, me, nn_ply);
        } else {
            self.place_stone_logged::<false>(su, me, nn_ply);
        }
        if self.rules.captures {
            let (mut pos_hit, mut neg_hit) = self.capture_ray_hits(su, p);
            if (pos_hit | neg_hit) != 0 {
                let si = s as isize;
                while pos_hit != 0 {
                    let d = (pos_hit.trailing_zeros() >> 4) as usize;
                    pos_hit &= pos_hit - 1;
                    let off = unsafe { *DIR.get_unchecked(d) };
                    let a = (si + off) as usize;
                    let b = (si + 2 * off) as usize;
                    if track_eval {
                        self.remove_stone_logged::<true>(a, op, nn_ply);
                        self.remove_stone_logged::<true>(b, op, nn_ply);
                    } else {
                        self.remove_stone_logged::<false>(a, op, nn_ply);
                        self.remove_stone_logged::<false>(b, op, nn_ply);
                    }
                    self.cap_undo.push(a as Pos);
                    self.cap_undo.push(b as Pos);
                    u.ncap += 2;
                    let c = self.captures[p as usize] as usize;
                    self.hash ^= z.caps[p as usize][c.min(7)] ^ z.caps[p as usize][(c + 1).min(7)];
                    self.captures[p as usize] += 1;
                }
                while neg_hit != 0 {
                    let d = (neg_hit.trailing_zeros() >> 4) as usize;
                    neg_hit &= neg_hit - 1;
                    let off = unsafe { *DIR.get_unchecked(d) };
                    let a = (si - off) as usize;
                    let b = (si - 2 * off) as usize;
                    if track_eval {
                        self.remove_stone_logged::<true>(a, op, nn_ply);
                        self.remove_stone_logged::<true>(b, op, nn_ply);
                    } else {
                        self.remove_stone_logged::<false>(a, op, nn_ply);
                        self.remove_stone_logged::<false>(b, op, nn_ply);
                    }
                    self.cap_undo.push(a as Pos);
                    self.cap_undo.push(b as Pos);
                    u.ncap += 2;
                    let c = self.captures[p as usize] as usize;
                    self.hash ^= z.caps[p as usize][c.min(7)] ^ z.caps[p as usize][(c + 1).min(7)];
                    self.captures[p as usize] += 1;
                }
            }
        }
        self.side = q;
        self.hash ^= z.side;
        self.stack.push(u);

        if !makes_five_fast && self.pending == 0 && self.captures[p as usize] < 5 && (self.stones as usize) < N * N {
            return Status::Ongoing;
        }
        let status = self.status_after(s, p, makes_five_fast);
        if self.pending != u.prev_pending {
            self.hash ^= z.pending[u.prev_pending as usize] ^ z.pending[self.pending as usize];
        }
        status
    }

    #[inline]
    fn status_after(&mut self, s: Pos, p: u8, makes_five_fast: bool) -> Status {
        let q = 1 - p;
        if self.rules.captures && self.captures[p as usize] >= 5 {
            return Status::Win(p, WinKind::Capture);
        }
        if self.pending == q + 1 {
            if self.has_five(q) {
                return Status::Win(q, WinKind::Five);
            }
            self.pending = 0;
        }
        debug_assert_eq!(makes_five_fast, self.makes_five(s as usize, stone(p)));
        if makes_five_fast {
            if self.rules.captures && self.five_breakable(p, s as usize) {
                self.pending = p + 1;
            } else {
                return Status::Win(p, WinKind::Five);
            }
        }
        if self.stones as usize == N * N {
            return Status::Draw;
        }
        Status::Ongoing
    }

    pub fn unmake(&mut self) {
        let u = self.stack.pop().expect("unmake with empty stack");
        let p = 1 - self.side;
        let nn_ply = self.stack.len() as u16;
        let s = u.pos as usize;
        let me = stone(p);
        let ncap = u.ncap as usize;
        unsafe {
            // If this move captured opponent pairs, restore them in reverse order first
            // (so NN pending-stone LIFO cancellation works cleanly even for captures).
            if ncap > 0 {
                let op_idx = (1 - p) as usize;
                let op = stone(1 - p);
                let diff_op = op as u16;
                for _ in 0..ncap {
                    let cap = self.cap_undo.pop().unwrap_unchecked() as usize;
                    self.cells[cap] = op;
                    self.stone_set[op_idx].set(cap);
                    self.stones += 1;
                    self.cand_set.clear(cap);
                    match self.nn.as_mut() {
                        Some(crate::nn::NnState::Line(acc)) => acc.stone(cap, EMPTY, op),
                        Some(crate::nn::NnState::Mix(acc)) => acc.stone(cap, EMPTY, op, nn_ply),
                        None => {}
                    }
                    let ci = cap as isize;
                    for d in 0..4usize {
                        let off = *DIR.get_unchecked(d);
                        *self.keys.get_unchecked_mut((ci - off) as usize).get_unchecked_mut(d) ^= diff_op << 8;
                        *self.keys.get_unchecked_mut((ci - 2 * off) as usize).get_unchecked_mut(d) ^= diff_op << 10;
                        *self.keys.get_unchecked_mut((ci - 3 * off) as usize).get_unchecked_mut(d) ^= diff_op << 12;
                        *self.keys.get_unchecked_mut((ci - 4 * off) as usize).get_unchecked_mut(d) ^= diff_op << 14;
                        *self.keys.get_unchecked_mut((ci + off) as usize).get_unchecked_mut(d) ^= diff_op << 6;
                        *self.keys.get_unchecked_mut((ci + 2 * off) as usize).get_unchecked_mut(d) ^= diff_op << 4;
                        *self.keys.get_unchecked_mut((ci + 3 * off) as usize).get_unchecked_mut(d) ^= diff_op << 2;
                        *self.keys.get_unchecked_mut((ci + 4 * off) as usize).get_unchecked_mut(d) ^= diff_op;
                    }
                    const ONE5: u64 = 0x0000_0001_0101_0101;
                    const ADD7F5: u64 = 0x0000_007F_7F7F_7F7F;
                    const HI5: u64 = 0x0000_0080_8080_8080;
                    let mut row = (ci - 2 * W as isize - 2) as usize;
                    for _ in 0..5 {
                        let ptr = self.near.as_mut_ptr().add(row) as *mut u64;
                        let v = ptr.read_unaligned();
                        ptr.write_unaligned(v.wrapping_add(ONE5));
                        let mut z = (!v.wrapping_add(ADD7F5)) & HI5;
                        while z != 0 {
                            let dx = (z.trailing_zeros() >> 3) as usize;
                            z &= z - 1;
                            let cu = row + dx;
                            if *self.cells.get_unchecked(cu) == EMPTY {
                                self.cand_set.set(cu);
                            }
                        }
                        row += W;
                    }
                }
                self.captures[p as usize] -= u.ncap / 2;
            }

            // Restore the played move `s` back to EMPTY.
            self.cells[s] = EMPTY;
            self.stone_set[p as usize].clear(s);
            self.stones -= 1;
            match self.nn.as_mut() {
                Some(crate::nn::NnState::Line(acc)) => acc.stone(s, me, EMPTY),
                Some(crate::nn::NnState::Mix(acc)) => acc.stone(s, me, EMPTY, nn_ply),
                None => {}
            }
            let diff = me as u16;
            let si = s as isize;
            for d in 0..4usize {
                let off = *DIR.get_unchecked(d);
                *self.keys.get_unchecked_mut((si - off) as usize).get_unchecked_mut(d) ^= diff << 8;
                *self.keys.get_unchecked_mut((si - 2 * off) as usize).get_unchecked_mut(d) ^= diff << 10;
                *self.keys.get_unchecked_mut((si - 3 * off) as usize).get_unchecked_mut(d) ^= diff << 12;
                *self.keys.get_unchecked_mut((si - 4 * off) as usize).get_unchecked_mut(d) ^= diff << 14;
                *self.keys.get_unchecked_mut((si + off) as usize).get_unchecked_mut(d) ^= diff << 6;
                *self.keys.get_unchecked_mut((si + 2 * off) as usize).get_unchecked_mut(d) ^= diff << 4;
                *self.keys.get_unchecked_mut((si + 3 * off) as usize).get_unchecked_mut(d) ^= diff << 2;
                *self.keys.get_unchecked_mut((si + 4 * off) as usize).get_unchecked_mut(d) ^= diff;
            }
            let target_pat = u.pat_undo_len as usize;
            while self.pat_undo.len() > target_pat {
                let (c, old_cp) = self.pat_undo.pop().unwrap_unchecked();
                *self.pat_packed.get_unchecked_mut(c as usize) = old_cp;
            }
            let target_p4 = u.p4_undo_len as usize;
            while self.p4_undo.len() > target_p4 {
                let (c, pl, old_code) = self.p4_undo.pop().unwrap_unchecked();
                let cu = c as usize;
                let plu = pl as usize;
                let cur = *self.p4[plu].get_unchecked(cu);
                *self.p4count[plu].get_unchecked_mut(cur as usize) -= 1;
                *self.p4count[plu].get_unchecked_mut(old_code as usize) += 1;
                *self.p4[plu].get_unchecked_mut(cu) = old_code;
                if ((old_code | cur) & P4_B4) != 0 {
                    if old_code >= P4_B4 {
                        self.four_set[plu].set(cu);
                    } else {
                        self.four_set[plu].clear(cu);
                    }
                    if old_code == P4_FIVE {
                        self.five_set[plu].set(cu);
                    } else if cur == P4_FIVE {
                        self.five_set[plu].clear(cu);
                    }
                }
            }
            if ncap > 0 {
                // Undo the `+1` to p4count[pl][0] added when each captured stone became EMPTY.
                self.p4count[0][0] -= ncap as u16;
                self.p4count[1][0] -= ncap as u16;
            }
            if !self.eval_dirty {
                let target_val = u.val_undo_len as usize;
                while self.val_undo.len() > target_val {
                    let (c, pl, old_v) = self.val_undo.pop().unwrap_unchecked();
                    *self.val[pl as usize].get_unchecked_mut(c as usize) = old_v;
                }
                self.val[0][s] = u.old_val_s[0];
                self.val[1][s] = u.old_val_s[1];
                self.eval_sum = u.old_eval_sum;
            } else {
                self.val_undo.truncate(u.val_undo_len as usize);
            }
            self.pat_packed[s] = u.old_pat_s;
            for plu in 0..2 {
                let old_code = u.old_p4_s[plu];
                self.p4[plu][s] = old_code;
                self.p4count[plu][old_code as usize] += 1;
                if old_code >= P4_B4 {
                    self.four_set[plu].set(s);
                    if old_code == P4_FIVE {
                        self.five_set[plu].set(s);
                    }
                }
            }
            const ONE5: u64 = 0x0000_0001_0101_0101;
            const ADD7F5: u64 = 0x0000_007F_7F7F_7F7F;
            const HI5: u64 = 0x0000_0080_8080_8080;
            let mut row = (si - 2 * W as isize - 2) as usize;
            for _ in 0..5 {
                let ptr = self.near.as_mut_ptr().add(row) as *mut u64;
                let nv = ptr.read_unaligned().wrapping_sub(ONE5);
                ptr.write_unaligned(nv);
                let mut z = (!nv.wrapping_add(ADD7F5)) & HI5;
                while z != 0 {
                    let dx = (z.trailing_zeros() >> 3) as usize;
                    z &= z - 1;
                    self.cand_set.clear(row + dx);
                }
                row += W;
            }
            if *self.near.get_unchecked(s) > 0 {
                self.cand_set.set(s);
            }
        }
        self.side = p;
        self.pending = u.prev_pending;
        self.hash = u.prev_hash;
    }

    /// Pass (null move, for null-move pruning): only the side to move and the
    /// hash change. Only valid with no pending five; undo with `unmake_null`.
    pub fn make_null(&mut self) {
        debug_assert_eq!(self.pending, 0);
        self.side = 1 - self.side;
        self.hash ^= zobrist().side;
    }

    pub fn unmake_null(&mut self) {
        self.side = 1 - self.side;
        self.hash ^= zobrist().side;
    }

    pub fn ply(&self) -> usize {
        self.stack.len()
    }

    pub fn last_move(&self) -> Option<Pos> {
        self.stack.last().map(|u| u.pos)
    }

    pub fn last_captures(&self) -> Vec<Pos> {
        let Some(u) = self.stack.last() else { return Vec::new() };
        let n = u.ncap as usize;
        self.cap_undo[self.cap_undo.len() - n..].to_vec()
    }

    pub fn history(&self) -> Vec<Pos> {
        self.stack.iter().map(|u| u.pos).collect()
    }

    /// Positions of the winning five(s) of `player`, for display.
    pub fn five_cells(&self, player: u8) -> Vec<Pos> {
        let code = stone(player);
        let mut out = Vec::new();
        for p in all_positions() {
            let s = p as usize;
            if self.cells[s] != code {
                continue;
            }
            for &d in &DIR {
                if self.cells[(s as isize - d) as usize] == code {
                    continue;
                }
                if self.run_len(s, d, code) >= 5 {
                    let mut c = s as isize;
                    while self.cells[c as usize] == code {
                        out.push(c as Pos);
                        c += d;
                    }
                }
            }
        }
        out
    }

    pub fn to_string_board(&self) -> String {
        let mut s = String::new();
        for y in 0..N {
            for x in 0..N {
                let p = pos(x, y);
                let ch = match self.at(p) {
                    1 => 'X',
                    2 => 'O',
                    _ => {
                        if Some(p) == self.last_move() {
                            '*'
                        } else {
                            '.'
                        }
                    }
                };
                s.push(ch);
                s.push(' ');
            }
            s.push('\n');
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(b: &mut Board, moves: &[(usize, usize)]) -> Status {
        let mut st = Status::Ongoing;
        for &(x, y) in moves {
            assert!(b.is_legal(pos(x, y), b.side), "illegal {:?}", (x, y));
            st = b.make(pos(x, y));
        }
        st
    }

    /// Recompute everything from scratch and compare with incremental state.
    fn check_consistency(b: &Board) {
        let mut fresh = Board::new(b.rules);
        if b.eval_dirty {
            fresh.eval_dirty = true;
            fresh.recompute_pat_t();
        }
        // replay stones directly
        for p in all_positions() {
            let c = b.at(p);
            if c != EMPTY {
                fresh.set_cell(p as usize, c, 0);
            }
        }
        if !b.eval_dirty {
            assert_eq!(fresh.eval_sum, b.eval_sum);
        }
        assert_eq!(fresh.p4count, b.p4count);
        assert_eq!(fresh.cand_set.0, b.cand_set.0);
        for pl in 0..2 {
            assert_eq!(fresh.stone_set[pl].0, b.stone_set[pl].0);
            assert_eq!(fresh.four_set[pl].0, b.four_set[pl].0);
            assert_eq!(fresh.five_set[pl].0, b.five_set[pl].0);
        }
        for p in all_positions() {
            let pu = p as usize;
            assert_eq!(fresh.keys[pu], b.keys[pu]);
            assert_eq!(fresh.near[pu], b.near[pu]);
            assert_eq!(fresh.p4[0][pu], b.p4[0][pu]);
            assert_eq!(fresh.p4[1][pu], b.p4[1][pu]);
            assert_eq!(fresh.pat_packed[pu], b.pat_packed[pu]);
        }
    }

    #[test]
    fn capture_and_undo() {
        let mut b = Board::new(Rules::SUBJECT);
        let h0 = b.hash;
        // Black X at (0,0), White pair (1,1),(2,2), Black captures at (3,3)
        play(&mut b, &[(0, 0), (1, 1), (10, 10), (2, 2)]);
        let st = play(&mut b, &[(3, 3)]);
        assert_eq!(st, Status::Ongoing);
        assert_eq!(b.captures[BLACK as usize], 1);
        assert_eq!(b.at(pos(1, 1)), EMPTY);
        assert_eq!(b.at(pos(2, 2)), EMPTY);
        check_consistency(&b);
        for _ in 0..5 {
            b.unmake();
        }
        assert_eq!(b.hash, h0);
        assert_eq!(b.stones, 0);
        check_consistency(&b);
    }

    #[test]
    fn moving_into_capture_is_safe() {
        let mut b = Board::new(Rules::SUBJECT);
        // X . O X : white plays the gap; no capture of white
        play(&mut b, &[(5, 5), (7, 5), (8, 5), (6, 5)]);
        assert_eq!(b.at(pos(6, 5)), stone(WHITE));
        assert_eq!(b.at(pos(7, 5)), stone(WHITE));
        assert_eq!(b.captures, [0, 0]);
    }

    #[test]
    fn double_three_forbidden() {
        let mut b = Board::new(Rules::SUBJECT);
        // Subject example: diagonal x at (1,1),(2,2); horizontal at (5,4),(6,4)? use own setup
        // Black stones: (4,4),(5,4) horizontal, (3,2),(3,3) vertical -> (3,4) makes two free threes
        play(&mut b, &[(4, 4), (15, 15), (5, 4), (15, 13), (3, 2), (13, 15), (3, 3), (17, 17)]);
        assert!(b.is_double_three(pos(3, 4), BLACK));
        assert!(!b.is_legal(pos(3, 4), BLACK));
        // Block one of them with white: then legal
        let mut b2 = b.clone();
        b2.unmake();
        play(&mut b2, &[(6, 4)]);
        assert!(b2.is_legal(pos(3, 4), BLACK));
    }

    #[test]
    fn five_wins_and_breakable_five() {
        let mut b = Board::new(Rules::SUBJECT);
        let st = play(
            &mut b,
            &[(0, 0), (18, 18), (1, 0), (18, 16), (2, 0), (16, 18), (3, 0), (14, 18), (4, 0)],
        );
        assert_eq!(st, Status::Win(BLACK, WinKind::Five));

        // Breakable five: black five on row 5, a black pair (6,6),(6,7) flanked by white at (6,8)
        let mut b = Board::new(Rules::SUBJECT);
        play(
            &mut b,
            &[(2, 5), (6, 8), (3, 5), (0, 18), (4, 5), (1, 18), (5, 5), (2, 18), (6, 6), (4, 18)],
        );
        // black (6,5),(6,6) vertical pair: white at (6,4)? (6,7) - set it so playing (6,5) gives pair (6,5),(6,6) between (6,4) and (6,7)
        let st = b.make(pos(6, 5));
        // pair (6,5),(6,6) is flanked by white at (6,8)? no: needs (6,4) and (6,7). Not capturable -> win
        assert_eq!(st, Status::Win(BLACK, WinKind::Five));

        let mut b = Board::new(Rules::SUBJECT);
        play(
            &mut b,
            &[(2, 5), (6, 7), (3, 5), (0, 18), (4, 5), (1, 18), (5, 5), (2, 18), (6, 6), (4, 18)],
        );
        // now (6,5),(6,6) pair with white at (6,7): white can capture at (6,4)
        let st = b.make(pos(6, 5));
        assert_eq!(st, Status::Ongoing);
        assert_eq!(b.pending, BLACK + 1);
        // white does not break -> black wins
        let mut b2 = b.clone();
        assert_eq!(b2.make(pos(10, 10)), Status::Win(BLACK, WinKind::Five));
        // white breaks by capture -> game goes on
        let st = b.make(pos(6, 4));
        assert_eq!(st, Status::Ongoing);
        assert_eq!(b.pending, 0);
        assert_eq!(b.captures[WHITE as usize], 1);
        check_consistency(&b);
    }

    #[test]
    fn ten_captures_win() {
        let mut b = Board::new(Rules::SUBJECT);
        b.captures[BLACK as usize] = 4;
        play(&mut b, &[(0, 0), (1, 0), (10, 10), (2, 0)]);
        assert_eq!(b.make(pos(3, 0)), Status::Win(BLACK, WinKind::Capture));
    }

    #[test]
    fn random_consistency() {
        for nn_mode in [false, true] {
            let mut b = Board::new(Rules::SUBJECT);
            if nn_mode {
                b.set_nn(true);
            }
            let mut r: u64 = 12345;
            let mut captures_seen = 0;
            let mut fives_checked = 0;
            for step in 0..5000 {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                let p = pos(4 + (r % 11) as usize, 4 + ((r >> 8) % 11) as usize);
                if b.is_legal(p, b.side) {
                    let side = b.side;
                    let was_five = b.pending == 0 && b.p4[side as usize][p as usize] == P4_FIVE;
                    let pred_win = if was_five { Some(b.is_winning_five(p, side)) } else { None };
                    let caps_before = b.captures;
                    let st = b.make(p);
                    if b.captures != caps_before {
                        captures_seen += 1;
                    }
                    if let Some(pw) = pred_win {
                        assert_eq!(pw, matches!(st, Status::Win(w, _) if w == side));
                        fives_checked += 1;
                    }
                    if !matches!(st, Status::Ongoing) {
                        b.unmake();
                    }
                }
                if r % 4 == 0 && b.ply() > 0 {
                    b.unmake();
                }
                if step % 250 == 0 {
                    check_consistency(&b);
                }
            }
            check_consistency(&b);
            assert!(captures_seen > 10 && fives_checked > 0);
            if nn_mode {
                let mut hand = b.clone();
                hand.set_nn(false);
                check_consistency(&hand);
            }
            while b.ply() > 0 {
                b.unmake();
            }
            check_consistency(&b);
        }
    }

    #[test]
    fn subject_double_three_example() {
        // Appendix VI.2: red at (1,1),(2,2) diagonal and (5,4),(6,4) horizontal;
        // playing a=(4,4) makes two free threes. A blue stone at b=(3,4) makes it legal.
        let o = 5; // shift away from the edge
        let mut b = Board::new(Rules::SUBJECT);
        play(&mut b, &[(1 + o, 1 + o), (18, 0), (2 + o, 2 + o), (18, 2), (5 + o, 4 + o), (18, 4), (6 + o, 4 + o), (18, 6)]);
        assert!(!b.is_legal(pos(4 + o, 4 + o), BLACK));
        let mut b = Board::new(Rules::SUBJECT);
        play(&mut b, &[(1 + o, 1 + o), (3 + o, 4 + o), (2 + o, 2 + o), (18, 2), (5 + o, 4 + o), (18, 4), (6 + o, 4 + o), (18, 6)]);
        assert!(b.is_legal(pos(4 + o, 4 + o), BLACK));
    }

    #[test]
    fn four_three_is_not_a_double_three() {
        // Column 7: black at y=6,8,10; playing (7,7) makes X X X . X (a broken
        // four: one more stone at y=5 would also give .XXXX., but a four is not
        // "an alignment of three stones"). Row 7: (5,7),(6,7) + (7,7) is a free
        // three. Four-three, legal.
        let mut b = Board::new(Rules::SUBJECT);
        play(&mut b, &[(7, 6), (18, 0), (7, 8), (18, 2), (7, 10), (18, 4), (5, 7), (18, 6), (6, 7), (18, 8)]);
        assert_eq!(b.free_three_count(pos(7, 7), BLACK), 1);
        assert!(b.is_legal(pos(7, 7), BLACK));
        // Without the y=10 stone the column is a plain free three: double-three.
        let mut b = Board::new(Rules::SUBJECT);
        play(&mut b, &[(7, 6), (18, 0), (7, 8), (18, 2), (0, 18), (18, 4), (5, 7), (18, 6), (6, 7), (18, 8)]);
        assert!(!b.is_legal(pos(7, 7), BLACK));
    }

    #[test]
    fn double_three_allowed_when_capturing() {
        // Same double-three shape as above, but the move also captures a white pair.
        let o = 5;
        let mut b = Board::new(Rules::SUBJECT);
        // black flank at (4+o, 7+o); white pair (4+o,5+o),(4+o,6+o) below a=(4+o,4+o)
        play(
            &mut b,
            &[(1 + o, 1 + o), (4 + o, 5 + o), (2 + o, 2 + o), (4 + o, 6 + o), (5 + o, 4 + o), (18, 4), (6 + o, 4 + o), (18, 6), (4 + o, 7 + o), (18, 8)],
        );
        assert!(b.free_three_count(pos(4 + o, 4 + o), BLACK) >= 2);
        assert!(b.is_legal(pos(4 + o, 4 + o), BLACK));
        b.make(pos(4 + o, 4 + o));
        assert_eq!(b.captures[BLACK as usize], 1);
    }

    #[test]
    fn breaking_five_by_fifth_capture() {
        // Black makes an unbreakable five but White has 4 pairs and can capture
        // one more anywhere: the game continues and White wins by capture.
        let mut b = Board::new(Rules::SUBJECT);
        b.captures[WHITE as usize] = 4;
        play(
            &mut b,
            &[(0, 10), (12, 12), (1, 10), (15, 14), (2, 10), (16, 15), (3, 10), (17, 16), (13, 13), (18, 18), (14, 13)],
        );
        // black pair (13,13),(14,13): white at (12,13)? place white flank at (15,13) needs (12,13).
        assert_eq!(b.pending, 0);
        let st = b.make(pos(15, 13));
        assert_eq!(st, Status::Ongoing);
        let st = b.make(pos(4, 10)); // black five
        assert_eq!(st, Status::Ongoing, "five must be pending: white can capture its 5th pair");
        assert_eq!(b.pending, BLACK + 1);
        assert_eq!(b.make(pos(12, 13)), Status::Win(WHITE, WinKind::Capture));
    }

    #[test]
    fn freestyle_rules_have_no_captures() {
        let mut b = Board::new(Rules::FREESTYLE);
        play(&mut b, &[(0, 0), (1, 1), (10, 10), (2, 2), (3, 3)]);
        assert_eq!(b.captures, [0, 0]);
        assert_eq!(b.at(pos(1, 1)), stone(WHITE));
    }
}
