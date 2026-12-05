//! Game-tree search: iterative-deepening negamax (Min-Max) with alpha-beta
//! pruning, principal variation search, a transposition table, threat-based
//! move restriction and a small threat quiescence search.

use crate::board::*;
use crate::pattern::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const INF: i32 = 10_000_000;
pub const MATE: i32 = 1_000_000;
pub const MATE_BOUND: i32 = MATE - 1000;
const MAX_PLY: usize = 128;

#[derive(Clone, Debug)]
pub struct Params {
    pub cell: CellWeights,
    /// Value of having captured n pairs.
    pub cap_w: [i32; 6],
    /// Value of each capture currently available to a player who has captured n pairs.
    pub cap_threat: [i32; 6],
    /// Value of the side to move having an open-four move available (with captures on).
    pub tempo_f4: i32,
    /// Bonus for the side to move (it plays first).
    pub tempo: i32,
    /// Maximum number of moves searched at each ply (beam), outside forced positions.
    pub width: [usize; 10],
    pub time_ms: u64,
    pub max_depth: i32,
    pub tt_bits: u32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            cell: CellWeights::default(),
            cap_w: [0, 250, 600, 1300, 3000, 0],
            cap_threat: [60, 90, 140, 250, 900, 0],
            tempo_f4: 6000,
            tempo: 40,
            width: [40, 22, 16, 12, 10, 9, 8, 8, 7, 7],
            time_ms: 450,
            max_depth: 40,
            tt_bits: 22,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct TTEntry {
    key: u64,
    score: i32,
    mv: Pos,
    depth: i8,
    flag: u8,
}

const EXACT: u8 = 0;
const LOWER: u8 = 1;
const UPPER: u8 = 2;

#[derive(Clone, Debug, Default)]
pub struct IterInfo {
    pub depth: i32,
    pub score: i32,
    pub best: Pos,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: Vec<Pos>,
}

#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    pub best: Pos,
    pub score: i32,
    pub depth: i32,
    pub seldepth: usize,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: Vec<Pos>,
    pub iterations: Vec<IterInfo>,
    /// Root moves in search order with their last known score (bounds for non-PV moves).
    pub root_moves: Vec<(Pos, i32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gen {
    Normal,
    /// Opponent threatens to make an open four: defend or counter-attack.
    Defend3,
    /// Opponent threatens five: block or break by capture.
    Defend4,
    /// Opponent has a five on the board that must be broken by capture.
    Break,
    /// We can win right now.
    Win,
}

// Move-ordering weights, indexed by P4 code:
//              none F2  B3 F2x2 B3+  F3  F3+ F3x2  B4   B4+  B4F3   F4     FIVE
const ORD_ATT: [i32; NP4] = [0, 20, 30, 70, 90, 400, 650, 750, 450, 1200, 6000, 12000, 200000];
const ORD_DEF: [i32; NP4] = [0, 10, 15, 40, 50, 300, 450, 500, 250, 700, 4000, 6000, 100000];
const ORD_PAT: [i32; NPAT] = [0, 1, 2, 3, 6, 6, 14, 14, 30, 40];

pub struct Searcher {
    pub board: Board,
    pub params: Params,
    tt: Vec<TTEntry>,
    tt_mask: usize,
    killers: [[Pos; 2]; MAX_PLY],
    history: Vec<[i32; SIZE]>,
    move_bufs: Vec<Vec<(Pos, i32)>>,
    mark: Vec<u32>,
    mark_gen: u32,
    nodes: u64,
    seldepth: usize,
    start: Instant,
    deadline: Instant,
    stop: bool,
    pub abort: Arc<AtomicBool>,
    root_scores: Vec<(Pos, i32)>,
    partial_best: Option<(Pos, i32)>,
}

impl Searcher {
    pub fn new(board: Board, params: Params) -> Searcher {
        let mut bits = params.tt_bits;
        // Never crash on allocation failure: fall back to smaller tables.
        let tt = loop {
            let n = 1usize << bits;
            let mut v: Vec<TTEntry> = Vec::new();
            if v.try_reserve_exact(n).is_ok() {
                v.resize(n, TTEntry::default());
                break v;
            }
            if bits <= 12 {
                break vec![TTEntry::default(); 1 << 12];
            }
            bits -= 1;
        };
        let tt_mask = tt.len() - 1;
        Searcher {
            board,
            params,
            tt,
            tt_mask,
            killers: [[NO_POS; 2]; MAX_PLY],
            history: vec![[0; SIZE]; 2],
            move_bufs: (0..MAX_PLY + 1).map(|_| Vec::with_capacity(128)).collect(),
            mark: vec![0; SIZE],
            mark_gen: 0,
            nodes: 0,
            seldepth: 0,
            start: Instant::now(),
            deadline: Instant::now(),
            stop: false,
            abort: Arc::new(AtomicBool::new(false)),
            root_scores: Vec::new(),
            partial_best: None,
        }
    }

    pub fn set_board(&mut self, board: &Board) {
        self.board = board.clone();
    }

    pub fn clear(&mut self) {
        for e in self.tt.iter_mut() {
            *e = TTEntry::default();
        }
        for h in self.history.iter_mut() {
            h.fill(0);
        }
    }

    // ---------------------------------------------------------------- evaluation

    /// Static evaluation from the point of view of the side to move.
    pub fn evaluate(&self) -> i32 {
        let b = &self.board;
        let me = b.side as usize;
        let op = 1 - me;
        let mut s = b.eval_sum[me] - b.eval_sum[op] + self.params.tempo;
        if b.rules.captures {
            let p = &self.params;
            s += p.cap_w[b.captures[me].min(5) as usize] - p.cap_w[b.captures[op].min(5) as usize];
            let (mc, oc) = self.count_capture_moves();
            s += mc * p.cap_threat[b.captures[me].min(5) as usize] * 3 / 2;
            s -= oc * p.cap_threat[b.captures[op].min(5) as usize];
        }
        s
    }

    /// Number of distinct capture moves available to (side to move, opponent).
    fn count_capture_moves(&self) -> (i32, i32) {
        let b = &self.board;
        let me = stone(b.side);
        let op = stone(1 - b.side);
        let (mut mc, mut oc) = (0, 0);
        for p in all_positions() {
            let s = p as isize;
            let v = b.cells[s as usize];
            if v == EMPTY {
                continue;
            }
            for &d in &DIR {
                if b.cells[(s + d) as usize] != v {
                    continue;
                }
                let a = b.cells[(s - d) as usize];
                let c = b.cells[(s + 2 * d) as usize];
                let other = if v == me { op } else { me };
                if (a == other && c == EMPTY) || (c == other && a == EMPTY) {
                    if v == me {
                        oc += 1
                    } else {
                        mc += 1
                    }
                }
            }
        }
        (mc, oc)
    }

    // ---------------------------------------------------------------- move generation

    fn next_mark(&mut self) -> u32 {
        self.mark_gen = self.mark_gen.wrapping_add(1);
        if self.mark_gen == 0 {
            self.mark.fill(0);
            self.mark_gen = 1;
        }
        self.mark_gen
    }

    fn order_score(&self, c: Pos, ply: usize, tt_move: Pos, my_caps: &[Pos], op_caps: &[Pos], my_threats: &[Pos]) -> i32 {
        if c == tt_move {
            return 1 << 28;
        }
        let b = &self.board;
        let me = b.side as usize;
        let op = 1 - me;
        let ci = c as usize;
        let mut s = ORD_ATT[b.p4[me][ci] as usize] + ORD_DEF[b.p4[op][ci] as usize];
        for d in 0..4 {
            s += ORD_PAT[b.pat[me][ci][d] as usize] + ORD_PAT[b.pat[op][ci][d] as usize] / 2;
        }
        if b.rules.captures {
            let n = my_caps.iter().filter(|&&x| x == c).count() as i32;
            if n > 0 {
                s += if b.captures[me] as i32 + n >= 5 { 300000 } else { 500 + 450 * (b.captures[me] as i32 + n) * n };
            }
            let n = op_caps.iter().filter(|&&x| x == c).count() as i32;
            if n > 0 {
                s += 350 + 400 * (b.captures[op] as i32 + 1) * n;
            }
            if my_threats.contains(&c) {
                s += 60 + 40 * b.captures[me] as i32;
            }
        }
        if self.killers[ply][0] == c {
            s += 300;
        } else if self.killers[ply][1] == c {
            s += 200;
        }
        s + (self.history[me][ci] >> 6).min(250)
    }

    fn gen_moves(&mut self, ply: usize, tt_move: Pos, out: &mut Vec<(Pos, i32)>) -> Gen {
        out.clear();
        let me = self.board.side;
        let op = 1 - me;
        let (meu, opu) = (me as usize, op as usize);
        let captures_on = self.board.rules.captures;
        let mut my_caps = Vec::new();
        let mut my_threats = Vec::new();
        let mut op_caps = Vec::new();
        if captures_on {
            self.board.capture_scan(me, Some(&mut my_caps), Some(&mut my_threats));
            self.board.capture_scan(op, Some(&mut op_caps), None);
        }
        let g = self.next_mark();
        let mut cands: Vec<Pos> = Vec::with_capacity(64);
        let b = &self.board;
        let add = |c: Pos, cands: &mut Vec<Pos>, mark: &mut Vec<u32>| {
            if mark[c as usize] != g {
                mark[c as usize] = g;
                cands.push(c);
            }
        };

        let kind;
        if b.pending == op + 1 {
            kind = Gen::Break;
            for &c in &my_caps {
                add(c, &mut cands, &mut self.mark);
            }
        } else if b.p4count[meu][P4_FIVE as usize] > 0 || (captures_on && b.captures[meu] >= 4 && !my_caps.is_empty()) {
            kind = Gen::Win;
            if b.p4count[meu][P4_FIVE as usize] > 0 {
                for c in all_positions() {
                    if b.p4[meu][c as usize] == P4_FIVE {
                        add(c, &mut cands, &mut self.mark);
                    }
                }
            }
            if b.captures[meu] >= 4 {
                for &c in &my_caps {
                    add(c, &mut cands, &mut self.mark);
                }
            }
        } else if b.p4count[opu][P4_FIVE as usize] > 0 {
            kind = Gen::Defend4;
            for c in all_positions() {
                if b.p4[opu][c as usize] == P4_FIVE {
                    add(c, &mut cands, &mut self.mark);
                }
            }
            for &c in my_caps.iter().chain(my_threats.iter()) {
                add(c, &mut cands, &mut self.mark);
            }
        } else if b.p4count[opu][P4_F4 as usize] + b.p4count[opu][P4_B4_F3 as usize] > 0 {
            kind = Gen::Defend3;
            for c in all_positions() {
                let ci = c as usize;
                if b.cells[ci] != EMPTY || b.near[ci] == 0 {
                    continue;
                }
                let opp_four = b.pat[opu][ci].iter().any(|&x| x >= B4);
                if opp_four || b.p4[meu][ci] >= P4_B4 {
                    add(c, &mut cands, &mut self.mark);
                }
            }
            for &c in my_caps.iter().chain(my_threats.iter()) {
                add(c, &mut cands, &mut self.mark);
            }
        } else {
            kind = Gen::Normal;
            for c in all_positions() {
                let ci = c as usize;
                if b.cells[ci] == EMPTY && b.near[ci] > 0 {
                    add(c, &mut cands, &mut self.mark);
                }
            }
        }

        for &c in &cands {
            if self.board.is_legal(c, me) {
                let s = self.order_score(c, ply, tt_move, &my_caps, &op_caps, &my_threats);
                out.push((c, s));
            }
        }
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let w = self.params.width[ply.min(self.params.width.len() - 1)];
        let cap = match kind {
            Gen::Normal => w,
            Gen::Defend3 => w.max(12),
            _ => usize::MAX,
        };
        out.truncate(cap);
        if kind == Gen::Win {
            // keep only the winning move candidates; if none is legal, fall back to normal
            if out.is_empty() {
                return Gen::Normal;
            }
        }
        kind
    }

    // ---------------------------------------------------------------- transposition table

    #[inline]
    fn tt_probe(&self, key: u64) -> Option<TTEntry> {
        let e = self.tt[key as usize & self.tt_mask];
        if e.key == key {
            Some(e)
        } else {
            None
        }
    }

    #[inline]
    fn tt_store(&mut self, key: u64, depth: i32, score: i32, flag: u8, mv: Pos, ply: usize) {
        let idx = key as usize & self.tt_mask;
        let e = &mut self.tt[idx];
        if e.key != key || depth as i8 >= e.depth || flag == EXACT {
            let s = if score > MATE_BOUND {
                score + ply as i32
            } else if score < -MATE_BOUND {
                score - ply as i32
            } else {
                score
            };
            *e = TTEntry { key, score: s, mv, depth: depth.clamp(-1, 127) as i8, flag };
        }
    }

    #[inline]
    fn from_tt(score: i32, ply: usize) -> i32 {
        if score > MATE_BOUND {
            score - ply as i32
        } else if score < -MATE_BOUND {
            score + ply as i32
        } else {
            score
        }
    }

    // ---------------------------------------------------------------- search

    #[inline]
    fn check_time(&mut self) {
        if self.nodes & 1023 == 0
            && (Instant::now() >= self.deadline || self.abort.load(Ordering::Relaxed))
        {
            self.stop = true;
        }
    }

    fn status_score(st: Status, me: u8, ply: usize) -> Option<i32> {
        match st {
            Status::Ongoing => None,
            Status::Draw => Some(0),
            Status::Win(w, _) => Some(if w == me { MATE - ply as i32 } else { -(MATE - ply as i32) }),
        }
    }

    fn negamax(&mut self, depth: i32, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        self.check_time();
        if self.stop {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if ply >= MAX_PLY - 2 {
            return self.evaluate();
        }
        // mate distance pruning
        let alpha_m = alpha.max(-(MATE - ply as i32));
        let beta_m = beta.min(MATE - ply as i32 - 1);
        if alpha_m >= beta_m {
            return alpha_m;
        }

        let key = self.board.hash;
        let mut tt_move = NO_POS;
        if let Some(e) = self.tt_probe(key) {
            tt_move = e.mv;
            if ply > 0 && e.depth as i32 >= depth {
                let s = Self::from_tt(e.score, ply);
                match e.flag {
                    EXACT => return s,
                    LOWER if s >= beta => return s,
                    UPPER if s <= alpha => return s,
                    _ => {}
                }
            }
        }

        if depth <= 0 {
            return self.qsearch(alpha, beta, ply, 0);
        }

        let mut moves = std::mem::take(&mut self.move_bufs[ply]);
        let kind = self.gen_moves(ply, tt_move, &mut moves);
        if moves.is_empty() {
            self.move_bufs[ply] = moves;
            return match kind {
                // cannot block / break: lost
                Gen::Defend4 | Gen::Break => -(MATE - ply as i32 - 2),
                _ => self.evaluate(),
            };
        }
        let me = self.board.side;
        let extend = matches!(kind, Gen::Defend4 | Gen::Break) && moves.len() <= 2 && ply < 40;
        let new_depth = if extend { depth } else { depth - 1 };

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = moves[0].0;
        for i in 0..moves.len() {
            let (m, ord) = moves[i];
            let st = self.board.make(m);
            let score = if let Some(s) = Self::status_score(st, me, ply + 1) {
                s
            } else if i == 0 {
                -self.negamax(new_depth, -beta, -alpha, ply + 1)
            } else {
                let mut r = 0;
                if kind == Gen::Normal && depth >= 3 && i >= 3 && ord < 600 {
                    r = if i >= 8 { 2 } else { 1 };
                }
                let mut s = -self.negamax(new_depth - r, -alpha - 1, -alpha, ply + 1);
                if s > alpha && r > 0 {
                    s = -self.negamax(new_depth, -alpha - 1, -alpha, ply + 1);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(new_depth, -beta, -alpha, ply + 1);
                }
                s
            };
            self.board.unmake();
            if self.stop {
                break;
            }
            if ply == 0 {
                self.root_scores.push((m, score));
            }
            if score > best {
                best = score;
                best_move = m;
                if ply == 0 && (self.partial_best.is_none() || score > alpha) {
                    self.partial_best = Some((m, score));
                }
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if kind == Gen::Normal {
                            let k = &mut self.killers[ply];
                            if k[0] != m {
                                k[1] = k[0];
                                k[0] = m;
                            }
                        }
                        let h = &mut self.history[me as usize][m as usize];
                        *h = (*h + depth * depth * 16).min(1 << 20);
                        break;
                    }
                }
            }
        }
        self.move_bufs[ply] = moves;
        if self.stop {
            return best.max(-INF + 1);
        }
        let flag = if best >= beta {
            LOWER
        } else if best > orig_alpha {
            EXACT
        } else {
            UPPER
        };
        self.tt_store(key, depth, best, flag, best_move, ply);
        best
    }

    /// Threat quiescence: resolve immediate wins and forced defences against fours
    /// so that the static evaluation is only applied to "quiet" positions.
    fn qsearch(&mut self, mut alpha: i32, beta: i32, ply: usize, qd: usize) -> i32 {
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);
        let me = self.board.side;
        let op = 1 - me;
        let (meu, opu) = (me as usize, op as usize);
        let captures_on = self.board.rules.captures;

        // Opponent's five on the board must be broken right now.
        if self.board.pending == op + 1 {
            let mut caps = Vec::new();
            self.board.capture_moves(me, &mut caps);
            let mut best = -(MATE - ply as i32 - 1);
            for c in caps {
                if !self.board.is_legal(c, me) {
                    continue;
                }
                let st = self.board.make(c);
                let s = match Self::status_score(st, me, ply + 1) {
                    Some(s) => s,
                    None => {
                        if qd < 8 {
                            -self.qsearch(-beta, -alpha, ply + 1, qd + 1)
                        } else {
                            -self.evaluate()
                        }
                    }
                };
                self.board.unmake();
                if s > best {
                    best = s;
                    if s > alpha {
                        alpha = s;
                        if alpha >= beta {
                            break;
                        }
                    }
                }
            }
            return best;
        }

        // Winning by the fifth capture.
        if captures_on && self.board.captures[meu] >= 4 {
            let mut caps = Vec::new();
            self.board.capture_moves(me, &mut caps);
            if !caps.is_empty() {
                return MATE - ply as i32 - 1;
            }
        }

        // Completing a five.
        let mut breakable_five = false;
        if self.board.p4count[meu][P4_FIVE as usize] > 0 {
            if !captures_on {
                return MATE - ply as i32 - 1;
            }
            for c in all_positions() {
                if self.board.p4[meu][c as usize] == P4_FIVE && self.board.is_legal(c, me) {
                    let st = self.board.make(c);
                    self.board.unmake();
                    if let Status::Win(w, _) = st {
                        if w == me {
                            return MATE - ply as i32 - 1;
                        }
                    }
                    breakable_five = true;
                }
            }
        }

        // Opponent threatens five: we must block.
        let nf = self.board.p4count[opu][P4_FIVE as usize];
        if nf > 0 {
            let mut blocks = Vec::new();
            for c in all_positions() {
                if self.board.p4[opu][c as usize] == P4_FIVE {
                    blocks.push(c);
                }
            }
            let mut caps = Vec::new();
            if captures_on {
                self.board.capture_moves(me, &mut caps);
            }
            if blocks.len() >= 2 && caps.is_empty() {
                return -(MATE - ply as i32 - 2);
            }
            if qd >= 6 {
                return self.evaluate() - 2000;
            }
            for &c in &caps {
                if !blocks.contains(&c) {
                    blocks.push(c);
                }
            }
            let mut best = -(MATE - ply as i32 - 2);
            for c in blocks {
                if !self.board.is_legal(c, me) {
                    continue;
                }
                let st = self.board.make(c);
                let s = match Self::status_score(st, me, ply + 1) {
                    Some(s) => s,
                    None => -self.qsearch(-beta, -alpha, ply + 1, qd + 1),
                };
                self.board.unmake();
                if s > best {
                    best = s;
                    if s > alpha {
                        alpha = s;
                        if alpha >= beta {
                            break;
                        }
                    }
                }
            }
            return best;
        }

        let mut stand = self.evaluate();
        // An open four (or double four) next move wins unless the opponent can
        // break it by capture.
        if self.board.p4count[meu][P4_F4 as usize] > 0 {
            if !captures_on {
                return MATE - ply as i32 - 3;
            }
            stand += self.params.tempo_f4;
        } else if self.board.p4count[meu][P4_B4_F3 as usize] > 0 {
            stand += self.params.tempo_f4 / 2;
        }
        if breakable_five {
            stand += self.params.tempo_f4 / 2;
        }
        stand
    }

    fn extract_pv(&mut self, first: Pos) -> Vec<Pos> {
        let mut pv = vec![first];
        let mut made = 0;
        if !self.board.is_legal(first, self.board.side) {
            return pv;
        }
        let st = self.board.make(first);
        made += 1;
        if st == Status::Ongoing {
            while pv.len() < 24 {
                let Some(e) = self.tt_probe(self.board.hash) else { break };
                if e.mv == NO_POS || !self.board.is_legal(e.mv, self.board.side) {
                    break;
                }
                pv.push(e.mv);
                let st = self.board.make(e.mv);
                made += 1;
                if st != Status::Ongoing {
                    break;
                }
            }
        }
        for _ in 0..made {
            self.board.unmake();
        }
        pv
    }

    /// Search the current position and return the best move.
    pub fn search(&mut self, mut on_iter: impl FnMut(&IterInfo)) -> SearchResult {
        self.start = Instant::now();
        self.deadline = self.start + Duration::from_millis(self.params.time_ms);
        self.stop = false;
        self.nodes = 0;
        self.seldepth = 0;
        self.killers = [[NO_POS; 2]; MAX_PLY];
        for h in self.history.iter_mut() {
            for v in h.iter_mut() {
                *v /= 4;
            }
        }
        let mut res = SearchResult::default();

        if self.board.stones == 0 {
            res.best = pos(N / 2, N / 2);
            res.pv = vec![res.best];
            res.depth = 0;
            return res;
        }

        // Fallback: best ordered legal move.
        {
            let mut moves = Vec::new();
            self.gen_moves(0, NO_POS, &mut moves);
            if moves.is_empty() {
                for c in all_positions() {
                    if self.board.is_legal(c, self.board.side) {
                        moves.push((c, 0));
                        break;
                    }
                }
            }
            res.best = moves.first().map(|m| m.0).unwrap_or(NO_POS);
            if moves.len() == 1 {
                // forced: still search a little for the info panel, but cap time
                self.deadline = self.start + Duration::from_millis(self.params.time_ms.min(60));
            }
        }

        let mut prev_score: i32 = 0;
        for depth in 1..=self.params.max_depth {
            self.root_scores.clear();
            self.partial_best = None;
            // aspiration window
            let (mut lo, mut hi) = if depth >= 4 && prev_score.abs() < MATE_BOUND {
                (prev_score - 400, prev_score + 400)
            } else {
                (-INF, INF)
            };
            let mut score;
            loop {
                self.root_scores.clear();
                score = self.negamax(depth, lo, hi, 0);
                if self.stop {
                    break;
                }
                if score <= lo {
                    lo = -INF;
                } else if score >= hi {
                    hi = INF;
                } else {
                    break;
                }
            }
            if self.stop {
                if let Some((m, s)) = self.partial_best {
                    if s > prev_score - 100 || res.depth == 0 {
                        res.best = m;
                    }
                }
                break;
            }
            let best = self.tt_probe(self.board.hash).map(|e| e.mv).filter(|&m| m != NO_POS);
            let best = best.or(self.partial_best.map(|p| p.0)).unwrap_or(res.best);
            res.best = best;
            res.score = score;
            res.depth = depth;
            prev_score = score;
            let pv = self.extract_pv(best);
            let info = IterInfo {
                depth,
                score,
                best,
                nodes: self.nodes,
                time_ms: self.start.elapsed().as_millis() as u64,
                pv: pv.clone(),
            };
            on_iter(&info);
            res.iterations.push(info);
            res.pv = pv;
            let mut rs = self.root_scores.clone();
            rs.sort_by(|a, b| b.1.cmp(&a.1));
            res.root_moves = rs;
            if score.abs() > MATE_BOUND && depth >= 2 {
                break;
            }
            let el = self.start.elapsed().as_millis() as u64;
            if el * 100 > self.params.time_ms * 42 {
                break;
            }
        }
        res.nodes = self.nodes;
        res.seldepth = self.seldepth;
        res.time_ms = self.start.elapsed().as_millis() as u64;
        res
    }
}

pub fn score_str(s: i32) -> String {
    if s > MATE_BOUND {
        format!("WIN in {}", MATE - s)
    } else if s < -MATE_BOUND {
        format!("LOSS in {}", MATE + s)
    } else {
        format!("{:+}", s)
    }
}
