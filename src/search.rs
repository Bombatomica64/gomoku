//! Game-tree search: iterative-deepening negamax (Min-Max) with alpha-beta
//! pruning, principal variation search, a transposition table, threat-based
//! move restriction and a small threat quiescence search.

use crate::board::*;
use crate::pattern::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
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
    /// Late move reductions.
    pub lmr: bool,
    /// Number of search threads (Lazy SMP).
    pub threads: usize,
    /// Max four-making moves tried per quiescence node (0 = off).
    pub qfours: usize,
    /// Max quiescence depth.
    pub qdepth: usize,
    /// Do not start a new iteration after this percentage of the time budget
    /// (once `min_depth` is reached).
    pub id_cut: u64,
    /// Depth the search always tries to complete (time permitting).
    pub min_depth: i32,
    /// Hard time limit (ms) while `min_depth` is not yet complete: past
    /// `time_ms`, the search may continue up to here to finish it. Once
    /// `min_depth` is done, `time_ms` applies again.
    pub hard_ms: u64,
    /// Node budget per move (0 = off): the search stops once the main thread
    /// has searched this many nodes. With `threads=1` and a long `time`, it
    /// gives fixed-node games that compare evaluations independently of speed.
    pub nodes: u64,
    /// Use the learned evaluation (`nn.rs`) when a network is loaded.
    pub nn: bool,
    /// Take the learned evaluation from `GOMOKU_NN_ALT` instead (arena
    /// comparisons of two networks).
    pub nn_alt: bool,
    /// Root move-ordering bonus per unit of transformer policy probability
    /// (`tf.rs`, when a network is loaded); 0 = off.
    pub tf: i32,
    /// Take the transformer from `GOMOKU_TF_ALT` instead (arena comparisons
    /// of two networks).
    pub tf_alt: bool,
    /// How the root prior enters move ordering. 0: `prior * tf` added to the
    /// ordering score (which also switches LMR off for boosted moves). 1: the
    /// prior over the candidate moves, sharpened by temperature `tf_temp`
    /// (`p^(1/T)`, renormalised), times `tf`, kept out of the LMR decision.
    pub tf_mode: u8,
    /// Temperature for `tf_mode` 1, in hundredths (100 = 1.0).
    pub tf_temp: u32,
    /// Root narrowing with `tf_mode` 1 (0 = off): beyond the first `tf_keep`
    /// moves, quiet root moves whose prior is below `tf_cut` / 10000 are not
    /// searched. Tactical moves (ordering score >= 600 without the prior)
    /// and the hash move are always kept.
    pub tf_keep: usize,
    pub tf_cut: u32,
    // Rapfi-style search levers below are all off by default; with every one
    // of them off the search is unchanged.
    /// `qtt=1`: transposition table in the quiescence search. A quiescence
    /// node probes the table and cuts on a stored bound (every entry is at
    /// least as deep as quiescence), and stores its result at depth -1. Such a
    /// store never replaces an entry of the same position with depth >= 0, nor
    /// an entry of another position written by negamax in the current search.
    pub qtt: bool,
    /// `ttfirst=1`: search the hash move before generating the other moves,
    /// and skip `gen_moves` when it fails high. Only away from the root and in
    /// positions whose generation is `Normal`, or `Defend3` when the hash move
    /// is one of the four cells (see `ttfirst_kind`).
    pub ttfirst: bool,
    /// `rfp=M`: reverse futility pruning (static null move). At a non-PV node
    /// with remaining depth <= `rfpd`, in a quiet position (`quiet_node`: no
    /// five threat, open-three threat or capture win for either side), return
    /// the static evaluation when it is >= `beta + M * depth`. Calls the
    /// evaluation at those interior nodes, so pair it with `tteval`. 0 = off.
    pub rfp: i32,
    /// `rfpd=D`: maximum remaining depth for `rfp`.
    pub rfp_depth: i32,
    /// `razor=M`: razoring. At a non-PV node with remaining depth 1 or 2, in a
    /// quiet position (as for `rfp`) where the side to move has no open-four or
    /// four-three move, when the static evaluation is below `alpha - M *
    /// depth`, run the quiescence search and return its value if it fails low.
    /// 0 = off.
    pub razor: i32,
    /// `lmp=K`: late move-count pruning. At a non-PV `Gen::Normal` node with
    /// remaining depth <= `lmpd`, once at least `K + depth` moves have been
    /// searched and a non-losing move exists (`best > -MATE_BOUND`), stop
    /// searching quiet moves (`ord < 600`). 0 = off.
    pub lmp: usize,
    /// `lmpd=D`: maximum remaining depth for `lmp`.
    pub lmp_depth: i32,
    /// `wmin=W`: minimum move-generation beam width across all plies (0 = off,
    /// use `width` as-is). Lets deeper plies stay wider when `lmp` / deeper LMR
    /// prune by remaining depth instead of ply.
    pub wmin: usize,
    /// `lmr2=S`: logarithmic heuristic/history-guided LMR strength in percent
    /// (e.g. `75`, `100`, `125`; 0 = off, use the baseline fixed 1/2-ply LMR).
    pub lmr2: i32,
    /// `hmal=1`: history gravity with malus (penalise failed-low quiet moves
    /// before a beta cutoff), giving signed history for move ordering and `lmr2`.
    pub hmal: bool,
    /// `tteval=1`: cache static evaluations in the 16-byte transposition-table
    /// entry (shared across SMP threads) and refine interior static evals with
    /// transposition-table bounds (Rapfi's `computeStaticEval`).
    pub tteval: bool,
    /// `impr=1`: track the static-evaluation improving trend (`eval[ply] >
    /// eval[ply-2]`) to tighten `rfp` when improving and increase `lmp`/`lmr2`
    /// pruning/reductions when not improving.
    pub impr: bool,
    /// `fp=M`: move-level futility pruning. At a non-PV `Gen::Normal` node with
    /// remaining depth 1 or 2, in a quiet position, when `eval + M * depth <=
    /// alpha` and at least one move has been searched (`best > -MATE_BOUND`),
    /// stop searching quiet moves (`ord < 600`). 0 = off.
    pub fp: i32,
    /// `iir=D`: internal iterative reduction. Away from the root, when no hash
    /// move is available and `depth >= D`, reduce `depth` by 1. 0 = off.
    pub iir: i32,
    /// `asp=W`: half-width of the aspiration window around the previous
    /// iteration's score (from depth 4).
    pub asp: i32,
    /// `lmrb=B`: base of the `lmr2` reduction, in hundredths of a ply.
    pub lmrb: i32,
    /// `lmrh=H`: with `hmal`, one ply less reduction per `H` of history.
    pub lmrh: i32,
    /// `rfpi=P`: `rfp` margin discount when improving, in percent of `rfp`.
    pub rfpi: i32,
    /// `extn=N`: extend forced defences (`Defend4` / `Break`) by one ply when
    /// they have at most `N` replies (was fixed at 2; 5 since SPSA round 3,
    /// see docs/SPSA.md).
    pub extn: usize,
    /// `nmp=R`: null-move pruning, base reduction `R` (0 = off). At a non-PV
    /// node with remaining depth >= `nmpd`, in a quiet position (as for
    /// `rfp`) where the side to move has no four to play and `eval >= beta`,
    /// the side to move passes and the opponent is searched with a null
    /// window at depth `depth - R - depth / 4`; if that still fails high, the
    /// node is cut. Never two passes in a row.
    pub nmp: i32,
    /// `nmpd=D`: minimum remaining depth for `nmp`.
    pub nmp_depth: i32,
    /// `pol=K`: learned move ordering (`policy.rs`, on by default with K = 160),
    /// K ordering points per nat
    /// of policy log-probability below the best candidate (0 = off). It only
    /// changes the order (and so which moves the beam keeps): the tactical
    /// thresholds of LMR / LMP / futility still read the hand-made score.
    pub pol: i32,
    /// `polr=M`: policy-guided LMR, after pierrelgol. A late quiet move whose
    /// policy score is `drop` (1/256 nats) below the best candidate's gets
    /// `clamp((drop - polro) / polrd, -1, M)` more plies of reduction (0 = off).
    pub polr: i32,
    pub polro: i32,
    pub polrd: i32,
    /// `se=M`: singular extension margin per ply (50 by default; 0 = off). When
    /// a TT move has a lower/exact bound at `tt_depth >= depth - 3` and
    /// `depth >= sed`, run a reduced-depth search excluding it at
    /// `tt_score - M * depth`; if all other moves fail low, extend the TT move
    /// by +1 ply. (+85 ±35 Elo at 4t/450ms on books/balanced.txt.)
    pub se: i32,
    /// `sed=D`: minimum depth for singular extensions (default 6).
    pub sed: i32,
    /// `semc=1`: multi-cut when the singular exclusion search fails high and
    /// `singular_beta >= beta` (default true).
    pub semc: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            cell: CellWeights::default(),
            // Texel-tuned with the cell weights (CellWeights::default).
            cap_w: [0, 333, 1229, 2749, 5129, 0],
            cap_threat: [995, 1144, 1257, 1818, 900, 0],
            tempo_f4: 3720,
            tempo: 1005,
            width: [30, 16, 12, 10, 8, 8, 7, 6, 6, 6],
            time_ms: 450,
            max_depth: 40,
            tt_bits: 22,
            lmr: true,
            threads: 1,
            qfours: 0,
            // Search parameters below `qdepth` (and `qdepth` itself) SPSA-tuned,
            // see docs/SPSA.md (+47 +/-19 Elo timed vs the previous defaults).
            qdepth: 5,
            id_cut: 42,
            min_depth: 10,
            hard_ms: 1000,
            nodes: 0,
            nn: false,
            nn_alt: false,
            tf: 0,
            tf_alt: false,
            tf_mode: 0,
            tf_temp: 100,
            tf_keep: 0,
            tf_cut: 0,
            qtt: true,
            ttfirst: false,
            rfp: 797,
            rfp_depth: 6,
            razor: 1440,
            lmp: 2,
            lmp_depth: 3,
            wmin: 18,
            lmr2: 141,
            hmal: true,
            tteval: true,
            impr: true,
            fp: 1321,
            iir: 4,
            asp: 424,
            lmrb: 47,
            lmrh: 6997,
            rfpi: 69,
            extn: 5,
            nmp: 0,
            nmp_depth: 3,
            // Learned move ordering: +38 +/-25 Elo timed (4 threads, 450 ms,
            // 400 games), +33 / +40 at fixed nodes; see docs/AI.md.
            pol: 160,
            polr: 0,
            polro: 512,
            polrd: 512,
            // Singular extensions + multi-cut: +85 +/-35 Elo (300g, 4t, 450 ms,
            // nn=1, books/balanced.txt; 186-114-0, avg 289ms vs 297ms).
            se: 50,
            sed: 6,
            semc: true,
        }
    }
}

impl Params {
    /// Apply overrides like `"cap_w.2=700,tempo=30,lmr=0"` (used for A/B testing).
    pub fn apply(&mut self, spec: &str) -> Result<(), String> {
        for kv in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("bad override {kv}"))?;
            let v: i64 = v.trim().parse().map_err(|_| format!("bad value in {kv}"))?;
            let (name, idx) = match k.split_once('.') {
                Some((n, i)) => (n, Some(i.parse::<usize>().map_err(|_| format!("bad index in {kv}"))?)),
                None => (k, None),
            };
            let arr: Option<&mut [i32]> = match name {
                "pat" => Some(&mut self.cell.pat[..]),
                "p4" => Some(&mut self.cell.p4[..]),
                "cap_w" => Some(&mut self.cap_w[..]),
                "cap_threat" => Some(&mut self.cap_threat[..]),
                _ => None,
            };
            if let Some(a) = arr {
                let i = idx.ok_or_else(|| format!("{name} needs an index"))?;
                *a.get_mut(i).ok_or_else(|| format!("index out of range in {kv}"))? = v as i32;
                continue;
            }
            match (name, idx) {
                ("width", Some(i)) => {
                    *self.width.get_mut(i).ok_or_else(|| format!("index out of range in {kv}"))? = v as usize
                }
                ("tempo_f4", None) => self.tempo_f4 = v as i32,
                ("tempo", None) => self.tempo = v as i32,
                ("time", None) => self.time_ms = v as u64,
                ("depth", None) => self.max_depth = v as i32,
                ("lmr", None) => self.lmr = v != 0,
                ("threads", None) => self.threads = (v.max(1)) as usize,
                ("qfours", None) => self.qfours = v.max(0) as usize,
                ("qdepth", None) => self.qdepth = v.max(0) as usize,
                ("id_cut", None) => self.id_cut = v.clamp(1, 100) as u64,
                ("min_depth", None) => self.min_depth = v as i32,
                ("hard", None) => self.hard_ms = v.max(0) as u64,
                ("nodes", None) => self.nodes = v.max(0) as u64,
                ("nn", None) => self.nn = v != 0,
                ("nn_alt", None) => self.nn_alt = v != 0,
                ("tf", None) => self.tf = v.max(0) as i32,
                ("tfalt", None) => self.tf_alt = v != 0,
                ("tfmode", None) => self.tf_mode = v.clamp(0, 1) as u8,
                ("tft", None) => self.tf_temp = v.clamp(10, 1000) as u32,
                ("tfkeep", None) => self.tf_keep = v.max(0) as usize,
                ("tfcut", None) => self.tf_cut = v.clamp(0, 10000) as u32,
                ("qtt", None) => self.qtt = v != 0,
                ("ttfirst", None) => self.ttfirst = v != 0,
                ("rfp", None) => self.rfp = v.max(0) as i32,
                ("rfpd", None) => self.rfp_depth = v.clamp(0, 20) as i32,
                ("razor", None) => self.razor = v.max(0) as i32,
                ("lmp", None) => self.lmp = v.max(0) as usize,
                ("lmpd", None) => self.lmp_depth = v.clamp(0, 20) as i32,
                ("wmin", None) => self.wmin = v.max(0) as usize,
                ("lmr2", None) => self.lmr2 = v.clamp(0, 300) as i32,
                ("hmal", None) => self.hmal = v != 0,
                ("tteval", None) => self.tteval = v != 0,
                ("impr", None) => self.impr = v != 0,
                ("fp", None) => self.fp = v.max(0) as i32,
                ("iir", None) => self.iir = v.clamp(0, 20) as i32,
                ("asp", None) => self.asp = v.clamp(1, 100_000) as i32,
                ("lmrb", None) => self.lmrb = v.clamp(-200, 300) as i32,
                ("lmrh", None) => self.lmrh = v.clamp(100, 1_000_000) as i32,
                ("rfpi", None) => self.rfpi = v.clamp(0, 100) as i32,
                ("extn", None) => self.extn = v.clamp(0, 20) as usize,
                ("nmp", None) => self.nmp = v.clamp(0, 20) as i32,
                ("nmpd", None) => self.nmp_depth = v.clamp(1, 20) as i32,
                ("pol", None) => self.pol = v.clamp(0, 100_000) as i32,
                ("polr", None) => self.polr = v.clamp(0, 6) as i32,
                ("polro", None) => self.polro = v.clamp(-10_000, 10_000) as i32,
                ("polrd", None) => self.polrd = v.clamp(1, 10_000) as i32,
                ("se", None) => self.se = v.clamp(0, 10_000) as i32,
                ("sed", None) => self.sed = v.clamp(2, 20) as i32,
                ("semc", None) => self.semc = v != 0,
                _ => return Err(format!("unknown parameter {k}")),
            }
        }
        Ok(())
    }
}

const EVAL_NONE: i16 = i16::MIN;
const EVAL_NONE_I32: i32 = i32::MIN;

#[derive(Clone, Copy)]
struct TTEntry {
    key: u64,
    score: i32,
    mv: Pos,
    depth: i8,
    flag: u8,
    eval: i16,
}

/// Lock-free transposition table shared by all search threads. Each slot
/// stores `key ^ data` and `data`; a torn write makes the XOR check fail, so
/// readers never see a corrupted entry.
///
/// Data layout (64 bits): signed score (0..21), move (21..31), depth (31..39),
/// flag (39..41), search generation (41..47), static eval i16 (47..63).
pub struct Tt {
    slots: Vec<[AtomicU64; 2]>,
    mask: usize,
    gen: AtomicU8,
}

impl Tt {
    pub fn new(mut bits: u32) -> Tt {
        // Never crash on allocation failure: fall back to smaller tables.
        loop {
            let n = 1usize << bits;
            let mut v: Vec<[AtomicU64; 2]> = Vec::new();
            if v.try_reserve_exact(n).is_ok() {
                v.resize_with(n, || [AtomicU64::new(0), AtomicU64::new(0)]);
                return Tt { slots: v, mask: n - 1, gen: AtomicU8::new(0) };
            }
            if bits <= 10 {
                let v = (0..1024).map(|_| [AtomicU64::new(0), AtomicU64::new(0)]).collect();
                return Tt { slots: v, mask: 1023, gen: AtomicU8::new(0) };
            }
            bits -= 1;
        }
    }

    fn clear(&self) {
        for s in &self.slots {
            s[0].store(0, Ordering::Relaxed);
            s[1].store(0, Ordering::Relaxed);
        }
    }

    /// Start a new search generation (entries of older ones become replaceable
    /// by quiescence stores).
    fn new_search(&self) {
        self.gen.store(self.gen.load(Ordering::Relaxed).wrapping_add(1) & 63, Ordering::Relaxed);
    }

    #[inline]
    fn pack(&self, e: &TTEntry) -> u64 {
        let sc = (e.score.clamp(-1_048_575, 1_048_575) as u32 & 0x1F_FFFF) as u64;
        sc | ((e.mv as u64 & 0x3FF) << 21)
            | ((e.depth as u8 as u64) << 31)
            | ((e.flag as u64 & 3) << 39)
            | ((self.gen.load(Ordering::Relaxed) as u64 & 63) << 41)
            | ((e.eval as u16 as u64) << 47)
    }

    #[inline]
    fn probe(&self, key: u64) -> Option<TTEntry> {
        let s = &self.slots[key as usize & self.mask];
        let k = s[0].load(Ordering::Relaxed);
        let d = s[1].load(Ordering::Relaxed);
        if k ^ d != key || d == 0 {
            return None;
        }
        Some(TTEntry {
            key,
            score: ((d << 43) as i64 >> 43) as i32,
            mv: ((d >> 21) & 0x3FF) as Pos,
            depth: (d >> 31) as u8 as i8,
            flag: ((d >> 39) & 3) as u8,
            eval: (d >> 47) as u16 as i16,
        })
    }

    #[inline]
    fn store(&self, mut e: TTEntry) {
        let s = &self.slots[e.key as usize & self.mask];
        if let Some(old) = self.probe(e.key) {
            if old.flag != EVAL_ONLY && e.depth < old.depth && e.flag != EXACT {
                if e.eval != EVAL_NONE && old.eval == EVAL_NONE {
                    let mut merged = old;
                    merged.eval = e.eval;
                    let d = self.pack(&merged);
                    s[0].store(e.key ^ d, Ordering::Relaxed);
                    s[1].store(d, Ordering::Relaxed);
                }
                return;
            }
            if e.eval == EVAL_NONE {
                e.eval = old.eval;
            }
        }
        let d = self.pack(&e);
        s[0].store(e.key ^ d, Ordering::Relaxed);
        s[1].store(d, Ordering::Relaxed);
    }

    #[inline(always)]
    fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let ptr = self.slots.as_ptr().add(key as usize & self.mask) as *const i8;
            std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    /// Store a quiescence result (depth < 0), optionally fusing a newly computed
    /// static evaluation into the same TT access (identical semantics to
    /// `store_eval` followed by `store_q`, with half the TT reads/writes).
    #[inline]
    fn store_q_with_eval(&self, mut e: TTEntry, computed_eval: i16) {
        let s = &self.slots[e.key as usize & self.mask];
        let k = s[0].load(Ordering::Relaxed);
        let d = s[1].load(Ordering::Relaxed);
        if d != 0 {
            let same = k ^ d == e.key;
            let flag = ((d >> 39) & 3) as u8;
            let cur_gen = self.gen.load(Ordering::Relaxed);
            if flag != EVAL_ONLY && (d >> 31) as u8 as i8 >= 0 {
                if same {
                    if computed_eval != EVAL_NONE && (d >> 47) as u16 as i16 == EVAL_NONE {
                        let nd = (d & !(0xFFFFu64 << 47)) | ((computed_eval as u16 as u64) << 47);
                        s[0].store(e.key ^ nd, Ordering::Relaxed);
                        s[1].store(nd, Ordering::Relaxed);
                    }
                    return;
                }
                if ((d >> 41) & 63) as u8 == cur_gen {
                    return;
                }
            }
            if same {
                let old_eval = (d >> 47) as u16 as i16;
                if e.eval == EVAL_NONE {
                    e.eval = if old_eval != EVAL_NONE { old_eval } else { computed_eval };
                }
            } else if computed_eval != EVAL_NONE
                && (flag == EVAL_ONLY || ((d >> 41) & 63) as u8 != cur_gen)
            {
                e.eval = computed_eval;
            }
        } else if computed_eval != EVAL_NONE {
            e.eval = computed_eval;
        }
        let d = self.pack(&e);
        s[0].store(e.key ^ d, Ordering::Relaxed);
        s[1].store(d, Ordering::Relaxed);
    }

    /// Cache a static evaluation without evicting a current-generation search
    /// entry of another position.
    #[inline]
    fn store_eval(&self, key: u64, eval: i16) {
        let s = &self.slots[key as usize & self.mask];
        let k = s[0].load(Ordering::Relaxed);
        let d = s[1].load(Ordering::Relaxed);
        if d != 0 {
            let same = k ^ d == key;
            let flag = ((d >> 39) & 3) as u8;
            if same {
                if (d >> 47) as u16 as i16 != EVAL_NONE {
                    return;
                }
                let nd = (d & !(0xFFFFu64 << 47)) | ((eval as u16 as u64) << 47);
                s[0].store(key ^ nd, Ordering::Relaxed);
                s[1].store(nd, Ordering::Relaxed);
                return;
            }
            if flag != EVAL_ONLY && ((d >> 41) & 63) as u8 == self.gen.load(Ordering::Relaxed) {
                return;
            }
        }
        let e = TTEntry { key, score: 0, mv: NO_POS, depth: -2, flag: EVAL_ONLY, eval };
        let nd = self.pack(&e);
        s[0].store(key ^ nd, Ordering::Relaxed);
        s[1].store(nd, Ordering::Relaxed);
    }
}

const EXACT: u8 = 0;
const LOWER: u8 = 1;
const UPPER: u8 = 2;
const EVAL_ONLY: u8 = 3;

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
    /// Only one move was possible (searched briefly, for the info panel).
    pub forced: bool,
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

/// Precomputed `ln(depth) * ln(idx + 1)` table for `lmr2`.
fn lmr_log(depth: i32, idx: usize) -> f32 {
    static LUT: std::sync::OnceLock<[[f32; 64]; 64]> = std::sync::OnceLock::new();
    let t = LUT.get_or_init(|| {
        let mut a = [[0.0f32; 64]; 64];
        for d in 1..64 {
            let ld = (d as f32).ln();
            for i in 1..64 {
                a[d][i] = ld * ((i + 1) as f32).ln();
            }
        }
        a
    });
    t[(depth as usize).min(63)][idx.min(63)]
}

pub struct Searcher {
    pub board: Board,
    pub params: Params,
    tt: Arc<Tt>,
    nn_model: Option<&'static crate::nn::Model>,
    policy_ref: Option<&'static crate::policy::Policy>,
    killers: [[Pos; 2]; MAX_PLY],
    static_evals: [i32; MAX_PLY],
    /// `null_move[ply]`: the move made at `ply` is a pass (`nmp`).
    null_move: [bool; MAX_PLY],
    /// `pol_drop[ply][pos]`: policy score of the move below the best
    /// candidate's at that node (1/256 nats), for `polr`. Written by
    /// `gen_moves` for its candidates only.
    pol_drop: Vec<[i32; SIZE]>,
    history: Vec<[i32; SIZE]>,
    skip_move: [Pos; MAX_PLY],
    move_bufs: Vec<Vec<(Pos, i32)>>,
    se_move_buf: Vec<(Pos, i32)>,
    pol_buf: Vec<i32>,
    pol_bonus_lut: [i32; SIZE],
    cands_buf: [Pos; 361],
    caps_buf: [Pos; 128],
    threats_buf: [Pos; 256],
    mark: Vec<u32>,
    mark_gen: u32,
    nodes: u64,
    tick: u64,
    seldepth: usize,
    start: Instant,
    deadline: Instant,
    stop: bool,
    pub abort: Arc<AtomicBool>,
    root_scores: Vec<(Pos, i32)>,
    partial_best: Option<(Pos, i32)>,
    /// Lazy SMP helper searchers (own boards/history, shared TT).
    helpers: Vec<Searcher>,
    /// Set by the main thread to stop the helpers.
    stop_helpers: Arc<AtomicBool>,
    is_helper: bool,
    helper_id: usize,
    /// Transformer policy for the root position, indexed by `Pos`.
    prior: Option<Arc<Vec<f32>>>,
    /// Ordering bonus each root move got from the prior (`tf_mode` 1), so LMR
    /// can judge the move without it.
    root_bonus: Vec<i32>,
}

impl Searcher {
    pub fn new(board: Board, params: Params) -> Searcher {
        if params.tf > 0 {
            crate::tf::warm_gpu_sidecar(params.tf_alt);
        }
        let tt = Arc::new(Tt::new(params.tt_bits));
        Self::with_tt(board, params, tt)
    }

    fn with_tt(board: Board, params: Params, tt: Arc<Tt>) -> Searcher {
        let mut board = board;
        board.set_weights(params.cell);
        board.set_nn_alt(params.nn, params.nn_alt);
        let nn_model = if params.nn { crate::nn::model_by(params.nn_alt) } else { None };
        let policy_ref = if params.pol > 0 || params.polr > 0 { crate::policy::policy() } else { None };
        let pol_drop = if params.polr > 0 { vec![[0; SIZE]; MAX_PLY + 1] } else { Vec::new() };
        Searcher {
            board,
            params,
            tt,
            nn_model,
            policy_ref,
            killers: [[NO_POS; 2]; MAX_PLY],
            static_evals: [EVAL_NONE_I32; MAX_PLY],
            null_move: [false; MAX_PLY],
            pol_drop,
            history: vec![[0; SIZE]; 2],
            skip_move: [NO_POS; MAX_PLY],
            move_bufs: (0..MAX_PLY + 1).map(|_| Vec::with_capacity(128)).collect(),
            se_move_buf: Vec::with_capacity(128),
            pol_buf: Vec::with_capacity(256),
            pol_bonus_lut: [0; SIZE],
            cands_buf: [0; 361],
            caps_buf: [0; 128],
            threats_buf: [0; 256],
            mark: vec![0; SIZE],
            mark_gen: 0,
            nodes: 0,
            tick: 0,
            seldepth: 0,
            start: Instant::now(),
            deadline: Instant::now(),
            stop: false,
            abort: Arc::new(AtomicBool::new(false)),
            root_scores: Vec::new(),
            partial_best: None,
            helpers: Vec::new(),
            stop_helpers: Arc::new(AtomicBool::new(false)),
            is_helper: false,
            helper_id: 0,
            prior: None,
            root_bonus: vec![0; SIZE],
        }
    }

    pub fn set_board(&mut self, board: &Board) {
        self.board = board.clone();
        self.board.set_weights(self.params.cell);
        self.board.set_nn_alt(self.params.nn, self.params.nn_alt);
        self.nn_model = if self.params.nn { crate::nn::model_by(self.params.nn_alt) } else { None };
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        for h in self.history.iter_mut() {
            h.fill(0);
        }
    }

    // ---------------------------------------------------------------- evaluation

    /// Static evaluation from the point of view of the side to move.
    pub fn evaluate(&mut self) -> i32 {
        self.evaluate_mode(true)
    }

    #[inline]
    fn evaluate_mode(&mut self, is_leaf: bool) -> i32 {
        if self.board.nn.is_some() {
            if let Some(v) = self.evaluate_nn(is_leaf) {
                return v;
            }
        }
        self.evaluate_hand()
    }

    /// Static evaluation reusing a TT-cached value when `tteval` is on.
    #[inline]
    fn eval_cached(&mut self, key: u64, tt_eval: i16, is_leaf: bool) -> i32 {
        if self.params.tteval && tt_eval != EVAL_NONE {
            return tt_eval as i32;
        }
        let v = self.evaluate_mode(is_leaf);
        if self.params.tteval {
            self.tt.store_eval(key, v.clamp(-32767, 32767) as i16);
        }
        v
    }
    /// Learned evaluation (side to move), when a network is loaded.
    fn evaluate_nn(&mut self, is_leaf: bool) -> Option<i32> {
        let me = self.board.side as usize;
        #[cfg(feature = "stats")]
        let t0 = Instant::now();
        let model = self.nn_model.or_else(|| crate::nn::model_by(self.params.nn_alt))?;
        let logit = self.board.nn_logit_with_leaf(model, me, is_leaf)?;
        crate::stat!(crate::stats::EVAL_NN, 1);
        crate::stat!(crate::stats::NN_REFRESH_NS, t0.elapsed().as_nanos());
        Some(((logit * model.scale()) as i32).clamp(-30000, 30000))
    }

    /// Handcrafted evaluation (side to move).
    pub fn evaluate_hand(&mut self) -> i32 {
        self.board.ensure_eval_sum();
        #[cfg(feature = "stats")]
        let t0 = Instant::now();
        let b = &self.board;
        let me = b.side as usize;
        let op = 1 - me;
        let mut s = b.eval_sum[me] - b.eval_sum[op] + self.params.tempo;
        if b.rules.captures {
            let p = &self.params;
            s += p.cap_w[b.captures[me].min(5) as usize] - p.cap_w[b.captures[op].min(5) as usize];
            #[cfg(feature = "stats")]
            let tc = Instant::now();
            let (mc, oc) = self.count_capture_moves();
            crate::stat!(crate::stats::CAPCOUNT_NS, tc.elapsed().as_nanos());
            s += mc * p.cap_threat[b.captures[me].min(5) as usize] * 3 / 2;
            s -= oc * p.cap_threat[b.captures[op].min(5) as usize];
        }
        crate::stat!(crate::stats::EVAL_HAND, 1);
        crate::stat!(crate::stats::HAND_NS, t0.elapsed().as_nanos());
        s
    }

    /// Number of distinct capture moves available to (side to move, opponent).
    pub fn count_capture_moves(&self) -> (i32, i32) {
        let b = &self.board;
        let me = stone(b.side);
        let op = stone(1 - b.side);
        let (mut mc, mut oc) = (0, 0);
        for p in b.stone_set[0].iter().chain(b.stone_set[1].iter()) {
            let s = p as isize;
            let v = b.cells[s as usize];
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

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn order_score_fast(
        &self,
        c: Pos,
        ply: usize,
        tt_move: Pos,
        n_my: i32,
        n_op: i32,
        n_thr: i32,
        ord_pat: i32,
        p4_me: u8,
        p4_op: u8,
    ) -> i32 {
        if c == tt_move {
            return 1 << 28;
        }
        let b = &self.board;
        let me = b.side as usize;
        let op = 1 - me;
        let ci = c as usize;
        let mut s = unsafe {
            *ORD_ATT.get_unchecked(p4_me as usize) + *ORD_DEF.get_unchecked(p4_op as usize)
        } + ord_pat;
        if (n_my | n_op | n_thr) != 0 {
            if n_my > 0 {
                s += if b.captures[me] as i32 + n_my >= 5 {
                    300000
                } else {
                    500 + 450 * (b.captures[me] as i32 + n_my) * n_my
                };
            }
            if n_op > 0 {
                s += 350 + 400 * (b.captures[op] as i32 + 1) * n_op;
            }
            if n_thr > 0 {
                s += 60 + 40 * b.captures[me] as i32;
            }
        }
        if self.killers[ply][0] == c {
            s += 300;
        } else if self.killers[ply][1] == c {
            s += 200;
        }
        let h = unsafe { *self.history[me].get_unchecked(ci) } >> 6;
        let hist = if self.params.hmal { h.clamp(-250, 250) } else { h.min(250) };
        s + hist
    }

    #[inline]
    fn update_history(&mut self, me: usize, m: Pos, bonus: i32) {
        const HIST_MAX: i32 = 16384;
        let h = &mut self.history[me][m as usize];
        let b = bonus.clamp(-HIST_MAX, HIST_MAX);
        *h += b - (*h * b.abs()) / HIST_MAX;
    }

    fn gen_moves(&mut self, ply: usize, tt_move: Pos, out: &mut Vec<(Pos, i32)>) -> Gen {
        out.clear();
        let me = self.board.side;
        let op = 1 - me;
        let (meu, opu) = (me as usize, op as usize);
        let captures_on = self.board.rules.captures;

        let mut ncands = 0usize;
        let kind;
        let fast_normal;
        {
            if self.board.pending == op + 1 {
                kind = Gen::Break;
                fast_normal = false;
                let (n_mc, _) = self.board.capture_scan_me(me, &mut self.caps_buf, None);
                let g = self.next_mark();
                for i in 0..n_mc {
                    let c = self.caps_buf[i];
                    let ci = c as usize;
                    if self.mark[ci] != g {
                        self.mark[ci] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                }
            } else if self.board.p4count[meu][P4_FIVE as usize] > 0
                || (captures_on && self.board.captures[meu] >= 4 && self.board.has_capture_move(me))
            {
                kind = Gen::Win;
                fast_normal = false;
                let g = self.next_mark();
                if self.board.p4count[meu][P4_FIVE as usize] > 0 {
                    for c in self.board.five_set[meu].iter() {
                        let ci = c as usize;
                        if self.mark[ci] != g {
                            self.mark[ci] = g;
                            self.cands_buf[ncands] = c;
                            ncands += 1;
                        }
                    }
                }
                if captures_on && self.board.captures[meu] >= 4 {
                    let (n_mc, _) = self.board.capture_scan_me(me, &mut self.caps_buf, None);
                    for i in 0..n_mc {
                        let c = self.caps_buf[i];
                        let ci = c as usize;
                        if self.mark[ci] != g {
                            self.mark[ci] = g;
                            self.cands_buf[ncands] = c;
                            ncands += 1;
                        }
                    }
                }
            } else if self.board.p4count[opu][P4_FIVE as usize] > 0 {
                kind = Gen::Defend4;
                fast_normal = false;
                let (n_mc, n_mt) = if captures_on {
                    self.board.capture_scan_me(me, &mut self.caps_buf, Some(&mut self.threats_buf))
                } else {
                    (0, 0)
                };
                let g = self.next_mark();
                for c in self.board.five_set[opu].iter() {
                    let ci = c as usize;
                    if self.mark[ci] != g {
                        self.mark[ci] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                }
                for i in 0..n_mc {
                    let c = self.caps_buf[i];
                    let ci = c as usize;
                    if self.mark[ci] != g {
                        self.mark[ci] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                }
                for i in 0..n_mt {
                    let c = self.threats_buf[i];
                    let ci = c as usize;
                    if self.mark[ci] != g {
                        self.mark[ci] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                }
            } else if self.board.p4count[opu][P4_F4 as usize] + self.board.p4count[opu][P4_B4_F3 as usize] > 0 {
                kind = Gen::Defend3;
                fast_normal = false;
                let (n_mc, n_mt) = if captures_on {
                    self.board.capture_scan_me(me, &mut self.caps_buf, Some(&mut self.threats_buf))
                } else {
                    (0, 0)
                };
                let g = self.next_mark();
                for c in self.board.four_set[opu].iter().chain(self.board.four_set[meu].iter()) {
                    let ci = c as usize;
                    if self.mark[ci] != g {
                        self.mark[ci] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                }
                for i in 0..n_mc {
                    let c = self.caps_buf[i];
                    let ci = c as usize;
                    if self.mark[ci] != g {
                        self.mark[ci] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                }
                for i in 0..n_mt {
                    let c = self.threats_buf[i];
                    let ci = c as usize;
                    if self.mark[ci] != g {
                        self.mark[ci] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                }
            } else {
                kind = Gen::Normal;
                if self.board.rules.pro > 0 && self.board.ply() == 2 {
                    fast_normal = false;
                    let g = self.next_mark();
                    let b = &self.board;
                    for c in b.cand_set.iter() {
                        self.mark[c as usize] = g;
                        self.cands_buf[ncands] = c;
                        ncands += 1;
                    }
                    let r = b.rules.pro as usize;
                    for c in all_positions() {
                        let d = king_distance(c, center());
                        let ci = c as usize;
                        if b.cells[ci] == EMPTY && (r..=r + 1).contains(&d) && self.mark[ci] != g {
                            self.mark[ci] = g;
                            self.cands_buf[ncands] = c;
                            ncands += 1;
                        }
                    }
                } else {
                    fast_normal = true;
                }
            }
        }

        let want_pol = (self.params.pol > 0 || self.params.polr > 0) && matches!(kind, Gen::Normal | Gen::Defend3);
        let pol_opt = if want_pol { self.policy_ref.or_else(crate::policy::policy) } else { None };
        let cap0 = match pol_opt {
            Some(pol) if captures_on => pol.zero_cap_score(self.board.captures[meu], self.board.captures[opu]),
            _ => 0,
        };

        self.pol_buf.clear();
        let mut best_pol = i32::MIN;
        if fast_normal {
            // Directly iterate `cand_set`: already empty, near > 0, deduplicated, ascending Pos order.
            // Zero `capture_scan`: capture/threat counts, `ord_pat`, and full `p4` come straight from `keys`.
            let cand_set = self.board.cand_set;
            if let Some(pol) = pol_opt {
                for c in cand_set.iter() {
                    if self.board.is_legal(c, me) {
                        let ci = c as usize;
                        let (v, n_my, n_op, n_thr, ord_pat, p4_me, p4_op) =
                            pol.score_and_caps(&self.board, ci, meu, opu, cap0);
                        let (n_my, n_op, n_thr) = if captures_on { (n_my as i32, n_op as i32, n_thr as i32) } else { (0, 0, 0) };
                        let s = self.order_score_fast(c, ply, tt_move, n_my, n_op, n_thr, ord_pat, p4_me, p4_op);
                        self.pol_buf.push(v);
                        best_pol = best_pol.max(v);
                        out.push((c, s));
                    }
                }
            } else {
                for c in cand_set.iter() {
                    if self.board.is_legal(c, me) {
                        let ci = c as usize;
                        let (n_my, n_op, n_thr) = if captures_on {
                            let (a, b, t) = self.board.cell_cap_counts(ci, meu);
                            (a as i32, b as i32, t as i32)
                        } else {
                            (0, 0, 0)
                        };
                        let ord_pat = self.board.ord_pat_sum(ci, meu);
                        let (p0, p1) = self.board.p4_pair_full(ci);
                        let (p4_me, p4_op) = if meu == 0 { (p0, p1) } else { (p1, p0) };
                        let s = self.order_score_fast(c, ply, tt_move, n_my, n_op, n_thr, ord_pat, p4_me, p4_op);
                        out.push((c, s));
                    }
                }
            }
        } else if let Some(pol) = pol_opt {
            for idx in 0..ncands {
                let c = self.cands_buf[idx];
                if self.board.is_legal(c, me) {
                    let ci = c as usize;
                    let (v, n_my, n_op, n_thr, ord_pat, p4_me, p4_op) =
                        pol.score_and_caps(&self.board, ci, meu, opu, cap0);
                    let (n_my, n_op, n_thr) = if captures_on { (n_my as i32, n_op as i32, n_thr as i32) } else { (0, 0, 0) };
                    let s = self.order_score_fast(c, ply, tt_move, n_my, n_op, n_thr, ord_pat, p4_me, p4_op);
                    self.pol_buf.push(v);
                    best_pol = best_pol.max(v);
                    out.push((c, s));
                }
            }
        } else {
            for idx in 0..ncands {
                let c = self.cands_buf[idx];
                if self.board.is_legal(c, me) {
                    let ci = c as usize;
                    let (n_my, n_op, n_thr) = if captures_on {
                        let (a, b, t) = self.board.cell_cap_counts(ci, meu);
                        (a as i32, b as i32, t as i32)
                    } else {
                        (0, 0, 0)
                    };
                    let ord_pat = self.board.ord_pat_sum(ci, meu);
                    let (p0, p1) = self.board.p4_pair_full(ci);
                    let (p4_me, p4_op) = if meu == 0 { (p0, p1) } else { (p1, p0) };
                    let s = self.order_score_fast(c, ply, tt_move, n_my, n_op, n_thr, ord_pat, p4_me, p4_op);
                    out.push((c, s));
                }
            }
        }

        let use_pol = pol_opt.is_some() && out.len() > 1;
        if use_pol {
            let k = self.params.pol as i64;
            if self.params.polr > 0 {
                if self.pol_drop.is_empty() {
                    self.pol_drop = vec![[0; SIZE]; MAX_PLY + 1];
                }
                let drops = &mut self.pol_drop[ply];
                for (m, &pv) in out.iter_mut().zip(self.pol_buf.iter()) {
                    drops[m.0 as usize] = best_pol - pv;
                    if m.0 == tt_move {
                        self.pol_bonus_lut[m.0 as usize] = 0;
                        continue;
                    }
                    let bonus = ((pv - best_pol) as i64 * k / 256) as i32;
                    self.pol_bonus_lut[m.0 as usize] = bonus;
                    m.1 += bonus;
                }
            } else {
                for (m, &pv) in out.iter_mut().zip(self.pol_buf.iter()) {
                    if m.0 == tt_move {
                        self.pol_bonus_lut[m.0 as usize] = 0;
                        continue;
                    }
                    let bonus = ((pv - best_pol) as i64 * k / 256) as i32;
                    self.pol_bonus_lut[m.0 as usize] = bonus;
                    m.1 += bonus;
                }
            }
        }

        let mut narrow = false;
        if ply == 0 && matches!(kind, Gen::Normal | Gen::Defend3) {
            if let Some(prior) = &self.prior {
                let k = self.params.tf as f32;
                if self.params.tf_mode == 0 {
                    for m in out.iter_mut() {
                        m.1 += (prior[m.0 as usize] * k) as i32;
                    }
                } else {
                    let inv_t = 100.0 / self.params.tf_temp as f32;
                    let z: f32 = out.iter().map(|m| prior[m.0 as usize].powf(inv_t)).sum();
                    for m in out.iter_mut() {
                        let q = if z > 0.0 { prior[m.0 as usize].powf(inv_t) / z } else { 0.0 };
                        let bonus = (q * k) as i32;
                        self.root_bonus[m.0 as usize] = bonus;
                        m.1 += bonus;
                    }
                    narrow = self.params.tf_keep > 0;
                }
            }
        }

        out.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let w = self.params.width[ply.min(self.params.width.len() - 1)].max(self.params.wmin);
        let cap = match kind {
            Gen::Normal => w,
            Gen::Defend3 => w.max(12),
            _ => usize::MAX,
        };
        out.truncate(cap);
        if use_pol {
            for m in out.iter_mut() {
                m.1 -= self.pol_bonus_lut[m.0 as usize];
            }
        }

        if narrow {
            if let Some(prior) = &self.prior {
                let (keep, cut) = (self.params.tf_keep, self.params.tf_cut as f32 / 10000.0);
                let mut i = 0;
                out.retain(|&(c, s)| {
                    i += 1;
                    i <= keep || c == tt_move || s - self.root_bonus[c as usize] >= 600 || prior[c as usize] >= cut
                });
            }
        }
        if kind == Gen::Win {
            // keep only the winning move candidates; if none is legal, fall back to normal
            if out.is_empty() {
                return Gen::Normal;
            }
        }
        kind
    }

    /// For the static-evaluation pruning (`rfp`): no five on the board or
    /// threatened by either side, no open-three (four-making) threat by the
    /// opponent and no capture win available to either side.
    fn quiet_node(&self) -> bool {
        let b = &self.board;
        let me = b.side;
        let (meu, opu) = (me as usize, 1 - me as usize);
        if b.pending != 0 || b.p4count[meu][P4_FIVE as usize] > 0 || b.p4count[opu][P4_FIVE as usize] > 0 {
            return false;
        }
        if b.p4count[opu][P4_F4 as usize] + b.p4count[opu][P4_B4_F3 as usize] > 0 {
            return false;
        }
        if b.rules.captures {
            if b.captures[meu] >= 4 && b.has_capture_move(me) {
                return false;
            }
            if b.captures[opu] >= 4 && b.has_capture_move(1 - me) {
                return false;
            }
        }
        true
    }

    /// For `ttfirst`: the kind `gen_moves` will return when it can be told
    /// without scanning captures and the hash move `m` is sure to be among its
    /// moves (`Normal`, or `Defend3` when `m` is a four cell of either side);
    /// None for forced positions or a move that is not a candidate.
    fn ttfirst_kind(&self, m: Pos) -> Option<Gen> {
        let b = &self.board;
        let me = b.side;
        let (meu, opu) = (me as usize, 1 - me as usize);
        if b.pending != 0 || b.p4count[meu][P4_FIVE as usize] > 0 || b.p4count[opu][P4_FIVE as usize] > 0 {
            return None;
        }
        // A capture could win outright (Gen::Win).
        if b.rules.captures && b.captures[meu] >= 4 {
            return None;
        }
        if !b.is_legal(m, me) {
            return None;
        }
        let mi = m as usize;
        if b.p4count[opu][P4_F4 as usize] + b.p4count[opu][P4_B4_F3 as usize] > 0 {
            return (b.four_set[opu].get(mi) || b.four_set[meu].get(mi)).then_some(Gen::Defend3);
        }
        (b.near[mi] > 0 || (b.rules.pro > 0 && b.ply() == 2)).then_some(Gen::Normal)
    }

    // ---------------------------------------------------------------- transposition table

    #[inline]
    fn tt_probe(&self, key: u64) -> Option<TTEntry> {
        self.tt.probe(key)
    }

    #[inline]
    fn tt_store(&mut self, key: u64, depth: i32, score: i32, flag: u8, mv: Pos, ply: usize) {
        let s = if score > MATE_BOUND {
            score + ply as i32
        } else if score < -MATE_BOUND {
            score - ply as i32
        } else {
            score
        };
        self.tt.store(TTEntry { key, score: s, mv, depth: depth.clamp(-1, 127) as i8, flag, eval: EVAL_NONE });
    }

    #[inline]
    fn tt_store_q_with_eval(&mut self, key: u64, score: i32, flag: u8, ply: usize, computed_eval: i16) {
        let s = if score > MATE_BOUND {
            score + ply as i32
        } else if score < -MATE_BOUND {
            score - ply as i32
        } else {
            score
        };
        self.tt.store_q_with_eval(
            TTEntry { key, score: s, mv: NO_POS, depth: -1, flag, eval: EVAL_NONE },
            computed_eval,
        );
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
        self.tick += 1;
        if self.tick & 255 == 0
            && ((self.params.nodes > 0 && self.nodes >= self.params.nodes)
                || Instant::now() >= self.deadline
                || self.abort.load(Ordering::Relaxed)
                || (self.is_helper && self.stop_helpers.load(Ordering::Relaxed)))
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

    fn negamax(&mut self, mut depth: i32, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        crate::stat!(crate::stats::NEG_NODES, 1);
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
        let skip = self.skip_move[ply];
        let mut tt_move = NO_POS;
        let mut tt_eval = EVAL_NONE;
        let mut tt_hit: Option<TTEntry> = None;
        if skip == NO_POS {
            if let Some(e) = self.tt_probe(key) {
                tt_hit = Some(e);
                tt_eval = e.eval;
                if e.flag != EVAL_ONLY {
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
            }
        }

        if depth <= 0 {
            return self.qsearch_with_tt(alpha, beta, ply, 0, tt_hit);
        }

        let me = self.board.side;
        let orig_alpha = alpha;
        let pv = beta - orig_alpha > 1;

        // Static-evaluation pruning (`rfp`, `razor`, `fp`) and improving trend (`impr`).
        let (rfp, razor, fp) = (self.params.rfp, self.params.razor, self.params.fp);
        let do_rfp = rfp > 0 && depth <= self.params.rfp_depth;
        let do_razor = razor > 0 && depth <= 2;
        let do_fp = fp > 0 && depth <= 2;
        let do_nmp = self.params.nmp > 0 && depth >= self.params.nmp_depth && (ply == 0 || !self.null_move[ply - 1]);
        let non_pv_prunable = ply > 0 && !pv && skip == NO_POS && beta.abs() < MATE_BOUND;
        let mut fp_prune = false;
        let mut not_improving = false;
        if ((do_rfp || do_razor || do_fp || do_nmp) && non_pv_prunable) || self.params.impr {
            if self.quiet_node() {
                let raw_eval = self.eval_cached(key, tt_eval, depth <= 1);
                let mut eval = raw_eval;
                if self.params.tteval {
                    if let Some(e) = tt_hit {
                        if e.flag != EVAL_ONLY {
                            let ts = Self::from_tt(e.score, ply);
                            if ts.abs() < MATE_BOUND
                                && (e.flag == EXACT
                                    || (e.flag == LOWER && ts > eval)
                                    || (e.flag == UPPER && ts < eval))
                            {
                                eval = ts;
                            }
                        }
                    }
                }
                let mut improving = false;
                if self.params.impr {
                    self.static_evals[ply] = raw_eval;
                    if ply >= 2 && self.static_evals[ply - 2] != EVAL_NONE_I32 {
                        improving = raw_eval > self.static_evals[ply - 2];
                        not_improving = !improving;
                    }
                }
                if non_pv_prunable {
                    if do_rfp {
                        let margin = rfp * depth - if improving { rfp * self.params.rfpi / 100 } else { 0 };
                        if eval - margin >= beta {
                            return eval;
                        }
                    }
                    let b = &self.board;
                    let attack =
                        b.p4count[me as usize][P4_F4 as usize] + b.p4count[me as usize][P4_B4_F3 as usize] > 0;
                    let no_four = b.four_set[me as usize].is_empty();
                    if do_razor && !attack && eval + razor * depth < alpha {
                        let v = self.qsearch(alpha, beta, ply, 0);
                        if v <= alpha || self.stop {
                            return v;
                        }
                    }
                    if do_fp && eval + fp * depth <= alpha {
                        fp_prune = true;
                    }
                    // Null move: if passing still fails high, a real move will too.
                    if do_nmp && eval >= beta && no_four {
                        let r = self.params.nmp + depth / 4;
                        self.board.make_null();
                        self.null_move[ply] = true;
                        let v = -self.negamax(depth - r, -beta, -beta + 1, ply + 1);
                        self.null_move[ply] = false;
                        self.board.unmake_null();
                        if self.stop {
                            return 0;
                        }
                        if v >= beta {
                            return if v >= MATE_BOUND { beta } else { v };
                        }
                    }
                }
            } else if self.params.impr {
                self.static_evals[ply] = EVAL_NONE_I32;
            }
        }

        // Internal iterative reduction (`iir`): reduce depth when no hash move is available.
        if self.params.iir > 0 && ply > 0 && skip == NO_POS && depth >= self.params.iir && tt_move == NO_POS {
            depth -= 1;
        }

        // Hash move first (`ttfirst`): on a fail high, no move generation.
        let mut pre: Option<(Pos, i32)> = None;
        if self.params.ttfirst && ply > 0 && skip == NO_POS && tt_move != NO_POS {
            if let Some(kind) = self.ttfirst_kind(tt_move) {
                let m = tt_move;
                self.tt.prefetch(self.board.child_hash_hint(m));
                let st = self.board.make(m);
                crate::stat!(crate::stats::SEARCHED_MOVES, 1);
                let score = match Self::status_score(st, me, ply + 1) {
                    Some(s) => s,
                    None => -self.negamax(depth - 1, -beta, -alpha, ply + 1),
                };
                self.board.unmake();
                if self.stop {
                    return -INF + 1;
                }
                if score >= beta {
                    crate::stat!(crate::stats::CUTS, 1);
                    crate::stat!(crate::stats::CUT_FIRST, 1);
                    crate::stat!(crate::stats::CUT_SHALLOW, (depth <= 2) as u64);
                    if kind == Gen::Normal {
                        let k = &mut self.killers[ply];
                        if k[0] != m {
                            k[1] = k[0];
                            k[0] = m;
                        }
                    }
                    if self.params.hmal {
                        self.update_history(me as usize, m, depth * depth * 16);
                    } else {
                        let h = &mut self.history[me as usize][m as usize];
                        *h = (*h + depth * depth * 16).min(1 << 20);
                    }
                    self.tt_store(key, depth, score, LOWER, m, ply);
                    return score;
                }
                pre = Some((m, score));
            }
        }

        let mut moves = if skip != NO_POS {
            std::mem::take(&mut self.se_move_buf)
        } else {
            std::mem::take(&mut self.move_bufs[ply])
        };
        let kind = self.gen_moves(ply, tt_move, &mut moves);
        crate::stat!(crate::stats::GEN_NODES, 1);
        crate::stat!(crate::stats::GEN_MOVES, moves.len());
        if moves.is_empty() {
            if skip != NO_POS {
                self.se_move_buf = moves;
                return alpha;
            }
            self.move_bufs[ply] = moves;
            if let Some((m, s)) = pre {
                self.tt_store(key, depth, s, if s > orig_alpha { EXACT } else { UPPER }, m, ply);
                return s;
            }
            return match kind {
                // cannot block / break: lost
                Gen::Defend4 | Gen::Break => -(MATE - ply as i32 - 2),
                _ => self.evaluate(),
            };
        }
        let extend = matches!(kind, Gen::Defend4 | Gen::Break) && moves.len() <= self.params.extn && ply < 40;
        let new_depth = if extend { depth } else { depth - 1 };

        let mut best = -INF;
        let mut best_move = moves[0].0;
        let mut searched = 0usize;
        if let Some((m, s)) = pre {
            best = s;
            best_move = m;
            alpha = alpha.max(s);
            searched = 1;
        }
        let lmp_limit = if self.params.lmp > 0
            && ply > 0
            && !pv
            && kind == Gen::Normal
            && depth <= self.params.lmp_depth
        {
            let base = self.params.lmp + depth as usize;
            if not_improving { ((base * 2 + 1) / 3).max(2) } else { base }
        } else {
            0
        };
        let do_move_fp = fp_prune && kind == Gen::Normal;
        for i in 0..moves.len() {
            let (m, ord) = moves[i];
            if m == skip || pre.is_some_and(|p| p.0 == m) {
                continue;
            }
            if ord < 600 && best > -MATE_BOUND {
                if (lmp_limit > 0 && searched >= lmp_limit) || (do_move_fp && searched > 0) {
                    break;
                }
            }
            // Singular extension (+ multi-cut): when the TT move is much better than
            // every other move on a reduced exclusion search, extend it by +1 ply.
            let mut move_ext = 0i32;
            if self.params.se > 0
                && ply > 0
                && depth >= self.params.sed
                && m == tt_move
                && skip == NO_POS
                && !extend
                && ply < 40
            {
                if let Some(e) = tt_hit {
                    if e.flag != EVAL_ONLY && (e.flag == LOWER || e.flag == EXACT) && e.depth as i32 >= depth - 3 {
                        let tt_score = Self::from_tt(e.score, ply);
                        if tt_score.abs() < MATE_BOUND {
                            let s_beta = (tt_score - self.params.se * depth).max(-MATE_BOUND);
                            let s_depth = (depth - 1) / 2;
                            self.skip_move[ply] = m;
                            let sv = self.negamax(s_depth, s_beta - 1, s_beta, ply);
                            self.skip_move[ply] = NO_POS;
                            if self.stop {
                                break;
                            }
                            if sv < s_beta {
                                move_ext = 1;
                            } else if self.params.semc && s_beta >= beta {
                                self.move_bufs[ply] = moves;
                                return s_beta;
                            } else if tt_score >= beta {
                                move_ext = -1;
                            }
                        }
                    }
                }
            }
            let child_depth = new_depth + move_ext;
            searched += 1;
            self.tt.prefetch(self.board.child_hash_hint(m));
            let st = self.board.make(m);
            crate::stat!(crate::stats::SEARCHED_MOVES, 1);
            let score = if let Some(s) = Self::status_score(st, me, ply + 1) {
                s
            } else if i == 0 || searched == 1 {
                -self.negamax(child_depth, -beta, -alpha, ply + 1)
            } else {
                let mut r = 0;
                // With tf_mode 1 the prior's bonus does not exempt a root move from LMR.
                let ord = if ply == 0 && self.params.tf_mode != 0 && self.prior.is_some() {
                    ord - self.root_bonus[m as usize]
                } else {
                    ord
                };
                if self.params.lmr && kind == Gen::Normal && ord < 600 {
                    if self.params.lmr2 > 0 {
                        if depth >= 2 && i >= 1 + usize::from(ply == 0) {
                            let mut red = (self.params.lmrb as f32 / 100.0 + (self.params.lmr2 as f32 / 100.0) * 0.60 * lmr_log(depth, i)) as i32;
                            if pv {
                                red -= 1;
                            } else if not_improving && red >= 1 {
                                red += 1;
                            }
                            if self.killers[ply][0] == m || self.killers[ply][1] == m {
                                red -= 1;
                            }
                            if ord >= 300 {
                                red -= 1;
                            } else if ord < 40 {
                                red += 1;
                            }
                            if self.params.polr > 0 {
                                let drop = self.pol_drop[ply][m as usize];
                                red += ((drop - self.params.polro) / self.params.polrd).clamp(-1, self.params.polr);
                            }
                            if self.params.hmal {
                                red -= self.history[me as usize][m as usize] / self.params.lmrh;
                            } else if self.history[me as usize][m as usize] >= 8192 {
                                red -= 1;
                            }
                            r = red.clamp(0, (child_depth - 1).max(0));
                        }
                    } else if depth >= 3 && i >= 3 {
                        r = if i >= 8 { 2 } else { 1 };
                    }
                }
                let mut s = -self.negamax(child_depth - r, -alpha - 1, -alpha, ply + 1);
                if s > alpha && r > 0 {
                    s = -self.negamax(child_depth, -alpha - 1, -alpha, ply + 1);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(child_depth, -beta, -alpha, ply + 1);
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
                        crate::stat!(crate::stats::CUTS, 1);
                        crate::stat!(crate::stats::CUT_FIRST, (i == 0) as u64);
                        crate::stat!(crate::stats::CUT_IDX, i);
                        crate::stat!(crate::stats::CUT_SHALLOW, (depth <= 2) as u64);
                        if kind == Gen::Normal && skip == NO_POS {
                            let k = &mut self.killers[ply];
                            if k[0] != m {
                                k[1] = k[0];
                                k[0] = m;
                            }
                        }
                        if self.params.hmal {
                            let bonus = depth * depth * 16;
                            self.update_history(me as usize, m, bonus);
                            if kind == Gen::Normal {
                                for &(pm, pord) in &moves[..i] {
                                    if pord < 600 {
                                        self.update_history(me as usize, pm, -bonus);
                                    }
                                }
                            }
                        } else {
                            let h = &mut self.history[me as usize][m as usize];
                            *h = (*h + depth * depth * 16).min(1 << 20);
                        }
                        break;
                    }
                }
            }
        }
        if skip != NO_POS {
            self.se_move_buf = moves;
            return if searched == 0 { alpha } else { best.max(-INF + 1) };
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

    /// Threat quiescence, with the transposition table when `qtt` is on.
    fn qsearch(&mut self, alpha: i32, beta: i32, ply: usize, qd: usize) -> i32 {
        if !self.params.qtt && !self.params.tteval {
            return self.qsearch_body(alpha, beta, ply, qd, EVAL_NONE, false).0;
        }
        let hit = self.tt_probe(self.board.hash);
        self.qsearch_with_tt(alpha, beta, ply, qd, hit)
    }

    fn qsearch_with_tt(
        &mut self,
        alpha: i32,
        beta: i32,
        ply: usize,
        qd: usize,
        tt_hit: Option<TTEntry>,
    ) -> i32 {
        if !self.params.qtt && !self.params.tteval {
            return self.qsearch_body(alpha, beta, ply, qd, EVAL_NONE, false).0;
        }
        let key = self.board.hash;
        let mut tt_eval = EVAL_NONE;
        if let Some(e) = tt_hit {
            tt_eval = e.eval;
            if self.params.qtt && e.flag != EVAL_ONLY {
                let s = Self::from_tt(e.score, ply);
                let cut = match e.flag {
                    EXACT => true,
                    LOWER => s >= beta,
                    UPPER => s <= alpha,
                    _ => false,
                };
                if cut {
                    self.nodes += 1;
                    crate::stat!(crate::stats::Q_NODES, 1);
                    return s;
                }
            }
        }
        let defer_eval = self.params.qtt && self.params.tteval && (self.params.qfours == 0 || qd >= self.params.qdepth);
        let (v, computed_eval) = self.qsearch_body(alpha, beta, ply, qd, tt_eval, defer_eval);
        if self.params.qtt && !self.stop {
            let flag = if v >= beta {
                LOWER
            } else if v > alpha {
                EXACT
            } else {
                UPPER
            };
            self.tt_store_q_with_eval(key, v, flag, ply, computed_eval);
        }
        v
    }

    /// Threat quiescence: resolve immediate wins and forced defences against fours
    /// so that the static evaluation is only applied to "quiet" positions.
    fn qsearch_body(
        &mut self,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        qd: usize,
        tt_eval: i16,
        defer_eval: bool,
    ) -> (i32, i16) {
        self.nodes += 1;
        crate::stat!(crate::stats::Q_NODES, 1);
        #[cfg(feature = "stats")]
        if self.tt_probe(self.board.hash).is_some() {
            crate::stat!(crate::stats::Q_TT, 1);
        }
        self.check_time();
        if self.stop {
            return (0, EVAL_NONE);
        }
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
                self.tt.prefetch(self.board.child_hash_hint(c));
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
            return (best, EVAL_NONE);
        }

        // Winning by the fifth capture.
        if captures_on && self.board.captures[meu] >= 4 && self.board.has_capture_move(me) {
            return (MATE - ply as i32 - 1, EVAL_NONE);
        }

        // Completing a five.
        let mut breakable_five = false;
        if self.board.p4count[meu][P4_FIVE as usize] > 0 {
            if !captures_on {
                return (MATE - ply as i32 - 1, EVAL_NONE);
            }
            let mut fives = [0 as Pos; 32];
            let mut nf = 0usize;
            for c in self.board.five_set[meu].iter() {
                if nf < fives.len() {
                    fives[nf] = c;
                    nf += 1;
                }
            }
            for &c in &fives[..nf] {
                if self.board.is_legal(c, me) {
                    if self.board.is_winning_five(c, me) {
                        return (MATE - ply as i32 - 1, EVAL_NONE);
                    }
                    breakable_five = true;
                }
            }
        }

        // Opponent threatens five: we must block.
        let nf = self.board.p4count[opu][P4_FIVE as usize];
        if nf > 0 {
            let mut blocks = [0 as Pos; 64];
            let mut nb = 0usize;
            for c in self.board.five_set[opu].iter() {
                if nb < blocks.len() {
                    blocks[nb] = c;
                    nb += 1;
                }
            }
            let mut caps = [0 as Pos; 64];
            let mut nc = 0usize;
            if captures_on {
                let me_s = stone(me);
                let op_s = stone(op);
                for p in self.board.stone_set[opu].iter() {
                    let s = p as isize;
                    for &d in &DIR {
                        if self.board.cells[(s + d) as usize] != op_s {
                            continue;
                        }
                        let a = (s - d) as usize;
                        let bl = (s + 2 * d) as usize;
                        let (ca, cb) = (self.board.cells[a], self.board.cells[bl]);
                        if ca == me_s && cb == EMPTY && nc < caps.len() {
                            caps[nc] = bl as Pos;
                            nc += 1;
                        } else if cb == me_s && ca == EMPTY && nc < caps.len() {
                            caps[nc] = a as Pos;
                            nc += 1;
                        }
                    }
                }
            }
            if nb >= 2 && nc == 0 {
                return (-(MATE - ply as i32 - 2), EVAL_NONE);
            }
            if qd >= self.params.qdepth + 2 {
                return (self.evaluate() - 2000, EVAL_NONE);
            }
            for &c in &caps[..nc] {
                if nb < blocks.len() && !blocks[..nb].contains(&c) {
                    blocks[nb] = c;
                    nb += 1;
                }
            }
            let mut best = -(MATE - ply as i32 - 2);
            for &c in &blocks[..nb] {
                if !self.board.is_legal(c, me) {
                    continue;
                }
                self.tt.prefetch(self.board.child_hash_hint(c));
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
            return (best, EVAL_NONE);
        }

        let is_leaf = self.params.qfours == 0 || qd >= self.params.qdepth;
        let (mut stand, computed_eval) = if defer_eval {
            if tt_eval != EVAL_NONE {
                (tt_eval as i32, EVAL_NONE)
            } else {
                let v = self.evaluate_mode(is_leaf);
                (v, v.clamp(-32767, 32767) as i16)
            }
        } else {
            (self.eval_cached(self.board.hash, tt_eval, is_leaf), EVAL_NONE)
        };
        crate::stat!(crate::stats::STAND, 1);
        #[cfg(feature = "stats")]
        {
            if crate::stats::cache_hit(self.board.hash) {
                crate::stat!(crate::stats::STAND_CACHE, 1);
            }
            if self.board.nn.is_some() && self.board.hash & 7 == 0 {
                let h = self.evaluate_hand();
                crate::stats::sample([stand, h, alpha, beta, qd as i32]);
            }
        }
        // An open four (or double four) next move wins unless the opponent can
        // break it by capture. The learned evaluation was trained on these
        // positions with their real outcome, so it gets no extra bonus.
        let learned = self.board.nn.is_some();
        if self.board.p4count[meu][P4_F4 as usize] > 0 {
            if !captures_on {
                return (MATE - ply as i32 - 3, computed_eval);
            }
            if !learned {
                stand += self.params.tempo_f4;
            }
        } else if self.board.p4count[meu][P4_B4_F3 as usize] > 0 && !learned {
            stand += self.params.tempo_f4 / 2;
        }
        if breakable_five {
            stand += self.params.tempo_f4 / 2;
        }
        if stand >= beta || qd >= self.params.qdepth || self.params.qfours == 0 {
            return (stand, computed_eval);
        }
        // Threat-space extension: continue with our own four-making moves
        // (the opponent's forced replies are handled above).
        let mut fours: Vec<(Pos, u8)> = Vec::new();
        for c in self.board.four_set[meu].iter() {
            if self.board.is_legal(c, me) {
                fours.push((c, self.board.p4_full(meu, c as usize)));
            }
        }
        if fours.is_empty() {
            return (stand, computed_eval);
        }
        fours.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        fours.truncate(self.params.qfours);
        let mut best = stand;
        alpha = alpha.max(stand);
        for (c, _) in fours {
            self.tt.prefetch(self.board.child_hash_hint(c));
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
        (best, computed_eval)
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
        self.tt.new_search();
        // Until min_depth is complete the search may run to the hard limit;
        // main_run moves the deadline back to time_ms once it is.
        self.deadline = self.start + Duration::from_millis(self.params.time_ms.max(self.params.hard_ms));
        self.reset_for_search();
        let mut res = SearchResult::default();

        if self.board.stones == 0 {
            res.best = pos(N / 2, N / 2);
            res.pv = vec![res.best];
            return res;
        }

        // Transformer policy at the root (bonus mode). Skip when root move
        // generation will ignore the prior (pending five, immediate win, or
        // forced defence against a four).
        self.prior = None;
        if self.params.tf > 0 && self.needs_root_prior() {
            if let Some(p) = crate::tf::gpu_root_prior(&self.board, self.params.tf_alt) {
                self.prior = Some(Arc::new(p));
            } else {
                let net = if self.params.tf_alt { crate::tf::alt_net() } else { crate::tf::net() };
                if let Some(net) = net {
                    self.prior = Some(Arc::new(net.root_prior(&self.board, self.params.threads.max(1))));
                }
            }
        }

        // Fallback: best ordered legal move.
        {
            let mut moves = Vec::new();
            self.gen_moves(0, NO_POS, &mut moves);
            if moves.is_empty() {
                if let Some(c) = all_positions().find(|&c| self.board.is_legal(c, self.board.side)) {
                    moves.push((c, 0));
                }
            }
            res.best = moves.first().map(|m| m.0).unwrap_or(NO_POS);
            if moves.len() <= 1 {
                // Forced: the move is known; search to the minimum depth only
                // (for the info panel), which is quick with one root move.
                res.forced = true;
            }
        }

        // Lazy SMP: helper threads search the same position and share the TT.
        let nthreads = self.params.threads.max(1);
        while self.helpers.len() < nthreads - 1 {
            let mut h = Searcher::with_tt(self.board.clone(), self.params.clone(), self.tt.clone());
            h.is_helper = true;
            h.helper_id = self.helpers.len() + 1;
            self.helpers.push(h);
        }
        self.helpers.truncate(nthreads - 1);
        self.stop_helpers.store(false, Ordering::Relaxed);
        let mut helpers = std::mem::take(&mut self.helpers);
        for h in helpers.iter_mut() {
            h.params = self.params.clone();
            h.set_board(&self.board);
            h.abort = self.abort.clone();
            h.stop_helpers = self.stop_helpers.clone();
            h.start = self.start;
            h.deadline = self.deadline;
            h.prior = self.prior.clone();
        }
        let stop_helpers = self.stop_helpers.clone();
        let mut res = std::thread::scope(|sc| {
            for h in helpers.iter_mut() {
                sc.spawn(move || h.helper_run());
            }
            let r = self.main_run(&mut on_iter, res);
            stop_helpers.store(true, Ordering::Relaxed);
            r
        });
        res.nodes += helpers.iter().map(|h| h.nodes).sum::<u64>();
        res.seldepth = res.seldepth.max(helpers.iter().map(|h| h.seldepth).max().unwrap_or(0));
        self.helpers = helpers;
        res.time_ms = self.start.elapsed().as_millis() as u64;
        res
    }

    fn needs_root_prior(&self) -> bool {
        let b = &self.board;
        let me = b.side;
        let op = 1 - me;
        let (meu, opu) = (me as usize, op as usize);
        if b.pending == op + 1 || b.p4count[meu][P4_FIVE as usize] > 0 || b.p4count[opu][P4_FIVE as usize] > 0 {
            return false;
        }
        if b.rules.captures && b.captures[meu] >= 4 {
            let mut caps = Vec::new();
            b.capture_moves(me, &mut caps);
            if !caps.is_empty() {
                return false;
            }
        }
        true
    }

    fn reset_for_search(&mut self) {
        self.stop = false;
        self.nodes = 0;
        self.seldepth = 0;
        self.killers = [[NO_POS; 2]; MAX_PLY];
        self.static_evals = [EVAL_NONE_I32; MAX_PLY];
        self.null_move = [false; MAX_PLY];
        for h in self.history.iter_mut() {
            for v in h.iter_mut() {
                *v /= 4;
            }
        }
    }

    fn helper_run(&mut self) {
        self.reset_for_search();
        for depth in 1..=self.params.max_depth {
            let d = depth + (self.helper_id % 2) as i32;
            self.negamax(d, -INF, INF, 0);
            if self.stop {
                break;
            }
        }
    }

    fn main_run(&mut self, on_iter: &mut impl FnMut(&IterInfo), mut res: SearchResult) -> SearchResult {
        let mut prev_score: i32 = 0;
        for depth in 1..=self.params.max_depth {
            // aspiration window
            let (mut lo, mut hi) = if depth >= 4 && prev_score.abs() < MATE_BOUND {
                (prev_score - self.params.asp, prev_score + self.params.asp)
            } else {
                (-INF, INF)
            };
            let mut score;
            loop {
                self.root_scores.clear();
                self.partial_best = None;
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
                // Use a move from the unfinished iteration only if it was fully
                // searched and is not worse than the previous choice.
                if let Some((m, s)) = self.partial_best {
                    if res.depth == 0 || (m != res.best && s > prev_score) {
                        res.best = m;
                        res.score = s;
                    }
                }
                break;
            }
            let best = self.partial_best.map(|p| p.0).unwrap_or(res.best);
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
            // A proven result needs no deeper search, but keep going to the
            // minimum depth so the reported depth stays meaningful.
            if (res.forced || score.abs() > MATE_BOUND) && depth >= self.params.min_depth {
                break;
            }
            if depth >= self.params.min_depth {
                self.deadline = self.start + Duration::from_millis(self.params.time_ms);
                let el = self.start.elapsed().as_millis() as u64;
                if el * 100 > self.params.time_ms * self.params.id_cut {
                    break;
                }
            }
        }
        res.nodes = self.nodes;
        res.seldepth = self.seldepth;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(moves: &[(usize, usize)]) -> Board {
        let mut b = Board::new(Rules::SUBJECT);
        for &(x, y) in moves {
            assert!(b.is_legal(pos(x, y), b.side));
            assert_eq!(b.make(pos(x, y)), Status::Ongoing);
        }
        b
    }

    fn best(b: &Board) -> SearchResult {
        let mut p = Params::default();
        p.time_ms = 200;
        p.tt_bits = 16;
        Searcher::new(b.clone(), p).search(|_| {})
    }

    #[test]
    fn completes_five() {
        // black: four on row 5 (open at x=7), white elsewhere; black to move
        let b = setup(&[(3, 5), (3, 12), (4, 5), (5, 12), (5, 5), (7, 12), (6, 5), (9, 14)]);
        let r = best(&b);
        assert!(r.best == pos(7, 5) || r.best == pos(2, 5));
        assert!(r.score > MATE_BOUND);
    }

    #[test]
    fn blocks_four() {
        // white has a four with one completion point; black must block it
        let b = setup(&[(9, 9), (3, 3), (10, 12), (4, 3), (15, 15), (5, 3), (12, 9), (6, 3)]);
        let r = best(&b);
        assert!(r.best == pos(7, 3) || r.best == pos(2, 3), "got {}", pos_name(r.best));
    }

    #[test]
    fn takes_fifth_capture() {
        let mut b = setup(&[(9, 9), (10, 9), (3, 3), (11, 9)]);
        b.captures[BLACK as usize] = 4;
        // black at (9,9), white pair (10,9),(11,9): black captures at (12,9) and wins
        let r = best(&b);
        assert_eq!(r.best, pos(12, 9));
        assert!(r.score > MATE_BOUND);
    }

    #[test]
    fn breaks_pending_five() {
        // black five that white can break by capturing (6,5),(6,6) at (6,4)
        let mut b = setup(&[(2, 5), (6, 7), (3, 5), (0, 18), (4, 5), (1, 18), (5, 5), (2, 18), (6, 6), (4, 18)]);
        assert_eq!(b.make(pos(6, 5)), Status::Ongoing);
        assert_eq!(b.pending, BLACK + 1);
        let r = best(&b);
        assert_eq!(r.best, pos(6, 4));
    }

    #[test]
    fn never_plays_forbidden_double_three() {
        let b = setup(&[(9, 9), (3, 15), (10, 9), (15, 15), (8, 7), (15, 3), (8, 8), (3, 3)]);
        // (8,9) would be a double three for black
        assert!(b.is_double_three(pos(8, 9), BLACK));
        let r = best(&b);
        assert_ne!(r.best, pos(8, 9));
        assert!(b.is_legal(r.best, BLACK));
    }

    #[test]
    fn pro_opening_restricts_black_and_the_search_obeys() {
        for radius in [3u8, 4] {
            let mut b = Board::new(Rules::SUBJECT.with_pro(radius));
            assert!(!b.is_legal(pos(3, 3), BLACK), "first stone must be the centre");
            assert!(b.is_legal(center(), BLACK));
            b.make(center());
            b.make(pos(10, 10));
            assert!(!b.is_legal(pos(11, 11), BLACK), "too close to the centre");
            assert!(b.is_legal(pos(9 + radius as usize, 9), BLACK));
            let r = best(&b);
            assert!(b.is_legal(r.best, BLACK), "radius {radius}: {}", pos_name(r.best));
            assert!(king_distance(r.best, center()) >= radius as usize);
            b.make(r.best);
            assert!(b.is_legal(pos(8, 8), WHITE), "no restriction afterwards");
        }
    }
}
