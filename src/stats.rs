//! Search and evaluation counters for profiling (`--features stats`).
//! Without the feature every hook compiles to nothing.

#[cfg(feature = "stats")]
mod imp {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    pub const NAMES: [&str; 20] = [
        "negamax nodes",
        "qsearch nodes",
        "evaluations (nn)",
        "evaluations (handcrafted)",
        "nn refresh ns",
        "nn head ns",
        "handcrafted ns",
        "dirty cells recomputed",
        "dirty cells unchanged (cancellable)",
        "stand-pat calls",
        "stand-pat eval-cache hits (2^20 direct-mapped)",
        "qsearch TT entry present",
        "count_capture_moves ns",
        "negamax nodes with moves generated",
        "moves generated at negamax nodes",
        "moves searched at negamax nodes",
        "negamax fail-high nodes",
        "fail-highs on the first move",
        "sum of fail-high move index",
        "fail-highs at depth <= 2",
    ];
    static C: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

    #[inline]
    pub fn add(i: usize, v: u64) {
        C[i].fetch_add(v, Ordering::Relaxed);
    }

    static SAMPLES: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);

    /// Stand-pat sample: learned value, handcrafted value, window, quiescence depth.
    pub fn sample(vals: [i32; 5]) {
        let mut g = SAMPLES.lock().unwrap();
        if g.is_none() {
            let path =
                std::env::var("GOMOKU_STATS_SAMPLES").unwrap_or_else(|_| "standpat.tsv".into());
            *g = Some(std::io::BufWriter::new(
                std::fs::File::create(path).unwrap(),
            ));
        }
        let w = g.as_mut().unwrap();
        let _ = writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}",
            vals[0], vals[1], vals[2], vals[3], vals[4]
        );
    }

    pub fn report() {
        if let Some(w) = SAMPLES.lock().unwrap().as_mut() {
            let _ = w.flush();
        }
        eprintln!("\nSTATS");
        for (i, n) in NAMES.iter().enumerate() {
            eprintln!("{:>16}  {}", C[i].load(Ordering::Relaxed), n);
        }
    }

    thread_local! {
        pub static CACHE: std::cell::RefCell<Vec<u64>> = std::cell::RefCell::new(vec![0; 1 << 20]);
    }

    /// Whether `key` was evaluated before (simulated direct-mapped eval cache).
    pub fn cache_hit(key: u64) -> bool {
        CACHE.with(|c| {
            let mut c = c.borrow_mut();
            let i = (key as usize) & ((1 << 20) - 1);
            let hit = c[i] == key;
            c[i] = key;
            hit
        })
    }
}

#[cfg(feature = "stats")]
pub use imp::*;

pub const NEG_NODES: usize = 0;
pub const Q_NODES: usize = 1;
pub const EVAL_NN: usize = 2;
pub const EVAL_HAND: usize = 3;
pub const NN_REFRESH_NS: usize = 4;
pub const NN_HEAD_NS: usize = 5;
pub const HAND_NS: usize = 6;
pub const DIRTY: usize = 7;
pub const DIRTY_SAME: usize = 8;
pub const STAND: usize = 9;
pub const STAND_CACHE: usize = 10;
pub const Q_TT: usize = 11;
pub const CAPCOUNT_NS: usize = 12;
pub const GEN_NODES: usize = 13;
pub const GEN_MOVES: usize = 14;
pub const SEARCHED_MOVES: usize = 15;
pub const CUTS: usize = 16;
pub const CUT_FIRST: usize = 17;
pub const CUT_IDX: usize = 18;
pub const CUT_SHALLOW: usize = 19;

/// Add `v` to counter `i` (no-op without the `stats` feature).
#[macro_export]
macro_rules! stat {
    ($i:expr, $v:expr) => {
        #[cfg(feature = "stats")]
        {
            $crate::stats::add($i, $v as u64);
        }
    };
}
