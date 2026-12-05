//! The AI worker: one long-lived thread that owns a single [`Searcher`], so its
//! transposition table survives from move to move.
//!
//! Requests arrive through a channel. Each carries a generation; `wanted` holds the
//! generation the UI still cares about and `abort` is the searcher's own stop flag.
//! Progress and results go to an inbox the UI drains on its frame ticker; anything
//! tagged with a generation the UI no longer wants is dropped on both sides.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gomoku::search::{IterInfo, Params, SearchResult, Searcher};

use super::game::{AiPort, Neural, SearchRequest};

/// Root ordering bonus per unit of transformer policy when the guide is on.
const GUIDE_BONUS: i32 = 3000;

/// Apply the neural-network choice; true if it changed (scores from the two
/// evaluations do not mix, so the caller clears the transposition table).
fn set_neural(p: &mut Params, n: Neural) -> bool {
    let tf = if n.guide { GUIDE_BONUS } else { 0 };
    let changed = p.nn != n.eval || p.tf != tf;
    p.nn = n.eval;
    p.tf = tf;
    changed
}

/// Generation 0 is never issued: `wanted == 0` means "nothing".
const NOTHING: u64 = 0;

pub enum AiEvent {
    Iteration { generation: u64, info: IterInfo },
    Finished { generation: u64, result: SearchResult, elapsed_ms: u64 },
    Failed { generation: u64 },
}

struct Shared {
    abort: Arc<AtomicBool>,
    wanted: AtomicU64,
    inbox: Mutex<Vec<AiEvent>>,
}

impl Shared {
    fn wants(&self, generation: u64) -> bool {
        self.wanted.load(Ordering::SeqCst) == generation
    }

    fn post(&self, event: AiEvent) {
        if let Ok(mut inbox) = self.inbox.lock() {
            inbox.push(event);
        }
    }
}

/// Handle to the worker thread. Cheap to clone; the thread ends when every handle is gone.
#[derive(Clone)]
pub struct AiWorker {
    jobs: Sender<SearchRequest>,
    shared: Arc<Shared>,
}

/// Search threads (Lazy SMP): at least 4, more on bigger machines (up to 8,
/// past which the shared-table search gains little).
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(4, 8)
}

impl AiWorker {
    pub fn spawn(threads: usize) -> AiWorker {
        let (jobs, rx) = channel();
        let shared = Arc::new(Shared {
            abort: Arc::new(AtomicBool::new(false)),
            wanted: AtomicU64::new(NOTHING),
            inbox: Mutex::new(Vec::new()),
        });
        let worker_shared = shared.clone();
        std::thread::Builder::new()
            .name("gomoku-ai".into())
            .spawn(move || run(rx, worker_shared, threads))
            .expect("failed to start the AI thread");
        AiWorker { jobs, shared }
    }

    /// Everything the worker reported since the last call.
    pub fn drain(&self) -> Vec<AiEvent> {
        self.shared.inbox.lock().map(|mut inbox| std::mem::take(&mut *inbox)).unwrap_or_default()
    }
}

impl AiPort for AiWorker {
    fn start(&mut self, request: SearchRequest) {
        self.shared.wanted.store(request.generation, Ordering::SeqCst);
        // Stop whatever runs now; the worker clears the flag before the next search.
        self.shared.abort.store(true, Ordering::SeqCst);
        if self.jobs.send(request).is_err() {
            // The thread is gone (it never panics out of its loop, but be safe).
            let generation = self.shared.wanted.load(Ordering::SeqCst);
            self.shared.post(AiEvent::Failed { generation });
        }
    }

    fn cancel(&mut self) {
        self.shared.wanted.store(NOTHING, Ordering::SeqCst);
        self.shared.abort.store(true, Ordering::SeqCst);
    }
}

fn run(rx: Receiver<SearchRequest>, shared: Arc<Shared>, threads: usize) {
    let mut searcher: Option<Searcher> = None;
    while let Ok(mut job) = rx.recv() {
        // Only the newest request can still be wanted.
        while let Ok(newer) = rx.try_recv() {
            job = newer;
        }
        let generation = job.generation;
        if !shared.wants(generation) {
            continue;
        }
        shared.abort.store(false, Ordering::SeqCst);
        // A cancel between the check and the reset would otherwise be lost.
        if !shared.wants(generation) {
            continue;
        }

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let s = searcher.get_or_insert_with(|| {
                let params = Params { threads, ..Params::default() };
                let mut s = Searcher::new(job.board.clone(), params);
                s.abort = shared.abort.clone();
                s
            });
            // Before set_board, which builds the network's state on the board.
            if set_neural(&mut s.params, job.neural) || job.new_game {
                s.clear();
            }
            s.set_board(&job.board);
            s.params.time_ms = job.time_ms;
            let started = Instant::now();
            let result = s.search(|info| {
                if shared.wants(generation) {
                    shared.post(AiEvent::Iteration { generation, info: info.clone() });
                }
            });
            (result, started.elapsed().as_millis() as u64)
        }));

        match outcome {
            Ok((result, elapsed_ms)) => {
                if shared.wants(generation) {
                    shared.post(AiEvent::Finished { generation, result, elapsed_ms });
                }
            }
            Err(_) => {
                // Rebuild the searcher next time; its state may be inconsistent.
                searcher = None;
                shared.post(AiEvent::Failed { generation });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gomoku::board::{pos, Board, Rules};
    use std::time::Duration;

    fn wait_for(worker: &AiWorker, mut done: impl FnMut(&AiEvent) -> bool) -> Vec<AiEvent> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut seen = Vec::new();
        while Instant::now() < deadline {
            for e in worker.drain() {
                let stop = done(&e);
                seen.push(e);
                if stop {
                    return seen;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("worker did not answer in time");
    }

    fn board() -> Board {
        let mut b = Board::new(Rules::SUBJECT);
        b.make(pos(9, 9));
        b.make(pos(10, 10));
        b
    }

    #[test]
    fn searches_and_reports_progress() {
        let mut w = AiWorker::spawn(1);
        w.start(SearchRequest { generation: 1_000_001, board: board(), time_ms: 60, new_game: true, neural: Default::default() });
        let events = wait_for(&w, |e| matches!(e, AiEvent::Finished { .. }));
        assert!(events.iter().any(|e| matches!(e, AiEvent::Iteration { generation: 1_000_001, .. })));
        match events.last() {
            Some(AiEvent::Finished { generation, result, elapsed_ms }) => {
                assert_eq!(*generation, 1_000_001);
                assert!(board().is_legal(result.best, 0));
                assert!(*elapsed_ms < 1000);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn neural_networks_can_be_switched_on_and_off() {
        let mut w = AiWorker::spawn(2);
        for (generation, on) in [(3_000_001, true), (3_000_002, false), (3_000_003, true)] {
            let neural = Neural { eval: on, guide: on };
            w.start(SearchRequest { generation, board: board(), time_ms: 60, new_game: false, neural });
            let events = wait_for(&w, |e| matches!(e, AiEvent::Finished { .. } | AiEvent::Failed { .. }));
            match events.last() {
                Some(AiEvent::Finished { generation: g, result, .. }) => {
                    assert_eq!(*g, generation);
                    assert!(board().is_legal(result.best, 0), "neural {on}");
                }
                _ => panic!("search failed with neural {on}"),
            }
        }
    }

    #[test]
    fn cancel_stops_quickly_and_suppresses_the_result() {
        let mut w = AiWorker::spawn(1);
        w.start(SearchRequest { generation: 2_000_001, board: board(), time_ms: 5000, new_game: true, neural: Default::default() });
        std::thread::sleep(Duration::from_millis(30));
        w.cancel();
        // The next search must start promptly, i.e. the first one stopped.
        let asked = Instant::now();
        w.start(SearchRequest { generation: 2_000_002, board: board(), time_ms: 50, new_game: false, neural: Default::default() });
        let events = wait_for(&w, |e| matches!(e, AiEvent::Finished { .. }));
        assert!(asked.elapsed() < Duration::from_millis(1500));
        assert!(!events.iter().any(|e| matches!(e, AiEvent::Finished { generation: 2_000_001, .. })));
        assert!(!events.iter().any(|e| matches!(e, AiEvent::Failed { .. })));
        assert!(matches!(events.last(), Some(AiEvent::Finished { generation: 2_000_002, .. })));
    }
}
