//! Headless modes: benchmark, self-play and the Gomocup "pbrain" protocol
//! (used to test the engine against other engines under freestyle rules).

use crate::board::*;
use crate::pattern::EMPTY;
use crate::search::*;
use std::io::{BufRead, Write};

/// A few middle-game positions reached by fixed move sequences.
fn bench_boards() -> Vec<Board> {
    let games: [&[(usize, usize)]; 4] = [
        &[(9, 9), (10, 10), (9, 10), (10, 9), (8, 11), (11, 8)],
        &[(9, 9), (9, 10), (10, 10), (8, 8), (11, 11), (12, 12), (10, 9), (10, 11), (11, 9)],
        &[(9, 9), (10, 9), (8, 10), (10, 10), (10, 8), (7, 11), (8, 9), (8, 8), (11, 10), (9, 11)],
        &[
            (9, 9), (10, 8), (8, 10), (7, 11), (10, 10), (11, 11), (9, 10), (9, 11), (8, 9), (7, 8),
            (10, 9), (11, 9), (8, 11), (8, 12),
        ],
    ];
    games
        .iter()
        .map(|g| {
            let mut b = Board::new(Rules::SUBJECT);
            for &(x, y) in g.iter() {
                b.make(pos(x, y));
            }
            b
        })
        .collect()
}

pub fn bench(time_ms: u64, spec: &str) {
    let mut params = Params::default();
    params.time_ms = time_ms;
    if let Err(e) = params.apply(spec) {
        eprintln!("{e}");
        return;
    }
    let boards = bench_boards();
    let n = boards.len();
    let mut total_ms = 0;
    let mut total_depth = 0;
    for (i, b) in boards.into_iter().enumerate() {
        let mut s = Searcher::new(b, params.clone());
        let r = s.search(|it| {
            if std::env::var("BENCH_ITERS").is_ok() {
                println!("   d{:2} {:>8} nodes {:>4}ms {}", it.depth, it.nodes, it.time_ms, score_str(it.score))
            }
        });
        total_ms += r.time_ms;
        total_depth += r.depth;
        println!(
            "pos {} best {} score {} depth {} sel {} nodes {} time {}ms ({:.0} kn/s) pv {}",
            i,
            pos_name(r.best),
            score_str(r.score),
            r.depth,
            r.seldepth,
            r.nodes,
            r.time_ms,
            r.nodes as f64 / r.time_ms.max(1) as f64,
            r.pv.iter().map(|&p| pos_name(p)).collect::<Vec<_>>().join(" ")
        );
    }
    println!("avg time {} ms, avg depth {:.1}", total_ms / n as u64, total_depth as f64 / n as f64);
}

/// Static-evaluation throughput on the bench positions: every legal move
/// next to the stones is made, evaluated and unmade, as at a search leaf
/// (with `nn=1` that includes the incremental accumulator update). The same
/// loop without the evaluation is timed too, and the difference gives the
/// cost of one evaluation.
pub fn evalbench(time_ms: u64, spec: &str) {
    let mut params = Params { tt_bits: 1, ..Params::default() };
    if let Err(e) = params.apply(spec) {
        eprintln!("{e}");
        return;
    }
    let mut searchers: Vec<(Searcher, Vec<Pos>)> = bench_boards()
        .into_iter()
        .map(|b| {
            let moves = all_positions().filter(|&p| b.at(p) == EMPTY && b.near[p as usize] > 0).collect();
            (Searcher::new(b, params.clone()), moves)
        })
        .collect();
    // One pass over all positions and moves: (moves made, sum of the evaluations).
    let mut pass = |eval: bool| {
        let (mut n, mut sum) = (0u64, 0i64);
        for (s, moves) in searchers.iter_mut() {
            for &m in moves.iter() {
                if !s.board.is_legal(m, s.board.side) {
                    continue;
                }
                s.board.make(m);
                if eval {
                    sum += s.evaluate() as i64;
                }
                s.board.unmake();
                n += 1;
            }
        }
        (n, sum)
    };
    // Seconds per move, best of several alternating rounds (the machine may be busy).
    let (mut t_plain, mut t_eval, mut sum) = (f64::MAX, f64::MAX, 0);
    let round_ms = (time_ms / 10).max(20) as u128;
    for _ in 0..5 {
        for eval in [false, true] {
            let start = std::time::Instant::now();
            let mut n = 0u64;
            while start.elapsed().as_millis() < round_ms {
                let (k, s) = pass(eval);
                n += k;
                sum = s;
            }
            let t = start.elapsed().as_secs_f64() / n as f64;
            let best = if eval { &mut t_eval } else { &mut t_plain };
            *best = best.min(t);
        }
    }
    let ns = (t_eval - t_plain) * 1e9;
    println!(
        "make+eval+unmake {:.0} k/s, make+unmake {:.0} k/s, evaluation {:.0} ns ({:.0} k evals/s), eval sum {}",
        1e-3 / t_eval,
        1e-3 / t_plain,
        ns,
        1e6 / ns.max(1e-9),
        sum
    );
}

/// Engine vs itself, used to check that games finish and to look at timings.
pub fn selfplay(games: usize, time_ms: u64, rules: Rules, verbose: bool) {
    let mut params = Params::default();
    params.time_ms = time_ms;
    let mut wins = [0; 3];
    let mut times = Vec::new();
    let mut depths = Vec::new();
    for g in 0..games {
        let mut b = Board::new(rules);
        // a little opening randomisation
        let mut r = 0x1234_5678u64 + g as u64 * 7919;
        let mut rnd = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        b.make(pos(9, 9));
        let x = 7 + (rnd() % 5) as usize;
        let y = 7 + (rnd() % 5) as usize;
        if b.is_legal(pos(x, y), b.side) {
            b.make(pos(x, y));
        }
        let mut s = Searcher::new(b.clone(), params.clone());
        let status = loop {
            s.set_board(&b);
            let res = s.search(|_| {});
            times.push(res.time_ms);
            depths.push(res.depth);
            if verbose {
                println!(
                    "{:3} {} {} d{} {}ms {}",
                    b.ply() + 1,
                    if b.side == BLACK { "X" } else { "O" },
                    pos_name(res.best),
                    res.depth,
                    res.time_ms,
                    score_str(res.score)
                );
            }
            let st = b.make(res.best);
            if st != Status::Ongoing {
                break st;
            }
        };
        match status {
            Status::Win(p, k) => {
                wins[p as usize] += 1;
                println!("game {}: {} wins by {:?} after {} moves, captures {:?}", g, if p == BLACK { "black" } else { "white" }, k, b.ply(), b.captures);
            }
            _ => {
                wins[2] += 1;
                println!("game {}: draw", g);
            }
        }
        if verbose {
            println!("{}", b.to_string_board());
        }
    }
    times.sort();
    let avg = times.iter().sum::<u64>() as f64 / times.len().max(1) as f64;
    let avgd = depths.iter().sum::<i32>() as f64 / depths.len().max(1) as f64;
    println!(
        "black {} white {} draw {} | avg move time {:.0} ms, max {} ms, avg depth {:.1}, min depth {}",
        wins[0],
        wins[1],
        wins[2],
        avg,
        times.last().unwrap_or(&0),
        avgd,
        depths.iter().min().unwrap_or(&0)
    );
}

/// Gomocup protocol (0-based "x,y" coordinates) under `rules`; `spec`
/// overrides search parameters as in `--arena` (e.g. "threads=4").
pub fn pbrain(rules: Rules, spec: &str) {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let mut params = Params::default();
    if let Err(e) = params.apply(spec) {
        eprintln!("{e}");
        return;
    }
    let mut board = Board::new(rules);
    let mut searcher: Option<Searcher> = None;
    let mut board_mode: Vec<(usize, usize, u8)> = Vec::new();
    let mut in_board = false;

    let think = |board: &mut Board, params: &Params, searcher: &mut Option<Searcher>, out: &mut std::io::Stdout| {
        let s = searcher.get_or_insert_with(|| Searcher::new(board.clone(), params.clone()));
        s.params.time_ms = params.time_ms;
        s.set_board(board);
        let r = s.search(|_| {});
        let (x, y) = xy(r.best);
        let _ = writeln!(out, "MESSAGE depth {} score {} nodes {} time {}ms", r.depth, score_str(r.score), r.nodes, r.time_ms);
        board.make(r.best);
        let _ = writeln!(out, "{},{}", x, y);
        let _ = out.flush();
    };

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim().to_string();
        let up = line.to_uppercase();
        if in_board {
            if up == "DONE" {
                in_board = false;
                board = Board::new(rules);
                // Replay: the protocol gives stones without order; place them alternately as
                // best we can. Our own stones are 1, opponent 2. Side to move is us.
                let mine: Vec<_> = board_mode.iter().filter(|s| s.2 == 1).cloned().collect();
                let theirs: Vec<_> = board_mode.iter().filter(|s| s.2 == 2).cloned().collect();
                let (first, second) = if mine.len() == theirs.len() { (mine, theirs) } else { (theirs, mine) };
                for i in 0..first.len().max(second.len()) {
                    if let Some(&(x, y, _)) = first.get(i) {
                        board.make(pos(x, y));
                    }
                    if let Some(&(x, y, _)) = second.get(i) {
                        board.make(pos(x, y));
                    }
                }
                think(&mut board, &params, &mut searcher, &mut out);
            } else {
                let v: Vec<usize> = line.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                if v.len() == 3 {
                    board_mode.push((v[0], v[1], v[2] as u8));
                }
            }
            continue;
        }
        let mut parts = up.split_whitespace();
        match parts.next() {
            Some("START") => {
                let n: usize = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0);
                if n == N {
                    board = Board::new(rules);
                    let _ = writeln!(out, "OK");
                } else {
                    let _ = writeln!(out, "ERROR unsupported size");
                }
            }
            Some("RESTART") => {
                board = Board::new(rules);
                let _ = writeln!(out, "OK");
            }
            Some("INFO") => {
                if parts.next() == Some("TIMEOUT_TURN") {
                    if let Some(t) = parts.next().and_then(|t| t.parse::<u64>().ok()) {
                        params.time_ms = t.saturating_sub(40).max(50);
                    }
                }
            }
            Some("BEGIN") => think(&mut board, &params, &mut searcher, &mut out),
            Some("TURN") => {
                let rest: String = parts.collect::<Vec<_>>().join("");
                let v: Vec<usize> = rest.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                if v.len() == 2 && v[0] < N && v[1] < N {
                    board.make(pos(v[0], v[1]));
                    think(&mut board, &params, &mut searcher, &mut out);
                } else {
                    let _ = writeln!(out, "ERROR bad coordinates");
                }
            }
            Some("BOARD") => {
                in_board = true;
                board_mode.clear();
            }
            Some("ABOUT") => {
                let _ = writeln!(out, "name=\"gomoku-rs\", version=\"0.1\", author=\"42\"");
            }
            Some("END") => break,
            _ => {
                let _ = writeln!(out, "UNKNOWN");
            }
        }
        let _ = out.flush();
    }
}

/// A/B match between two parameter sets under the given rules.
/// Every opening is played twice with colours swapped. Openings are random
/// (from `seed`), or taken from an opening book file (`book`, see
/// `referee::load_book`) starting at entry `seed - 1`.
pub fn arena(a_spec: &str, b_spec: &str, pairs: usize, time_ms: u64, jobs: usize, rules: Rules, seed: u64, book: &str) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    let mut pa = Params::default();
    let mut pb = Params::default();
    pa.time_ms = time_ms;
    pb.time_ms = time_ms;
    pa.tt_bits = 20;
    pb.tt_bits = 20;
    if let Err(e) = pa.apply(a_spec).and_then(|_| pb.apply(b_spec)) {
        eprintln!("{e}");
        return;
    }
    // openings
    let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    };
    // Distinct openings (up to symmetry) of 3 to 7 stones in the 9x9 centre,
    // as for self-play: with fewer stones there are so few openings that the
    // near-deterministic engines replay the same games.
    let mut openings = Vec::new();
    if !book.is_empty() {
        // Book openings in file order, starting at entry `seed - 1`, wrapping.
        match crate::referee::load_book(book) {
            Ok(b) if !b.is_empty() => {
                let start = (seed.max(1) - 1) as usize;
                openings = (0..pairs).map(|i| b[(start + i) % b.len()].clone()).collect();
                if pairs > b.len() {
                    eprintln!("warning: {pairs} pairs but only {} book openings; some repeat", b.len());
                }
            }
            Ok(_) => {
                eprintln!("{book}: empty book");
                return;
            }
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    while openings.len() < pairs {
        let mut b = Board::new(rules);
        let n = 3 + (rnd() % 5) as usize;
        let mut ok = true;
        for i in 0..n {
            let p = if i == 0 { pos(9, 9) } else { pos(5 + (rnd() % 9) as usize, 5 + (rnd() % 9) as usize) };
            if !b.is_legal(p, b.side) || b.make(p) != Status::Ongoing {
                ok = false;
                break;
            }
        }
        if ok && seen.insert(crate::tune::opening_key(&b.history())) {
            openings.push(b.history());
        }
    }
    let tasks: Vec<(usize, bool)> = (0..pairs).flat_map(|i| [(i, true), (i, false)]).collect();
    let next = Arc::new(AtomicUsize::new(0));
    // (A points, A wins, B wins, draws, per-move stats of A, per-move stats of B)
    let results = Arc::new(Mutex::new((0.0f64, 0usize, 0usize, 0usize, MoveStats::default(), MoveStats::default())));
    // A's points per opening (both colours), for the paired error estimate.
    let pair_pts = Arc::new(Mutex::new(vec![(0.0f64, 0u8); pairs]));
    let openings = Arc::new(openings);
    let tasks = Arc::new(tasks);
    let handles: Vec<_> = (0..jobs.max(1))
        .map(|_| {
            let (next, results, openings, tasks, pa, pb, pair_pts) =
                (next.clone(), results.clone(), openings.clone(), tasks.clone(), pa.clone(), pb.clone(), pair_pts.clone());
            std::thread::spawn(move || loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= tasks.len() {
                    break;
                }
                let (oi, a_black) = tasks[i];
                let mut b = Board::new(rules);
                for &m in &openings[oi] {
                    b.make(m);
                }
                // after the opening, "black" engine is the one owning the BLACK stones
                let mut sa = Searcher::new(b.clone(), pa.clone());
                let mut sb = Searcher::new(b.clone(), pb.clone());
                let a_color = if a_black { BLACK } else { WHITE };
                let (mut a_stats, mut b_stats) = (MoveStats::default(), MoveStats::default());
                let status = loop {
                    let res = if b.side == a_color {
                        sa.set_board(&b);
                        let r = sa.search(|_| {});
                        a_stats.push(&r);
                        r
                    } else {
                        sb.set_board(&b);
                        let r = sb.search(|_| {});
                        b_stats.push(&r);
                        r
                    };
                    if res.best == NO_POS || !b.is_legal(res.best, b.side) {
                        break Status::Win(1 - b.side, WinKind::Five);
                    }
                    let st = b.make(res.best);
                    if st != Status::Ongoing {
                        break st;
                    }
                };
                let (pts, tag) = match status {
                    Status::Win(p, k) => {
                        if p == a_color {
                            (1.0, format!("A wins ({:?})", k))
                        } else {
                            (0.0, format!("B wins ({:?})", k))
                        }
                    }
                    _ => (0.5, "draw".to_string()),
                };
                {
                    let mut pp = pair_pts.lock().unwrap();
                    pp[oi].0 += pts;
                    pp[oi].1 += 1;
                }
                let mut g = results.lock().unwrap();
                g.0 += pts;
                if pts == 1.0 {
                    g.1 += 1
                } else if pts == 0.0 {
                    g.2 += 1
                } else {
                    g.3 += 1
                }
                g.4.extend(a_stats);
                g.5.extend(b_stats);
                println!(
                    "opening {:3} A={} {:16} moves {:3} caps {:?} | running A {}-{}-{}",
                    oi,
                    if a_black { "black" } else { "white" },
                    tag,
                    b.ply(),
                    b.captures,
                    g.1,
                    g.2,
                    g.3
                );
            })
        })
        .collect();
    for h in handles {
        let _ = h.join();
    }
    let g = results.lock().unwrap();
    let n = (g.1 + g.2 + g.3) as f64;
    let score = g.0 / n.max(1.0);
    let elo = if score > 0.0 && score < 1.0 { -400.0 * (1.0 / score - 1.0).log10() } else { f64::NAN };
    // standard error of the mean score -> elo error (approx)
    // Standard error from the per-opening pair scores: the two games of a
    // pair share the opening, so colour advantage and opening bias cancel.
    let pp = pair_pts.lock().unwrap();
    let full: Vec<f64> = pp.iter().filter(|p| p.1 == 2).map(|p| p.0 / 2.0).collect();
    let m = full.len() as f64;
    let mean = full.iter().sum::<f64>() / m.max(1.0);
    let var = full.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0).max(1.0);
    let se = (var / m.max(1.0)).sqrt();
    let elo_err = 400.0 / std::f64::consts::LN_10 * se / (score * (1.0 - score)).max(1e-6) * 1.96;
    println!(
        "\nRESULT A {} - B {} - D {}  score {:.1}%  elo {:+.0} ±{:.0}  | A {}",
        g.1, g.2, g.3, score * 100.0, elo, elo_err, g.4.summary()
    );
    println!("TIMING A {}", g.4.timing());
    println!("TIMING B {}", g.5.timing());
    #[cfg(feature = "stats")]
    crate::stats::report();
}

/// Per-move search statistics of one arena side.
#[derive(Default)]
struct MoveStats {
    times: Vec<u64>,
    /// Depth of each move; forced moves (one legal reply) are stored as `-1 - depth`.
    depths: Vec<i32>,
    nodes: Vec<u64>,
}

impl MoveStats {
    fn push(&mut self, r: &crate::search::SearchResult) {
        self.times.push(r.time_ms);
        self.depths.push(if r.forced { -1 - r.depth } else { r.depth });
        self.nodes.push(r.nodes);
    }

    fn extend(&mut self, o: MoveStats) {
        self.times.extend(o.times);
        self.depths.extend(o.depths);
        self.nodes.extend(o.nodes);
    }

    /// Depth summary over searched (not forced) moves.
    fn summary(&self) -> String {
        let searched: Vec<i32> = self.depths.iter().copied().filter(|&d| d >= 0).collect();
        let forced_d: Vec<i32> = self.depths.iter().filter(|&&d| d < 0).map(|&d| -1 - d).collect();
        let avg_d = searched.iter().sum::<i32>() as f64 / searched.len().max(1) as f64;
        let ge10 = searched.iter().filter(|&&d| d >= 10).count() as f64 / searched.len().max(1) as f64 * 100.0;
        let mut hist = [0usize; 12];
        for &d in &searched {
            hist[(d as usize).min(11)] += 1;
        }
        format!(
            "avg time {:.0}ms avg depth {:.1} depth>=10 {:.1}% (forced moves apart: {}, {} at depth >= 10; depth histogram {:?})",
            self.times.iter().sum::<u64>() as f64 / self.times.len().max(1) as f64,
            avg_d,
            ge10,
            forced_d.len(),
            forced_d.iter().filter(|&&d| d >= 10).count(),
            hist
        )
    }

    /// Move-time percentiles, share of moves over 500 ms, depth >= 10 share and nodes/s.
    fn timing(&self) -> String {
        let mut t = self.times.clone();
        t.sort_unstable();
        let n = t.len().max(1);
        let pct = |q: f64| t.get(((q * n as f64).ceil() as usize).saturating_sub(1).min(n - 1)).copied().unwrap_or(0);
        let over = t.iter().filter(|&&x| x > 500).count() as f64 / n as f64 * 100.0;
        let all_ms = t.iter().sum::<u64>();
        let searched: Vec<i32> = self.depths.iter().copied().filter(|&d| d >= 0).collect();
        let ge10 = searched.iter().filter(|&&d| d >= 10).count() as f64 / searched.len().max(1) as f64 * 100.0;
        format!(
            "moves {} avg {:.0}ms p50 {}ms p90 {}ms p99 {}ms max {}ms >500ms {:.2}% depth>=10 {:.1}% avg nodes {:.0} {:.0} kn/s",
            t.len(),
            all_ms as f64 / n as f64,
            pct(0.50),
            pct(0.90),
            pct(0.99),
            t.last().copied().unwrap_or(0),
            over,
            ge10,
            self.nodes.iter().sum::<u64>() as f64 / n as f64,
            self.nodes.iter().sum::<u64>() as f64 / all_ms.max(1) as f64
        )
    }
}
