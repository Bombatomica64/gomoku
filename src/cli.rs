//! Headless modes: benchmark, self-play and the Gomocup "pbrain" protocol
//! (used to test the engine against other engines under freestyle rules).

use crate::board::*;
use crate::search::*;
use std::io::{BufRead, Write};

pub fn bench(time_ms: u64) {
    let mut params = Params::default();
    params.time_ms = time_ms;
    // A few middle-game positions reached by fixed move sequences.
    let games: [&[(usize, usize)]; 4] = [
        &[(9, 9), (10, 10), (9, 10), (10, 9), (8, 11), (11, 8)],
        &[(9, 9), (9, 10), (10, 10), (8, 8), (11, 11), (12, 12), (10, 9), (10, 11), (11, 9)],
        &[(9, 9), (10, 9), (8, 10), (10, 10), (10, 8), (7, 11), (8, 9), (8, 8), (11, 10), (9, 11)],
        &[
            (9, 9), (10, 8), (8, 10), (7, 11), (10, 10), (11, 11), (9, 10), (9, 11), (8, 9), (7, 8),
            (10, 9), (11, 9), (8, 11), (8, 12),
        ],
    ];
    let mut total_ms = 0;
    let mut total_depth = 0;
    for (i, g) in games.iter().enumerate() {
        let mut b = Board::new(Rules::SUBJECT);
        for &(x, y) in g.iter() {
            b.make(pos(x, y));
        }
        let mut s = Searcher::new(b, params.clone());
        let r = s.search(|_| {});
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
    println!(
        "avg time {} ms, avg depth {:.1}",
        total_ms / games.len() as u64,
        total_depth as f64 / games.len() as f64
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

/// Gomocup protocol (freestyle rules, 0-based "x,y" coordinates).
pub fn pbrain(rules: Rules) {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let mut params = Params::default();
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
