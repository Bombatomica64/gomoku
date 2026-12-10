//! Referee for one game between two external engines that speak the Gomocup
//! ("pbrain") protocol, under any `Rules` (normally the subject rules). Our
//! `Board` decides legality (double-three), captures, the endgame-capture rule
//! and the result, so an opponent only has to track the position itself.
//!
//! The opening is sent with `BOARD` to each engine on its first move; after
//! that every move goes with `TURN x,y`. `BOARD` lists stones, not captures,
//! so openings must not let the first reply capture (`tools/ladder` checks).

use crate::board::{pos, xy, Board, Pos, Rules, Status, WinKind, BLACK, N};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

enum Reply {
    Move(usize, usize, u64),
    Timeout,
    Died,
}

impl Engine {
    fn spawn(cmd: &str, cwd: Option<&str>) -> std::io::Result<Engine> {
        let mut c = Command::new("sh");
        c.arg("-c").arg(format!("exec {cmd}")).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        if let Some(d) = cwd.filter(|d| !d.is_empty()) {
            c.current_dir(d);
        }
        let mut child = c.spawn()?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(Engine { child, stdin, lines })
    }

    fn send(&mut self, s: &str) {
        let _ = writeln!(self.stdin, "{s}");
        let _ = self.stdin.flush();
    }

    /// Waits for a line accepted by `f`, skipping MESSAGE/DEBUG chatter.
    fn wait_for<T>(&mut self, limit: Duration, mut f: impl FnMut(&str) -> Option<T>) -> Result<T, Reply> {
        let deadline = Instant::now() + limit;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    if let Some(v) = f(line.trim()) {
                        return Ok(v);
                    }
                }
                Err(RecvTimeoutError::Timeout) => return Err(Reply::Timeout),
                Err(RecvTimeoutError::Disconnected) => return Err(Reply::Died),
            }
        }
    }

    fn read_move(&mut self, limit: Duration) -> Reply {
        let t0 = Instant::now();
        let r = self.wait_for(limit, |l| {
            let v: Vec<&str> = l.split(',').map(str::trim).collect();
            match v.as_slice() {
                [a, b] => Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)),
                _ => None,
            }
        });
        match r {
            Ok((x, y)) => Reply::Move(x, y, t0.elapsed().as_millis() as u64),
            Err(e) => e,
        }
    }

    fn close(mut self) {
        self.send("END");
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(500) {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Config<'a> {
    pub cmds: [&'a str; 2],
    pub cwds: [Option<&'a str>; 2],
    pub opening: Vec<Pos>,
    pub time_ms: u64,
    /// A move slower than this loses the game.
    pub forfeit_ms: u64,
    pub rules: Rules,
    /// Accept a move that our double-three rule forbids only because one of
    /// its "free threes" is already a four (`XXX.X`): most engines allow
    /// four-three, so a strict referee would forfeit their winning moves.
    pub allow_four_three: bool,
}

/// Double-three test that ignores lines which are already fours.
fn double_three_without_fours(board: &Board, s: Pos, player: u8) -> bool {
    let t = crate::pattern::tables();
    let threes = (0..4)
        .filter(|&d| {
            let k = board.key(s, d) as usize;
            t.free_three[player as usize][k] && t.pattern[player as usize][k] < crate::pattern::B4
        })
        .count();
    threes >= 2 && !board.captures_at(s, player)
}

/// Parses "9,9 10,10 8,9" (0-based x,y) into positions.
pub fn parse_moves(s: &str) -> Option<Vec<Pos>> {
    s.split([' ', ';']).filter(|t| !t.is_empty()).map(|t| {
        let (a, b) = t.split_once(',')?;
        let (x, y) = (a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?);
        (x < N && y < N).then(|| pos(x, y))
    }).collect()
}

/// Plays one game and prints a single result line:
/// `result=B|W|D reason=... plies=N ms_b=avg/max ms_w=avg/max moves=x,y;...`
pub fn run(cfg: &Config) -> i32 {
    let mut board = Board::new(cfg.rules);
    for &m in &cfg.opening {
        if !board.is_legal(m, board.side) || board.make(m) != Status::Ongoing {
            println!("result=? reason=bad-opening");
            return 2;
        }
    }
    let mut engines: Vec<Engine> = Vec::new();
    for i in 0..2 {
        match Engine::spawn(cfg.cmds[i], cfg.cwds[i]) {
            Ok(e) => engines.push(e),
            Err(e) => {
                println!("result=? reason=spawn-{}:{e}", if i == 0 { "black" } else { "white" });
                return 2;
            }
        }
    }
    let side_name = |s: u8| if s == BLACK { "B" } else { "W" };
    // Handshake. A slow start (Python, loading weights) is not the engine's move time.
    for (i, e) in engines.iter_mut().enumerate() {
        e.send(&format!("START {N}"));
        let ok = e.wait_for(Duration::from_secs(60), |l| l.to_uppercase().starts_with("OK").then_some(()));
        if ok.is_err() {
            println!("result={} reason=no-start-{}", side_name(1 - i as u8), side_name(i as u8));
            for e in engines {
                e.close();
            }
            return 0;
        }
        e.send(&format!("INFO timeout_turn {}", cfg.time_ms));
        e.send("INFO timeout_match 1000000000");
        e.send("INFO max_memory 0");
        e.send("INFO rule 0");
    }
    let mut started = [false, false];
    let mut four_threes = 0;
    let mut times: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
    let limit = Duration::from_millis(cfg.forfeit_ms);
    let (result, reason) = loop {
        let side = board.side;
        let e = &mut engines[side as usize];
        if !started[side as usize] {
            started[side as usize] = true;
            e.send("BOARD");
            // Stones as they stand, in move order where possible: 1 = own, 2 = opponent.
            let mut sent = std::collections::HashSet::new();
            for p in board.history() {
                if board.at(p) != 0 && sent.insert(p) {
                    let (x, y) = xy(p);
                    let own = if board.at(p) == crate::board::stone(side) { 1 } else { 2 };
                    e.send(&format!("{x},{y},{own}"));
                }
            }
            e.send("DONE");
        } else {
            let (x, y) = xy(board.last_move().unwrap());
            e.send(&format!("TURN {x},{y}"));
        }
        let (x, y, ms) = match e.read_move(limit) {
            Reply::Move(x, y, ms) => (x, y, ms),
            Reply::Timeout => break (Some(1 - side), "timeout".to_string()),
            Reply::Died => break (Some(1 - side), "crash".to_string()),
        };
        times[side as usize].push(ms);
        let four_three = cfg.allow_four_three
            && x < N
            && y < N
            && board.at(pos(x, y)) == 0
            && board.opening_allows(pos(x, y))
            && board.is_double_three(pos(x, y), side)
            && !double_three_without_fours(&board, pos(x, y), side);
        if four_three {
            four_threes += 1;
        }
        if x >= N || y >= N || (!board.is_legal(pos(x, y), side) && !four_three) {
            let why = if x < N && y < N && board.at(pos(x, y)) == 0 { "forbidden" } else { "occupied" };
            break (Some(1 - side), format!("illegal-{why}-{x},{y}"));
        }
        match board.make(pos(x, y)) {
            Status::Ongoing => {}
            Status::Win(p, WinKind::Five) => break (Some(p), "five".to_string()),
            Status::Win(p, WinKind::Capture) => break (Some(p), "capture".to_string()),
            Status::Draw => break (None, "full".to_string()),
        }
    };
    for e in engines {
        e.close();
    }
    let stat = |t: &[u64]| {
        let avg = t.iter().sum::<u64>() as f64 / t.len().max(1) as f64;
        format!("{:.0}/{}", avg, t.iter().max().unwrap_or(&0))
    };
    let moves: Vec<String> = board.history().iter().map(|&p| {
        let (x, y) = xy(p);
        format!("{x},{y}")
    }).collect();
    println!(
        "result={} reason={} plies={} four_threes={} ms_b={} ms_w={} moves={}",
        result.map_or("D", side_name),
        reason,
        board.ply(),
        four_threes,
        stat(&times[0]),
        stat(&times[1]),
        moves.join(";")
    );
    0
}

/// `count` distinct random openings (up to symmetry) of 3 to 7 stones in the
/// 9x9 centre, as `--arena` builds them, keeping only those where no capture
/// happened and the side to move cannot capture (see the module note on `BOARD`).
pub fn openings(count: usize, rules: Rules, seed: u64) -> Vec<Vec<Pos>> {
    let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    };
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut caps = Vec::new();
    while out.len() < count {
        let mut b = Board::new(rules);
        let n = 3 + (rnd() % 5) as usize;
        let mut ok = true;
        for i in 0..n {
            let p = if i == 0 { pos(9, 9) } else { pos(5 + (rnd() % 9) as usize, 5 + (rnd() % 9) as usize) };
            if !b.is_legal(p, b.side) || b.make(p) != Status::Ongoing || !b.last_captures().is_empty() {
                ok = false;
                break;
            }
        }
        caps.clear();
        b.capture_moves(b.side, &mut caps);
        if ok && caps.is_empty() && seen.insert(crate::tune::opening_key(&b.history())) {
            out.push(b.history());
        }
    }
    out
}

/// Prints openings for `tools/ladder`, one per line as "x,y x,y ...".
/// Text of an opening: `x,y x,y ...`.
pub fn opening_str(o: &[Pos]) -> String {
    o.iter().map(|&p| {
        let (x, y) = xy(p);
        format!("{x},{y}")
    }).collect::<Vec<_>>().join(" ")
}

/// Reads an opening book: one opening per line (`x,y x,y ...`), anything
/// after `#` ignored, blank lines skipped.
pub fn load_book(path: &str) -> Result<Vec<Vec<Pos>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        out.push(parse_moves(line).ok_or_else(|| format!("{path}:{}: bad opening", i + 1))?);
    }
    Ok(out)
}

/// Positions for a midgame book: from each game of `paths` (`--gendata`
/// format), one position at a random ply in `plies`, reached by the game's
/// own moves, with no five on the board or to complete, no five pending and
/// no capture win available. With `min_caps` > 0, only positions where both
/// sides have captured at least that many pairs. At most `count` positions.
pub fn positions_from_games(paths: &[String], count: usize, plies: (usize, usize), min_caps: u8, seed: u64) -> Vec<Vec<Pos>> {
    let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    };
    let mut out = Vec::new();
    let mut caps = Vec::new();
    for path in paths {
        let Ok(text) = std::fs::read_to_string(path) else {
            eprintln!("cannot open {path}");
            continue;
        };
        for line in text.lines() {
            if out.len() >= count {
                return out;
            }
            let moves: Vec<Pos> =
                line.split_whitespace().skip(1).filter_map(|v| v.split('/').next()?.parse().ok()).collect();
            let mut b = Board::new(Rules::SUBJECT);
            let mut eligible = Vec::new();
            for (i, &m) in moves.iter().enumerate() {
                if i >= plies.0 && i <= plies.1 {
                    let (me, op) = (b.side as usize, 1 - b.side as usize);
                    caps.clear();
                    b.capture_moves(b.side, &mut caps);
                    let quiet = b.pending == 0
                        && b.five_set[me].is_empty()
                        && b.five_set[op].is_empty()
                        && !(b.captures[me] >= 4 && !caps.is_empty());
                    if quiet && b.captures[0] >= min_caps && b.captures[1] >= min_caps {
                        eligible.push(i);
                    }
                }
                if i >= plies.1 || b.make(m) != Status::Ongoing {
                    break;
                }
            }
            if !eligible.is_empty() {
                let i = eligible[(rnd() % eligible.len() as u64) as usize];
                out.push(moves[..i].to_vec());
            }
        }
    }
    out
}

/// `--makebook`: a balanced book. Scores the candidate positions `ops`
/// (random openings from [`openings`], or midgame positions from
/// [`positions_from_games`]) with a search of `spec` (e.g. a fixed node
/// budget, one thread), from the side to move's point of view, and prints, in
/// order, the first `count` whose |score| is at most `band`, each followed by
/// `# score caps=<Black pairs>/<White pairs>`. A histogram of all scores goes
/// to stderr.
pub fn make_book(count: usize, ops: Vec<Vec<Pos>>, rules: Rules, what: &str, spec: &str, jobs: usize, band: i32) {
    use crate::search::{Params, Searcher};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let mut params = Params { tt_bits: 20, time_ms: 100_000, hard_ms: 0, threads: 1, ..Params::default() };
    if let Err(e) = params.apply(spec) {
        eprintln!("{e}");
        return;
    }
    let candidates = ops.len();
    let scores = Mutex::new(vec![None::<i32>; ops.len()]);
    let caps = Mutex::new(vec![[0u8; 2]; ops.len()]);
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..jobs.max(1) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= ops.len() {
                    break;
                }
                let mut b = Board::new(rules);
                for &m in &ops[i] {
                    b.make(m);
                }
                caps.lock().unwrap()[i] = b.captures;
                let mut s = Searcher::new(b, params.clone());
                let r = s.search(|_| {});
                scores.lock().unwrap()[i] = Some(r.score);
                if (i + 1) % 100 == 0 {
                    eprintln!("{} / {}", i + 1, ops.len());
                }
            });
        }
    });
    let scores: Vec<i32> = scores.into_inner().unwrap().into_iter().map(|s| s.unwrap_or(i32::MAX)).collect();
    let edges = [100, 250, 500, 1000, 2000, 4000, 8000, i32::MAX];
    let mut hist = [0usize; 8];
    for &v in &scores {
        hist[edges.iter().position(|&e| v.abs() <= e).unwrap_or(7)] += 1;
    }
    eprintln!("|score| <= {:?}: {:?} of {}", edges, hist, scores.len());
    let mut kept = 0;
    let caps = caps.into_inner().unwrap();
    println!("# balanced book: up to {count} of {candidates} {what} with |score| <= {band}, search \"{spec}\"");
    for ((o, &v), c) in ops.iter().zip(&scores).zip(&caps) {
        if kept < count && v.abs() <= band {
            println!("{}  # {v} caps={}/{}", opening_str(o), c[0], c[1]);
            kept += 1;
        }
    }
    eprintln!("kept {kept}");
}

pub fn print_openings(count: usize, rules: Rules, seed: u64) {
    for o in openings(count, rules, seed) {
        println!("{}", opening_str(&o));
    }
}
