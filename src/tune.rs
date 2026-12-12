//! Fitting the evaluation weights to game results ("Texel tuning").
//!
//! The static evaluation is linear in its weights: it counts line patterns,
//! pattern combinations, captured pairs and capture threats for both sides,
//! and multiplies each count by a weight. So for every position we can write
//! the evaluation as `features · weights`, and fit the weights by logistic
//! regression: the predicted probability that the side to move wins is
//! `sigmoid(eval / K)`, and we minimise the squared error against the real
//! outcome of the game the position came from.
//!
//! `gendata` plays self-play games and saves them; `tune` replays them,
//! extracts the features of every quiet position and runs the regression.

use crate::board::*;
use crate::pattern::*;
use crate::search::*;
use std::io::{BufRead, Write};

/// Number of tuned weights.
pub const NF: usize = 32;
const F_PAT: usize = 0; // pat[1..=9]
const F_P4: usize = 9; // p4[1..=12]
const F_CAPW: usize = 21; // cap_w[1..=4]
const F_CAPT: usize = 25; // cap_threat[0..=4]
const F_TEMPO: usize = 30;
const F_TEMPO_F4: usize = 31;

/// Parameter name of each feature, in `Params::apply` syntax.
pub fn feature_names() -> Vec<String> {
    let mut v = Vec::with_capacity(NF);
    v.extend((1..=9).map(|i| format!("pat.{i}")));
    v.extend((1..=12).map(|i| format!("p4.{i}")));
    v.extend((1..=4).map(|i| format!("cap_w.{i}")));
    v.extend((0..=4).map(|i| format!("cap_threat.{i}")));
    v.push("tempo".into());
    v.push("tempo_f4".into());
    v
}

/// Human-readable label of each feature.
pub fn feature_labels() -> Vec<String> {
    let mut v = Vec::with_capacity(NF);
    v.extend((1..=9).map(|i| format!("pattern {}", PAT_NAMES[i])));
    v.extend((1..=12).map(|i| format!("combo {}", P4_NAMES[i])));
    v.extend((1..=4).map(|i| format!("{i} pairs captured")));
    v.extend((0..=4).map(|i| format!("capture threat at {i} pairs")));
    v.push("side to move".into());
    v.push("open four next move".into());
    v
}

pub fn weights_of(p: &Params) -> [f64; NF] {
    let mut w = [0.0; NF];
    for i in 1..=9 {
        w[F_PAT + i - 1] = p.cell.pat[i] as f64;
    }
    for i in 1..=12 {
        w[F_P4 + i - 1] = p.cell.p4[i] as f64;
    }
    for i in 1..=4 {
        w[F_CAPW + i - 1] = p.cap_w[i] as f64;
    }
    for i in 0..=4 {
        w[F_CAPT + i] = p.cap_threat[i] as f64;
    }
    w[F_TEMPO] = p.tempo as f64;
    w[F_TEMPO_F4] = p.tempo_f4 as f64;
    w
}

pub fn spec_of(w: &[f64; NF]) -> String {
    feature_names()
        .iter()
        .zip(w.iter())
        .map(|(n, v)| format!("{n}={}", v.round() as i64))
        .collect::<Vec<_>>()
        .join(",")
}

/// Positions where the static evaluation is meaningful: nobody can complete a
/// five, the side to move cannot win by capture right now, and no five is
/// waiting to be broken. (An opponent threatening its 5th capture is kept: the
/// quiescence search does not resolve that case, so the evaluation sees it.)
pub fn is_quiet(s: &Searcher) -> bool {
    let b = &s.board;
    let me = b.side as usize;
    let op = 1 - me;
    if b.pending != 0 || !b.five_set[me].is_empty() || !b.five_set[op].is_empty() {
        return false;
    }
    if b.captures[me] >= 5 || b.captures[op] >= 5 {
        return false;
    }
    let (mc, _) = s.count_capture_moves();
    !(b.captures[me] == 4 && mc > 0)
}

/// Identifier of a game's opening (the moves played before the engine took
/// over), the same for all 8 symmetric versions of it. Used to keep games that
/// share an opening on the same side of the train/validation split.
pub fn opening_key(opening: &[Pos]) -> u32 {
    let xy: Vec<(i32, i32)> =
        opening.iter().map(|&m| ((m as usize % W - PAD) as i32, (m as usize / W - PAD) as i32)).collect();
    let m = N as i32 - 1;
    let syms: [fn(i32, i32, i32) -> (i32, i32); 8] = [
        |x, y, _| (x, y),
        |x, y, m| (m - x, y),
        |x, y, m| (x, m - y),
        |x, y, m| (m - x, m - y),
        |x, y, _| (y, x),
        |x, y, m| (m - y, x),
        |x, y, m| (y, m - x),
        |x, y, m| (m - y, m - x),
    ];
    syms.iter()
        .map(|f| {
            // Stones of each colour as a sorted set: move order does not matter.
            let mut v: Vec<(usize, i32, i32)> =
                xy.iter().enumerate().map(|(i, &(x, y))| { let (a, b) = f(x, y, m); (i % 2, a, b) }).collect();
            v.sort_unstable();
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for (c, a, b) in v {
                for byte in [c as u8, a as u8, b as u8] {
                    h = (h ^ byte as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
            (h ^ (h >> 32)) as u32
        })
        .min()
        .unwrap_or(0)
}

/// Features of the position from the side to move's point of view, so that
/// `features · weights` equals the quiescence stand-pat score (static eval plus
/// the open-four tempo bonus).
pub fn features(s: &Searcher) -> [f32; NF] {
    let b = &s.board;
    let me = b.side as usize;
    let op = 1 - me;
    let mut f = [0f32; NF];
    for y in 0..N {
        for x in 0..N {
            let c = pos(x, y) as usize;
            if b.cells[c] != EMPTY {
                continue;
            }
            for (p, sign) in [(me, 1.0), (op, -1.0)] {
                for d in 0..4 {
                    let pt = b.pat_at(p, c, d) as usize;
                    if pt > 0 {
                        f[F_PAT + pt - 1] += sign;
                    }
                }
                let code = b.p4[p][c] as usize;
                if code > 0 {
                    f[F_P4 + code - 1] += sign;
                }
            }
        }
    }
    if b.rules.captures {
        let (cm, co) = (b.captures[me] as usize, b.captures[op] as usize);
        if (1..=4).contains(&cm) {
            f[F_CAPW + cm - 1] += 1.0;
        }
        if (1..=4).contains(&co) {
            f[F_CAPW + co - 1] -= 1.0;
        }
        let (mc, oc) = s.count_capture_moves();
        if cm <= 4 {
            f[F_CAPT + cm] += 1.5 * mc as f32;
        }
        if co <= 4 {
            f[F_CAPT + co] -= oc as f32;
        }
    }
    f[F_TEMPO] = 1.0;
    if b.p4count[me][P4_F4 as usize] > 0 {
        f[F_TEMPO_F4] = 1.0;
    } else if b.p4count[me][P4_B4_F3 as usize] > 0 {
        f[F_TEMPO_F4] = 0.5;
    }
    f
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Play `games` self-play games (subject rules) and append them to `out`, one
/// per line: the result for Black (`1`, `0` or `0.5`) followed by the moves,
/// each as `pos/score` where `score` is the search score for the side that
/// played it (opening moves have no score).
pub fn gendata(games: usize, time_ms: u64, jobs: usize, seed: u64, spec: &str, out: &str) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    let mut params = Params::default();
    params.time_ms = time_ms;
    params.tt_bits = 16;
    if let Err(e) = params.apply(spec) {
        eprintln!("{e}");
        return;
    }
    let file = match std::fs::OpenOptions::new().create(true).append(true).open(out) {
        Ok(f) => Arc::new(Mutex::new(std::io::BufWriter::new(f))),
        Err(e) => {
            eprintln!("cannot open {out}: {e}");
            return;
        }
    };
    let next = Arc::new(AtomicUsize::new(0));
    let start = std::time::Instant::now();
    let handles: Vec<_> = (0..jobs.max(1))
        .map(|_| {
            let (next, file, params) = (next.clone(), file.clone(), params.clone());
            std::thread::spawn(move || {
                let mut s = Searcher::new(Board::new(Rules::SUBJECT), params);
                loop {
                    let gi = next.fetch_add(1, Ordering::SeqCst);
                    if gi >= games {
                        break;
                    }
                    let mut rng = Rng((seed ^ (gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1);
                    for _ in 0..4 {
                        rng.next();
                    }
                    // Random opening: 3 to 7 stones in the 9x9 centre square (fewer
                    // stones give too few distinct openings, and the engine plays
                    // almost deterministically from each).
                    let mut b = Board::new(Rules::SUBJECT);
                    let n = 3 + (rng.next() % 5) as usize;
                    let mut tries = 0;
                    while b.ply() < n && tries < 100 {
                        tries += 1;
                        let p = if b.ply() == 0 {
                            pos(9, 9)
                        } else {
                            pos(5 + (rng.next() % 9) as usize, 5 + (rng.next() % 9) as usize)
                        };
                        if b.at(p) == EMPTY && b.is_legal(p, b.side) && b.make(p) != Status::Ongoing {
                            b.unmake();
                        }
                    }
                    s.clear();
                    // Search score of each move from the mover's point of view (none for the opening).
                    let mut scores: Vec<Option<i32>> = vec![None; b.ply()];
                    let status = loop {
                        s.set_board(&b);
                        let r = s.search(|_| {});
                        if r.best == NO_POS || !b.is_legal(r.best, b.side) {
                            break Status::Win(1 - b.side, WinKind::Five);
                        }
                        scores.push(Some(r.score));
                        let st = b.make(r.best);
                        if st != Status::Ongoing {
                            break st;
                        }
                    };
                    let result = match status {
                        Status::Win(BLACK, _) => "1",
                        Status::Win(_, _) => "0",
                        _ => "0.5",
                    };
                    let moves: Vec<String> = b
                        .history()
                        .iter()
                        .zip(scores.iter())
                        .map(|(m, sc)| match sc {
                            Some(v) => format!("{m}/{v}"),
                            None => m.to_string(),
                        })
                        .collect();
                    let mut f = file.lock().unwrap();
                    let _ = writeln!(f, "{result} {}", moves.join(" "));
                    let _ = f.flush();
                    if gi % 50 == 0 {
                        eprintln!("game {gi} ({} moves, {result}) after {:.0}s", b.ply(), start.elapsed().as_secs_f64());
                    }
                }
            })
        })
        .collect();
    for h in handles {
        let _ = h.join();
    }
}

/// Size of one record written by `dump_nn`.
pub const NN_RECORD: usize = 361 + 2 + 4 + 1 + 4;
/// With `policy`, records also carry the move played (u16 LE, y * 19 + x) and
/// whether the position is quiet (u8).
pub const TF_RECORD: usize = NN_RECORD + 3;
/// KataGo-aux transformer v2 record (384 bytes): NN_RECORD (372) + mv (u16) +
/// opp_mv (u16) + last1 (u16) + last2 (u16) + margin (i8) + remaining (u16) + flags (u8).
pub const TF2_RECORD: usize = NN_RECORD + 12;

/// Export the quiet positions of the games in `paths` for network training.
/// Each record: 361 cells from the side to move's view (0 empty, 1 own,
/// 2 opponent, row-major y then x), own and opponent captured pairs (u8),
/// search score for the side to move (i32 LE), game result for the side to
/// move (u8: 0 loss, 1 draw, 2 win) and the game's opening key (u32 LE, see
/// `opening_key`; split train/validation on it).
///
/// With `policy` (transformer training), every searched position is exported,
/// not only quiet ones, and each record ends with the move played and a quiet
/// flag (`TF_RECORD` bytes).
pub fn dump_nn(paths: &[String], out: &str, policy: bool, filter_blunders: bool) {
    let mut w = match std::fs::File::create(out) {
        Ok(f) => std::io::BufWriter::new(f),
        Err(e) => {
            eprintln!("cannot create {out}: {e}");
            return;
        }
    };
    // With a network named by GOMOKU_NN, also write its logit for each record
    // to `<out>.eval` (f32 LE), to check the trainer computes the same thing.
    let net = std::env::var_os("GOMOKU_NN").and_then(|_| crate::nn::model());
    let mut evals = net.and_then(|_| std::fs::File::create(format!("{out}.eval")).ok()).map(std::io::BufWriter::new);
    let mut s = Searcher::new(Board::new(Rules::SUBJECT), Params { tt_bits: 1, nn: net.is_some(), ..Params::default() });
    let (mut games, mut n, mut blunders) = (0u32, 0usize, 0usize);
    for path in paths {
        let Ok(f) = std::fs::File::open(path) else {
            eprintln!("cannot open {path}");
            continue;
        };
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let mut it = line.split_whitespace();
            let Some(rb) = it.next().and_then(|v| v.parse::<f32>().ok()) else { continue };
            let moves: Vec<(Pos, Option<i32>)> = it
                .filter_map(|v| {
                    let mut p = v.split('/');
                    let m = p.next()?.parse().ok()?;
                    Some((m, p.next().and_then(|x| x.parse().ok())))
                })
                .collect();
            games += 1;
            let opening: Vec<Pos> = moves.iter().take_while(|m| m.1.is_none()).map(|m| m.0).collect();
            let key = opening_key(&opening);
            let mut b = Board::new(Rules::SUBJECT);
            for (mi, &(m, score)) in moves.iter().enumerate() {
                if let (Some(score), true) = (score, b.ply() >= 4) {
                    s.set_board(&b);
                    let quiet = is_quiet(&s);
                    if quiet || policy {
                        let me = stone(b.side);
                        let mut rec = Vec::with_capacity(TF_RECORD);
                        for p in all_positions() {
                            let v = b.at(p);
                            rec.push(if v == EMPTY { 0 } else if v == me { 1 } else { 2 });
                        }
                        let (cm, co) = (b.captures[b.side as usize], b.captures[1 - b.side as usize]);
                        rec.push(cm);
                        rec.push(co);
                        rec.extend_from_slice(&score.to_le_bytes());
                        let r = if b.side == BLACK { rb } else { 1.0 - rb };
                        rec.push((r * 2.0).round() as u8);
                        rec.extend_from_slice(&key.to_le_bytes());
                        if policy {
                            let (x, y) = (m as usize % W - PAD, m as usize / W - PAD);
                            rec.extend_from_slice(&((y * N + x) as u16).to_le_bytes());
                            let blunder = if filter_blunders && score.abs() <= MATE_BOUND {
                                if let Some(&(_, Some(next_sc))) = moves.get(mi + 1) {
                                    next_sc > MATE_BOUND || -(score as i64 + next_sc as i64) < -2500
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if blunder {
                                blunders += 1;
                            }
                            rec.push((quiet as u8) | ((blunder as u8) << 1));
                        }
                        let _ = w.write_all(&rec);
                        if let (Some(ev), Some(x)) = (evals.as_mut(), s.board.nn_logit(b.side as usize)) {
                            let _ = ev.write_all(&x.to_le_bytes());
                        }
                        n += 1;
                    }
                }
                if b.make(m) != Status::Ongoing {
                    break;
                }
            }
        }
    }
    let _ = w.flush();
    if let Some(mut ev) = evals {
        let _ = ev.flush();
    }
    if filter_blunders {
        eprintln!("{games} games, {n} positions ({blunders} blunder moves masked) -> {out}");
    } else {
        eprintln!("{games} games, {n} positions -> {out}");
    }
}

/// Export rich 384-byte KataGo-auxiliary records (`TF2_RECORD`) for `tools/nn/tf_v2.py`.
/// Skips unscored random opening stones and records `mv`, `opp_mv`, `last1`, `last2`,
/// final capture `margin`, `remaining` plies, and `flags` (quiet / pending / blunder).
pub fn dump_tf2(paths: &[String], out: &str) {
    let mut w = match std::fs::File::create(out) {
        Ok(f) => std::io::BufWriter::with_capacity(1 << 20, f),
        Err(e) => {
            eprintln!("cannot create {out}: {e}");
            return;
        }
    };
    let pos_idx = |m: Pos| -> u16 {
        let (x, y) = (m as usize % W - PAD, m as usize / W - PAD);
        (y * N + x) as u16
    };
    let mut s = Searcher::new(Board::new(Rules::SUBJECT), Params { tt_bits: 1, nn: false, ..Params::default() });
    let (mut games, mut n, mut quiet_n) = (0u32, 0usize, 0usize);
    let mut pending_recs: Vec<(u8, Vec<u8>)> = Vec::with_capacity(64);
    for path in paths {
        let Ok(f) = std::fs::File::open(path) else {
            eprintln!("cannot open {path}");
            continue;
        };
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let mut it = line.split_whitespace();
            let Some(rb) = it.next().and_then(|v| v.parse::<f32>().ok()) else { continue };
            let moves: Vec<(Pos, Option<i32>)> = it
                .filter_map(|v| {
                    let mut p = v.split('/');
                    let m = p.next()?.parse().ok()?;
                    Some((m, p.next().and_then(|x| x.parse().ok())))
                })
                .collect();
            if moves.is_empty() {
                continue;
            }
            games += 1;
            let opening: Vec<Pos> = moves.iter().take_while(|m| m.1.is_none()).map(|m| m.0).collect();
            let key = opening_key(&opening);
            let mut b = Board::new(Rules::SUBJECT);
            pending_recs.clear();
            let total_plies = moves.len();
            for (mi, &(m, score)) in moves.iter().enumerate() {
                if let (Some(score), true) = (score, b.ply() >= 4) {
                    s.set_board(&b);
                    let quiet = is_quiet(&s);
                    let me = stone(b.side);
                    let mut rec = Vec::with_capacity(TF2_RECORD);
                    for p in all_positions() {
                        let v = b.at(p);
                        rec.push(if v == EMPTY { 0 } else if v == me { 1 } else { 2 });
                    }
                    let side = b.side as usize;
                    rec.push(b.captures[side]);
                    rec.push(b.captures[1 - side]);
                    rec.extend_from_slice(&score.to_le_bytes());
                    let r = if b.side == BLACK { rb } else { 1.0 - rb };
                    rec.push((r * 2.0).round() as u8);
                    rec.extend_from_slice(&key.to_le_bytes());
                    rec.extend_from_slice(&pos_idx(m).to_le_bytes());
                    let opp_mv = moves.get(mi + 1).map_or(u16::MAX, |&(om, _)| pos_idx(om));
                    rec.extend_from_slice(&opp_mv.to_le_bytes());
                    let last1 = if mi >= 1 { pos_idx(moves[mi - 1].0) } else { u16::MAX };
                    let last2 = if mi >= 2 { pos_idx(moves[mi - 2].0) } else { u16::MAX };
                    rec.extend_from_slice(&last1.to_le_bytes());
                    rec.extend_from_slice(&last2.to_le_bytes());
                    rec.push(0u8); // margin placeholder, filled after game ends
                    let rem = (total_plies - mi).min(u16::MAX as usize) as u16;
                    rec.extend_from_slice(&rem.to_le_bytes());
                    let own_pend = u8::from(b.pending == b.side + 1);
                    let opp_pend = u8::from(b.pending == (1 - b.side) + 1);
                    let blunder = if score.abs() <= MATE_BOUND {
                        moves.get(mi + 1).and_then(|&(_, ns)| ns).is_some_and(|next_sc| {
                            next_sc > MATE_BOUND || -(score as i64 + next_sc as i64) < -2500
                        })
                    } else {
                        false
                    };
                    let flags = (quiet as u8) | (own_pend << 1) | (opp_pend << 2) | ((blunder as u8) << 3);
                    rec.push(flags);
                    debug_assert_eq!(rec.len(), TF2_RECORD);
                    pending_recs.push((b.side, rec));
                    if quiet {
                        quiet_n += 1;
                    }
                }
                if b.make(m) != Status::Ongoing {
                    break;
                }
            }
            let final_caps = b.captures;
            for (side_u8, mut rec) in pending_recs.drain(..) {
                let s_idx = side_u8 as usize;
                let margin = (final_caps[s_idx] as i8 - final_caps[1 - s_idx] as i8) as u8;
                rec[NN_RECORD + 8] = margin;
                let _ = w.write_all(&rec);
                n += 1;
            }
        }
    }
    let _ = w.flush();
    eprintln!("{games} games, {n} tf2 positions ({quiet_n} quiet) -> {out}");
}

/// `--dumppol`: training data for the learned move ordering (`policy.rs`).
/// For every position of the games where a search score is recorded (the
/// engine chose the move), from ply 4, with no five on the board or to
/// complete and no capture win: the features of every legal cell near the
/// stones and which of them was played. Record: u32 opening key, u16 number
/// of candidates `n`, u16 index of the move played, then `n` times
/// `u16 keys[4], u16 combo, u8 mycap, u8 opcap, u8 thr, u8 0` (14 bytes).
pub fn dump_pol(paths: &[String], out: &str) {
    let mut w = match std::fs::File::create(out) {
        Ok(f) => std::io::BufWriter::new(f),
        Err(e) => {
            eprintln!("cannot create {out}: {e}");
            return;
        }
    };
    let (mut games, mut n, mut skipped) = (0u32, 0usize, 0usize);
    let (mut my_caps, mut op_caps, mut my_threats) = (Vec::new(), Vec::new(), Vec::new());
    for path in paths {
        let Ok(f) = std::fs::File::open(path) else {
            eprintln!("cannot open {path}");
            continue;
        };
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let mut it = line.split_whitespace();
            if it.next().and_then(|v| v.parse::<f32>().ok()).is_none() {
                continue;
            }
            let moves: Vec<(Pos, bool)> = it
                .filter_map(|v| {
                    let mut p = v.split('/');
                    let m = p.next()?.parse().ok()?;
                    Some((m, p.next().is_some()))
                })
                .collect();
            games += 1;
            let opening: Vec<Pos> = moves.iter().take_while(|m| !m.1).map(|m| m.0).collect();
            let key = opening_key(&opening);
            let mut b = Board::new(Rules::SUBJECT);
            for &(m, searched) in &moves {
                let me = b.side as usize;
                let op = 1 - me;
                let forced = b.pending != 0 || !b.five_set[me].is_empty() || !b.five_set[op].is_empty();
                if searched && b.ply() >= 4 && !forced {
                    my_caps.clear();
                    op_caps.clear();
                    my_threats.clear();
                    b.capture_scan(b.side, Some(&mut my_caps), Some(&mut my_threats));
                    b.capture_scan(1 - b.side, Some(&mut op_caps), None);
                    if !(b.captures[me] >= 4 && !my_caps.is_empty()) {
                        let mut feats = Vec::with_capacity(96);
                        let mut label = None;
                        for c in all_positions() {
                            if b.at(c) == EMPTY && b.near[c as usize] > 0 && b.is_legal(c, b.side) {
                                if c == m {
                                    label = Some(feats.len());
                                }
                                feats.push(crate::policy::features(&b, c, &my_caps, &op_caps, &my_threats));
                            }
                        }
                        match label {
                            Some(l) if feats.len() < u16::MAX as usize => {
                                let mut rec = Vec::with_capacity(12 + 14 * feats.len());
                                rec.extend_from_slice(&key.to_le_bytes());
                                rec.extend_from_slice(&(feats.len() as u16).to_le_bytes());
                                rec.extend_from_slice(&(l as u16).to_le_bytes());
                                for f in &feats {
                                    for k in f.keys {
                                        rec.extend_from_slice(&k.to_le_bytes());
                                    }
                                    rec.extend_from_slice(&f.combo.to_le_bytes());
                                    rec.extend_from_slice(&[f.mycap, f.opcap, f.thr, 0]);
                                }
                                let _ = w.write_all(&rec);
                                n += 1;
                            }
                            _ => skipped += 1,
                        }
                    }
                }
                if b.make(m) != Status::Ongoing {
                    break;
                }
            }
        }
    }
    let _ = w.flush();
    eprintln!("{games} games, {n} positions ({skipped} skipped: move not among the candidates) -> {out}");
}

/// A position ready for regression.
struct Sample {
    f: [f32; NF],
    /// Result for the side to move: 1 win, 0.5 draw, 0 loss.
    r: f32,
    /// Held out for validation.
    test: bool,
}

fn load(paths: &[String], skip_plies: usize) -> Vec<Sample> {
    let mut out = Vec::new();
    let mut s = Searcher::new(Board::new(Rules::SUBJECT), Params { tt_bits: 1, ..Params::default() });
    let mut games = 0usize;
    for path in paths {
        let f = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("cannot open {path}: {e}");
                continue;
            }
        };
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let mut it = line.split_whitespace();
            let rb: f32 = match it.next().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => continue,
            };
            let moves: Vec<(Pos, bool)> = it
                .filter_map(|v| {
                    let mut p = v.split('/');
                    Some((p.next()?.parse().ok()?, p.next().is_some()))
                })
                .collect();
            games += 1;
            let opening: Vec<Pos> = moves.iter().take_while(|m| !m.1).map(|m| m.0).collect();
            let test = opening_key(&opening) % 10 == 0;
            let mut b = Board::new(Rules::SUBJECT);
            for (i, &(m, searched)) in moves.iter().enumerate() {
                if i >= skip_plies && searched {
                    s.set_board(&b);
                    if is_quiet(&s) {
                        let r = if b.side == BLACK { rb } else { 1.0 - rb };
                        out.push(Sample { f: features(&s), r, test });
                    }
                }
                if b.make(m) != Status::Ongoing {
                    break;
                }
            }
        }
    }
    eprintln!("{games} games, {} quiet positions", out.len());
    out
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Mean squared error and its gradient over the samples (training or test set).
fn loss_grad(data: &[Sample], w: &[f64; NF], k: f64, test: bool, want_grad: bool) -> (f64, [f64; NF]) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let chunk = data.len().div_ceil(threads).max(1);
    let parts: Vec<(f64, usize, [f64; NF])> = std::thread::scope(|sc| {
        let hs: Vec<_> = data
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    let mut e = 0.0;
                    let mut n = 0usize;
                    let mut g = [0.0; NF];
                    for smp in part.iter().filter(|s| s.test == test) {
                        let mut v = 0.0;
                        for i in 0..NF {
                            v += smp.f[i] as f64 * w[i];
                        }
                        let p = sigmoid(v / k);
                        let d = p - smp.r as f64;
                        e += d * d;
                        n += 1;
                        if want_grad {
                            let c = 2.0 * d * p * (1.0 - p) / k;
                            for i in 0..NF {
                                g[i] += c * smp.f[i] as f64;
                            }
                        }
                    }
                    (e, n, g)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let n: usize = parts.iter().map(|p| p.1).sum::<usize>().max(1);
    let mut g = [0.0; NF];
    let mut e = 0.0;
    for (pe, _, pg) in &parts {
        e += pe;
        for i in 0..NF {
            g[i] += pg[i];
        }
    }
    for gi in g.iter_mut() {
        *gi /= n as f64;
    }
    (e / n as f64, g)
}

/// Fit the weights to the games in `paths`, starting from `spec` applied to
/// the defaults. Prints the fitted weights and writes them as a parameter
/// string to `out`.
pub fn tune(paths: &[String], spec: &str, iters: usize, out: &str) {
    let mut params = Params::default();
    if let Err(e) = params.apply(spec) {
        eprintln!("{e}");
        return;
    }
    let data = load(paths, 4);
    if data.is_empty() {
        return;
    }
    let w0 = weights_of(&params);
    // Features that almost never occur can't be fitted: keep them fixed.
    let mut active = [true; NF];
    for i in 0..NF {
        let nz = data.iter().filter(|s| s.f[i] != 0.0).count();
        if nz < data.len() / 1000 + 50 {
            active[i] = false;
        }
    }
    // Scale K so that the current weights give the best fit.
    let (mut lo, mut hi) = (10.0f64, 20000.0f64);
    for _ in 0..60 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if loss_grad(&data, &w0, m1, false, false).0 < loss_grad(&data, &w0, m2, false, false).0 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let k = (lo + hi) / 2.0;
    let (e_train0, _) = loss_grad(&data, &w0, k, false, false);
    let (e_test0, _) = loss_grad(&data, &w0, k, true, false);
    eprintln!("K = {k:.1}, start: train {e_train0:.6} test {e_test0:.6}");

    // Adam in weight units: each weight moves at most ~lr per step.
    let mut w = w0;
    let (mut m, mut v) = ([0.0f64; NF], [0.0f64; NF]);
    let (b1, b2, eps) = (0.9, 0.999, 1e-12);
    for t in 1..=iters {
        let lr = 2.0 * (1.0 - 0.9 * t as f64 / iters as f64);
        let (e, g) = loss_grad(&data, &w, k, false, true);
        for i in 0..NF {
            if !active[i] {
                continue;
            }
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = m[i] / (1.0 - b1.powi(t as i32));
            let vh = v[i] / (1.0 - b2.powi(t as i32));
            w[i] -= lr * mh / (vh.sqrt() + eps);
            // Pattern and capture weights are values of good things: keep them >= 0.
            if i != F_TEMPO && w[i] < 0.0 {
                w[i] = 0.0;
            }
        }
        if t % 200 == 0 || t == iters {
            let (et, _) = loss_grad(&data, &w, k, true, false);
            eprintln!("iter {t}: train {e:.6} test {et:.6}");
        }
    }
    let (e_test, _) = loss_grad(&data, &w, k, true, false);
    println!("test loss {e_test0:.6} -> {e_test:.6}");
    for ((label, name), (a, b)) in feature_labels().iter().zip(feature_names()).zip(w0.iter().zip(w.iter())) {
        println!("{name:14} {label:30} {:7.0} -> {:7.0}", a, b);
    }
    let s = spec_of(&w);
    println!("{s}");
    if let Err(e) = std::fs::write(out, format!("{s}\n")) {
        eprintln!("cannot write {out}: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `features · weights` must reproduce the engine's evaluation exactly.
    #[test]
    fn features_match_evaluate() {
        let params = Params::default();
        let w = weights_of(&params);
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut checked = 0;
        for _ in 0..40 {
            let mut b = Board::new(Rules::SUBJECT);
            for _ in 0..60 {
                let p = pos(4 + (rng.next() % 11) as usize, 4 + (rng.next() % 11) as usize);
                if b.at(p) != EMPTY || !b.is_legal(p, b.side) {
                    continue;
                }
                if b.make(p) != Status::Ongoing {
                    break;
                }
                let mut s = Searcher::new(b.clone(), Params { tt_bits: 1, ..params.clone() });
                if !is_quiet(&s) {
                    continue;
                }
                let f = features(&s);
                let lin: f64 = f.iter().zip(w.iter()).map(|(a, b)| *a as f64 * b).sum();
                let me = b.side as usize;
                let mut want = s.evaluate();
                if b.p4count[me][P4_F4 as usize] > 0 {
                    want += params.tempo_f4;
                } else if b.p4count[me][P4_B4_F3 as usize] > 0 {
                    want += params.tempo_f4 / 2;
                }
                // evaluate() rounds 1.5 x capture threats down.
                assert!((lin - want as f64).abs() <= 1.0, "linear {lin} vs evaluate {want}\n{}", b.to_string_board());
                checked += 1;
            }
        }
        assert!(checked > 500, "only {checked} positions checked");
    }
}

#[cfg(test)]
mod opening_tests {
    use super::*;

    #[test]
    fn opening_key_is_symmetric_and_order_free() {
        let a = [pos(9, 9), pos(10, 8), pos(7, 11)];
        // Mirror x -> 18 - x, and black stones in another order.
        let b = [pos(9, 9), pos(8, 8), pos(11, 11)];
        let c = [pos(9, 9), pos(10, 8), pos(7, 12)];
        assert_eq!(opening_key(&a), opening_key(&b));
        assert_ne!(opening_key(&a), opening_key(&c));
    }
}
