//! Game controller: the state machine behind the game screen, free of GPUI.
//!
//! It owns the [`Board`], decides whose turn it is, validates human moves, starts and
//! cancels AI searches through an [`AiPort`], and applies search results only when they
//! belong to the current request (every request carries a fresh generation number).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use gomoku::board::{all_positions, pos_name, Board, Pos, Rules, Status, WinKind, BLACK, NO_POS, WHITE};
use gomoku::search::{IterInfo, SearchResult};

/// Allowed thinking times; the subject requires an average below 500 ms.
pub const TIME_CHOICES: [u64; 3] = [100, 250, 450];
pub const DEFAULT_TIME_MS: u64 = 450;
pub const MAX_TIME_MS: u64 = 480;
/// Captured pairs needed to win.
pub const CAPTURE_GOAL: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    HumanVsAi,
    AiVsHuman,
    Hotseat,
    AiVsAi,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::HumanVsAi, Mode::AiVsHuman, Mode::Hotseat, Mode::AiVsAi];

    pub fn label(self) -> &'static str {
        match self {
            Mode::HumanVsAi => "Human vs AI",
            Mode::AiVsHuman => "AI vs Human",
            Mode::Hotseat => "Hotseat",
            Mode::AiVsAi => "AI vs AI",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Mode::HumanVsAi => "You play Black and move first.",
            Mode::AiVsHuman => "The AI plays Black and opens; you play White.",
            Mode::Hotseat => "Two players share the board. Ask the AI for a hint at any time.",
            Mode::AiVsAi => "Watch the AI play both sides. Pause to inspect a position.",
        }
    }

    pub fn controller(self, player: u8) -> Controller {
        match (self, player) {
            (Mode::HumanVsAi, BLACK) | (Mode::AiVsHuman, WHITE) | (Mode::Hotseat, _) => Controller::Human,
            _ => Controller::Ai,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Controller {
    Human,
    Ai,
}

/// Optional neural networks (bonus). Off, the AI uses the handcrafted,
/// Texel-tuned evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Neural {
    /// Evaluate positions with the small learned network (`nets/small-nn.bin`).
    pub eval: bool,
    /// Order the root moves with the transformer's policy (`nets/transformer.bin`).
    pub guide: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameSettings {
    pub mode: Mode,
    pub time_ms: u64,
    pub rules: Rules,
    pub neural: Neural,
}

impl Default for GameSettings {
    fn default() -> Self {
        GameSettings { mode: Mode::HumanVsAi, time_ms: DEFAULT_TIME_MS, rules: Rules::SUBJECT, neural: Neural::default() }
    }
}

pub fn player_name(player: u8) -> &'static str {
    if player == BLACK {
        "Black"
    } else {
        "White"
    }
}

/// Why a human move was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveError {
    GameOver,
    AiToMove,
    Occupied,
    DoubleThree,
}

impl MoveError {
    pub fn message(self, at: Pos) -> String {
        let at = pos_name(at);
        match self {
            MoveError::GameOver => "The game is over. Start a new game or undo.".into(),
            MoveError::AiToMove => "Wait for the AI to play.".into(),
            MoveError::Occupied => format!("{at} is already occupied."),
            MoveError::DoubleThree => format!("{at} is forbidden: it would create two free threes."),
        }
    }
}

/// What a search was started for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// The AI plays the result.
    Move,
    /// The result is shown as a hint for the human to move.
    Suggest,
}

/// A request for the AI worker.
#[derive(Clone)]
pub struct SearchRequest {
    pub generation: u64,
    pub board: Board,
    pub time_ms: u64,
    /// First request of a new game: the worker clears its transposition table.
    pub new_game: bool,
    pub neural: Neural,
}

/// The engine seam: the real implementation is the worker thread in `ai.rs`.
pub trait AiPort {
    fn start(&mut self, request: SearchRequest);
    fn cancel(&mut self);
}

/// Unique across the whole process, so a result can never match a later game's request.
fn next_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

pub struct Thinking {
    pub generation: u64,
    pub purpose: Purpose,
    pub side: u8,
    pub started: Instant,
    pub iterations: Vec<IterInfo>,
}

/// The last completed search, for the analysis panel.
pub struct AiReport {
    pub purpose: Purpose,
    pub side: u8,
    /// Move number (1-based) the search was for.
    pub move_number: usize,
    pub elapsed_ms: u64,
    pub result: SearchResult,
}

/// Search output drawn on the board; valid only for the position it describes.
pub struct Overlay {
    /// Side to move in the analysed position.
    pub side: u8,
    /// Root candidates, best first, with their scores.
    pub candidates: Vec<(Pos, i32)>,
    /// Principal variation from the analysed position.
    pub pv: Vec<Pos>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Neutral,
    Danger,
}

pub struct Notice {
    pub text: String,
    pub tone: Tone,
    pub shown: Instant,
}

pub const NOTICE_TIME: Duration = Duration::from_millis(3500);
pub const FLASH_TIME: Duration = Duration::from_millis(1200);

/// Stones removed by the last move, briefly drawn fading out.
pub struct CaptureFlash {
    pub cells: Vec<Pos>,
    /// Owner of the removed stones.
    pub player: u8,
    pub started: Instant,
}

/// Hover feedback for an intersection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoverHint {
    Ghost(u8),
    Forbidden,
}

pub struct Game {
    settings: GameSettings,
    board: Board,
    status: Status,
    port: Box<dyn AiPort>,
    thinking: Option<Thinking>,
    report: Option<AiReport>,
    overlay: Option<Overlay>,
    suggestion: Option<Pos>,
    notice: Option<Notice>,
    flash: Option<CaptureFlash>,
    /// Engine-reported duration of each AI move, in order.
    ai_times: Vec<u64>,
    paused: bool,
    fresh: bool,
}

impl Game {
    pub fn new(settings: GameSettings, port: Box<dyn AiPort>) -> Game {
        let settings = GameSettings { time_ms: settings.time_ms.min(MAX_TIME_MS), ..settings };
        let mut game = Game {
            settings,
            board: Board::new(settings.rules),
            status: Status::Ongoing,
            port,
            thinking: None,
            report: None,
            overlay: None,
            suggestion: None,
            notice: None,
            flash: None,
            ai_times: Vec::new(),
            paused: false,
            fresh: true,
        };
        game.advance();
        game
    }

    // ----- reading -----

    pub fn settings(&self) -> GameSettings {
        self.settings
    }
    pub fn board(&self) -> &Board {
        &self.board
    }
    pub fn is_over(&self) -> bool {
        self.status != Status::Ongoing
    }
    pub fn side(&self) -> u8 {
        self.board.side
    }
    pub fn controller(&self, player: u8) -> Controller {
        self.settings.mode.controller(player)
    }
    pub fn thinking(&self) -> Option<&Thinking> {
        self.thinking.as_ref()
    }
    pub fn report(&self) -> Option<&AiReport> {
        self.report.as_ref()
    }
    pub fn overlay(&self) -> Option<&Overlay> {
        self.overlay.as_ref()
    }
    pub fn suggestion(&self) -> Option<Pos> {
        self.suggestion
    }
    pub fn paused(&self) -> bool {
        self.paused
    }
    pub fn ai_times(&self) -> &[u64] {
        &self.ai_times
    }
    pub fn move_number(&self) -> usize {
        self.board.ply() + 1
    }

    pub fn notice(&self, now: Instant) -> Option<&Notice> {
        self.notice.as_ref().filter(|n| now.duration_since(n.shown) < NOTICE_TIME)
    }

    pub fn flash(&self, now: Instant) -> Option<&CaptureFlash> {
        self.flash.as_ref().filter(|f| now.duration_since(f.started) < FLASH_TIME)
    }

    /// Whether the screen needs periodic repaints (live timer, fading effects).
    pub fn animating(&self, now: Instant) -> bool {
        self.thinking.is_some() || self.flash(now).is_some() || self.notice(now).is_some()
    }

    pub fn human_to_move(&self) -> bool {
        !self.is_over() && self.controller(self.side()) == Controller::Human
    }

    pub fn can_suggest(&self) -> bool {
        self.human_to_move() && self.thinking.is_none() && self.suggestion.is_none()
    }

    pub fn can_undo(&self) -> bool {
        self.undo_target().is_some()
    }

    pub fn hover_hint(&self, at: Pos) -> Option<HoverHint> {
        if !self.human_to_move() || self.board.at(at) != gomoku::pattern::EMPTY {
            return None;
        }
        let side = self.side();
        if self.board.is_double_three(at, side) {
            Some(HoverHint::Forbidden)
        } else {
            Some(HoverHint::Ghost(side))
        }
    }

    /// Winning five to highlight, if the game was won by alignment.
    pub fn winning_cells(&self) -> Vec<Pos> {
        match self.status {
            Status::Win(p, WinKind::Five) => self.board.five_cells(p),
            _ => Vec::new(),
        }
    }

    /// The line summarising the game state.
    pub fn headline(&self) -> String {
        match self.status {
            Status::Win(p, WinKind::Five) => format!("{} wins by five", player_name(p)),
            Status::Win(p, WinKind::Capture) => format!("{} wins by capture (10 stones)", player_name(p)),
            Status::Draw => "Draw: the board is full".into(),
            Status::Ongoing => {
                let side = self.side();
                let who = match self.controller(side) {
                    Controller::Human if self.settings.mode == Mode::Hotseat => "",
                    Controller::Human => " (you)",
                    Controller::Ai => " (AI)",
                };
                format!("{}{} to move", player_name(side), who)
            }
        }
    }

    /// "Black has five — White must break it by capture!" while such a five stands.
    pub fn pending_banner(&self) -> Option<String> {
        if self.is_over() || self.board.pending == 0 {
            return None;
        }
        let owner = self.board.pending - 1;
        Some(format!("{} has five — {} must break it by capture!", player_name(owner), player_name(1 - owner)))
    }

    // ----- commands -----

    /// A human move. Refused with a reason when it is not allowed.
    pub fn play(&mut self, at: Pos) -> Result<(), MoveError> {
        let result = self.check_human_move(at);
        match result {
            Ok(()) => self.apply_move(at, None),
            Err(e) => self.set_notice(e.message(at), Tone::Danger),
        }
        result
    }

    fn check_human_move(&self, at: Pos) -> Result<(), MoveError> {
        if self.is_over() {
            return Err(MoveError::GameOver);
        }
        if self.controller(self.side()) == Controller::Ai {
            return Err(MoveError::AiToMove);
        }
        if self.board.at(at) != gomoku::pattern::EMPTY {
            return Err(MoveError::Occupied);
        }
        if !self.board.is_legal(at, self.side()) {
            return Err(MoveError::DoubleThree);
        }
        Ok(())
    }

    /// Ask the AI for the best move of the human to move (hotseat hint).
    pub fn suggest(&mut self) -> bool {
        if !self.can_suggest() {
            return false;
        }
        self.start_search(Purpose::Suggest);
        true
    }

    /// Undo: one ply in hotseat and AI vs AI (which pauses); back to the human's previous
    /// turn against the AI.
    pub fn undo(&mut self) -> bool {
        let Some(target) = self.undo_target() else {
            return false;
        };
        self.cancel_search();
        while self.board.ply() > target {
            self.board.unmake();
        }
        self.status = Status::Ongoing;
        self.suggestion = None;
        self.overlay = None;
        self.flash = None;
        self.notice = None;
        if self.settings.mode == Mode::AiVsAi {
            self.paused = true;
        }
        self.advance();
        true
    }

    fn undo_target(&self) -> Option<usize> {
        let ply = self.board.ply();
        match self.settings.mode {
            Mode::Hotseat | Mode::AiVsAi => ply.checked_sub(1),
            Mode::HumanVsAi | Mode::AiVsHuman => {
                // Undo back to the position before the human's last move.
                let human = if self.settings.mode == Mode::HumanVsAi { BLACK } else { WHITE } as usize;
                (0..ply).rev().find(|t| t % 2 == human)
            }
        }
    }

    /// Pause or resume the AI vs AI demo.
    pub fn toggle_pause(&mut self) {
        if self.settings.mode != Mode::AiVsAi {
            return;
        }
        self.paused = !self.paused;
        if self.paused {
            self.cancel_search();
        } else {
            self.advance();
        }
    }

    /// Stop any search; called when leaving the screen.
    pub fn stop(&mut self) {
        self.cancel_search();
        self.paused = true;
    }

    // ----- AI results -----

    pub fn on_iteration(&mut self, generation: u64, info: IterInfo) {
        if let Some(t) = self.thinking.as_mut().filter(|t| t.generation == generation) {
            t.iterations.push(info);
        }
    }

    /// Apply a finished search. Returns false for a stale result (ignored).
    pub fn on_result(&mut self, generation: u64, result: SearchResult, elapsed_ms: u64) -> bool {
        if self.thinking.as_ref().map(|t| t.generation) != Some(generation) {
            return false;
        }
        let thinking = self.thinking.take().expect("checked above");
        let side = thinking.side;
        let best = if self.board.at(result.best) == gomoku::pattern::EMPTY && self.board.is_legal(result.best, side) {
            result.best
        } else {
            self.fallback_move()
        };
        let mut candidates = result.root_moves.clone();
        candidates.sort_by_key(|c| std::cmp::Reverse(c.1));
        if let Some(i) = candidates.iter().position(|c| c.0 == best) {
            let c = candidates.remove(i);
            candidates.insert(0, c);
        }
        candidates.truncate(5);
        let overlay = Overlay { side, candidates, pv: result.pv.clone() };
        self.report =
            Some(AiReport { purpose: thinking.purpose, side, move_number: self.move_number(), elapsed_ms, result });
        if best == NO_POS {
            self.set_notice("The AI found no legal move.".into(), Tone::Danger);
            return true;
        }
        match thinking.purpose {
            Purpose::Move => {
                self.ai_times.push(elapsed_ms);
                self.apply_move(best, Some(overlay));
            }
            Purpose::Suggest => {
                self.suggestion = Some(best);
                self.overlay = Some(overlay);
                self.set_notice(format!("Suggested move: {}", pos_name(best)), Tone::Neutral);
            }
        }
        true
    }

    /// The worker could not search (engine failure): keep the game going.
    pub fn on_failure(&mut self, generation: u64) {
        if self.thinking.as_ref().map(|t| t.generation) != Some(generation) {
            return;
        }
        let purpose = self.thinking.take().map(|t| t.purpose);
        self.set_notice("The AI failed to search this position.".into(), Tone::Danger);
        if purpose == Some(Purpose::Move) {
            let best = self.fallback_move();
            if best != NO_POS {
                self.apply_move(best, None);
            }
        }
    }

    // ----- internals -----

    fn apply_move(&mut self, at: Pos, overlay: Option<Overlay>) {
        // Any running search (a hint) describes the previous position.
        self.cancel_search();
        let mover = self.side();
        self.status = self.board.make(at);
        let captured = self.board.last_captures();
        self.flash = (!captured.is_empty()).then(|| CaptureFlash {
            cells: captured,
            player: 1 - mover,
            started: Instant::now(),
        });
        self.suggestion = None;
        self.overlay = overlay;
        if self.controller(mover) == Controller::Human {
            self.notice = None;
        }
        self.advance();
    }

    /// Start the AI if it is its turn.
    fn advance(&mut self) {
        if !self.is_over() && !self.paused && self.thinking.is_none() && self.controller(self.side()) == Controller::Ai
        {
            self.start_search(Purpose::Move);
        }
    }

    fn start_search(&mut self, purpose: Purpose) {
        let generation = next_generation();
        self.thinking =
            Some(Thinking { generation, purpose, side: self.side(), started: Instant::now(), iterations: Vec::new() });
        self.port.start(SearchRequest {
            generation,
            board: self.board.clone(),
            time_ms: self.settings.time_ms,
            new_game: std::mem::take(&mut self.fresh),
            neural: self.settings.neural,
        });
    }

    fn cancel_search(&mut self) {
        if self.thinking.take().is_some() {
            self.port.cancel();
        }
    }

    fn set_notice(&mut self, text: String, tone: Tone) {
        self.notice = Some(Notice { text, tone, shown: Instant::now() });
    }

    /// A legal move near the action, used only if the engine misbehaves.
    fn fallback_move(&self) -> Pos {
        let side = self.side();
        let legal = |p: &Pos| self.board.at(*p) == gomoku::pattern::EMPTY && self.board.is_legal(*p, side);
        all_positions().filter(legal).max_by_key(|&p| self.board.near[p as usize]).unwrap_or(NO_POS)
    }
}

impl Drop for Game {
    fn drop(&mut self) {
        self.cancel_search();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gomoku::board::pos;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Log {
        started: Vec<SearchRequest>,
        cancels: usize,
    }

    struct FakePort(Rc<RefCell<Log>>);

    impl AiPort for FakePort {
        fn start(&mut self, request: SearchRequest) {
            self.0.borrow_mut().started.push(request);
        }
        fn cancel(&mut self) {
            self.0.borrow_mut().cancels += 1;
        }
    }

    fn game(mode: Mode) -> (Game, Rc<RefCell<Log>>) {
        let log = Rc::new(RefCell::new(Log::default()));
        let settings = GameSettings { mode, ..GameSettings::default() };
        (Game::new(settings, Box::new(FakePort(log.clone()))), log)
    }

    fn result(best: Pos) -> SearchResult {
        SearchResult { best, pv: vec![best], root_moves: vec![(best, 10)], ..SearchResult::default() }
    }

    fn last_generation(log: &Rc<RefCell<Log>>) -> u64 {
        log.borrow().started.last().expect("a search was started").generation
    }

    #[test]
    fn human_vs_ai_alternates_and_ai_starts_after_human_move() {
        let (mut g, log) = game(Mode::HumanVsAi);
        assert!(log.borrow().started.is_empty(), "human opens");
        g.play(pos(9, 9)).unwrap();
        assert_eq!(log.borrow().started.len(), 1);
        assert!(log.borrow().started[0].new_game);
        assert_eq!(g.play(pos(3, 3)), Err(MoveError::AiToMove));
        let gen = last_generation(&log);
        assert!(g.on_result(gen, result(pos(10, 10)), 120));
        assert_eq!(g.board().ply(), 2);
        assert_eq!(g.ai_times(), &[120]);
        assert!(g.thinking().is_none());
        assert!(g.human_to_move());
    }

    #[test]
    fn ai_opens_in_ai_vs_human() {
        let (g, log) = game(Mode::AiVsHuman);
        assert_eq!(log.borrow().started.len(), 1);
        assert!(g.thinking().is_some());
        assert!(!g.human_to_move());
    }

    #[test]
    fn stale_results_are_ignored() {
        let (mut g, log) = game(Mode::HumanVsAi);
        g.play(pos(9, 9)).unwrap();
        let old = last_generation(&log);
        assert!(g.undo());
        assert_eq!(log.borrow().cancels, 1);
        assert_eq!(g.board().ply(), 0);
        assert!(!g.on_result(old, result(pos(10, 10)), 100));
        assert_eq!(g.board().ply(), 0);
        g.on_iteration(old, IterInfo::default());
        assert!(g.thinking().is_none());
    }

    #[test]
    fn occupied_and_double_three_are_refused_with_reason() {
        let (mut g, _) = game(Mode::Hotseat);
        g.play(pos(9, 9)).unwrap();
        assert_eq!(g.play(pos(9, 9)), Err(MoveError::Occupied));
        assert!(g.notice(Instant::now()).unwrap().text.contains("occupied"));

        let (mut g, _) = game(Mode::Hotseat);
        // Black: (5,7) (6,7) and (7,5) (7,6); playing (7,7) makes two free threes.
        for (b, w) in [((5, 7), (0, 0)), ((6, 7), (18, 0)), ((7, 5), (0, 18)), ((7, 6), (18, 18))] {
            g.play(pos(b.0, b.1)).unwrap();
            g.play(pos(w.0, w.1)).unwrap();
        }
        assert_eq!(g.hover_hint(pos(7, 7)), Some(HoverHint::Forbidden));
        assert_eq!(g.play(pos(7, 7)), Err(MoveError::DoubleThree));
        assert!(g.notice(Instant::now()).unwrap().text.contains("free threes"));
        assert_eq!(g.hover_hint(pos(9, 9)), Some(HoverHint::Ghost(BLACK)));
    }

    #[test]
    fn freestyle_allows_double_three() {
        let log = Rc::new(RefCell::new(Log::default()));
        let settings = GameSettings { mode: Mode::Hotseat, rules: Rules::FREESTYLE, ..GameSettings::default() };
        let mut g = Game::new(settings, Box::new(FakePort(log)));
        for (b, w) in [((5, 7), (0, 0)), ((6, 7), (18, 0)), ((7, 5), (0, 18)), ((7, 6), (18, 18))] {
            g.play(pos(b.0, b.1)).unwrap();
            g.play(pos(w.0, w.1)).unwrap();
        }
        assert!(g.play(pos(7, 7)).is_ok());
    }

    #[test]
    fn undo_against_ai_returns_to_human_turn() {
        let (mut g, log) = game(Mode::HumanVsAi);
        g.play(pos(9, 9)).unwrap();
        g.on_result(last_generation(&log), result(pos(10, 10)), 50);
        g.play(pos(8, 8)).unwrap();
        // AI is thinking about its second move: undo cancels it and removes the human move.
        assert!(g.thinking().is_some());
        assert!(g.undo());
        assert_eq!(g.board().ply(), 2);
        assert!(g.human_to_move());
        assert!(g.thinking().is_none());
        // Undo again removes AI reply and human move.
        assert!(g.undo());
        assert_eq!(g.board().ply(), 0);
        assert!(!g.can_undo());
        assert!(!g.undo());
    }

    #[test]
    fn undo_in_ai_vs_human_never_hands_the_turn_back_to_the_ai_alone() {
        let (mut g, log) = game(Mode::AiVsHuman);
        g.on_result(last_generation(&log), result(pos(9, 9)), 50);
        // Only the AI has played: nothing of the human's to undo.
        assert!(!g.can_undo());
        g.play(pos(8, 8)).unwrap();
        g.on_result(last_generation(&log), result(pos(10, 10)), 50);
        assert!(g.undo());
        assert_eq!(g.board().ply(), 1);
        assert!(g.human_to_move());
    }

    #[test]
    fn suggestion_in_hotseat() {
        let (mut g, log) = game(Mode::Hotseat);
        g.play(pos(9, 9)).unwrap();
        assert!(g.can_suggest());
        assert!(g.suggest());
        assert!(!g.suggest(), "one search at a time");
        let gen = last_generation(&log);
        assert!(g.on_result(gen, result(pos(10, 10)), 80));
        assert_eq!(g.suggestion(), Some(pos(10, 10)));
        assert_eq!(g.board().ply(), 1, "a suggestion is not played");
        assert!(g.ai_times().is_empty());
        g.play(pos(10, 10)).unwrap();
        assert_eq!(g.suggestion(), None);
    }

    #[test]
    fn playing_during_a_hint_cancels_it() {
        let (mut g, log) = game(Mode::Hotseat);
        g.suggest();
        let gen = last_generation(&log);
        g.play(pos(9, 9)).unwrap();
        assert_eq!(log.borrow().cancels, 1);
        assert!(!g.on_result(gen, result(pos(10, 10)), 80));
        assert_eq!(g.board().ply(), 1);
    }

    #[test]
    fn ai_vs_ai_runs_until_paused() {
        let (mut g, log) = game(Mode::AiVsAi);
        for i in 0..4 {
            let gen = last_generation(&log);
            assert!(g.on_result(gen, result(pos(i, 0)), 10));
        }
        assert_eq!(g.board().ply(), 4);
        assert_eq!(log.borrow().started.len(), 5);
        g.toggle_pause();
        assert!(g.paused());
        assert!(g.thinking().is_none());
        g.toggle_pause();
        assert_eq!(log.borrow().started.len(), 6);
        assert!(g.undo());
        assert!(g.paused());
        assert_eq!(g.board().ply(), 3);
    }

    #[test]
    fn illegal_ai_result_falls_back_to_a_legal_move() {
        let (mut g, log) = game(Mode::HumanVsAi);
        g.play(pos(9, 9)).unwrap();
        assert!(g.on_result(last_generation(&log), result(pos(9, 9)), 10));
        assert_eq!(g.board().ply(), 2);
        assert_ne!(g.board().last_move(), Some(pos(9, 9)));
    }

    #[test]
    fn five_in_a_row_ends_the_game_and_blocks_moves() {
        let log = Rc::new(RefCell::new(Log::default()));
        let settings = GameSettings { mode: Mode::Hotseat, rules: Rules::FREESTYLE, ..GameSettings::default() };
        let mut g = Game::new(settings, Box::new(FakePort(log)));
        for x in 0..4 {
            g.play(pos(x, 0)).unwrap();
            g.play(pos(x, 5)).unwrap();
        }
        g.play(pos(4, 0)).unwrap();
        assert_eq!(g.status, Status::Win(BLACK, WinKind::Five));
        assert_eq!(g.headline(), "Black wins by five");
        assert_eq!(g.winning_cells().len(), 5);
        assert_eq!(g.play(pos(10, 10)), Err(MoveError::GameOver));
        assert!(!g.can_suggest());
        assert!(g.undo());
        assert_eq!(g.status, Status::Ongoing);
    }

    #[test]
    fn captures_flash_and_count() {
        let (mut g, _) = game(Mode::Hotseat);
        // Black (0,0), White (1,0), Black (5,5), White (2,0), Black (3,0) captures the pair.
        g.play(pos(0, 0)).unwrap();
        g.play(pos(1, 0)).unwrap();
        g.play(pos(5, 5)).unwrap();
        g.play(pos(2, 0)).unwrap();
        g.play(pos(3, 0)).unwrap();
        assert_eq!(g.board().captures[BLACK as usize], 1);
        let flash = g.flash(Instant::now()).expect("capture flash");
        assert_eq!(flash.player, WHITE);
        assert_eq!(flash.cells.len(), 2);
    }

    #[test]
    fn time_is_capped() {
        let log = Rc::new(RefCell::new(Log::default()));
        let settings = GameSettings { mode: Mode::AiVsHuman, time_ms: 5000, ..GameSettings::default() };
        let g = Game::new(settings, Box::new(FakePort(log.clone())));
        assert_eq!(g.settings().time_ms, MAX_TIME_MS);
        assert_eq!(log.borrow().started[0].time_ms, MAX_TIME_MS);
    }

    #[test]
    fn pending_banner_names_both_players() {
        let (mut g, _) = game(Mode::Hotseat);
        assert!(g.pending_banner().is_none());
        // Black builds a five on row 5 whose stone (2,5) sits in a capturable pair (2,5)-(2,6)
        // flanked by White at (2,7): White can break the five by playing (2,4).
        let moves = [(2, 6), (2, 7), (0, 5), (18, 18), (1, 5), (18, 16), (2, 5), (18, 14), (3, 5), (16, 18), (4, 5)];
        for (x, y) in moves {
            g.play(pos(x, y)).unwrap();
        }
        assert_eq!(g.status, Status::Ongoing);
        assert_eq!(g.pending_banner().as_deref(), Some("Black has five — White must break it by capture!"));
        g.play(pos(2, 4)).unwrap();
        assert_eq!(g.board().captures[WHITE as usize], 1);
        assert!(g.pending_banner().is_none());
        assert_eq!(g.status, Status::Ongoing);
    }
}
