//! The game screen: owns the [`Game`] controller, feeds it the AI worker's events on a
//! frame ticker, turns pointer input into moves and builds the board scene.

use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use gomoku::board::{all_positions, pos, Pos};
use gomoku::pattern::EMPTY;
use gomoku::search::score_str;
use gpui_kit::component::alert::Alert;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{h_flex, v_flex, ActiveTheme, IconName, Sizable, StyledExt};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    div, App, AppContext as _, Context, Entity, EventEmitter, FocusHandle, Focusable, InteractiveElement, IntoElement,
    MouseButton, MouseDownEvent, MouseMoveEvent, ParentElement, Render, StatefulInteractiveElement, Styled, Task,
    TestSupportExt, Window,
};

use super::ai::{AiEvent, AiWorker};
use super::board_view::{board_canvas, heat_level, BoardScene, Geometry};
use super::game::{Game, GameSettings, Purpose, Tone};
use super::palette::BoardPalette;
use super::{BackToMenu, NewGame, Suggest, ToggleCandidates, ToggleHeatmap, TogglePause, TogglePv, ToggleTheme, Undo};

pub const CONTEXT: &str = "GomokuGame";
const TICK: Duration = Duration::from_millis(25);

pub enum GameViewEvent {
    BackToMenu,
}

impl EventEmitter<GameViewEvent> for GameView {}

pub struct GameView {
    pub(super) game: Game,
    worker: AiWorker,
    focus: FocusHandle,
    geometry: Rc<Cell<Option<Geometry>>>,
    hover: Option<Pos>,
    pub(super) show_candidates: bool,
    pub(super) show_pv: bool,
    pub(super) show_heat: bool,
    was_animating: bool,
    _ticker: Task<()>,
}

impl GameView {
    pub fn new(settings: GameSettings, worker: AiWorker, cx: &mut Context<Self>) -> GameView {
        let game = Game::new(settings, Box::new(worker.clone()));
        // Drains AI progress and drives the live timer and fades. Dropped with the view.
        let ticker = cx.spawn(async move |this, cx| loop {
            cx.background_executor().timer(TICK).await;
            if this.update(cx, |this, cx| this.tick(cx)).is_err() {
                break;
            }
        });
        GameView {
            game,
            worker,
            focus: cx.focus_handle(),
            geometry: Rc::new(Cell::new(None)),
            hover: None,
            show_candidates: true,
            show_pv: false,
            show_heat: false,
            was_animating: false,
            _ticker: ticker,
        }
    }

    fn tick(&mut self, cx: &mut Context<Self>) {
        let events = self.worker.drain();
        let changed = !events.is_empty();
        for event in events {
            match event {
                AiEvent::Iteration { generation, info } => self.game.on_iteration(generation, info),
                AiEvent::Finished { generation, result, elapsed_ms } => {
                    self.game.on_result(generation, result, elapsed_ms);
                }
                AiEvent::Failed { generation } => self.game.on_failure(generation),
            }
        }
        let animating = self.game.animating(Instant::now());
        if changed || animating || self.was_animating {
            cx.notify();
        }
        self.was_animating = animating;
    }

    // ----- commands (buttons and key bindings share these) -----

    pub fn undo(&mut self, cx: &mut Context<Self>) {
        self.game.undo();
        cx.notify();
    }

    pub fn choose(&mut self, choice: super::game::Choice, cx: &mut Context<Self>) {
        self.game.choose(choice);
        cx.notify();
    }

    pub fn suggest(&mut self, cx: &mut Context<Self>) {
        self.game.suggest();
        cx.notify();
    }

    pub fn restart(&mut self, cx: &mut Context<Self>) {
        let settings = self.game.settings();
        self.game.stop();
        self.game = Game::new(settings, Box::new(self.worker.clone()));
        self.hover = None;
        cx.notify();
    }

    pub fn toggle_pause(&mut self, cx: &mut Context<Self>) {
        self.game.toggle_pause();
        cx.notify();
    }

    pub fn leave(&mut self, cx: &mut Context<Self>) {
        self.game.stop();
        cx.emit(GameViewEvent::BackToMenu);
    }

    pub fn play_at(&mut self, at: Pos, cx: &mut Context<Self>) {
        let _ = self.game.play(at);
        cx.notify();
    }

    // ----- pointer -----

    fn cell_at(&self, x: f32, y: f32) -> Option<Pos> {
        self.geometry.get()?.hit(x, y).map(|(cx, cy)| pos(cx, cy))
    }

    fn on_mouse_move(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        let hover = self.cell_at(event.position.x.into(), event.position.y.into());
        if hover != self.hover {
            self.hover = hover;
            cx.notify();
        }
    }

    fn on_mouse_down(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        self.focus.focus(window, cx);
        if let Some(at) = self.cell_at(event.position.x.into(), event.position.y.into()) {
            self.play_at(at, cx);
        }
    }

    // ----- rendering -----

    fn scene(&self, palette: BoardPalette, now: Instant) -> BoardScene {
        let game = &self.game;
        let board = game.board();
        let stones = all_positions()
            .filter_map(|p| match board.at(p) {
                EMPTY => None,
                code => Some((p, code - 1)),
            })
            .collect();
        let (flash, flash_alpha) = match game.flash(now) {
            Some(f) => {
                let t = now.duration_since(f.started).as_secs_f32() / super::game::FLASH_TIME.as_secs_f32();
                let cells = f.cells.iter().filter(|&&p| board.at(p) == EMPTY).map(|&p| (p, f.player)).collect();
                (cells, (1. - t).clamp(0., 1.))
            }
            None => (Vec::new(), 0.),
        };
        let overlay = game.overlay();
        // The suggestion is drawn on its own; overlays leave its cell alone.
        let free = |p: Pos| board.at(p) == EMPTY && game.suggestion() != Some(p);
        let candidates = match overlay {
            Some(o) if self.show_candidates => o
                .candidates
                .iter()
                .enumerate()
                .filter(|(_, (p, _))| free(*p))
                .map(|(i, (p, s))| (*p, i + 1, score_str(*s).into()))
                .collect(),
            _ => Vec::new(),
        };
        let pv = match overlay {
            Some(o) if self.show_pv => {
                o.pv.iter()
                    .enumerate()
                    .filter(|(_, p)| free(**p))
                    .map(|(i, p)| (*p, i + 1, o.side ^ (i as u8 & 1)))
                    .collect()
            }
            _ => Vec::new(),
        };
        let heat = if self.show_heat && !game.is_over() {
            let side = game.side();
            all_positions()
                .filter(|&p| board.at(p) == EMPTY)
                .filter_map(|p| {
                    let mine = heat_level(board.p4_full(side as usize, p as usize));
                    let theirs = heat_level(board.p4_full(1 - side as usize, p as usize));
                    match (mine, theirs) {
                        (Some(m), Some(t)) if t > m => Some((p, t, false)),
                        (Some(m), _) => Some((p, m, true)),
                        (None, Some(t)) => Some((p, t, false)),
                        (None, None) => None,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        BoardScene {
            palette,
            stones,
            last_move: board.last_move(),
            winning: game.winning_cells(),
            flash,
            flash_alpha,
            hover: self.hover.and_then(|p| game.hover_hint(p).map(|h| (p, h))),
            suggestion: game.suggestion().map(|p| (p, game.side())),
            candidates,
            pv,
            heat,
        }
    }

    /// Headline and the persistent state line (game over, a five to break, or a hint).
    /// The line has a fixed height so the board never jumps.
    fn render_status(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let game = &self.game;
        let theme = cx.theme();
        let headline = h_flex()
            .gap_3()
            .items_center()
            .child(div().text_xl().font_semibold().child(game.headline()))
            .when(game.paused() && !game.is_over(), |row| {
                row.child(div().text_sm().text_color(theme.muted_foreground).child("Paused"))
            });
        let line = if game.is_over() {
            Alert::info("game-over", "Undo to revisit the position, or start a new game.")
                .title("Game over")
                .small()
                .into_any_element()
        } else if let Some(banner) = game.pending_banner() {
            Alert::warning("pending-five", banner).small().into_any_element()
        } else {
            let hint = match game.thinking() {
                Some(t) if t.purpose == Purpose::Suggest => "Looking for a good move…",
                Some(_) => "The AI is thinking. Clicks are ignored until it plays.",
                None if game.paused() => "Paused. Press Space or Resume to continue.",
                None if game.human_to_move() => "Click an intersection to play. Press H for a suggestion.",
                None => "",
            };
            div().text_sm().text_color(theme.muted_foreground).child(hint).into_any_element()
        };
        v_flex().flex_1().min_w_0().gap_2().child(headline).child(h_flex().h_12().items_center().child(line))
    }

    /// Transient feedback (a refused move, a suggestion), floating over the board's lower
    /// edge so it never resizes the board.
    fn render_notice(&self, now: Instant, cx: &Context<Self>) -> Option<impl IntoElement> {
        let theme = cx.theme();
        let notice = self.game.notice(now)?;
        let alert = match notice.tone {
            Tone::Danger => Alert::error("notice", notice.text.clone()),
            Tone::Neutral => Alert::info("notice", notice.text.clone()),
        };
        Some(
            h_flex().absolute().bottom_2().left_0().right_0().justify_center().child(
                // Opaque backing: the alert's own tint is translucent over the wood.
                div()
                    .id("notice-box")
                    .occlude()
                    .max_w_112()
                    .bg(theme.popover)
                    .rounded(theme.radius)
                    .shadow_md()
                    .child(alert.small()),
            ),
        )
    }
}

impl Focusable for GameView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for GameView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let now = Instant::now();
        let palette = BoardPalette::for_theme(cx.theme());
        let scene = self.scene(palette, now);
        let theme = cx.theme().clone();
        let back = Button::new("back-to-menu")
            .ghost()
            .small()
            .icon(IconName::ArrowLeft)
            .label("Menu")
            .tooltip_with_action("Back to the start screen", &BackToMenu, Some(CONTEXT))
            .on_click(cx.listener(|this, _, _, cx| this.leave(cx)));
        let theme_toggle = Button::new("toggle-theme")
            .ghost()
            .small()
            .icon(if theme.is_dark() { IconName::Sun } else { IconName::Moon })
            .tooltip_with_action("Light or dark theme", &ToggleTheme, None)
            .on_click(|_, window, cx| window.dispatch_action(Box::new(ToggleTheme), cx));
        h_flex()
            .id("game-screen")
            .key_context(CONTEXT)
            .track_focus(&self.focus)
            .on_action(cx.listener(|this, _: &Undo, _, cx| this.undo(cx)))
            .on_action(cx.listener(|this, _: &Suggest, _, cx| this.suggest(cx)))
            .on_action(cx.listener(|this, _: &NewGame, _, cx| this.restart(cx)))
            .on_action(cx.listener(|this, _: &BackToMenu, _, cx| this.leave(cx)))
            .on_action(cx.listener(|this, _: &TogglePause, _, cx| this.toggle_pause(cx)))
            .on_action(cx.listener(|this, _: &ToggleCandidates, _, cx| {
                this.show_candidates = !this.show_candidates;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &TogglePv, _, cx| {
                this.show_pv = !this.show_pv;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleHeatmap, _, cx| {
                this.show_heat = !this.show_heat;
                cx.notify();
            }))
            .size_full()
            .bg(theme.background)
            .text_color(theme.foreground)
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .p_4()
                    .gap_3()
                    .child(
                        h_flex()
                            .items_start()
                            .justify_between()
                            .gap_3()
                            .child(self.render_status(cx))
                            .child(h_flex().gap_1().child(theme_toggle).child(back)),
                    )
                    .child(
                        div()
                            .id("board")
                            .test_support()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .relative()
                            .on_mouse_move(cx.listener(Self::on_mouse_move))
                            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
                            .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                                if !*hovered && this.hover.take().is_some() {
                                    cx.notify();
                                }
                            }))
                            .child(board_canvas(scene, self.geometry.clone()))
                            .children(self.render_notice(now, cx)),
                    ),
            )
            .child(self.render_panel(window, cx))
    }
}

/// Opens a game screen for `settings`.
pub fn open(settings: GameSettings, worker: AiWorker, window: &mut Window, cx: &mut App) -> Entity<GameView> {
    let view = cx.new(|cx| GameView::new(settings, worker, cx));
    view.read(cx).focus.clone().focus(window, cx);
    view
}
