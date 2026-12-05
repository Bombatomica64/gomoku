//! Graphical interface (GPUI Kit): application setup, key bindings and the root view
//! that switches between the start screen and a game.

mod ai;
mod board_view;
mod game;
mod game_view;
mod menu;
mod palette;
mod panel;

use gpui_kit::component::{ActiveTheme, Theme, ThemeMode};
use gpui_kit::{
    actions, px, size, App, AppContext as _, Bounds, Context, Entity, FocusHandle, Focusable, InteractiveElement,
    IntoElement, KeyBinding, ParentElement, Render, Styled, Subscription, TitlebarOptions, Window, WindowBounds,
    WindowOptions,
};

use ai::AiWorker;
use game::GameSettings;
use game_view::{GameView, GameViewEvent};

actions!(
    gomoku,
    [
        Undo,
        Suggest,
        NewGame,
        BackToMenu,
        TogglePause,
        ToggleCandidates,
        TogglePv,
        ToggleHeatmap,
        StartGame,
        ToggleTheme,
        Quit,
    ]
);

const APP_CONTEXT: &str = "Gomoku";

#[cfg(target_os = "macos")]
const PRIMARY: [&str; 2] = ["cmd-z", "cmd-q"];
#[cfg(not(target_os = "macos"))]
const PRIMARY: [&str; 2] = ["ctrl-z", "ctrl-q"];

fn bind_keys(cx: &mut App) {
    let game = Some(game_view::CONTEXT);
    let menu = Some(menu::CONTEXT);
    cx.bind_keys([
        KeyBinding::new("u", Undo, game),
        KeyBinding::new(PRIMARY[0], Undo, game),
        KeyBinding::new("h", Suggest, game),
        KeyBinding::new("n", NewGame, game),
        KeyBinding::new("escape", BackToMenu, game),
        KeyBinding::new("space", TogglePause, game),
        KeyBinding::new("1", ToggleCandidates, game),
        KeyBinding::new("2", TogglePv, game),
        KeyBinding::new("3", ToggleHeatmap, game),
        KeyBinding::new("enter", StartGame, menu),
        KeyBinding::new("t", ToggleTheme, Some(APP_CONTEXT)),
        KeyBinding::new(PRIMARY[1], Quit, None),
    ]);
}

/// Start the GUI; returns when the window is closed.
pub fn run() {
    gpui_kit::application().with_assets(gpui_kit::assets::Assets).run(|cx: &mut App| {
        gpui_kit::init(cx);
        bind_keys(cx);
        cx.on_action(|_: &Quit, cx: &mut App| cx.quit());
        cx.on_window_closed(|cx: &mut App, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(1320.), px(900.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions { title: Some("Gomoku".into()), ..Default::default() }),
            window_min_size: Some(size(px(860.), px(600.))),
            app_id: Some("gomoku".into()),
            ..Default::default()
        };
        let opened = gpui_kit::open_window(options, cx, |window, cx| {
            window.set_window_title("Gomoku");
            Theme::sync_system_appearance(Some(window), cx);
            cx.new(|cx| GomokuApp::new(window, cx))
        });
        if let Err(e) = opened {
            eprintln!("Gomoku: cannot open a window: {e}");
            cx.quit();
        }
    });
}

pub struct GomokuApp {
    focus: FocusHandle,
    /// Choices on the start screen, kept for the next game.
    settings: GameSettings,
    worker: AiWorker,
    game: Option<Entity<GameView>>,
    /// The user picked light or dark explicitly: stop following the system.
    theme_chosen: bool,
    _game_events: Option<Subscription>,
    _appearance: Subscription,
}

impl GomokuApp {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        focus.focus(window, cx);
        let appearance = cx.observe_window_appearance(window, |this, window, cx| {
            if !this.theme_chosen {
                Theme::sync_system_appearance(Some(window), cx);
            }
        });
        GomokuApp {
            focus,
            settings: GameSettings::default(),
            worker: AiWorker::spawn(ai::default_threads()),
            game: None,
            theme_chosen: false,
            _game_events: None,
            _appearance: appearance,
        }
    }

    fn start_game(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let view = game_view::open(self.settings, self.worker.clone(), window, cx);
        self._game_events = Some(cx.subscribe_in(&view, window, |this, _, event, window, cx| match event {
            GameViewEvent::BackToMenu => this.back_to_menu(window, cx),
        }));
        self.game = Some(view);
        cx.notify();
    }

    fn back_to_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(view) = self.game.take() {
            view.update(cx, |view, _| view.game.stop());
        }
        self._game_events = None;
        self.focus.focus(window, cx);
        cx.notify();
    }

    fn toggle_theme(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let mode = if cx.theme().is_dark() { ThemeMode::Light } else { ThemeMode::Dark };
        self.theme_chosen = true;
        Theme::change(mode, Some(window), cx);
    }
}

impl Focusable for GomokuApp {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for GomokuApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let root = gpui_kit::div()
            .id("gomoku")
            .key_context(APP_CONTEXT)
            .on_action(cx.listener(|this, _: &ToggleTheme, window, cx| this.toggle_theme(window, cx)))
            .size_full()
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground);
        match &self.game {
            Some(view) => root.child(view.clone()),
            None => root.child(self.render_menu(window, cx)),
        }
    }
}

#[cfg(test)]
mod ui_tests {
    use super::game::{Mode, MoveError};
    use super::*;
    use gomoku::board::{pos, BLACK, N};
    use gpui_kit::test::TestWindowExt;
    use gpui_kit::{point, TestAppContext, WindowHandle};

    fn open(cx: &mut TestAppContext) -> (WindowHandle<gpui_kit::base::Root>, Entity<GomokuApp>) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            bind_keys(cx);
            let bounds = Bounds { origin: Default::default(), size: size(px(1200.), px(820.)) };
            let options = WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
            let (window, app) =
                gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| GomokuApp::new(window, cx))).unwrap();
            (window.downcast::<gpui_kit::base::Root>().unwrap(), app)
        })
    }

    fn ply(app: &Entity<GomokuApp>, cx: &mut TestAppContext) -> Option<usize> {
        cx.read(|cx| app.read(cx).game.as_ref().map(|g| g.read(cx).game.board().ply()))
    }

    /// Clicks the board at intersection `at` through real hit testing.
    fn click_cell(window: &mut Window, at: (usize, usize), cx: &mut App) {
        let b = window.find("board").bounds();
        let g =
            board_view::Geometry::fit(b.origin.x.into(), b.origin.y.into(), b.size.width.into(), b.size.height.into())
                .expect("board fits");
        let (x, y) = g.center(at.0, at.1);
        window.click_at("board", point(px(x) - b.origin.x, px(y) - b.origin.y), cx);
    }

    #[gpui_kit::test]
    fn start_play_refuse_undo_and_leave(cx: &mut TestAppContext) {
        let (handle, app) = open(cx);
        cx.update(|cx| app.update(cx, |app, _| app.settings.mode = Mode::Hotseat));
        cx.update_window(handle.into(), |_, window, cx| {
            window.render_frame(cx);
            window.click("start-game", cx);
            window.render_frame(cx);
        })
        .unwrap();
        assert_eq!(ply(&app, cx), Some(0), "game screen is open");

        cx.update_window(handle.into(), |_, window, cx| {
            click_cell(window, (9, 9), cx);
            window.render_frame(cx);
        })
        .unwrap();
        assert_eq!(ply(&app, cx), Some(1));
        let black_at_center = cx.read(|cx| {
            let view = app.read(cx).game.clone().unwrap();
            view.read(cx).game.board().at(pos(9, 9)) == gomoku::board::stone(BLACK)
        });
        assert!(black_at_center);

        // The same intersection again is refused, with a visible reason.
        cx.update_window(handle.into(), |_, window, cx| {
            click_cell(window, (9, 9), cx);
            window.render_frame(cx);
        })
        .unwrap();
        assert_eq!(ply(&app, cx), Some(1));
        let notice = cx.read(|cx| {
            let view = app.read(cx).game.clone().unwrap();
            view.read(cx).game.notice(std::time::Instant::now()).map(|n| n.text.clone())
        });
        assert_eq!(notice.as_deref(), Some(MoveError::Occupied.message(pos(9, 9)).as_str()));
        assert_eq!(notice.as_deref(), Some("K10 is already occupied."));
        cx.update_window(handle.into(), |_, window, cx| {
            click_cell(window, (N - 1, 0), cx);
            window.render_frame(cx);
        })
        .unwrap();
        assert_eq!(ply(&app, cx), Some(2));

        // Keyboard: undo, then back to the menu.
        cx.update_window(handle.into(), |_, window, cx| {
            window.press("u", cx);
            window.render_frame(cx);
        })
        .unwrap();
        assert_eq!(ply(&app, cx), Some(1));
        cx.update_window(handle.into(), |_, window, cx| {
            window.press("escape", cx);
            window.render_frame(cx);
        })
        .unwrap();
        assert_eq!(ply(&app, cx), None, "back on the start screen");
    }

    #[gpui_kit::test]
    fn resizing_and_ai_game_never_panics(cx: &mut TestAppContext) {
        let (handle, app) = open(cx);
        cx.update(|cx| {
            app.update(cx, |app, _| {
                app.settings.mode = Mode::AiVsAi;
                app.settings.time_ms = 100;
            })
        });
        cx.update_window(handle.into(), |_, window, cx| {
            window.render_frame(cx);
            // Enter starts the game from the start screen.
            window.press("enter", cx);
            window.render_frame(cx);
            // Clicks on the board while the AI thinks are refused, not fatal.
            click_cell(window, (3, 3), cx);
            click_cell(window, (9, 9), cx);
        })
        .unwrap();
        for (w, h) in [(300., 200.), (1600., 700.), (860., 1200.), (2., 2.)] {
            cx.simulate_window_resize(handle.into(), size(px(w), px(h)));
            cx.update_window(handle.into(), |_, window, cx| window.render_frame(cx)).unwrap();
        }
        assert!(ply(&app, cx).is_some());
    }
}
