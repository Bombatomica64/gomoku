//! The side panel of the game screen: players and captures, the AI timer, commands,
//! overlay switches and the AI's reasoning (search statistics, PV, iterations).

use std::time::Instant;

use gomoku::board::{pos_name, Pos, BLACK, WHITE};
use gomoku::search::{score_str, IterInfo};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::description_list::DescriptionList;
use gpui_kit::component::progress::Progress;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::separator::Separator;
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{h_flex, v_flex, ActiveTheme, Disableable, IconName, Sizable, StyledExt};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    div, rems, AnyElement, Context, Hsla, InteractiveElement, IntoElement, ParentElement, Rems, SharedString, Styled,
    Window,
};

use super::board_view::HEAT_LABELS;
use super::game::{player_name, Choice, Mode, Opening, Purpose, CAPTURE_GOAL};
use super::game_view::{GameView, CONTEXT};
use super::palette::BoardPalette;
use super::{NewGame, Suggest, TogglePause, Undo};

/// `1234567` → `1,234,567`.
pub fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub fn speed(nodes: u64, ms: u64) -> String {
    if ms == 0 {
        return "—".into();
    }
    format!("{} kn/s", thousands(nodes / ms))
}

pub fn moves_text(moves: &[Pos]) -> String {
    if moves.is_empty() {
        return "—".into();
    }
    moves.iter().map(|&p| pos_name(p)).collect::<Vec<_>>().join(" ")
}

fn section_title(title: &'static str, cx: &Context<GameView>) -> impl IntoElement {
    div().text_xs().font_semibold().text_color(cx.theme().muted_foreground).child(title)
}

fn swatch(color: Hsla, border: Hsla) -> impl IntoElement {
    div().size_3().flex_none().rounded_full().bg(color).border_1().border_color(border)
}

impl GameView {
    pub(super) fn render_panel(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        v_flex()
            .id("side-panel")
            .w_80()
            .flex_none()
            .h_full()
            .border_l_1()
            .border_color(theme.border)
            .bg(theme.sidebar)
            .text_color(theme.sidebar_foreground)
            .child(
                v_flex()
                    .id("side-panel-content")
                    .size_full()
                    .p_4()
                    .gap_4()
                    .child(self.render_players(cx))
                    .when_some(self.render_choice(cx), |col, choice| col.child(choice))
                    .child(Separator::horizontal())
                    .child(self.render_timer(cx))
                    .child(Separator::horizontal())
                    .child(self.render_commands(cx))
                    .child(Separator::horizontal())
                    .child(self.render_overlay_switches(cx))
                    .child(Separator::horizontal())
                    .child(self.render_analysis(cx))
                    .overflow_y_scrollbar(),
            )
    }

    fn render_players(&self, cx: &Context<Self>) -> impl IntoElement {
        let game = &self.game;
        let theme = cx.theme();
        let palette = BoardPalette::for_theme(theme);
        let mode = game.settings().mode;
        let rules = if game.settings().rules.captures { "Subject rules" } else { "Freestyle" };
        let opening = match game.settings().opening {
            Opening::Standard => String::new(),
            o => format!(" · {}", o.label()),
        };
        let neural = game.settings().neural;
        let nets = match (neural.eval, neural.guide) {
            (false, false) => "",
            (true, false) => " · Learned eval",
            (false, true) => " · Transformer guide",
            (true, true) => " · Learned eval + guide",
        };
        let mut col =
            v_flex().gap_3().child(h_flex().justify_between().child(section_title("Players", cx)).child(
                div().text_xs().text_color(theme.muted_foreground).child(format!("{} · {}{}{}", mode.label(), rules, opening, nets)),
            ));
        if let Some(note) = game.opening_note() {
            col = col.child(div().text_sm().text_color(theme.muted_foreground).child(note));
        }
        let decided = game.colours_decided();
        for player in [BLACK, WHITE] {
            let who = if decided { game.player_label(player) } else { "not chosen yet" };
            let to_move = decided && !game.is_over() && game.side() == player;
            let pairs = game.board().captures[player as usize];
            let color = if player == BLACK { palette.black_stone } else { palette.white_stone };
            let row = v_flex()
                .gap_1()
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(swatch(color, theme.muted_foreground))
                        .child(div().text_sm().when(to_move, |d| d.font_semibold()).child(format!(
                            "{} · {}",
                            player_name(player),
                            who
                        )))
                        .when(to_move, |r| {
                            r.child(div().text_xs().text_color(theme.muted_foreground).child("to move"))
                        }),
                )
                .when(game.settings().rules.captures, |r| {
                    r.child(
                        h_flex()
                            .gap_3()
                            .items_center()
                            .child(
                                div().flex_1().child(
                                    Progress::new(SharedString::from(format!("captures-{player}")))
                                        .value(pairs.min(CAPTURE_GOAL) as f32 * 100. / CAPTURE_GOAL as f32)
                                        .accessibility_label(format!("{} captured pairs", player_name(player))),
                                ),
                            )
                            .child(
                                div()
                                    .flex_none()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(format!("{pairs}/{CAPTURE_GOAL} pairs ({} stones)", pairs * 2)),
                            ),
                    )
                });
            col = col.child(row);
        }
        col
    }

    fn render_timer(&self, cx: &Context<Self>) -> impl IntoElement {
        let game = &self.game;
        let theme = cx.theme();
        let big =
            |text: String| div().text_2xl().font_semibold().font_family(theme.mono_font_family.clone()).child(text);
        let mut col = v_flex().gap_1().child(section_title("AI timer", cx));
        if let Some(t) = game.thinking() {
            let ms = Instant::now().duration_since(t.started).as_millis() as u64;
            let label = match t.purpose {
                Purpose::Move => format!("{} is thinking…", player_name(t.side)),
                Purpose::Suggest => format!("Looking for a move for {}…", player_name(t.side)),
                Purpose::Choose => "The AI is choosing its colour…".to_string(),
            };
            col = col
                .child(h_flex().gap_2().items_center().child(Spinner::new().small()).child(big(format!("{ms} ms"))))
                .child(div().text_sm().text_color(theme.muted_foreground).child(label));
        } else if let Some(r) = game.report() {
            let what = match r.purpose {
                Purpose::Move => format!("Last AI move: {}, move {}", player_name(r.side), r.move_number),
                Purpose::Suggest => format!("Suggestion for move {}", r.move_number),
                Purpose::Choose => "Colour choice (swap opening)".to_string(),
            };
            col = col
                .child(big(format!("{} ms", r.elapsed_ms)))
                .child(div().text_sm().text_color(theme.muted_foreground).child(what));
        } else if game.ai_opening_stones() > 0 {
            let n = game.ai_opening_stones();
            col = col.child(big("— ms".into())).child(div().text_sm().text_color(theme.muted_foreground).child(format!(
                "The AI placed {n} opening stone{} instantly, by static evaluation; timed searches start after the colour choice.",
                if n == 1 { "" } else { "s" }
            )));
        } else {
            col = col
                .child(big("— ms".into()))
                .child(div().text_sm().text_color(theme.muted_foreground).child("The AI has not played yet."));
        }
        let times = game.ai_times();
        if !times.is_empty() {
            let avg = times.iter().sum::<u64>() / times.len() as u64;
            let max = times.iter().copied().max().unwrap_or(0);
            col = col.child(div().text_xs().text_color(theme.muted_foreground).child(format!(
                "Average {avg} ms · max {max} ms · {} AI moves · limit {} ms",
                times.len(),
                game.settings().time_ms
            )));
        }
        col
    }

    /// Swap openings: the colour decision, when it is a human's to make.
    fn render_choice(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let options = self.game.pending_choice()?;
        let theme = cx.theme().clone();
        let mut buttons = h_flex().gap_2().flex_wrap();
        for (i, choice) in options.into_iter().enumerate() {
            let button = Button::new(("swap-choice", i)).label(choice.label()).small();
            let button = if choice == Choice::PlaceTwo { button } else { button.primary() };
            buttons = buttons.child(button.on_click(cx.listener(move |this, _, _, cx| this.choose(choice, cx))));
        }
        Some(
            v_flex()
                .gap_2()
                .p_3()
                .rounded_md()
                .border_1()
                .border_color(theme.primary)
                .child(div().text_sm().font_semibold().child(self.game.headline()))
                .child(div().text_xs().text_color(theme.muted_foreground).child(
                    "White moves next. Pick the side you think is better in this position.",
                ))
                .child(buttons)
                .into_any_element(),
        )
    }

    fn render_commands(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let game = &self.game;
        let mode = game.settings().mode;
        let suggest_label =
            if game.thinking().map(|t| t.purpose) == Some(Purpose::Suggest) { "Thinking…" } else { "Suggest move" };
        v_flex().gap_2().child(section_title("Game", cx)).child(
            h_flex()
                .gap_2()
                .flex_wrap()
                .child(
                    Button::new("undo")
                        .icon(IconName::Undo2)
                        .label("Undo")
                        .small()
                        .disabled(!game.can_undo())
                        .tooltip_with_action("Undo", &Undo, Some(CONTEXT))
                        .on_click(cx.listener(|this, _, _, cx| this.undo(cx))),
                )
                .when(mode != Mode::AiVsAi, |row| {
                    row.child(
                        Button::new("suggest")
                            .icon(IconName::Star)
                            .label(suggest_label)
                            .small()
                            .disabled(!game.can_suggest())
                            .tooltip_with_action("Ask the AI for the best move", &Suggest, Some(CONTEXT))
                            .on_click(cx.listener(|this, _, _, cx| this.suggest(cx))),
                    )
                })
                .when(mode == Mode::AiVsAi, |row| {
                    let paused = game.paused();
                    row.child(
                        Button::new("pause")
                            .icon(if paused { IconName::Play } else { IconName::Pause })
                            .label(if paused { "Resume" } else { "Pause" })
                            .small()
                            .disabled(game.is_over())
                            .tooltip_with_action("Pause or resume the demo", &TogglePause, Some(CONTEXT))
                            .on_click(cx.listener(|this, _, _, cx| this.toggle_pause(cx))),
                    )
                })
                .child(
                    Button::new("new-game")
                        .icon(IconName::RefreshCw)
                        .label("New game")
                        .small()
                        .tooltip_with_action("Restart with the same settings", &NewGame, Some(CONTEXT))
                        .on_click(cx.listener(|this, _, _, cx| this.restart(cx))),
                ),
        )
    }

    fn render_overlay_switches(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let palette = BoardPalette::for_theme(&theme);
        v_flex()
            .gap_2()
            .child(section_title("Board overlays", cx))
            .child(
                Switch::new("show-candidates")
                    .label("Candidate moves (top 5)")
                    .checked(self.show_candidates)
                    .small()
                    .tooltip("Key 1")
                    .on_change(cx.listener(|this, on: &bool, _, cx| {
                        this.show_candidates = *on;
                        cx.notify();
                    })),
            )
            .child(
                Switch::new("show-pv")
                    .label("Principal variation")
                    .checked(self.show_pv)
                    .small()
                    .tooltip("Key 2")
                    .on_change(cx.listener(|this, on: &bool, _, cx| {
                        this.show_pv = *on;
                        cx.notify();
                    })),
            )
            .child(
                Switch::new("show-heat")
                    .label("Threat heatmap")
                    .checked(self.show_heat)
                    .small()
                    .tooltip("Key 3")
                    .on_change(cx.listener(|this, on: &bool, _, cx| {
                        this.show_heat = *on;
                        cx.notify();
                    })),
            )
            .when(self.show_heat, |col| {
                let mut legend = v_flex().gap_1().pl_1().child(
                    div()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("Filled: side to move · ring: opponent (stronger shown)"),
                );
                for (i, label) in HEAT_LABELS.iter().enumerate() {
                    legend = legend.child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(swatch(palette.heat[i], palette.heat[i]))
                            .child(div().text_xs().child(*label)),
                    );
                }
                col.child(legend)
            })
    }

    fn render_analysis(&self, cx: &Context<Self>) -> impl IntoElement {
        let game = &self.game;
        let theme = cx.theme();
        let mut col = v_flex().gap_2().child(section_title("AI reasoning", cx));

        let (iterations, live): (&[IterInfo], bool) = match (game.thinking(), game.report()) {
            (Some(t), _) => (&t.iterations, true),
            (None, Some(r)) => (&r.result.iterations, false),
            (None, None) => (&[], false),
        };

        if let (false, Some(r)) = (live, game.report()) {
            let res = &r.result;
            col = col.child(
                DescriptionList::horizontal()
                    .columns(1)
                    .label_width(rems(6.))
                    .small()
                    .item("Best move", pos_name(res.best), 1)
                    .item("Score", score_str(res.score), 1)
                    .item("Depth", format!("{} (selective {})", res.depth, res.seldepth), 1)
                    .item("Nodes", thousands(res.nodes), 1)
                    .item("Speed", speed(res.nodes, res.time_ms), 1)
                    .item("Search time", format!("{} ms", res.time_ms), 1)
                    .item("Main line", moves_text(&res.pv), 1),
            );
        } else if let Some(last) = iterations.last() {
            col = col.child(
                DescriptionList::horizontal()
                    .columns(1)
                    .label_width(rems(6.))
                    .small()
                    .item("Best so far", pos_name(last.best), 1)
                    .item("Score", score_str(last.score), 1)
                    .item("Depth", last.depth.to_string(), 1)
                    .item("Nodes", thousands(last.nodes), 1)
                    .item("Speed", speed(last.nodes, last.time_ms), 1)
                    .item("Main line", moves_text(&last.pv), 1),
            );
        } else {
            col = col.child(
                div()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child("Search statistics appear after the AI's first move or a suggestion."),
            );
        }

        if !iterations.is_empty() {
            col = col.child(iteration_table(iterations, cx));
        }
        col
    }
}

fn iteration_table(iterations: &[IterInfo], cx: &Context<GameView>) -> AnyElement {
    let theme = cx.theme();
    let mono = theme.mono_font_family.clone();
    let cell = |text: String, width: Rems| div().w(width).flex_none().text_right().child(text);
    let widths = [rems(1.75), rems(4.5), rems(2.75), rems(3.25), rems(4.5)];
    let header = h_flex()
        .gap_1()
        .text_color(theme.muted_foreground)
        .child(cell("D".into(), widths[0]))
        .child(cell("Score".into(), widths[1]))
        .child(cell("Best".into(), widths[2]))
        .child(cell("Time".into(), widths[3]))
        .child(cell("Nodes".into(), widths[4]));
    let mut table =
        v_flex().gap_0p5().text_xs().font_family(mono).child(header).child(div().h_px().w_full().bg(theme.border));
    for it in iterations {
        table = table.child(
            h_flex()
                .gap_1()
                .child(cell(it.depth.to_string(), widths[0]))
                .child(cell(score_str(it.score), widths[1]))
                .child(cell(pos_name(it.best), widths[2]))
                .child(cell(format!("{}ms", it.time_ms), widths[3]))
                .child(cell(thousands(it.nodes), widths[4])),
        );
    }
    table.into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_numbers() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1000), "1,000");
        assert_eq!(thousands(1234567), "1,234,567");
        assert_eq!(speed(931_000, 1000), "931 kn/s");
        assert_eq!(speed(5, 0), "—");
        assert_eq!(moves_text(&[]), "—");
        assert_eq!(moves_text(&[gomoku::board::pos(0, 0), gomoku::board::pos(18, 18)]), "A19 T1");
    }
}
