//! Start screen: choose the mode, the AI's time per move and the rules.

use gomoku::board::Rules;
use gpui_kit::component::button::{Button, ButtonGroup, ButtonVariants};
use gpui_kit::component::kbd::Kbd;
use gpui_kit::component::radio::RadioGroup;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{h_flex, v_flex, ActiveTheme, IconName, Selectable, Sizable, StyledExt};
use gpui_kit::{div, Context, InteractiveElement, IntoElement, ParentElement, Styled, Window};

use super::game::{Mode, Opening, TIME_CHOICES};
use super::{GomokuApp, StartGame};

pub const CONTEXT: &str = "GomokuMenu";

const RULES: [(&str, Rules); 2] =
    [("Subject rules (captures + no double-three)", Rules::SUBJECT), ("Freestyle (no captures)", Rules::FREESTYLE)];

const SHORTCUTS: [(&str, &str); 8] = [
    ("U", "Undo"),
    ("H", "Suggest a move"),
    ("N", "New game"),
    ("Space", "Pause AI vs AI"),
    ("1 2 3", "Candidates, line, heatmap"),
    ("Esc", "Back to this menu"),
    ("T", "Light or dark theme"),
    ("Enter", "Start (on this screen)"),
];

impl GomokuApp {
    pub(super) fn render_menu(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let settings = self.settings;
        let section = |title: &'static str| div().text_sm().font_semibold().child(title);
        let mode_index = Mode::ALL.iter().position(|&m| m == settings.mode);
        let rules_index = RULES.iter().position(|(_, r)| *r == settings.rules);
        let opening_index = Opening::ALL.iter().position(|&o| o == settings.opening);

        let time_group = ButtonGroup::new("time-per-move")
            .outline()
            .small()
            .children(TIME_CHOICES.iter().map(|&ms| {
                Button::new(("time", ms as usize)).label(format!("{ms} ms")).selected(settings.time_ms == ms)
            }))
            .on_click(cx.listener(|this, clicked: &Vec<usize>, _, cx| {
                if let Some(&i) = clicked.first() {
                    if let Some(&ms) = TIME_CHOICES.get(i) {
                        this.settings.time_ms = ms;
                        cx.notify();
                    }
                }
            }));

        let theme_icon = if theme.is_dark() { IconName::Sun } else { IconName::Moon };
        let form = v_flex()
            .w_full()
            .max_w_128()
            .gap_6()
            .child(
                h_flex()
                    .items_start()
                    .justify_between()
                    .child(v_flex().gap_1().child(div().text_3xl().font_bold().child("Gomoku")).child(
                        div().text_color(theme.muted_foreground).child("Align five stones, or capture five pairs."),
                    ))
                    .child(
                        Button::new("toggle-theme")
                            .ghost()
                            .icon(theme_icon)
                            .tooltip("Switch between light and dark (T)")
                            .on_click(cx.listener(|this, _, window, cx| this.toggle_theme(window, cx))),
                    ),
            )
            .child(
                v_flex()
                    .gap_2()
                    .child(section("Mode"))
                    .child(
                        RadioGroup::vertical("mode")
                            .children(Mode::ALL.iter().map(|m| m.label()))
                            .selected_index(mode_index)
                            .on_change(cx.listener(|this, i: &usize, _, cx| {
                                if let Some(&mode) = Mode::ALL.get(*i) {
                                    this.settings.mode = mode;
                                    cx.notify();
                                }
                            })),
                    )
                    .child(div().text_sm().text_color(theme.muted_foreground).child(settings.mode.description())),
            )
            .child(
                v_flex().gap_2().child(section("AI time per move")).child(time_group).child(
                    div()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child("The subject requires less than 500 ms per move on average."),
                ),
            )
            .child(
                v_flex().gap_2().child(section("Rules")).child(
                    RadioGroup::vertical("rules")
                        .children(RULES.iter().map(|(label, _)| *label))
                        .selected_index(rules_index)
                        .on_change(cx.listener(|this, i: &usize, _, cx| {
                            if let Some((_, rules)) = RULES.get(*i) {
                                this.settings.rules = *rules;
                                cx.notify();
                            }
                        })),
                ),
            )
            .child(
                v_flex()
                    .gap_2()
                    .child(section("Opening"))
                    .child(
                        RadioGroup::horizontal("opening")
                            .children(Opening::ALL.iter().map(|o| o.label()))
                            .selected_index(opening_index)
                            .on_change(cx.listener(|this, i: &usize, _, cx| {
                                if let Some(&opening) = Opening::ALL.get(*i) {
                                    this.settings.opening = opening;
                                    cx.notify();
                                }
                            })),
                    )
                    .child(div().text_sm().text_color(theme.muted_foreground).child(settings.opening.description())),
            )
            .child(
                v_flex()
                    .gap_2()
                    .child(section("Neural networks (bonus)"))
                    .child(
                        Switch::new("neural-eval")
                            .label("Learned evaluation (Kitsune)")
                            .checked(settings.neural.eval)
                            .tooltip("Score positions with Kitsune, a small network trained on self-play")
                            .on_change(cx.listener(|this, on: &bool, _, cx| {
                                this.settings.neural.eval = *on;
                                cx.notify();
                            })),
                    )
                    .child(
                        Switch::new("neural-guide")
                            .label("Transformer move guide (Tengu)")
                            .checked(settings.neural.guide)
                            .tooltip("Try first the moves Tengu (policy/value transformer) prefers")
                            .on_change(cx.listener(|this, on: &bool, _, cx| {
                                this.settings.neural.guide = *on;
                                cx.notify();
                            })),
                    )
                    .child(div().text_sm().text_color(theme.muted_foreground).child(
                        "The learned evaluation is on by default (distilled from the transformer); \
                         switched off, the AI uses its handcrafted evaluation, tuned on self-play. \
                         The Min-Max search is the same either way.",
                    )),
            )
            .child(self.render_shortcuts(cx));

        // The settings scroll; the Start button stays visible below them.
        let footer = h_flex().w_full().justify_center().px_8().py_3().border_t_1().border_color(theme.border).child(
            h_flex().w_full().max_w_128().justify_end().child(
                Button::new("start-game")
                    .primary()
                    .label("Start game")
                    .icon(IconName::Play)
                    .tooltip_with_action("Start game", &StartGame, Some(CONTEXT))
                    .on_click(cx.listener(|this, _, window, cx| this.start_game(window, cx))),
            ),
        );

        v_flex()
            .id("menu")
            .key_context(CONTEXT)
            .track_focus(&self.focus)
            .on_action(cx.listener(|this, _: &StartGame, window, cx| this.start_game(window, cx)))
            .size_full()
            .child(
                v_flex()
                    .id("menu-settings")
                    .flex_1()
                    .min_h_0()
                    .items_center()
                    .p_8()
                    .child(form)
                    .overflow_y_scrollbar(),
            )
            .child(footer)
    }

    fn render_shortcuts(&self, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let mut grid = v_flex().gap_1();
        for (key, what) in SHORTCUTS {
            grid = grid.child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .child(h_flex().w_24().flex_none().child(Kbd::label(key)))
                    .child(div().text_sm().text_color(theme.muted_foreground).child(what)),
            );
        }
        v_flex().gap_2().child(div().text_sm().font_semibold().child("Keyboard")).child(grid)
    }
}
