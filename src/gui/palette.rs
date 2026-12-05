//! Board colour tokens: the product's own theme layer for the goban.
//!
//! The wood, the stones and the analysis marks are data colours (they depict a physical
//! board and encode threat levels), so they are defined here once, in a light and a dark
//! variant, rather than borrowed from semantic UI roles. Overlays that do carry a UI
//! meaning (a forbidden move) read the active theme.

use gpui_kit::component::Theme;
use gpui_kit::{hsla, Hsla};

#[derive(Clone, Copy)]
pub struct BoardPalette {
    pub wood_light: Hsla,
    pub wood_dark: Hsla,
    pub wood_edge: Hsla,
    pub grid: Hsla,
    pub label: Hsla,
    pub black_stone: Hsla,
    pub black_shade: Hsla,
    pub black_shine: Hsla,
    pub white_stone: Hsla,
    pub white_shade: Hsla,
    pub white_shine: Hsla,
    pub stone_shadow: Hsla,
    pub last_move: Hsla,
    pub winning: Hsla,
    pub forbidden: Hsla,
    pub suggestion: Hsla,
    pub candidate: Hsla,
    pub candidate_best: Hsla,
    pub candidate_text: Hsla,
    pub captured: Hsla,
    /// Threat heat, from building shapes to winning threats.
    pub heat: [Hsla; 4],
}

impl BoardPalette {
    pub fn for_theme(theme: &Theme) -> BoardPalette {
        let dark = theme.is_dark();
        BoardPalette {
            wood_light: if dark { hsla(0.095, 0.42, 0.52, 1.) } else { hsla(0.10, 0.58, 0.70, 1.) },
            wood_dark: if dark { hsla(0.085, 0.45, 0.42, 1.) } else { hsla(0.09, 0.55, 0.60, 1.) },
            wood_edge: if dark { hsla(0.08, 0.40, 0.25, 1.) } else { hsla(0.08, 0.45, 0.42, 1.) },
            grid: hsla(0.08, 0.45, 0.12, 0.85),
            label: hsla(0.08, 0.40, 0.14, 0.85),
            black_stone: hsla(0., 0., 0.16, 1.),
            black_shade: hsla(0., 0., 0.0, 0.95),
            black_shine: hsla(0., 0., 1.0, 0.30),
            white_stone: hsla(0.12, 0.10, 0.97, 1.),
            white_shade: hsla(0.10, 0.08, 0.40, 0.55),
            white_shine: hsla(0., 0., 1.0, 0.95),
            stone_shadow: hsla(0., 0., 0., 0.45),
            last_move: hsla(0.01, 0.82, 0.55, 1.),
            winning: hsla(0.38, 0.85, 0.45, 1.),
            forbidden: theme.danger,
            suggestion: hsla(0.58, 0.95, 0.55, 1.),
            candidate: hsla(0.60, 0.80, 0.45, 0.92),
            candidate_best: hsla(0.38, 0.80, 0.36, 0.95),
            candidate_text: hsla(0., 0., 1., 1.),
            captured: hsla(0.01, 0.85, 0.55, 1.),
            heat: [
                hsla(0.52, 0.90, 0.33, 1.),
                hsla(0.07, 0.95, 0.50, 1.),
                hsla(0.00, 0.85, 0.50, 1.),
                hsla(0.83, 0.80, 0.50, 1.),
            ],
        }
    }
}
