//! The goban: geometry (pixel ↔ intersection), and painting of the board, stones and
//! analysis overlays on a GPUI `canvas`.
//!
//! Geometry is recomputed from the canvas bounds on every frame, so any window size
//! works; the last geometry is shared with the view for hit testing pointer events.

use std::cell::Cell;
use std::rc::Rc;

use gomoku::board::{pos_name, xy, Pos, N};
use gpui_kit::{
    canvas, linear_color_stop, linear_gradient, point, px, quad, size, App, BorderStyle, Bounds, BoxShadow, Corners,
    Edges, Hsla, IntoElement, PathBuilder, Pixels, Point, SharedString, Styled, TextAlign, TextRun, Window,
};

use super::game::HoverHint;
use super::palette::BoardPalette;

/// Space around the outer lines, in grid steps: room for stones and coordinates.
const MARGIN: f32 = 1.15;
const STAR_POINTS: [usize; 3] = [3, 9, 15];

/// Board placement within the canvas, in window pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    /// Centre of the top-left intersection (A19).
    pub origin: (f32, f32),
    /// Distance between neighbouring lines.
    pub step: f32,
}

impl Geometry {
    /// Largest square board that fits `(x, y, width, height)`, centred. None if too small.
    pub fn fit(x: f32, y: f32, width: f32, height: f32) -> Option<Geometry> {
        if ![x, y, width, height].iter().all(|v| v.is_finite()) {
            return None;
        }
        let side = width.min(height);
        if side < 40. {
            return None;
        }
        let step = side / ((N - 1) as f32 + 2. * MARGIN);
        let span = step * (N - 1) as f32;
        Some(Geometry { origin: (x + (width - span) / 2., y + (height - span) / 2.), step })
    }

    pub fn center(&self, col: usize, row: usize) -> (f32, f32) {
        (self.origin.0 + col as f32 * self.step, self.origin.1 + row as f32 * self.step)
    }

    /// Intersection under a point: the nearest one, if the point is within half a step.
    pub fn hit(&self, x: f32, y: f32) -> Option<(usize, usize)> {
        let fx = (x - self.origin.0) / self.step;
        let fy = (y - self.origin.1) / self.step;
        if !fx.is_finite() || !fy.is_finite() {
            return None;
        }
        let (cx, cy) = (fx.round(), fy.round());
        let max = (N - 1) as f32;
        if cx < 0. || cy < 0. || cx > max || cy > max {
            return None;
        }
        Some((cx as usize, cy as usize))
    }

    /// Wooden square, `(x, y, side)`.
    pub fn board_rect(&self) -> (f32, f32, f32) {
        let m = MARGIN * self.step;
        (self.origin.0 - m, self.origin.1 - m, self.step * (N - 1) as f32 + 2. * m)
    }
}

/// Everything the board paints this frame, prepared by the view.
pub struct BoardScene {
    pub palette: BoardPalette,
    /// (position, player) for every stone on the board.
    pub stones: Vec<(Pos, u8)>,
    pub last_move: Option<Pos>,
    pub winning: Vec<Pos>,
    /// Recently captured stones (position, owner) and how visible they still are (0..1).
    pub flash: Vec<(Pos, u8)>,
    pub flash_alpha: f32,
    pub hover: Option<(Pos, HoverHint)>,
    /// Suggested move and the side it is for.
    pub suggestion: Option<(Pos, u8)>,
    /// Root candidates: position, rank (1 = best), score label.
    pub candidates: Vec<(Pos, usize, SharedString)>,
    /// Principal variation: position, number, player.
    pub pv: Vec<(Pos, usize, u8)>,
    /// Threat dots: position, level 0..3, true for the side to move.
    pub heat: Vec<(Pos, usize, bool)>,
}

/// Heat level (0..3) of an engine P4 threat code, None for no threat.
pub fn heat_level(code: u8) -> Option<usize> {
    match code {
        0 => None,
        1..=4 => Some(0),
        5..=7 => Some(1),
        8..=10 => Some(2),
        _ => Some(3),
    }
}

pub const HEAT_LABELS: [&str; 4] = ["Two / blocked three", "Free three", "Four", "Open four / five"];

/// The board element. `geometry` receives the layout used for this frame.
pub fn board_canvas(scene: BoardScene, geometry: Rc<Cell<Option<Geometry>>>) -> impl IntoElement {
    canvas(
        move |bounds, _, _| {
            let g = Geometry::fit(
                f32::from(bounds.origin.x),
                f32::from(bounds.origin.y),
                f32::from(bounds.size.width),
                f32::from(bounds.size.height),
            );
            geometry.set(g);
            g
        },
        move |_, g, window, cx| {
            if let Some(g) = g {
                paint(&scene, &g, window, cx);
            }
        },
    )
    .size_full()
}

fn pt(p: (f32, f32)) -> Point<Pixels> {
    point(px(p.0), px(p.1))
}

fn at(g: &Geometry, p: Pos) -> Point<Pixels> {
    let (x, y) = xy(p);
    pt(g.center(x, y))
}

fn disc(window: &mut Window, c: Point<Pixels>, r: f32, color: Hsla) {
    let b = Bounds::centered_at(c, size(px(2. * r), px(2. * r)));
    window.paint_quad(quad(b, Corners::all(px(r)), color, Edges::all(px(0.)), color, BorderStyle::default()));
}

fn ring(window: &mut Window, c: Point<Pixels>, r: f32, width: f32, color: Hsla) {
    let b = Bounds::centered_at(c, size(px(2. * r), px(2. * r)));
    window.paint_quad(quad(
        b,
        Corners::all(px(r)),
        gpui_kit::transparent_black(),
        Edges::all(px(width)),
        color,
        BorderStyle::default(),
    ));
}

fn line(window: &mut Window, from: Point<Pixels>, to: Point<Pixels>, width: f32, color: Hsla) {
    let mut b = PathBuilder::stroke(px(width));
    b.move_to(from);
    b.line_to(to);
    if let Ok(path) = b.build() {
        window.paint_path(path, color);
    }
}

fn text(window: &mut Window, cx: &mut App, s: &str, c: Point<Pixels>, font_size: f32, color: Hsla) {
    let font = window.text_style().font();
    let run = TextRun { len: s.len(), font, color, background_color: None, underline: None, strikethrough: None };
    let shaped = window.text_system().shape_line(SharedString::from(s.to_string()), px(font_size), &[run], None);
    let line_height = px(font_size * 1.2);
    let origin = point(c.x - shaped.width() / 2., c.y - line_height / 2.);
    let _ = shaped.paint(origin, line_height, TextAlign::Left, None, window, cx);
}

/// A shaded stone: drop shadow, body, inner shade toward the lower right, soft highlight.
fn stone(window: &mut Window, pal: &BoardPalette, c: Point<Pixels>, r: f32, player: u8, alpha: f32) {
    let (body, shade, shine) = if player == 0 {
        (pal.black_stone, pal.black_shade, pal.black_shine)
    } else {
        (pal.white_stone, pal.white_shade, pal.white_shine)
    };
    let b = Bounds::centered_at(c, size(px(2. * r), px(2. * r)));
    let radii = Corners::all(px(r));
    if alpha >= 1. {
        window.paint_drop_shadows(
            b,
            radii,
            &[BoxShadow::new(px(r * 0.10), px(r * 0.16), pal.stone_shadow).blur_radius(px(r * 0.22))],
        );
    }
    window.paint_quad(quad(b, radii, body.opacity(alpha), Edges::all(px(0.)), body, BorderStyle::default()));
    window.paint_inset_shadows(
        b,
        radii,
        &[BoxShadow::new(px(-r * 0.30), px(-r * 0.36), shade.opacity(alpha)).blur_radius(px(r * 0.55)).inset()],
    );
    // Highlight: a blurred blob up and to the left of the centre.
    let hl = Bounds::centered_at(point(c.x - px(r * 0.32), c.y - px(r * 0.36)), size(px(r * 0.5), px(r * 0.4)));
    window.paint_drop_shadows(
        hl,
        Corners::all(px(r * 0.25)),
        &[BoxShadow::new(px(0.), px(0.), shine.opacity(alpha)).blur_radius(px(r * 0.22))],
    );
}

fn paint(scene: &BoardScene, g: &Geometry, window: &mut Window, cx: &mut App) {
    let pal = &scene.palette;
    let step = g.step;
    let r = step * 0.47;

    // Wood.
    let (bx, by, side) = g.board_rect();
    let wood = Bounds { origin: point(px(bx), px(by)), size: size(px(side), px(side)) };
    let corner = Corners::all(px((step * 0.25).min(8.)));
    window.paint_drop_shadows(
        wood,
        corner,
        &[BoxShadow::new(px(0.), px(step * 0.12), pal.stone_shadow).blur_radius(px(step * 0.4))],
    );
    window.paint_quad(quad(
        wood,
        corner,
        linear_gradient(135., linear_color_stop(pal.wood_light, 0.), linear_color_stop(pal.wood_dark, 1.)),
        Edges::all(px(1.)),
        pal.wood_edge,
        BorderStyle::default(),
    ));

    // Grid, snapped to device pixels so every line has the same weight.
    let sf = window.scale_factor().max(0.5);
    let snap = |v: f32| (v * sf).round() / sf;
    let lw = ((step * 0.035).clamp(1., 2.) * sf).round().max(1.) / sf;
    let (left, top) = g.center(0, 0);
    let (right, bottom) = g.center(N - 1, N - 1);
    let (left, top, right, bottom) = (snap(left), snap(top), snap(right), snap(bottom));
    for i in 0..N {
        let (x, y) = g.center(i, i);
        let (x, y) = (snap(x) - lw / 2., snap(y) - lw / 2.);
        let row = Bounds { origin: point(px(left - lw / 2.), px(y)), size: size(px(right - left + lw), px(lw)) };
        let col = Bounds { origin: point(px(x), px(top - lw / 2.)), size: size(px(lw), px(bottom - top + lw)) };
        window.paint_quad(gpui_kit::fill(row, pal.grid));
        window.paint_quad(gpui_kit::fill(col, pal.grid));
    }
    for &sx in &STAR_POINTS {
        for &sy in &STAR_POINTS {
            disc(window, pt(g.center(sx, sy)), (step * 0.1).max(2.), pal.grid);
        }
    }

    // Coordinates: letters above and below, numbers left and right (as pos_name spells them).
    let font_size = (step * 0.36).clamp(8., 15.);
    let off = step * 0.78;
    for i in 0..N {
        let name = pos_name(gomoku::board::pos(i, i));
        let (col, row) = name.split_at(1);
        let (x, y) = g.center(i, i);
        let (_, top) = g.center(i, 0);
        let (_, bottom) = g.center(i, N - 1);
        let (left, _) = g.center(0, i);
        let (right, _) = g.center(N - 1, i);
        text(window, cx, col, pt((x, top - off)), font_size, pal.label);
        text(window, cx, col, pt((x, bottom + off)), font_size, pal.label);
        text(window, cx, row, pt((left - off, y)), font_size, pal.label);
        text(window, cx, row, pt((right + off, y)), font_size, pal.label);
    }

    // Threat heat under the stones layer (cells are empty).
    for &(p, level, mine) in &scene.heat {
        let c = at(g, p);
        let rr = step * (0.10 + 0.04 * level as f32);
        let color = pal.heat[level.min(3)];
        if mine {
            disc(window, c, rr, color.opacity(0.9));
        } else {
            ring(window, c, rr + 1., (step * 0.05).max(1.5), color.opacity(0.9));
        }
    }

    // Stones.
    for &(p, player) in &scene.stones {
        stone(window, pal, at(g, p), r, player, 1.);
    }

    // Captured stones fading out, crossed in red.
    if scene.flash_alpha > 0. {
        for &(p, player) in &scene.flash {
            let c = at(g, p);
            stone(window, pal, c, r, player, 0.75 * scene.flash_alpha);
            ring(window, c, r, (step * 0.08).max(2.), pal.captured.opacity(scene.flash_alpha));
        }
    }

    // Winning five.
    for &p in &scene.winning {
        ring(window, at(g, p), r * 1.02, (step * 0.1).max(2.), pal.winning);
    }

    // Last move.
    if let Some(p) = scene.last_move {
        disc(window, at(g, p), r * 0.28, pal.last_move);
    }

    // Principal variation as numbered translucent stones (empty cells only).
    let small = (step * 0.42).clamp(8., 16.);
    for &(p, n, player) in &scene.pv {
        let c = at(g, p);
        stone(window, pal, c, r * 0.92, player, 0.55);
        let ink = if player == 0 { pal.white_stone } else { pal.black_stone };
        text(window, cx, &n.to_string(), c, small, ink);
    }

    // Root candidates: numbered badges with their score below.
    for (p, rank, score) in &scene.candidates {
        let c = at(g, *p);
        let fill = if *rank == 1 { pal.candidate_best } else { pal.candidate };
        disc(window, c, r * 0.62, fill);
        text(window, cx, &rank.to_string(), c, small, pal.candidate_text);
        let below = point(c.x, c.y + px(r * 0.95));
        let tiny = (step * 0.28).clamp(7., 12.);
        let bw = tiny * 0.62 * score.len() as f32 + 4.;
        let b = Bounds::centered_at(below, size(px(bw), px(tiny * 1.25)));
        window.paint_quad(quad(b, Corners::all(px(3.)), fill, Edges::all(px(0.)), fill, BorderStyle::default()));
        text(window, cx, score, below, tiny, pal.candidate_text);
    }

    // Suggested move.
    if let Some((p, player)) = scene.suggestion {
        let c = at(g, p);
        stone(window, pal, c, r, player, 0.5);
        ring(window, c, r * 1.12, (step * 0.1).max(2.), pal.suggestion);
    }

    // Hover feedback.
    match scene.hover {
        Some((p, HoverHint::Ghost(player))) => stone(window, pal, at(g, p), r, player, 0.45),
        Some((p, HoverHint::Forbidden)) => {
            let c = at(g, p);
            let d = px(r * 0.6);
            let w = (step * 0.12).max(2.);
            line(window, point(c.x - d, c.y - d), point(c.x + d, c.y + d), w, pal.forbidden);
            line(window, point(c.x - d, c.y + d), point(c.x + d, c.y - d), w, pal.forbidden);
        }
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_the_smaller_side_and_centres() {
        let g = Geometry::fit(0., 0., 1000., 600.).unwrap();
        let (bx, by, side) = g.board_rect();
        assert!((side - 600.).abs() < 0.01);
        assert!((by - 0.).abs() < 0.01);
        assert!((bx - 200.).abs() < 0.01);
        // Corner intersections are symmetric around the centre.
        let (x0, y0) = g.center(0, 0);
        let (x1, y1) = g.center(N - 1, N - 1);
        assert!(((x0 + x1) / 2. - 500.).abs() < 0.01);
        assert!(((y0 + y1) / 2. - 300.).abs() < 0.01);
    }

    #[test]
    fn too_small_or_degenerate_bounds_give_no_board() {
        assert!(Geometry::fit(0., 0., 10., 500.).is_none());
        assert!(Geometry::fit(0., 0., f32::NAN, 500.).is_none());
        assert!(Geometry::fit(0., 0., 0., 0.).is_none());
    }

    #[test]
    fn hit_round_trips_every_intersection() {
        let g = Geometry::fit(37., 12., 800., 750.).unwrap();
        for y in 0..N {
            for x in 0..N {
                let (cx, cy) = g.center(x, y);
                assert_eq!(g.hit(cx, cy), Some((x, y)));
                // Anywhere within the cell's square snaps to the same intersection.
                let q = g.step * 0.45;
                assert_eq!(g.hit(cx + q, cy - q), Some((x, y)));
            }
        }
    }

    #[test]
    fn hit_outside_the_grid_is_none() {
        let g = Geometry::fit(0., 0., 600., 600.).unwrap();
        let (x0, y0) = g.center(0, 0);
        assert_eq!(g.hit(x0 - g.step * 0.6, y0), None);
        assert_eq!(g.hit(x0, y0 - g.step * 0.6), None);
        let (x1, y1) = g.center(N - 1, N - 1);
        assert_eq!(g.hit(x1 + g.step * 0.6, y1), None);
        assert_eq!(g.hit(-5000., 1e9), None);
        assert_eq!(g.hit(f32::NAN, 3.), None);
    }

    #[test]
    fn labels_follow_pos_name() {
        assert_eq!(pos_name(gomoku::board::pos(0, 0)), "A19");
        assert_eq!(pos_name(gomoku::board::pos(8, 8)), "J11");
        assert_eq!(pos_name(gomoku::board::pos(18, 18)), "T1");
    }

    #[test]
    fn heat_levels_cover_all_codes() {
        assert_eq!(heat_level(0), None);
        assert_eq!(heat_level(gomoku::pattern::P4_F2), Some(0));
        assert_eq!(heat_level(gomoku::pattern::P4_F3), Some(1));
        assert_eq!(heat_level(gomoku::pattern::P4_B4), Some(2));
        assert_eq!(heat_level(gomoku::pattern::P4_F4), Some(3));
        assert_eq!(heat_level(gomoku::pattern::P4_FIVE), Some(3));
    }
}
