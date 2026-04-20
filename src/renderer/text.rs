//! Fit a line of translated text inside a bounding box: greedy word-wrap, then
//! shrink the font size until everything fits both the width and the height.

use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use image::{Rgb, RgbImage};
use imageproc::drawing::draw_text_mut;

const MIN_SIZE: f32 = 10.0;
const MAX_SIZE: f32 = 48.0;
const LINE_GAP_RATIO: f32 = 0.22;
/// Text colour (near-black, slightly warm to avoid clashing with paper tones).
const INK: Rgb<u8> = Rgb([18, 18, 18]);
/// Soft outline for contrast against patterned backgrounds (SFX etc).
const HALO: Rgb<u8> = Rgb([255, 255, 255]);

pub fn draw_fitted_text(
    canvas: &mut RgbImage,
    font: &FontArc,
    raw_text: &str,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) {
    if w < 4 || h < 4 {
        return;
    }
    let text = raw_text.trim();
    if text.is_empty() {
        return;
    }

    // Start from ~80% of box height, clamp to sane range.
    let start = (h as f32 * 0.8).clamp(MIN_SIZE, MAX_SIZE);
    let (size, lines) = shrink_to_fit(font, text, w as f32, h as f32, start);

    let scale = PxScale::from(size);
    let scaled = font.as_scaled(scale);
    let line_h = (size + size * LINE_GAP_RATIO).round();

    let total_h = line_h * lines.len() as f32;
    let start_y = y as f32 + ((h as f32 - total_h) / 2.0).max(0.0);

    for (i, line) in lines.iter().enumerate() {
        let line_w = measure(font, line, scale);
        let draw_x = (x as f32 + (w as f32 - line_w) / 2.0).max(x as f32) as i32;
        let draw_y = (start_y + i as f32 * line_h).round() as i32;

        // White halo — offset draws at ±1px so text stays legible on noisy bg.
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            draw_text_mut(
                canvas,
                HALO,
                draw_x + dx,
                draw_y + dy,
                scale,
                font,
                line,
            );
        }
        draw_text_mut(canvas, INK, draw_x, draw_y, scale, font, line);

        let _ = scaled.ascent(); // keep type known; silences unused warning on some toolchains
    }
}

/// Greedy word-wrap; if a single word is wider than the box, break it by chars.
fn wrap(font: &FontArc, text: &str, max_w: f32, scale: PxScale) -> Vec<String> {
    let space_w = measure(font, " ", scale);
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0.0f32;

    for raw_token in text.split_whitespace() {
        for token in split_if_too_wide(font, raw_token, max_w, scale) {
            let token_w = measure(font, &token, scale);
            let needed = if cur.is_empty() { token_w } else { cur_w + space_w + token_w };
            if needed <= max_w || cur.is_empty() {
                if !cur.is_empty() {
                    cur.push(' ');
                    cur_w += space_w;
                }
                cur.push_str(&token);
                cur_w += token_w;
            } else {
                lines.push(std::mem::take(&mut cur));
                cur.push_str(&token);
                cur_w = token_w;
            }
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

fn split_if_too_wide(font: &FontArc, token: &str, max_w: f32, scale: PxScale) -> Vec<String> {
    if measure(font, token, scale) <= max_w {
        return vec![token.to_string()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in token.chars() {
        let trial = format!("{cur}{ch}");
        if measure(font, &trial, scale) > max_w && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn measure(font: &FontArc, s: &str, scale: PxScale) -> f32 {
    let scaled = font.as_scaled(scale);
    let mut width = 0.0f32;
    let mut prev: Option<ab_glyph::GlyphId> = None;
    for c in s.chars() {
        let id = font.glyph_id(c);
        if let Some(p) = prev {
            width += scaled.kern(p, id);
        }
        width += scaled.h_advance(id);
        prev = Some(id);
    }
    width
}

fn shrink_to_fit(
    font: &FontArc,
    text: &str,
    max_w: f32,
    max_h: f32,
    start: f32,
) -> (f32, Vec<String>) {
    let mut size = start;
    loop {
        let scale = PxScale::from(size);
        let lines = wrap(font, text, max_w, scale);
        let line_h = size + size * LINE_GAP_RATIO;
        let total_h = line_h * lines.len() as f32;
        let widest = lines
            .iter()
            .map(|l| measure(font, l, scale))
            .fold(0.0f32, f32::max);

        if (widest <= max_w && total_h <= max_h) || size <= MIN_SIZE {
            return (size, lines);
        }
        // Shrink ~8% per step; converges in <20 iterations from 48px to 10px.
        size = (size * 0.92).max(MIN_SIZE);
    }
}
