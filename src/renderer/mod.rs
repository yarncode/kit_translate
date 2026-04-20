//! Step 4: inpainting + rendering.
//!
//! Pipeline per image:
//!   1. Inpaint — erase original text by filling each polygon with the median
//!      colour of a thin ring *outside* the polygon. That ring samples the
//!      speech-bubble interior almost perfectly, giving seamless wipes for
//!      flat manga bubbles. Simple, fast, no ML dependency.
//!   2. Render — draw the translated text back into each bounding box,
//!      auto-wrapping to fit width and auto-shrinking the font so it fits
//!      both bbox width *and* height.

mod inpaint;
mod text;

use std::path::Path;
use std::sync::Arc;

use ab_glyph::FontArc;
use anyhow::{Context, Result};
use image::{DynamicImage, RgbImage};

use crate::detector::Detection;

pub struct Renderer {
    font: Arc<FontArc>,
    /// Extra padding (in px) added around each polygon when building the
    /// inpaint mask — DB detector under-segments a bit; overshoot for safety.
    pub mask_dilate: u32,
    /// How thick the sample ring *outside* the polygon is (px).
    pub sample_ring: u32,
}

impl Renderer {
    pub fn load(font_path: &Path) -> Result<Self> {
        let abs = std::fs::canonicalize(font_path).with_context(|| {
            format!(
                "font not found at {} — run scripts/download_font.sh or pass --font",
                font_path.display()
            )
        })?;
        tracing::info!(path = %abs.display(), "loading render font");
        let bytes = std::fs::read(&abs)?;
        let font = FontArc::try_from_vec(bytes).context("invalid font file")?;
        Ok(Self {
            font: Arc::new(font),
            mask_dilate: 6,
            sample_ring: 8,
        })
    }

    /// Produce the fully-rendered output image.
    /// Only detections with `translation` set get drawn; the rest are still
    /// inpainted (text erased), so a partial-translation preview still looks clean.
    pub fn render(&self, src: &DynamicImage, detections: &[Detection]) -> RgbImage {
        let mut canvas = src.to_rgb8();

        // Pass 1: erase every detection's text region.
        for det in detections {
            inpaint::fill_polygon(
                &mut canvas,
                &det.polygon.points,
                self.mask_dilate,
                self.sample_ring,
            );
        }

        // Pass 2: draw translations.
        for det in detections {
            let Some(translation) = det.translation.as_deref() else {
                continue;
            };
            if translation.trim().is_empty() {
                continue;
            }
            text::draw_fitted_text(
                &mut canvas,
                &self.font,
                translation,
                det.bbox.x,
                det.bbox.y,
                det.bbox.w,
                det.bbox.h,
            );
        }

        canvas
    }
}
