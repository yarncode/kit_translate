//! Step 2: text recognition.
//!
//! Wraps a PaddleOCR PP-OCRv3 CRNN+CTC recognition model exported to ONNX.
//! Input layout: NCHW float32, height fixed at 48, width dynamic, RGB normalized
//! to [-1, 1] via `(x/255 - 0.5) / 0.5`.
//! Output layout: [N, T, C] log-probs where C = `dict.len() + 2` (blank at 0,
//! dict chars at 1..=N, ASCII space at the last index — PaddleOCR convention).

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use image::{imageops::FilterType, DynamicImage, GenericImageView, RgbImage};
use ndarray::Array4;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::Serialize;

use crate::detector::Detection;

const REC_HEIGHT: u32 = 48;
const REC_MAX_WIDTH: u32 = 320;

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct RecognizedText {
    pub text: String,
    pub confidence: f32,
    /// True if the crop was rotated 90° before OCR (vertical text reading down).
    pub rotated: bool,
}

pub struct TextRecognizer {
    session: Mutex<Session>,
    /// Output index → character. Index 0 stays empty (CTC blank).
    charset: Vec<String>,
}

impl TextRecognizer {
    pub fn load(model_path: &Path, dict_path: &Path) -> Result<Self> {
        let model_abs = std::fs::canonicalize(model_path).with_context(|| {
            format!("recognition model not found at {}", model_path.display())
        })?;
        let dict_abs = std::fs::canonicalize(dict_path).with_context(|| {
            format!("recognition dict not found at {}", dict_path.display())
        })?;
        tracing::info!(model = %model_abs.display(), dict = %dict_abs.display(), "loading recognizer");

        let raw_dict = std::fs::read_to_string(&dict_abs)?;
        let mut charset: Vec<String> = Vec::with_capacity(raw_dict.lines().count() + 2);
        // Index 0 = CTC blank. We never emit it but the offset matters for decoding.
        charset.push(String::new());
        for line in raw_dict.lines() {
            // PaddleOCR dicts have one symbol per line, never trim — the literal
            // space character is a meaningful entry.
            charset.push(line.to_string());
        }
        // PaddleOCR appends an explicit space class at the end of the output dim.
        charset.push(" ".to_string());

        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(num_cpus())?
            .commit_from_file(model_abs)?;

        tracing::info!(classes = charset.len(), "recognizer ready");
        Ok(Self {
            session: Mutex::new(session),
            charset,
        })
    }

    /// Recognize text inside every detection. Detections are mutated to attach
    /// their `text` field.
    pub fn recognize_all(&self, image: &DynamicImage, detections: &mut [Detection]) {
        for d in detections.iter_mut() {
            match self.recognize_one(image, d) {
                Ok(rec) => d.text = Some(rec),
                Err(e) => tracing::warn!(error = %e, "recognize_one failed"),
            }
        }
    }

    fn recognize_one(&self, image: &DynamicImage, det: &Detection) -> Result<RecognizedText> {
        let crop = crop_detection(image, det);
        let (cw, ch) = crop.dimensions();
        // Heuristic: a clearly-tall-and-narrow box is vertical Japanese text.
        // Rotate 90° clockwise so the rightmost column becomes the top row,
        // i.e. left-to-right horizontal as the model expects.
        let rotated = ch > cw && (ch as f32 / cw.max(1) as f32) > 1.5;
        let work = if rotated {
            DynamicImage::ImageRgb8(rotate_90_cw(&crop))
        } else {
            DynamicImage::ImageRgb8(crop)
        };

        let (input, target_w) = build_rec_tensor(&work);
        let input_tensor = Tensor::from_array(input)?;

        let mut session = self.session.lock().expect("recognizer mutex poisoned");
        let input_name = session.inputs[0].name.clone();
        let output_name = session
            .outputs
            .first()
            .map(|o| o.name.clone())
            .context("rec model has no outputs")?;
        let outputs = session.run(ort::inputs![input_name => input_tensor])?;

        let logits = outputs[output_name.as_str()].try_extract_array::<f32>()?;
        let logits = logits
            .into_dimensionality::<ndarray::Ix3>()
            .context("expected rec output of shape [N, T, C]")?;

        let (text, confidence) = ctc_greedy_decode(logits.view(), &self.charset);

        tracing::debug!(
            chars = text.chars().count(),
            score = confidence,
            rotated,
            target_w,
            "recognized"
        );

        Ok(RecognizedText {
            text,
            confidence,
            rotated,
        })
    }
}

fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
}

/// Crop the axis-aligned bounding box, with a small padding so we don't shave
/// off ascenders / descenders.
fn crop_detection(image: &DynamicImage, det: &Detection) -> RgbImage {
    let (img_w, img_h) = image.dimensions();
    let pad: i32 = 2;
    let x0 = (det.bbox.x as i32 - pad).max(0) as u32;
    let y0 = (det.bbox.y as i32 - pad).max(0) as u32;
    let x1 = ((det.bbox.x + det.bbox.w) as i32 + pad).min(img_w as i32) as u32;
    let y1 = ((det.bbox.y + det.bbox.h) as i32 + pad).min(img_h as i32) as u32;
    let w = (x1 - x0).max(1);
    let h = (y1 - y0).max(1);
    image.crop_imm(x0, y0, w, h).to_rgb8()
}

fn rotate_90_cw(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut out = RgbImage::new(h, w);
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            out.put_pixel(h - 1 - y, x, *p);
        }
    }
    out
}

/// Resize so height = REC_HEIGHT keeping aspect, clamp width to REC_MAX_WIDTH,
/// then right-pad with zeros to a multiple of 32 (the model strides by ~8 in
/// the time dim, and most exports prefer width-padded inputs).
fn build_rec_tensor(img: &DynamicImage) -> (Array4<f32>, u32) {
    let (w, h) = img.dimensions();
    let ratio = w as f32 / h as f32;
    let mut resized_w = (REC_HEIGHT as f32 * ratio).ceil() as u32;
    if resized_w < 16 {
        resized_w = 16;
    }
    if resized_w > REC_MAX_WIDTH {
        resized_w = REC_MAX_WIDTH;
    }
    // Pad to next multiple of 32 to keep ONNX shape inference happy and to give
    // CTC a few extra blank frames at the end.
    let pad_w = ((resized_w + 31) / 32 * 32).max(32);

    let resized = image::imageops::resize(&img.to_rgb8(), resized_w, REC_HEIGHT, FilterType::Triangle);

    let (h, w) = (REC_HEIGHT as usize, pad_w as usize);
    let mut arr = Array4::<f32>::zeros((1, 3, h, w));
    for (x, y, px) in resized.enumerate_pixels() {
        let (x, y) = (x as usize, y as usize);
        for c in 0..3 {
            // PaddleOCR rec normalization: (x/255 - 0.5) / 0.5  ==  2x/255 - 1
            arr[[0, c, y, x]] = (px.0[c] as f32 / 255.0 - 0.5) / 0.5;
        }
    }
    (arr, pad_w)
}

/// Greedy CTC decode. Per-frame argmax → collapse repeats → drop blanks.
/// Confidence is the average per-character softmax probability.
fn ctc_greedy_decode(
    logits: ndarray::ArrayView3<f32>,
    charset: &[String],
) -> (String, f32) {
    let (_n, t, c) = (logits.shape()[0], logits.shape()[1], logits.shape()[2]);

    let mut text = String::new();
    let mut sum_conf = 0.0f32;
    let mut count = 0usize;
    let mut prev_idx: i32 = -1;

    for ti in 0..t {
        let row = logits.slice(ndarray::s![0, ti, ..]);
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for ci in 0..c {
            let v = row[ci];
            if v > best_val {
                best_val = v;
                best_idx = ci;
            }
        }
        if best_idx == 0 {
            prev_idx = -1; // blank — reset the dedup window
            continue;
        }
        if best_idx as i32 == prev_idx {
            continue;
        }
        prev_idx = best_idx as i32;
        if let Some(ch) = charset.get(best_idx) {
            text.push_str(ch);
            sum_conf += best_val;
            count += 1;
        }
    }

    let confidence = if count == 0 { 0.0 } else { sum_conf / count as f32 };
    (text, confidence)
}
