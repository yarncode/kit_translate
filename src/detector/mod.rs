use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView};
use ndarray::{Array4, ArrayView2};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;

mod postprocess;

pub use postprocess::Detection;

/// Wraps a DB-style text-detection ONNX model (PaddleOCR PP-OCRv4 by default).
///
/// Inference is single-threaded behind a Mutex — ORT sessions are not Sync, and
/// for local/single-user use the simplest serialization is fine.
pub struct TextDetector {
    session: Mutex<Session>,
    /// Longer side the input image is resized to. Must be a multiple of 32.
    target_long_side: u32,
}

impl TextDetector {
    pub fn load(model_path: &Path, target_long_side: u32) -> Result<Self> {
        anyhow::ensure!(
            target_long_side % 32 == 0,
            "input_size must be a multiple of 32 (DB models stride by 32)"
        );

        let abs = std::fs::canonicalize(model_path).with_context(|| {
            format!(
                "model file not found at {} — run scripts/download_model.sh first",
                model_path.display()
            )
        })?;
        tracing::info!(path = %abs.display(), "loading detection model");

        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(num_cpus())?
            .commit_from_file(abs)?;

        Ok(Self {
            session: Mutex::new(session),
            target_long_side,
        })
    }

    /// Returns detections in the *original* image's coordinate space.
    pub fn detect(&self, img: &DynamicImage) -> Result<Vec<Detection>> {
        let (orig_w, orig_h) = img.dimensions();
        let (resized, scale_w, scale_h, target_w, target_h) =
            preprocess(img, self.target_long_side);

        let input_array = build_input_tensor(&resized, target_w, target_h);
        let input_tensor = Tensor::from_array(input_array)?;

        let mut session = self.session.lock().expect("detector mutex poisoned");
        let input_name = session.inputs[0].name.clone();
        let out_name = session
            .outputs
            .first()
            .map(|o| o.name.clone())
            .context("model has no outputs")?;

        let outputs = session.run(ort::inputs![input_name => input_tensor])?;
        let prob = outputs[out_name.as_str()].try_extract_array::<f32>()?;
        let prob = prob
            .into_dimensionality::<ndarray::Ix4>()
            .context("expected probability map of shape [1,1,H,W]")?;
        let map: ArrayView2<f32> = prob.slice(ndarray::s![0, 0, .., ..]);

        let detections = postprocess::probmap_to_detections(
            map,
            scale_w,
            scale_h,
            orig_w,
            orig_h,
        );

        Ok(detections)
    }
}

fn num_cpus() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2)
}

/// Resize so that the longer side equals `target_long_side`, then pad the
/// shorter side to a multiple of 32 with black. Returns the padded RGB image
/// plus the scale factors `(scale_w, scale_h)` from resized → original.
fn preprocess(
    img: &DynamicImage,
    target_long_side: u32,
) -> (image::RgbImage, f32, f32, u32, u32) {
    let (w, h) = img.dimensions();
    let long_side = w.max(h) as f32;
    let ratio = target_long_side as f32 / long_side;

    let new_w = ((w as f32 * ratio).round() as u32).max(32);
    let new_h = ((h as f32 * ratio).round() as u32).max(32);
    let pad_w = ((new_w + 31) / 32) * 32;
    let pad_h = ((new_h + 31) / 32) * 32;

    let resized = image::imageops::resize(
        &img.to_rgb8(),
        new_w,
        new_h,
        image::imageops::FilterType::Triangle,
    );
    let mut padded = image::RgbImage::from_pixel(pad_w, pad_h, image::Rgb([0, 0, 0]));
    image::imageops::overlay(&mut padded, &resized, 0, 0);

    let scale_w = w as f32 / new_w as f32;
    let scale_h = h as f32 / new_h as f32;
    (padded, scale_w, scale_h, pad_w, pad_h)
}

/// Build NCHW float tensor with PP-OCR mean/std normalization.
fn build_input_tensor(rgb: &image::RgbImage, w: u32, h: u32) -> Array4<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let (w, h) = (w as usize, h as usize);
    let mut arr = Array4::<f32>::zeros((1, 3, h, w));
    for (x, y, px) in rgb.enumerate_pixels() {
        let (x, y) = (x as usize, y as usize);
        for c in 0..3 {
            let v = px.0[c] as f32 / 255.0;
            arr[[0, c, y, x]] = (v - MEAN[c]) / STD[c];
        }
    }
    arr
}
