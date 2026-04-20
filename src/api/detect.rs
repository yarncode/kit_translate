use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::{Multipart, Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};

use crate::detector::Detection;
use crate::state::AppState;

#[derive(Deserialize, Default)]
pub struct DetectQuery {
    /// `?ocr=false` to skip Step 2 even when a recognizer is loaded.
    #[serde(default = "default_true")]
    pub ocr: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Serialize)]
pub struct DetectResponse {
    pub width: u32,
    pub height: u32,
    pub detect_ms: u128,
    pub ocr_ms: u128,
    pub ocr_enabled: bool,
    pub detections: Vec<Detection>,
}

pub async fn handle(
    State(state): State<Arc<AppState>>,
    Query(q): Query<DetectQuery>,
    mut multipart: Multipart,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let mut bytes: Option<bytes::Bytes> = None;
    while let Some(field) = multipart.next_field().await.map_err(bad_request)? {
        if field.name() == Some("image") {
            bytes = Some(field.bytes().await.map_err(bad_request)?);
            break;
        }
    }
    let bytes = bytes.ok_or((StatusCode::BAD_REQUEST, "missing 'image' field".into()))?;

    let want_ocr = q.ocr && state.recognizer.is_some();

    let state_cloned = state.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<DetectResponse> {
        let img = image::load_from_memory(&bytes)?;
        let (w, h) = (img.width(), img.height());

        let t_det = Instant::now();
        let mut detections = state_cloned.detector.detect(&img)?;
        let detect_ms = t_det.elapsed().as_millis();

        let mut ocr_ms = 0u128;
        if want_ocr {
            if let Some(rec) = state_cloned.recognizer.as_ref() {
                let t_ocr = Instant::now();
                rec.recognize_all(&img, &mut detections);
                ocr_ms = t_ocr.elapsed().as_millis();
            }
        }

        Ok(DetectResponse {
            width: w,
            height: h,
            detect_ms,
            ocr_ms,
            ocr_enabled: want_ocr,
            detections,
        })
    })
    .await
    .map_err(internal)?
    .map_err(internal)?;

    tracing::info!(
        count = result.detections.len(),
        det_ms = result.detect_ms,
        ocr_ms = result.ocr_ms,
        ocr = result.ocr_enabled,
        "detect+ocr complete"
    );
    Ok(Json(result))
}

fn bad_request<E: std::fmt::Display>(e: E) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, e.to_string())
}
fn internal<E: std::fmt::Display>(e: E) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}
