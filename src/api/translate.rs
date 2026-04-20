use std::sync::Arc;
use std::time::Instant;

use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use serde::{Deserialize, Serialize};

use crate::detector::Detection;
use crate::state::AppState;

#[derive(Deserialize)]
pub struct TranslateRequest {
    pub detections: Vec<Detection>,
}

#[derive(Serialize)]
pub struct TranslateResponse {
    pub translate_ms: u128,
    pub translated: usize,
    pub detections: Vec<Detection>,
}

pub async fn handle(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TranslateRequest>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let Some(translator) = state.translator.as_ref() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "translator not configured on this server".into(),
        ));
    };

    let mut detections = req.detections;
    let t = Instant::now();
    translator
        .translate_all(&mut detections)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;
    let translate_ms = t.elapsed().as_millis();

    let translated = detections.iter().filter(|d| d.translation.is_some()).count();

    tracing::info!(count = translated, ms = translate_ms, "translate complete");

    Ok(Json(TranslateResponse {
        translate_ms,
        translated,
        detections,
    }))
}
