use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

use axum::{
    body::Bytes,
    extract::{Multipart, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
};
use image::{ImageFormat, RgbImage};

use crate::detector::Detection;
use crate::state::AppState;

pub async fn handle(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Response, (StatusCode, String)> {
    let Some(renderer) = state.renderer.clone_ref_none() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "renderer not configured (no font loaded)".into(),
        ));
    };
    let _ = renderer; // ensure state.renderer isn't dropped until we copy below

    let mut image_bytes: Option<Bytes> = None;
    let mut detections_json: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?
    {
        match field.name() {
            Some("image") => {
                image_bytes = Some(
                    field
                        .bytes()
                        .await
                        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?,
                );
            }
            Some("detections") => {
                detections_json = Some(
                    field
                        .text()
                        .await
                        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?,
                );
            }
            _ => {}
        }
    }

    let image_bytes = image_bytes
        .ok_or((StatusCode::BAD_REQUEST, "missing 'image' field".into()))?;
    let detections_json = detections_json
        .ok_or((StatusCode::BAD_REQUEST, "missing 'detections' field".into()))?;
    let detections: Vec<Detection> = serde_json::from_str(&detections_json)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("bad detections JSON: {e}")))?;

    // Heavy work in a blocking task so we don't stall the async runtime.
    let state_cloned = state.clone();
    let out: RgbImage = tokio::task::spawn_blocking(move || -> anyhow::Result<RgbImage> {
        let img = image::load_from_memory(&image_bytes)?;
        let renderer = state_cloned
            .renderer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("renderer dropped"))?;
        Ok(renderer.render(&img, &detections))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let t = Instant::now();
    let mut png = Vec::with_capacity((out.width() * out.height() * 3) as usize / 2);
    out.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    tracing::info!(encode_ms = t.elapsed().as_millis(), "rendered image encoded");

    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        png,
    )
        .into_response())
}

// Small helper trait so we can peek at `Option<Renderer>` without moving it.
trait OptExt<T> {
    fn clone_ref_none(&self) -> Option<()>;
}
impl<T> OptExt<T> for Option<T> {
    fn clone_ref_none(&self) -> Option<()> {
        self.as_ref().map(|_| ())
    }
}
