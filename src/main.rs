use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use anyhow::Result;
use axum::{routing::{get, post}, Router};
use clap::Parser;
use tower_http::{cors::CorsLayer, limit::RequestBodyLimitLayer, services::ServeDir, trace::TraceLayer};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

mod api;
mod detector;
mod recognizer;
mod renderer;
mod state;
mod translator;

use detector::TextDetector;
use recognizer::TextRecognizer;
use renderer::Renderer;
use state::AppState;
use translator::{Translator, TranslatorConfig};

#[derive(Parser, Debug)]
#[command(name = "kit_translate")]
struct Args {
    #[arg(long, default_value = "0.0.0.0:8080")]
    bind: SocketAddr,

    // -------- Step 1: detection --------
    #[arg(long, default_value = "models/ppocr_v4_det.onnx")]
    model: PathBuf,

    /// Longer side the image is resized to before inference. Larger = more
    /// accurate on small text but slower and heavier on memory.
    #[arg(long, default_value_t = 960)]
    input_size: u32,

    // -------- Step 2: recognition --------

    /// Optional Step 2 recognition model (PaddleOCR PP-OCRv3 rec ONNX).
    /// If absent, the server runs detection-only.
    #[arg(long, default_value = "models/ppocr_v3_japan_rec.onnx")]
    rec_model: PathBuf,

    /// Charset file matching the rec model. Required when --rec-model is provided.
    #[arg(long, default_value = "models/japan_dict.txt")]
    rec_dict: PathBuf,

    // -------- Step 3: translation --------

    /// OpenAI-compatible LLM endpoint. Ollama's is `http://localhost:11434/v1`.
    #[arg(long, default_value = "http://localhost:11434/v1")]
    llm_endpoint: String,

    /// Model name at the endpoint, e.g. `qwen2.5:7b`, `gemma3:4b`, `aya-expanse:8b`.
    #[arg(long, default_value = "qwen2.5:7b")]
    llm_model: String,

    /// Optional bearer token (leave empty for local Ollama).
    #[arg(long, default_value = "")]
    llm_api_key: String,

    /// Source language written into the prompt.
    #[arg(long, default_value = "Japanese")]
    source_lang: String,

    /// Target language written into the prompt.
    #[arg(long, default_value = "Vietnamese")]
    target_lang: String,

    /// Number of bubbles per LLM request. Bigger batches give the model more
    /// context but use more tokens per call.
    #[arg(long, default_value_t = 8)]
    llm_batch_size: usize,

    /// Per-request timeout in seconds.
    #[arg(long, default_value_t = 120)]
    llm_timeout_secs: u64,

    /// Disable Step 3 even if endpoint is reachable.
    #[arg(long, default_value_t = false)]
    no_translate: bool,

    // -------- Step 4: rendering --------

    /// TTF/OTF font used when rendering translated text. Must cover the
    /// target language's glyphs (for Vietnamese: include Latin + diacritics).
    #[arg(long, default_value = "models/render.ttf")]
    font: PathBuf,

    // -------- Frontend --------

    /// Directory with the built Vue frontend. If absent, only the API is served.
    #[arg(long, default_value = "frontend/dist")]
    static_dir: PathBuf,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,kit_translate=debug")))
        .with(tracing_subscriber::fmt::layer())
        .init();

    let args = Args::parse();
    tracing::info!(?args, "starting kit_translate");

    let detector = TextDetector::load(&args.model, args.input_size)?;

    let recognizer = if args.rec_model.is_file() && args.rec_dict.is_file() {
        Some(TextRecognizer::load(&args.rec_model, &args.rec_dict)?)
    } else {
        tracing::warn!(
            model = %args.rec_model.display(),
            dict = %args.rec_dict.display(),
            "rec model or dict missing — running detection-only"
        );
        None
    };

    let translator = if args.no_translate {
        None
    } else {
        let api_key = (!args.llm_api_key.is_empty()).then_some(args.llm_api_key.clone());
        let cfg = TranslatorConfig {
            endpoint: args.llm_endpoint.clone(),
            model: args.llm_model.clone(),
            source_lang: args.source_lang.clone(),
            target_lang: args.target_lang.clone(),
            batch_size: args.llm_batch_size.max(1),
            api_key,
            timeout: Duration::from_secs(args.llm_timeout_secs),
            temperature: 0.2,
        };
        match Translator::new(cfg) {
            Ok(t) => {
                if t.ping().await {
                    tracing::info!(endpoint = %args.llm_endpoint, model = %args.llm_model, "translator ready");
                } else {
                    tracing::warn!(
                        endpoint = %args.llm_endpoint,
                        "LLM endpoint unreachable — translate API will return 503 until it comes up"
                    );
                }
                Some(t)
            }
            Err(e) => {
                tracing::warn!(error = %e, "failed to build translator — Step 3 disabled");
                None
            }
        }
    };

    let renderer = if args.font.is_file() {
        match Renderer::load(&args.font) {
            Ok(r) => Some(r),
            Err(e) => {
                tracing::warn!(error = %e, "failed to load font — Step 4 disabled");
                None
            }
        }
    } else {
        tracing::warn!(font = %args.font.display(), "font missing — Step 4 disabled");
        None
    };

    let state = Arc::new(AppState { detector, recognizer, translator, renderer });

    let api = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/detect", post(api::detect::handle))
        .route("/translate", post(api::translate::handle))
        .route("/render", post(api::render::handle));

    let mut app = Router::new()
        .nest("/api", api)
        .layer(RequestBodyLimitLayer::new(32 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    if args.static_dir.is_dir() {
        tracing::info!(dir = %args.static_dir.display(), "serving static frontend");
        app = app.fallback_service(ServeDir::new(&args.static_dir).append_index_html_on_directories(true));
    } else {
        tracing::warn!(dir = %args.static_dir.display(), "static dir missing — API only");
    }

    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    tracing::info!("listening on http://{}", args.bind);
    axum::serve(listener, app).await?;
    Ok(())
}
