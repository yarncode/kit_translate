//! Step 3: translation via an OpenAI-compatible local LLM endpoint.
//!
//! Works with Ollama (`http://localhost:11434/v1`), llama.cpp server,
//! LM Studio, vLLM — anything that speaks the OpenAI chat-completions API.
//!
//! Batching strategy: send N consecutive bubbles in a single request so the
//! LLM can preserve tone, honorifics, and speaker voice across the batch
//! (the "soul" part the brief calls out). Output is strict JSON for robust
//! parsing.

use std::time::Duration;

use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::detector::Detection;

#[derive(Clone)]
pub struct TranslatorConfig {
    /// Base URL, e.g. `http://localhost:11434/v1`.
    pub endpoint: String,
    pub model: String,
    pub source_lang: String,
    pub target_lang: String,
    pub batch_size: usize,
    /// Optional bearer token. Ignored for local Ollama, required by some
    /// vLLM / remote deployments.
    pub api_key: Option<String>,
    pub timeout: Duration,
    /// Temperature passed to the LLM. 0.2 is a safe default for translation;
    /// higher = more creative but less consistent across batches.
    pub temperature: f32,
}

impl Default for TranslatorConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://localhost:11434/v1".into(),
            model: "qwen2.5:7b".into(),
            source_lang: "Japanese".into(),
            target_lang: "Vietnamese".into(),
            batch_size: 8,
            api_key: None,
            timeout: Duration::from_secs(120),
            temperature: 0.2,
        }
    }
}

pub struct Translator {
    client: Client,
    cfg: TranslatorConfig,
}

impl Translator {
    pub fn new(cfg: TranslatorConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(cfg.timeout)
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self { client, cfg })
    }

    /// Ping the LLM endpoint — light `/models` call; returns true if reachable.
    pub async fn ping(&self) -> bool {
        let url = format!("{}/models", self.cfg.endpoint.trim_end_matches('/'));
        match self.client.get(&url).send().await {
            Ok(r) => r.status().is_success(),
            Err(_) => false,
        }
    }

    /// Translate every detection whose `text.text` is non-empty, in batches.
    /// Mutates detections to attach a `translation` string.
    pub async fn translate_all(&self, detections: &mut [Detection]) -> Result<()> {
        // Gather (index, original_text) pairs.
        let items: Vec<(usize, String)> = detections
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                d.text.as_ref().and_then(|t| {
                    if t.text.trim().is_empty() {
                        None
                    } else {
                        Some((i, t.text.clone()))
                    }
                })
            })
            .collect();

        if items.is_empty() {
            return Ok(());
        }

        for chunk in items.chunks(self.cfg.batch_size) {
            let input: Vec<BubbleIn> = chunk
                .iter()
                .enumerate()
                .map(|(n, (_, text))| BubbleIn {
                    id: n as u32 + 1,
                    text: text.clone(),
                })
                .collect();

            let translations = self.translate_batch(&input).await?;

            // Map back to detection indices. The LLM returns ids 1..=N matching
            // our local numbering within the batch.
            for t in translations {
                let local_idx = t.id as usize;
                if local_idx == 0 || local_idx > chunk.len() {
                    tracing::warn!(got_id = t.id, "out-of-range translation id — skipping");
                    continue;
                }
                let (det_idx, _) = chunk[local_idx - 1];
                detections[det_idx].translation = Some(t.text);
            }
        }

        Ok(())
    }

    async fn translate_batch(&self, bubbles: &[BubbleIn]) -> Result<Vec<BubbleOut>> {
        let sys = format!(
            "You are a professional manga and comic-book translator. \
             Translate the following consecutive speech bubbles from {src} to {tgt}. \
             Rules:\n\
             - Preserve tone, emotion, character voice, and honorifics across the batch. \
               Treat these lines as part of a single scene — keep continuity.\n\
             - Output natural, colloquial {tgt} that sounds like a published translation, \
               not a literal word-for-word gloss.\n\
             - Keep sound effects (SFX) short and punchy if any appear.\n\
             - Return STRICT JSON of the form: \
               {{\"translations\":[{{\"id\":<int>,\"text\":\"<translated>\"}}, ...]}}. \
               Do NOT include the original text, commentary, markdown, or code fences.",
            src = self.cfg.source_lang,
            tgt = self.cfg.target_lang,
        );

        let user_payload = serde_json::json!({ "bubbles": bubbles });
        let user_content = serde_json::to_string(&user_payload)?;

        let body = ChatRequest {
            model: &self.cfg.model,
            temperature: self.cfg.temperature,
            response_format: Some(ResponseFormat { kind: "json_object" }),
            messages: vec![
                ChatMessage { role: "system", content: sys.as_str() },
                ChatMessage { role: "user",   content: user_content.as_str() },
            ],
        };

        let url = format!("{}/chat/completions", self.cfg.endpoint.trim_end_matches('/'));
        let mut req = self.client.post(&url).json(&body);
        if let Some(key) = self.cfg.api_key.as_deref() {
            req = req.bearer_auth(key);
        }

        let resp = req.send().await.with_context(|| {
            format!("POST {url} failed — is the LLM server running?")
        })?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("LLM returned {status}: {body}");
        }

        let chat: ChatResponse = resp.json().await.context("invalid LLM JSON")?;
        let raw = chat
            .choices
            .into_iter()
            .next()
            .context("empty choices")?
            .message
            .content;

        parse_translations(&raw, bubbles.len())
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    messages: Vec<ChatMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatResponseMessage,
}

#[derive(Deserialize)]
struct ChatResponseMessage {
    content: String,
}

#[derive(Serialize, Debug)]
struct BubbleIn {
    id: u32,
    text: String,
}

#[derive(Debug)]
struct BubbleOut {
    id: u32,
    text: String,
}

/// Parse the LLM's response into translations. Tolerant to:
///  - strict `{"translations":[{"id":1,"text":"..."}]}`
///  - leading markdown fences
///  - bare JSON array
///  - a sometimes-seen `{"1": "..."}` mapping from confused models
fn parse_translations(raw: &str, batch_size: usize) -> Result<Vec<BubbleOut>> {
    let cleaned = strip_code_fence(raw.trim());

    // Try the canonical envelope first.
    if let Ok(v) = serde_json::from_str::<Envelope>(cleaned) {
        return Ok(v
            .translations
            .into_iter()
            .map(|t| BubbleOut { id: t.id, text: t.text })
            .collect());
    }
    // Then a bare array.
    if let Ok(v) = serde_json::from_str::<Vec<Bubble>>(cleaned) {
        return Ok(v
            .into_iter()
            .map(|t| BubbleOut { id: t.id, text: t.text })
            .collect());
    }
    // Then the {"1": "...", "2": "..."} shape.
    if let Ok(v) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(cleaned) {
        let mut out = Vec::with_capacity(batch_size);
        for (k, val) in v {
            if let (Ok(id), Some(text)) = (k.parse::<u32>(), val.as_str()) {
                out.push(BubbleOut { id, text: text.to_string() });
            }
        }
        if !out.is_empty() {
            out.sort_by_key(|b| b.id);
            return Ok(out);
        }
    }

    bail!("could not parse LLM response as translations JSON: {raw:?}")
}

fn strip_code_fence(s: &str) -> &str {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("```json").or_else(|| s.strip_prefix("```")) {
        let rest = rest.trim_start_matches('\n');
        if let Some(end) = rest.rfind("```") {
            return rest[..end].trim();
        }
        return rest.trim();
    }
    s
}

#[derive(Deserialize)]
struct Envelope {
    translations: Vec<Bubble>,
}
#[derive(Deserialize)]
struct Bubble {
    id: u32,
    text: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_canonical_envelope() {
        let raw = r#"{"translations":[{"id":1,"text":"Xin chào"},{"id":2,"text":"Thế giới"}]}"#;
        let out = parse_translations(raw, 2).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "Xin chào");
    }

    #[test]
    fn parses_fenced() {
        let raw = "```json\n{\"translations\":[{\"id\":1,\"text\":\"OK\"}]}\n```";
        let out = parse_translations(raw, 1).unwrap();
        assert_eq!(out[0].text, "OK");
    }

    #[test]
    fn parses_id_map() {
        let raw = r#"{"1":"A","2":"B"}"#;
        let out = parse_translations(raw, 2).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "A");
    }
}
