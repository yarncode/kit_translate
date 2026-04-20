# kit_translate

Local manga / comic translation toolkit. End-to-end pipeline runs on CPU,
fully offline except for the LLM call in Step 3 (which can also be local).

```
Page → [1] Detect → [2] Recognize → [3] Translate → [4] Inpaint + Render → Translated page
```

| Step | What it does                               | Engine                                   |
|------|--------------------------------------------|------------------------------------------|
| 1    | Bounding boxes + polygon contours for text | PaddleOCR PP-OCRv4 det (ONNX, ~4.5 MB)   |
| 2    | OCR each region (JP, vertical auto-rotate) | PaddleOCR PP-OCRv3 japan rec (ONNX, ~10 MB) |
| 3    | Translate in batched LLM calls             | Any OpenAI-compatible endpoint (Ollama)  |
| 4    | Erase original text + draw translation     | Pure-Rust inpaint + `ab_glyph` renderer  |

## Quickstart

```bash
# 1. Models + font
make setup                            # onnx × 2 + dict + TTF  (~15 MB)

# 2. Local LLM (skip if you already run Ollama)
make ollama                           # installs Ollama + pulls qwen2.5:7b

# 3. Run it
make run                              # http://127.0.0.1:8080
```

Open the UI, drop a page, and click through **Dịch** (Step 3) then
**Inpaint + Render** (Step 4). The rendered tab has a Download button.

## Layout

```
src/                # Rust server
  main.rs           # axum bootstrap + CLI
  detector/         # Step 1 — DB-style detection
  recognizer/       # Step 2 — CRNN + CTC
  translator/       # Step 3 — batched LLM client (OpenAI-compatible)
  renderer/         # Step 4 — inpaint + text drawing
    inpaint.rs      #   median-colour bubble wipe, no ML dep
    text.rs         #   word-wrap + auto-shrink font fitting
  api/
    detect.rs       # POST /api/detect?ocr=true|false
    translate.rs    # POST /api/translate     (JSON in, JSON out)
    render.rs       # POST /api/render        (multipart → image/png)
frontend/           # Vue 3 + Element Plus
models/             # ONNX + dict + TTF (gitignored)
scripts/
  download_model.sh # det + rec + dict + font
  download_font.sh  # just the font (stand-alone)
```

## Step 3 — Translation (local LLM)

Uses any OpenAI-compatible chat-completions endpoint. Ollama is the default
because it's one command to set up and trivial to swap models.

**Why batched?** The translator sends N consecutive bubbles per request so the
LLM can preserve tone, honorifics, and speaker voice across the batch — the
"soul" part of a good manga translation. Default batch = 8.

**Prompt**: see [src/translator/mod.rs](src/translator/mod.rs) — a short
system prompt that asks for natural, published-style output and STRICT JSON
so parsing is robust to the occasional markdown fence or id-map shape.

**Swap model**:

```bash
# Good for JP → VI translation, roughly in order of size:
ollama pull gemma3:4b           # fast, small
ollama pull qwen2.5:7b          # default — solid JP → VI
ollama pull aya-expanse:8b      # Cohere, strong multilingual
ollama pull qwen2.5:14b         # better quality, needs ~10 GB RAM

make run LLM_MODEL=aya-expanse:8b
```

**Remote OpenAI-compatible endpoints** also work — set `--llm-endpoint`
and `--llm-api-key`:

```bash
cargo run --release -- \
  --llm-endpoint https://api.openai.com/v1 \
  --llm-api-key  $OPENAI_API_KEY \
  --llm-model    gpt-4o-mini
```

## Step 4 — Inpaint + Render

**Inpaint** (no ML dep): for each detected polygon, sample the ring of pixels
just outside the polygon, take the median colour, and fill the polygon
interior. Works great on flat speech bubbles. The mask is dilated a few
pixels to catch anti-aliased halos. See
[src/renderer/inpaint.rs](src/renderer/inpaint.rs).

**Render**: greedy word-wrap, then shrink the font size until the translated
text fits both the width and the height of the bbox. Black ink with a 1-px
white halo so it stays readable on noisy backgrounds. See
[src/renderer/text.rs](src/renderer/text.rs).

Font default is [Be Vietnam Pro Bold](https://fonts.google.com/specimen/Be+Vietnam+Pro)
— designed for Vietnamese diacritics. Swap with any TTF/OTF:

```bash
make run FONT=/path/to/YourFont.ttf   # or edit the Makefile
```

## CLI flags

```text
--bind             default 0.0.0.0:8080

# Step 1
--model            default models/ppocr_v4_det.onnx
--input-size       default 960  (multiple of 32)

# Step 2 (auto-disabled if file missing)
--rec-model        default models/ppocr_v3_japan_rec.onnx
--rec-dict         default models/japan_dict.txt

# Step 3 (auto-disabled with --no-translate)
--llm-endpoint     default http://localhost:11434/v1
--llm-model        default qwen2.5:7b
--llm-api-key      default empty (required for remote endpoints)
--source-lang      default Japanese
--target-lang      default Vietnamese
--llm-batch-size   default 8
--llm-timeout-secs default 120
--no-translate     turn off Step 3 entirely

# Step 4 (auto-disabled if font missing)
--font             default models/render.ttf

# Frontend
--static-dir       default frontend/dist
```

## API

All endpoints use JSON except where noted.

### `POST /api/detect?ocr=true|false`  ·  `multipart` field `image`

Runs Step 1, and Step 2 when `ocr=true` (default). Returns the detections
array with optional per-region `text`.

### `POST /api/translate`  ·  JSON `{ "detections": [...] }`

Takes the detections array from `/detect`, runs Step 3, returns the same
shape with `translation` filled in on every region that had non-empty OCR
text. Returns **503** if the LLM is not configured, **502** if the LLM is
unreachable or returns invalid JSON.

### `POST /api/render`  ·  `multipart` fields `image` + `detections` (JSON string)

Runs Step 4 and returns `image/png` bytes. Regions with `translation` get
text drawn; regions without are still inpainted (their original text is
erased). Returns **503** if no font is loaded.

## Dev mode

```bash
make run         # terminal A — server on :8080
make web         # terminal B — vite dev server on :5173 with HMR
```

Or `make dev` to spawn both at once.

## Make targets

```text
make setup        everything (models, font, deps, builds)
make ollama       install Ollama + pull the default LLM
make run          run the server
make web          vite dev server with HMR
make dev          run + web together
make models       just download models + font
make frontend     just build frontend/dist
make build        just compile Rust (release)
make clean        rm target/ frontend/dist/
make clean-models also remove downloaded models + font
```

## Roadmap

- **Batch pages** — directory input, render a whole chapter at once.
- **Context memory** — feed previous pages' bubbles to the LLM as few-shot context.
- **Smarter rendering** — detect speech-bubble shape, fit text to the actual
  bubble ellipse instead of the bbox.
- **Better inpainting** — swap the median-fill for LaMa ONNX on backgrounds
  that aren't flat bubbles (SFX on complex art).
