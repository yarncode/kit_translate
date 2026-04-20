# kit_translate — convenience targets.
# All paths are relative to the Makefile so `make` works from any cwd.

ROOT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
MODELS    := $(ROOT)/models
FRONTEND  := $(ROOT)/frontend
DIST      := $(FRONTEND)/dist
BIN       := $(ROOT)/target/release/kit_translate

DET_MODEL := $(MODELS)/ppocr_v4_det.onnx
REC_MODEL := $(MODELS)/ppocr_v3_japan_rec.onnx
REC_DICT  := $(MODELS)/japan_dict.txt
FONT      := $(MODELS)/render.ttf

PORT      ?= 8080
WEB_PORT  ?= 5173

# Step 3 (LLM). Override via `make run LLM_MODEL=gemma3:4b` etc.
LLM_ENDPOINT ?= http://localhost:11434/v1
LLM_MODEL    ?= qwen2.5:7b
SOURCE_LANG  ?= Japanese
TARGET_LANG  ?= Vietnamese

.PHONY: help setup models frontend build run web dev clean clean-models

help:
	@echo "kit_translate targets:"
	@echo "  make setup    Download ONNX models + install frontend deps + build everything"
	@echo "  make run      Run the server at http://127.0.0.1:$(PORT) (serves prebuilt UI)"
	@echo "  make web      Run the Vite dev server at http://127.0.0.1:$(WEB_PORT) (proxies /api → server)"
	@echo "                NOTE: also start 'make run' in another terminal."
	@echo
	@echo "  make ollama       Install Ollama + pull $(LLM_MODEL) for Step 3"
	@echo "  make models       Just download the ONNX models + font"
	@echo "  make frontend     Just (re)build the Vue frontend"
	@echo "  make build        Just compile the Rust server (release)"
	@echo "  make clean        Remove Rust target/ and frontend dist/"
	@echo "  make clean-models Also remove downloaded ONNX models"

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

setup: models frontend build
	@echo
	@echo "Setup complete. Run 'make run' to start the server."

models: $(DET_MODEL) $(REC_MODEL) $(REC_DICT) $(FONT)

$(DET_MODEL) $(REC_MODEL) $(REC_DICT) $(FONT): $(ROOT)/scripts/download_model.sh
	@bash $(ROOT)/scripts/download_model.sh

frontend: $(DIST)/index.html

$(DIST)/index.html: $(FRONTEND)/package.json $(wildcard $(FRONTEND)/src/**/*) $(FRONTEND)/index.html $(FRONTEND)/vite.config.ts
	@cd $(FRONTEND) && \
	  if [ ! -d node_modules ]; then npm install --no-audit --no-fund; fi && \
	  npm run build

build: $(BIN)

$(BIN): $(wildcard $(ROOT)/src/**/*.rs) $(ROOT)/Cargo.toml
	@cd $(ROOT) && cargo build --release

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

run: $(BIN) models
	@if [ ! -f $(DIST)/index.html ]; then \
	  echo "warn: frontend not built — run 'make frontend' if you want the UI on $(PORT)."; \
	fi
	@$(BIN) \
	  --bind 0.0.0.0:$(PORT) \
	  --model $(DET_MODEL) \
	  --rec-model $(REC_MODEL) \
	  --rec-dict $(REC_DICT) \
	  --font $(FONT) \
	  --llm-endpoint $(LLM_ENDPOINT) \
	  --llm-model $(LLM_MODEL) \
	  --source-lang $(SOURCE_LANG) \
	  --target-lang $(TARGET_LANG) \
	  --static-dir $(DIST)

# Vite dev server with HMR. Pair with `make run` in a second terminal —
# vite.config.ts proxies /api → 127.0.0.1:8080 by default.
web:
	@cd $(FRONTEND) && \
	  if [ ! -d node_modules ]; then npm install --no-audit --no-fund; fi && \
	  npm run dev

# Convenience: run server + web together (Ctrl-C kills both).
dev:
	@$(MAKE) -j2 run web

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

clean:
	@rm -rf $(ROOT)/target
	@rm -rf $(DIST)
	@echo "removed target/ and frontend/dist/"

clean-models:
	@rm -f $(DET_MODEL) $(REC_MODEL) $(REC_DICT) $(FONT)
	@echo "removed downloaded models"

# Convenience: install Ollama + pull the default LLM.
ollama:
	@if ! command -v ollama >/dev/null 2>&1; then \
	  echo "installing ollama..."; \
	  curl -fsSL https://ollama.com/install.sh | sh; \
	else \
	  echo "ollama already installed: $$(ollama --version | head -1)"; \
	fi
	@echo "pulling $(LLM_MODEL)..."
	@ollama pull $(LLM_MODEL)
