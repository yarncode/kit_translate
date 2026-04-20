#!/usr/bin/env bash
# Download the local ONNX models kit_translate needs.
#
#   Step 1  Detection   PaddleOCR PP-OCRv4 det           (~4.5 MB)
#   Step 2  Recognition PaddleOCR PP-OCRv3 japan rec     (~10 MB)
#                       + japan_dict.txt charset
#
# All three end up in models/. The downloads are skipped if the file already
# exists; pass --force to re-download.

set -euo pipefail

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="$ROOT_DIR/models"
mkdir -p "$MODELS_DIR"

fetch() {
  local url="$1" dst="$2"
  if [[ -f "$dst" && $FORCE -eq 0 ]]; then
    echo "  exists: $(basename "$dst") — skipping"
    return
  fi
  echo "  fetch:  $(basename "$dst")  <-  $url"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 2 -o "$dst" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$dst" "$url"
  else
    echo "Need curl or wget installed." >&2
    exit 1
  fi
  echo "  size:   $(du -h "$dst" | cut -f1)"
}

echo "[1/3] detection model"
fetch \
  "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx" \
  "$MODELS_DIR/ppocr_v4_det.onnx"

echo "[2/3] recognition model (Japanese)"
fetch \
  "https://huggingface.co/breezedeus/cnocr-ppocr-japan_PP-OCRv3/resolve/main/japan_PP-OCRv3_rec_infer.onnx" \
  "$MODELS_DIR/ppocr_v3_japan_rec.onnx"

echo "[3/4] recognition charset (Japanese)"
fetch \
  "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/ppocr/utils/dict/japan_dict.txt" \
  "$MODELS_DIR/japan_dict.txt"

echo "[4/4] render font (Be Vietnam Pro Bold)"
fetch \
  "https://github.com/google/fonts/raw/main/ofl/bevietnampro/BeVietnamPro-Bold.ttf" \
  "$MODELS_DIR/render.ttf"

echo
echo "All assets in $MODELS_DIR"
echo
echo "Next: for Step 3 (translation), install Ollama and pull a model:"
echo "  curl -fsSL https://ollama.com/install.sh | sh"
echo "  ollama pull qwen2.5:7b"
