#!/usr/bin/env bash
# Download a Vietnamese-capable TTF for the renderer (Step 4).
#
# Default: "Be Vietnam Pro Bold" — designed for Vietnamese, great for panel
# rendering (uppercase-friendly, strong diacritics). Swap FONT_URL below for
# a different face if you want a manga-style font.

set -euo pipefail

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="$ROOT_DIR/models"
mkdir -p "$MODELS_DIR"
DST="$MODELS_DIR/render.ttf"

if [[ -f "$DST" && $FORCE -eq 0 ]]; then
  echo "font already exists at $DST — pass --force to overwrite"
  exit 0
fi

FONT_URL="https://github.com/google/fonts/raw/main/ofl/bevietnampro/BeVietnamPro-Bold.ttf"

echo "downloading font -> $DST"
if command -v curl >/dev/null 2>&1; then
  curl -L --fail --retry 2 -o "$DST" "$FONT_URL"
elif command -v wget >/dev/null 2>&1; then
  wget -O "$DST" "$FONT_URL"
else
  echo "need curl or wget installed." >&2
  exit 1
fi

echo "done: $(du -h "$DST" | cut -f1)"
