#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODELS_DIR="$PROJECT_ROOT/models"

mkdir -p "$MODELS_DIR"

URL="https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-UD-Q4_K_XL.gguf"
# URL="https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-UD-Q4_K_XL.gguf"

FILENAME="$(basename "$URL")"

curl -L "$URL" -o "$MODELS_DIR/$FILENAME"

mkdir -p "$PROJECT_ROOT/data/raw" \
    "$PROJECT_ROOT/data/processed" \
    "$PROJECT_ROOT/data/qdrant" \
    "$PROJECT_ROOT/data/snapshots"