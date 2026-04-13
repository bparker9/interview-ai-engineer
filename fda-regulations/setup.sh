#!/usr/bin/env bash

set -euo pipefail

SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS_DIR="$SETUP_DIR/models"

mkdir -p "$MODELS_DIR"

URL="https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-UD-Q4_K_XL.gguf"
# URL="https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-UD-Q4_K_XL.gguf"

FILENAME="$(basename "$URL")"

curl -L "$URL" -o "$MODELS_DIR/$FILENAME"

DATA_RAW_DIR="$SETUP_DIR/data/raw"

mkdir -p "$DATA_RAW_DIR"

DATA_PROCESSED_DIR="$SETUP_DIR/data/processed"

mkdir -p "$DATA_PROCESSED_DIR"