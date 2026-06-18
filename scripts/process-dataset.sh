#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET_JSON="${1:-data/dataset.json}"
MODEL_PATH="${MODEL_PATH:-models/LTX-2.3/ltx-2.3-22b-dev.safetensors}"
TEXT_ENCODER_PATH="${TEXT_ENCODER_PATH:-models/gemma-3-12b-it-qat-q4_0-unquantized}"
RESOLUTION_BUCKETS="${RESOLUTION_BUCKETS:-576x576x49}"
OUTPUT_DIR="${OUTPUT_DIR:-data/precomputed}"

mkdir -p "$OUTPUT_DIR"

exec .venv/bin/python packages/ltx-trainer/scripts/process_dataset.py "$DATASET_JSON" \
  --resolution-buckets "$RESOLUTION_BUCKETS" \
  --model-path "$MODEL_PATH" \
  --text-encoder-path "$TEXT_ENCODER_PATH" \
  --output-dir "$OUTPUT_DIR"
