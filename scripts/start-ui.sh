#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
  echo "Missing .venv. Run: UV_CONCURRENT_DOWNLOADS=16 uv sync --frozen --extra xformers"
  exit 1
fi

export HF_HOME="${HF_HOME:-$PWD/cache/huggingface}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec .venv/bin/python packages/ltx-trainer/webui_train.py
