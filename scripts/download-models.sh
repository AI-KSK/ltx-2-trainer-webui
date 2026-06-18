#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export HF_HOME="${HF_HOME:-$PWD/cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is not set. Export your HuggingFace token before downloading gated Gemma assets."
  echo "Example: export HF_TOKEN=hf_..."
  exit 2
fi

.venv/bin/python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

root = Path.cwd()
models = root / "models"
models.mkdir(exist_ok=True)
token = os.environ["HF_TOKEN"]
workers = int(os.environ.get("HF_DOWNLOAD_WORKERS", "16"))

ltx_dir = models / "LTX-2.3"
ltx_dir.mkdir(parents=True, exist_ok=True)
hf_hub_download(
    repo_id="Lightricks/LTX-2.3",
    filename=os.environ.get("LTX_MODEL_FILE", "ltx-2.3-22b-dev.safetensors"),
    local_dir=ltx_dir,
    token=token,
)

snapshot_download(
    repo_id="google/gemma-3-12b-it-qat-q4_0-unquantized",
    local_dir=models / "gemma-3-12b-it-qat-q4_0-unquantized",
    token=token,
    max_workers=workers,
)

print("Downloaded model assets into", models)
PY
