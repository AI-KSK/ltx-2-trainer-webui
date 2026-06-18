#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

.venv/bin/python - <<'PY'
import torch
import ltx_core
import ltx_pipelines
import ltx_trainer

print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
print("ltx_core", getattr(ltx_core, "__version__", "installed"))
print("ltx_pipelines", getattr(ltx_pipelines, "__version__", "installed"))
print("ltx_trainer", getattr(ltx_trainer, "__version__", "installed"))
PY
