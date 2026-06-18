#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Required training assets:"
test -f models/LTX-2.3/ltx-2.3-22b-dev.safetensors && echo "OK base dev checkpoint" || echo "MISSING base dev checkpoint"
test -d models/gemma-3-12b-it-qat-q4_0-unquantized && echo "OK Gemma text encoder dir" || echo "MISSING Gemma text encoder dir"

echo
echo "Model directory summary:"
du -sh models/* 2>/dev/null | sort -h || true

echo
echo "Safetensors files:"
find models -type f -name '*.safetensors' -printf '%p %s\n' | sort
