#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$#" -lt 1 ]; then
  echo "Usage: CIVITAI_TOKEN=... $0 URL [output-file]"
  exit 2
fi

if [ -z "${CIVITAI_TOKEN:-}" ]; then
  echo "CIVITAI_TOKEN is not set."
  exit 2
fi

URL="$1"
OUT="${2:-models/civitai/$(basename "${URL%%\?*}")}"
mkdir -p "$(dirname "$OUT")"

if command -v aria2c >/dev/null 2>&1; then
  exec aria2c \
    --max-connection-per-server="${CIVITAI_CONNECTIONS:-16}" \
    --split="${CIVITAI_SPLIT:-16}" \
    --min-split-size=1M \
    --continue=true \
    --header="Authorization: Bearer ${CIVITAI_TOKEN}" \
    --dir="$(dirname "$OUT")" \
    --out="$(basename "$OUT")" \
    "$URL"
fi

exec curl -L --fail --continue-at - \
  -H "Authorization: Bearer ${CIVITAI_TOKEN}" \
  -o "$OUT" \
  "$URL"
