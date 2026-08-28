#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

uv python install 3.10
uv sync --locked --extra gpu --group dev
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
uv run --locked --extra gpu mhc2-plm-verify \
  --bundle "$BUNDLE_ROOT" \
  --model-smoke \
  --plm-smoke \
  --require-cuda
