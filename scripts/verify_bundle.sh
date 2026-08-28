#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
uv run --locked --extra gpu mhc2-plm-verify \
  --bundle "$BUNDLE_ROOT" \
  --deep \
  --model-smoke \
  --plm-smoke
