#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

uv sync --locked --group dev
uv run --locked mhc2-plm-verify --bundle "$BUNDLE_ROOT" --model-smoke
uv run --locked mhc2-plm-train --config "$BUNDLE_ROOT/configs/pilot-small.toml"
uv run --locked mhc2-plm-evaluate \
  --config "$BUNDLE_ROOT/configs/pilot-small.toml" \
  --checkpoint "$BUNDLE_ROOT/runs/pilot-small/best.pt"

