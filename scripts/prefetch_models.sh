#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

uv sync --locked --extra gpu
uv run --locked --extra gpu python -m mhc2_plm.prefetch \
  --cache-dir "$BUNDLE_ROOT/models/huggingface" \
  --model biohub/ESMC-300M@a59b831785f907e96e6a246b1d142bfb76df31ee \
  --model biohub/ESMC-600M@a7e82012c83126b9eedb055fea9fa84b6c02f094 \
  --model biohub/ESMC-6B@45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a
