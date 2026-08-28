#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

CONFIG="${1:-configs/gpu-esmc-300m.toml}"
GPU_COUNT="${GPU_COUNT:-1}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable; run this launcher on a CUDA GPU node." >&2
  exit 1
fi

uv sync --locked --extra gpu
uv run --locked --extra gpu mhc2-plm-verify --bundle "$BUNDLE_ROOT" --require-cuda
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
uv run --locked --extra gpu torchrun \
  --standalone \
  --nproc_per_node "$GPU_COUNT" \
  -m mhc2_plm.train \
  --config "$BUNDLE_ROOT/$CONFIG"
