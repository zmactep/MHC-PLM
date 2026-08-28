#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

CONFIG="${1:?usage: resume_gpu.sh CONFIG CHECKPOINT}"
CHECKPOINT="${2:?usage: resume_gpu.sh CONFIG CHECKPOINT}"
GPU_COUNT="${GPU_COUNT:-1}"

uv sync --locked --extra gpu
uv run --locked --extra gpu mhc2-plm-verify --bundle "$BUNDLE_ROOT" --require-cuda
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
uv run --locked --extra gpu torchrun \
  --standalone \
  --nproc_per_node "$GPU_COUNT" \
  -m mhc2_plm.train \
  --config "$BUNDLE_ROOT/$CONFIG" \
  --resume "$BUNDLE_ROOT/$CHECKPOINT"
