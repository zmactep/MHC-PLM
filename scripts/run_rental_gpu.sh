#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-configs/gpu-esmc-300m-rental.toml}"
OUTPUT_DIR="$BUNDLE_ROOT/runs/gpu-esmc-300m-rental"

mkdir -p "$OUTPUT_DIR"
rm -f "$OUTPUT_DIR/exit-code.txt"
exec > >(tee -a "$OUTPUT_DIR/train-console.log") 2>&1

finish() {
  status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$OUTPUT_DIR/exit-code.txt"
  printf 'finished_utc=%s exit_code=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status"
  exit "$status"
}
trap finish EXIT

UV_BIN_DIR="${UV_BIN_DIR:-$HOME/.local/bin}"
export PATH="$UV_BIN_DIR:$PATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$BUNDLE_ROOT"
printf 'started_utc=%s config=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CONFIG"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
uv sync --locked --extra gpu
uv run --locked --extra gpu python -c \
  'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
/usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
  uv run --locked --extra gpu torchrun \
    --standalone \
    --nproc_per_node 1 \
    -m mhc2_plm.train \
    --config "$BUNDLE_ROOT/$CONFIG"
