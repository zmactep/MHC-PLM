#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:?usage: run_study_gpu.sh CONFIG.toml}"
UV_BIN_DIR="${UV_BIN_DIR:-$HOME/.local/bin}"
export PATH="$UV_BIN_DIR:$PATH"

cd "$BUNDLE_ROOT"
OUTPUT_DIR="$(
  uv run --locked --extra gpu python -c \
    'import sys; from mhc2_plm.config import load_config; print(load_config(sys.argv[1]).run.output_dir)' \
    "$CONFIG"
)"
mkdir -p "$OUTPUT_DIR"
rm -f "$OUTPUT_DIR/exit-code.txt"
exec > >(tee -a "$OUTPUT_DIR/train-console.log") 2>&1

telemetry_pid=""
finish() {
  status=$?
  trap - EXIT INT TERM
  if [[ -n "$telemetry_pid" ]]; then
    kill "$telemetry_pid" 2>/dev/null || true
    wait "$telemetry_pid" 2>/dev/null || true
  fi
  printf '%s\n' "$status" > "$OUTPUT_DIR/exit-code.txt"
  printf 'finished_utc=%s exit_code=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status"
  exit "$status"
}
trap finish EXIT INT TERM

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

printf 'started_utc=%s config=%s output=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CONFIG" "$OUTPUT_DIR"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
uv sync --locked --extra gpu
uv run --locked --extra gpu python -c \
  'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu \
  --format=csv,noheader,nounits \
  -l 10 > "$OUTPUT_DIR/gpu-telemetry.csv" &
telemetry_pid=$!

/usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
  uv run --locked --extra gpu torchrun \
    --standalone \
    --nproc_per_node 1 \
    -m mhc2_plm.train \
    --config "$CONFIG"
