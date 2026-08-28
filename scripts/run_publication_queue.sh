#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WAIT_FOR_TMUX_SESSION="${1:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if ! command -v uv >/dev/null 2>&1; then
  for uv_candidate in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    if [[ -x "$uv_candidate" ]]; then
      export PATH="$(dirname "$uv_candidate"):$PATH"
      break
    fi
  done
fi
command -v uv >/dev/null 2>&1 || {
  printf 'uv is required but was not found in PATH\n' >&2
  exit 1
}

cd "$BUNDLE_ROOT"
exec > >(tee -a runs/publication-queue.log) 2>&1

if [[ -n "$WAIT_FOR_TMUX_SESSION" ]]; then
  printf 'waiting_utc=%s tmux_session=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$WAIT_FOR_TMUX_SESSION"
  while tmux has-session -t "$WAIT_FOR_TMUX_SESSION" 2>/dev/null; do
    sleep 15
  done
fi

evaluate_fixed() {
  config="$1"
  run_dir="$2"
  printf 'evaluation_started_utc=%s run=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_dir"
  uv run --locked --extra gpu mhc2-plm-evaluate \
    --config "$config" \
    --checkpoint "$run_dir/best.pt" \
    --output-dir "$run_dir/evaluation-fixed"
}

run_stage() {
  config="$1"
  run_dir="$2"
  ./scripts/run_study_gpu.sh "$config"
  evaluate_fixed "$config" "$run_dir"
}

evaluate_fixed configs/study-esmc-300m-stage2.toml runs/study-esmc-300m-stage2
run_stage configs/study-esmc-300m-stage3.toml runs/study-esmc-300m-stage3
run_stage configs/study-esmc-600m.toml runs/study-esmc-600m

printf 'completed_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  > runs/PUBLICATION_QUEUE_COMPLETE
printf 'publication queue complete\n'
