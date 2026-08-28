#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PUBLICATION_MARKER="${1:-runs/PUBLICATION_QUEUE_COMPLETE}"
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
exec > >(tee -a runs/generalization-queue.log) 2>&1

printf 'waiting_utc=%s marker=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PUBLICATION_MARKER"
while [[ ! -f "$PUBLICATION_MARKER" ]]; do
  sleep 30
done

labels=(stage2 stage3 600m)
configs=(
  configs/study-esmc-300m-stage2.toml
  configs/study-esmc-300m-stage3.toml
  configs/study-esmc-600m.toml
)
runs=(
  runs/study-esmc-300m-stage2
  runs/study-esmc-300m-stage3
  runs/study-esmc-600m
)

evaluate_core_disjoint() {
  config="$1"
  run_dir="$2"
  output_dir="$run_dir/evaluation-core-disjoint"
  if [[ -f "$output_dir/metrics.json" && -f "$output_dir/predictions.tsv.gz" ]]; then
    printf 'evaluation_skipped_utc=%s scope=core_disjoint run=%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_dir"
    return
  fi
  printf 'evaluation_started_utc=%s scope=core_disjoint run=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_dir"
  uv run --locked --extra gpu mhc2-plm-evaluate \
    --config "$config" \
    --checkpoint "$run_dir/best.pt" \
    --eval-root data/prepared/core-disjoint-fold1 \
    --output-dir "$output_dir"
}

run_ensemble() {
  scope="$1"
  evaluation_dir="$2"
  output_dir="runs/comparison-$scope"
  if [[ -f "$output_dir/comparison.json" && -f "$output_dir/best-individual.txt" ]]; then
    printf 'ensemble_skipped_utc=%s scope=%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$scope"
    return
  fi
  inputs=()
  for index in "${!labels[@]}"; do
    inputs+=(--input "${labels[$index]}=${runs[$index]}/$evaluation_dir/predictions.tsv.gz")
  done
  printf 'ensemble_started_utc=%s scope=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$scope"
  uv run --locked mhc2-plm-ensemble "${inputs[@]}" --output-dir "$output_dir"
}

for index in "${!labels[@]}"; do
  evaluate_core_disjoint "${configs[$index]}" "${runs[$index]}"
done

run_ensemble fixed evaluation-fixed
run_ensemble core-disjoint evaluation-core-disjoint

best_individual="$(< runs/comparison-core-disjoint/best-individual.txt)"

selected_index=-1
for index in "${!labels[@]}"; do
  if [[ "${labels[$index]}" == "$best_individual" ]]; then
    selected_index="$index"
    break
  fi
done
if [[ "$selected_index" -lt 0 ]]; then
  printf 'Unknown selected model label: %s\n' "$best_individual" >&2
  exit 1
fi

selected_run="${runs[$selected_index]}"
selected_config="${configs[$selected_index]}"
printf 'selected_model=%s\nselected_run=%s\nselected_config=%s\n' \
  "$best_individual" "$selected_run" "$selected_config" \
  > runs/generalization-selection.txt

uv run --locked mhc2-plm-summarize \
  --runs-root runs \
  --output-json runs/study-summary.json \
  --output-tsv runs/study-summary.tsv

printf 'completed_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  > runs/GENERALIZATION_QUEUE_COMPLETE
printf 'generalization queue complete\n'
