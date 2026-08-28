#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GENERALIZATION_MARKER="${1:-runs/GENERALIZATION_QUEUE_COMPLETE}"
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
exec > >(tee -a runs/followup-queue.log) 2>&1

printf 'waiting_utc=%s marker=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$GENERALIZATION_MARKER"
while [[ ! -f "$GENERALIZATION_MARKER" ]]; do
  sleep 30
done

evaluate_fixed() {
  config="$1"
  run_dir="$2"
  output_dir="$run_dir/evaluation-fixed"
  if [[ -s "$output_dir/metrics.json" && -s "$output_dir/predictions.tsv.gz" ]]; then
    printf 'evaluation_skipped_utc=%s scope=fixed run=%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_dir"
    return
  fi
  printf 'evaluation_started_utc=%s scope=fixed run=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_dir"
  uv run --locked --extra gpu mhc2-plm-evaluate \
    --config "$config" \
    --checkpoint "$run_dir/best.pt" \
    --output-dir "$output_dir"
}

run_stage() {
  config="$1"
  run_dir="$2"
  exit_code=""
  if [[ -s "$run_dir/exit-code.txt" ]]; then
    exit_code="$(< "$run_dir/exit-code.txt")"
  fi
  if [[ -s "$run_dir/evaluation-fixed/metrics.json" && \
        -s "$run_dir/evaluation-fixed/predictions.tsv.gz" ]]; then
    printf 'stage_skipped_utc=%s run=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_dir"
    return
  fi
  if [[ ! -s "$run_dir/best.pt" || "$exit_code" != "0" ]]; then
    if [[ -e "$run_dir/run-metadata.json" ]]; then
      printf 'incomplete existing run requires explicit resume: %s\n' "$run_dir" >&2
      exit 1
    fi
    ./scripts/run_study_gpu.sh "$config"
  fi
  evaluate_fixed "$config" "$run_dir"
}

evaluate_core_disjoint() {
  config="$1"
  run_dir="$2"
  output_dir="$run_dir/evaluation-core-disjoint"
  if [[ -s "$output_dir/metrics.json" && -s "$output_dir/predictions.tsv.gz" ]]; then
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

evaluate_full() {
  label="$1"
  config="$2"
  run_dir="$3"
  output_dir="$run_dir/evaluation-full-fold"
  if [[ -s "$output_dir/metrics.json" && -s "$output_dir/predictions.tsv.gz" ]]; then
    printf 'evaluation_skipped_utc=%s scope=full_fold model=%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$label"
    return
  fi
  printf 'evaluation_started_utc=%s scope=full_fold model=%s run=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$label" "$run_dir"
  uv run --locked --extra gpu mhc2-plm-evaluate \
    --config "$config" \
    --checkpoint "$run_dir/best.pt" \
    --full-fold \
    --output-dir "$output_dir"
}

run_ensemble() {
  scope="$1"
  evaluation_dir="$2"
  output_dir="runs/comparison-followup-$scope"
  shift 2
  selected_labels=("$@")
  inputs=()
  for label in "${selected_labels[@]}"; do
    inputs+=(--input "$label=${run_by_label[$label]}/$evaluation_dir/predictions.tsv.gz")
  done
  printf 'ensemble_started_utc=%s scope=%s models=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$scope" "${selected_labels[*]}"
  uv run --locked mhc2-plm-ensemble "${inputs[@]}" --output-dir "$output_dir"
}

# First squeeze the already strongest checkpoint, then train an independent
# end-to-end seed replica of the full three-stage optimization protocol.
run_stage configs/study-esmc-300m-stage4.toml runs/study-esmc-300m-stage4
run_stage \
  configs/study-esmc-300m-replica-s3333-stage1.toml \
  runs/study-esmc-300m-replica-s3333-stage1
run_stage \
  configs/study-esmc-300m-replica-s3333-stage2.toml \
  runs/study-esmc-300m-replica-s3333-stage2
run_stage \
  configs/study-esmc-300m-replica-s3333-stage3.toml \
  runs/study-esmc-300m-replica-s3333-stage3

evaluate_core_disjoint \
  configs/study-esmc-300m-stage4.toml \
  runs/study-esmc-300m-stage4
evaluate_core_disjoint \
  configs/study-esmc-300m-replica-s3333-stage3.toml \
  runs/study-esmc-300m-replica-s3333-stage3

labels=(stage2 stage3 600m stage4 replica_s3333)
declare -A config_by_label=(
  [stage2]=configs/study-esmc-300m-stage2.toml
  [stage3]=configs/study-esmc-300m-stage3.toml
  [600m]=configs/study-esmc-600m.toml
  [stage4]=configs/study-esmc-300m-stage4.toml
  [replica_s3333]=configs/study-esmc-300m-replica-s3333-stage3.toml
)
declare -A run_by_label=(
  [stage2]=runs/study-esmc-300m-stage2
  [stage3]=runs/study-esmc-300m-stage3
  [600m]=runs/study-esmc-600m
  [stage4]=runs/study-esmc-300m-stage4
  [replica_s3333]=runs/study-esmc-300m-replica-s3333-stage3
)

run_ensemble fixed evaluation-fixed "${labels[@]}"
run_ensemble core-disjoint evaluation-core-disjoint "${labels[@]}"

comparison_json=runs/comparison-followup-core-disjoint/comparison.json
best_individual="$(
  uv run --locked python -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["best_individual"])' \
    "$comparison_json"
)"
mapfile -t ensemble_members < <(
  uv run --locked python -c \
    'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["best_ensemble"]))' \
    "$comparison_json"
)

full_labels=("${ensemble_members[@]}")
individual_already_selected=false
for label in "${full_labels[@]}"; do
  if [[ "$label" == "$best_individual" ]]; then
    individual_already_selected=true
    break
  fi
done
if [[ "$individual_already_selected" == false ]]; then
  full_labels+=("$best_individual")
fi
for label in "${full_labels[@]}"; do
  evaluate_full "$label" "${config_by_label[$label]}" "${run_by_label[$label]}"
done

printf '%s\n' "${ensemble_members[@]}" \
  > runs/comparison-followup-core-disjoint/preselected-full-ensemble.txt
if [[ "${#full_labels[@]}" -ge 2 ]]; then
  run_ensemble full-audit evaluation-full-fold "${full_labels[@]}"
  cp runs/comparison-followup-core-disjoint/preselected-full-ensemble.txt \
    runs/comparison-followup-full-audit/core-selected-members.txt
fi

uv run --locked mhc2-plm-summarize \
  --runs-root runs \
  --output-json runs/study-summary.json \
  --output-tsv runs/study-summary.tsv

printf 'completed_utc=%s\nbest_individual=%s\ncore_selected_ensemble=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "$best_individual" "${ensemble_members[*]}" \
  > runs/FOLLOWUP_QUEUE_COMPLETE
printf 'follow-up queue complete\n'
