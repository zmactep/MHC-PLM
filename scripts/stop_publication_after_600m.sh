#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUEUE_SESSION="${1:-mhcqueue}"

cd "$BUNDLE_ROOT"
printf 'waiting_utc=%s target=runs/study-esmc-600m/evaluation-fixed/metrics.json\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

while [[ ! -s runs/study-esmc-600m/evaluation-fixed/metrics.json || \
         ! -s runs/study-esmc-600m/evaluation-fixed/predictions.tsv.gz ]]; do
  if ! tmux has-session -t "$QUEUE_SESSION" 2>/dev/null; then
    printf 'publication queue exited before the 600M evaluation completed\n' >&2
    exit 1
  fi
  sleep 2
done

# The already-running Bash process parsed the old queue body before the user
# cancelled the 6B runs. Stop it only after both 600M evaluation artifacts are
# durable; the revised queue script itself now also ends at this boundary.
tmux send-keys -t "$QUEUE_SESSION" C-c
for _ in {1..15}; do
  tmux has-session -t "$QUEUE_SESSION" 2>/dev/null || break
  sleep 1
done
if tmux has-session -t "$QUEUE_SESSION" 2>/dev/null; then
  tmux send-keys -t "$QUEUE_SESSION" C-c
  for _ in {1..15}; do
    tmux has-session -t "$QUEUE_SESSION" 2>/dev/null || break
    sleep 1
  done
fi
if tmux has-session -t "$QUEUE_SESSION" 2>/dev/null; then
  printf 'publication queue did not stop after two interrupts\n' >&2
  exit 1
fi

six_b_pattern='(mhc2_plm\.train|mhc2_plm\.evaluate|mhc2-plm-(train|evaluate)).*study-esmc-6b'
for _ in {1..30}; do
  if ! pgrep -f "$six_b_pattern" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
if pgrep -f "$six_b_pattern" >/dev/null 2>&1; then
  printf 'a cancelled 6B process is still running\n' >&2
  exit 1
fi

printf 'completed_utc=%s\ncancelled_stages=study-esmc-6b-frozen,study-esmc-6b-lora\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > runs/PUBLICATION_QUEUE_COMPLETE
printf 'publication queue stopped after 600M as requested\n'
