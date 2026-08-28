#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_HOST="${1:?usage: sync_gpu_results.sh USER@HOST [REMOTE_ROOT] [REMOTE_MODEL_ROOT]}"
REMOTE_ROOT="${2:-/root/mhc2_plm}"
REMOTE_MODEL_ROOT="${3:-/dev/shm/mhc2_models}"

cd "$BUNDLE_ROOT"
mkdir -p runs models/huggingface/models--biohub--ESMC-6B analysis

ssh "$REMOTE_HOST" "
  set -e
  cd '$REMOTE_ROOT'
  checksum_tmp=/tmp/mhc2-plm-runs-sha256
  find runs -type f ! -name SHA256SUMS -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 sha256sum > \"\$checksum_tmp\"
  mv \"\$checksum_tmp\" runs/SHA256SUMS
"

rsync -a --partial "$REMOTE_HOST:$REMOTE_ROOT/runs/" "$BUNDLE_ROOT/runs/"
rsync -a --partial \
  "$REMOTE_HOST:$REMOTE_MODEL_ROOT/huggingface/models--biohub--ESMC-6B/" \
  "$BUNDLE_ROOT/models/huggingface/models--biohub--ESMC-6B/"
rsync -a \
  "$REMOTE_HOST:$REMOTE_MODEL_ROOT/manifest.json" \
  "$BUNDLE_ROOT/analysis/remote-model-manifest-600m-6b.json"

shasum -a 256 -c runs/SHA256SUMS
printf 'synced_utc=%s remote_host=%s remote_root=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REMOTE_HOST" "$REMOTE_ROOT" \
  > analysis/last-gpu-sync.txt

printf 'GPU results and ESMC-6B cache are synchronized and checksummed.\n'
