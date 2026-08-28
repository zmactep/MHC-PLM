#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

ARCHIVE="$BUNDLE_ROOT/data/source/NetMHCIIpan-4.3-training.tar.gz"
EXPECTED_SHA256="bde8e21addba99ed8a2202f5c6aff40d653cddc425aa728fb5b9378c3aaa2261"

uv run --locked mhc2-plm-data prepare \
  --archive "$ARCHIVE" \
  --extracted "$BUNDLE_ROOT/data/extracted" \
  --prepared "$BUNDLE_ROOT/data/prepared" \
  --expected-sha256 "$EXPECTED_SHA256" \
  --shards 64

uv run --locked mhc2-plm-data pilot \
  --prepared "$BUNDLE_ROOT/data/prepared" \
  --destination "$BUNDLE_ROOT/data/prepared/validation-fold1" \
  --fold 1 \
  --train-per-stratum 512 \
  --eval-per-stratum 4096 \
  --seed 1111
