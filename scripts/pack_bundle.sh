#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="${1:-$BUNDLE_ROOT/packages/mhc2_plm_gpu_bundle.tar.gz}"
mkdir -p "$(dirname "$OUTPUT")"

tar \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='.ruff_cache' \
  --exclude='.DS_Store' \
  --exclude='models/huggingface/.locks' \
  --exclude='data/extracted' \
  --exclude='packages' \
  -czf "$OUTPUT" \
  -C "$(dirname "$BUNDLE_ROOT")" \
  "$(basename "$BUNDLE_ROOT")"

OUTPUT_DIR="$(cd "$(dirname "$OUTPUT")" && pwd)"
OUTPUT_NAME="$(basename "$OUTPUT")"
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$OUTPUT_DIR" && sha256sum "$OUTPUT_NAME" > "$OUTPUT_NAME.sha256")
else
  (cd "$OUTPUT_DIR" && shasum -a 256 "$OUTPUT_NAME" > "$OUTPUT_NAME.sha256")
fi
ls -lh "$OUTPUT" "$OUTPUT.sha256"
