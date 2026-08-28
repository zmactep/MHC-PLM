#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BUNDLE_ROOT"

uv run --locked mhc2-plm-core-disjoint \
  --prepared-root data/prepared \
  --output-root data/prepared/core-disjoint-fold1 \
  --audit-output analysis/split-audit-exact-peptides.json \
  --held-out-fold 1
