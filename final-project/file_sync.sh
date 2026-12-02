#!/usr/bin/env bash
# usage: bash scripts/sync_contrast.sh [--dryrun]
set -euo pipefail
for n in $(seq 1 11); do
  echo "== R${n}"
  aws s3 sync "s3://nmdatasets/NeurIPS25/R${n}_L100_bdf" "/mnt/data/raw/R${n}_L100_bdf" \
    --no-sign-request --exclude "*" \
    --include "*contrastChangeDetection*" --include "participants.*" \
    --include "dataset_description.json" --include "README" --include "code/*" "$@"
done