#!/usr/bin/env bash
# Run this command on the login node; all Python/installation stays in allocations.
set -Eeuo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PROJECT_ROOT="$PWD" SV2_EXPECTED_COMMIT="$(git rev-parse HEAD)"
if [[ -n "$(git status --porcelain)" ]]; then
  printf '%s\n' 'Commit or stash tracked modifications before submitting.' >&2
  exit 1
fi
mkdir -p logs
FULL_OUT="${SV2_FULL_OUT:-$PWD/data/sv2_480p81f_v1}"
unset SV2_OUT SV2_REFERENCE_SMOKE SV2_SETUP_ONLY SV2_MAX_SECONDS
export SV2_GPUS_PER_NODE=8 SV2_CAPTION_GROUP=2
SMOKE=$(sbatch --parsable --export=ALL scripts/smoke_data_1node8gpu.sbatch)
SMOKE="${SMOKE%%;*}"
export SV2_REFERENCE_SMOKE="$PWD/output/berzelius_data_smoke/$SMOKE"
export SV2_OUT="$FULL_OUT"
export SV2_LIMIT=0 SV2_AUTO_CONTINUE=1
FULL=$(sbatch --parsable --dependency="afterok:$SMOKE" --kill-on-invalid-dep=yes --export=ALL scripts/prepare_data_2node16gpu.sbatch)
printf 'SV2 8-GPU validation job: %s\nSV2 16-GPU full data job: %s (after successful validation)\n' "$SMOKE" "$FULL"
