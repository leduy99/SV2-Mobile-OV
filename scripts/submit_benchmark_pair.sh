#!/usr/bin/env bash
# Shell-only login-node submitter; do not update the checkout used by data jobs.
set -Eeuo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PROJECT_ROOT="$PWD" SV2_BENCH_COMMIT="$(git rev-parse HEAD)"
[[ -z "$(git status --porcelain)" ]] || { printf '%s\n' 'Submit from a clean checkout' >&2; exit 1; }
mkdir -p logs
unset SV2_BENCH_REFERENCE_SMOKE
SMOKE=$(sbatch --parsable --export=ALL scripts/smoke_sv2_native_1node1gpu.sbatch)
SMOKE="${SMOKE%%;*}"
export SV2_BENCH_REFERENCE_SMOKE="$PWD/output/benchmark_smoke/$SMOKE"
FULL=$(sbatch --parsable --dependency="afterok:$SMOKE" --kill-on-invalid-dep=yes --export=ALL scripts/vbench_sv2_native_1node8gpu.sbatch)
printf 'SV2 native validation job: %s\nSV2 full 8-GPU VBench job: %s (after successful validation)\n' "$SMOKE" "$FULL"
