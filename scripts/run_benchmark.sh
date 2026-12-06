#!/usr/bin/env bash
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "$PROJECT_ROOT"
[[ "$(git rev-parse HEAD)" == "${SV2_BENCH_COMMIT:-$(git rev-parse HEAD)}" ]] || { printf '%s\n' 'Benchmark checkout changed while queued' >&2; exit 1; }
export HF_HOME="${SV2_BENCH_HF_HOME:-/proj/cvl/users/x_fahkh2/caches}"
export VBENCH_CACHE_DIR="${SV2_BENCH_SCORE_CACHE:-/proj/cvl/users/x_fahkh2/LongSANA-Mobile-OV/.cache/vbench}"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache" TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export TMPDIR="$PROJECT_ROOT/.cache/tmp" PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export PYTHONPATH="$PROJECT_ROOT" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" logs
bash scripts/setup_benchmark.sh
ARGS=()
PROFILE="${SV2_BENCH_PROFILE:-release}"
read -r -a RESOLUTIONS <<< "${SV2_BENCH_RESOLUTIONS:-832x480 512x288}"
if [[ -n "${SV2_BENCH_REFERENCE_SMOKE:-}" ]]; then ARGS+=(--reference-smoke "$SV2_BENCH_REFERENCE_SMOKE"); fi
if [[ "${SV2_BENCH_MAX_PROMPTS:-0}" == 0 && "$PROFILE" == release ]]; then
  ARGS+=(--longsana-result "${LONGSANA_RESULT:-/proj/cvl/users/x_fahkh2/LongSANA-Mobile-OV/output/vbench_longsana_native_5x/result.json}")
fi
"$PROJECT_ROOT/.envs/bench_inference/bin/python" -u -m sv2_bench.benchmark \
  --source-repo "$PROJECT_ROOT/third_party/Sana" --vbench-repo "$PROJECT_ROOT/third_party/VBench" \
  --vbench-python "$PROJECT_ROOT/scripts/sv2_vbench_python.sh" \
  --output-dir "${SV2_BENCH_OUT:-$PROJECT_ROOT/output/vbench_sv2_5b_matched_5x_v2}" \
  --workers "${SV2_BENCH_WORKERS:-8}" --samples-per-prompt "${SV2_BENCH_SAMPLES:-5}" \
  --max-prompts "${SV2_BENCH_MAX_PROMPTS:-0}" --frames 81 --seed "${SV2_BENCH_SEED:-2026}" \
  --profile "$PROFILE" --resolutions "${RESOLUTIONS[@]}" "${ARGS[@]}"
