#!/usr/bin/env bash
#SBATCH --job-name=sv2-paper81
#SBATCH --partition=berzelius
#SBATCH --account=berzelius-2026-196
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:8
#SBATCH --time=12:00:00
#SBATCH --output=logs/sv2-paper81-%j.out
#SBATCH --error=logs/sv2-paper81-%j.out
set -Eeuo pipefail
module load buildenv-nvhpc/24.5-cuda12.4
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
export SV2_BENCH_COMMIT="${SV2_BENCH_COMMIT:-$(git -C "$PROJECT_ROOT" rev-parse HEAD)}"
export SV2_BENCH_PROFILE=paper81 SV2_BENCH_SEED=0 SV2_BENCH_RESOLUTIONS=832x480
export SV2_BENCH_WORKERS=8
FULL_OUT="${SV2_BENCH_OUT:-$PROJECT_ROOT/output/vbench_sv2_paper81_public_5x_v1}"
SMOKE_OUT="$FULL_OUT/preflight_${SLURM_JOB_ID}"
echo 'Paper81: 832x480, 81f/16fps, 40 DPM steps, CFG6, shift6, motion30, base seed0.'
echo 'Public checkpoint identity with the author 81-frame checkpoint is unverified; not an exact score reproduction.'
unset SV2_BENCH_REFERENCE_SMOKE
export SV2_BENCH_MAX_PROMPTS=2 SV2_BENCH_SAMPLES=1 SV2_BENCH_OUT="$SMOKE_OUT"
srun --ntasks=1 --gres=gpu:8 bash "$PROJECT_ROOT/scripts/run_benchmark.sh"
export SV2_BENCH_REFERENCE_SMOKE="$SMOKE_OUT"
export SV2_BENCH_MAX_PROMPTS=0 SV2_BENCH_SAMPLES=5 SV2_BENCH_OUT="$FULL_OUT"
srun --ntasks=1 --gres=gpu:8 bash "$PROJECT_ROOT/scripts/run_benchmark.sh"
