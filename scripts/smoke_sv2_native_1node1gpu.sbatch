#!/usr/bin/env bash
#SBATCH --job-name=sv2-bench-check
#SBATCH --partition=berzelius
#SBATCH --account=berzelius-2026-196
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/sv2-bench-check-%j.out
#SBATCH --error=logs/sv2-bench-check-%j.out
set -Eeuo pipefail
module load buildenv-nvhpc/24.5-cuda12.4
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
export SV2_BENCH_WORKERS=1 SV2_BENCH_SAMPLES=1 SV2_BENCH_MAX_PROMPTS=2
export SV2_BENCH_OUT="$PROJECT_ROOT/output/benchmark_smoke/$SLURM_JOB_ID"
srun --ntasks=1 --gres=gpu:1 bash "$PROJECT_ROOT/scripts/run_benchmark.sh"
