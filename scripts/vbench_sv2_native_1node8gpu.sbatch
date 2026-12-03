#!/usr/bin/env bash
#SBATCH --job-name=sv2-vbench
#SBATCH --partition=berzelius
#SBATCH --account=berzelius-2026-196
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:8
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/sv2-vbench-%j.out
#SBATCH --error=logs/sv2-vbench-%j.out
set -Eeuo pipefail
module load buildenv-nvhpc/24.5-cuda12.4
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
export SV2_BENCH_WORKERS=8 SV2_BENCH_SAMPLES=5 SV2_BENCH_MAX_PROMPTS=0
srun --ntasks=1 --gres=gpu:8 bash "$PROJECT_ROOT/scripts/run_benchmark.sh"
