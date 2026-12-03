#!/usr/bin/env bash
#SBATCH --job-name=sv2-data-check
#SBATCH --partition=berzelius
#SBATCH --account=berzelius-2026-196
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:8
#SBATCH --time=06:00:00
#SBATCH --output=logs/sv2-data-check-%j.out
#SBATCH --error=logs/sv2-data-check-%j.out
set -Eeuo pipefail
module load buildenv-nvhpc/24.5-cuda12.4
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
export HF_HOME="${SV2_HF_HOME:-/proj/cvl/users/x_fahkh2/caches}"
export VBENCH_CACHE_DIR="${SV2_VBENCH_CACHE:-/proj/cvl/users/x_fahkh2/caches/vbench}"
export SV2_OUT="${SV2_OUT:-$PROJECT_ROOT/output/berzelius_data_smoke/$SLURM_JOB_ID}"
export SV2_LIMIT=8 SV2_AUTO_CONTINUE=0 SV2_MAX_SECONDS=18900
exec bash "$PROJECT_ROOT/scripts/run_data_job.sh"
