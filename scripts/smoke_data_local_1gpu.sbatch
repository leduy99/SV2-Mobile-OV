#!/usr/bin/env bash
#SBATCH --job-name=sv2-data-smoke
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/sv2-data-smoke-%j.out
#SBATCH --error=logs/sv2-data-smoke-%j.out
set -Eeuo pipefail
export PROJECT_ROOT="${SLURM_SUBMIT_DIR:?}"
export QUALITY_BASE_PYTHON=/share_4/users/duy/.conda/envs/vbench_mobileov_20260515/bin/python
export CAPTION_BASE_PYTHON=/share_4/users/duy/.conda/envs/mobileov/bin/python
export CACHE_BASE_PYTHON=/share_4/users/duy/project/unified_video/LongSANA-Mobile-OV/.envs/inference/bin/python
export HF_HOME=/share_4/users/duy/.cache/huggingface
export VBENCH_CACHE_DIR=/share_4/users/duy/.cache/vbench
export VBENCH_REPO=/share_4/users/duy/project/unified_video/New-Mobile-OV/checkpoints/vbench_repo
export SV2_INPUT=/share_4/users/duy/project/unified_video/New-Mobile-OV/output/alignment_data_checks/stage1_live_release
export SV2_OUT="$PROJECT_ROOT/output/local_data_smoke/$SLURM_JOB_ID"
export SV2_GPUS_PER_NODE=1 SV2_CAPTION_GROUP=1 SV2_LIMIT=8 SV2_AUTO_CONTINUE=0 SV2_MAX_SECONDS=12600
exec bash scripts/run_data_job.sh
