#!/usr/bin/env bash
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Submit this script through sbatch}"
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "$PROJECT_ROOT"
if [[ -n "${SV2_EXPECTED_COMMIT:-}" && "$(git rev-parse HEAD)" != "$SV2_EXPECTED_COMMIT" ]]; then
  printf '%s\n' 'Checkout changed after submission; resubmit from the intended commit.' >&2
  exit 1
fi
export PYTHONPATH="$PROJECT_ROOT" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME="${HF_HOME:-/proj/cvl/users/x_fahkh2/caches}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HF_HOME/pip_sv2}"
export TMPDIR="${TMPDIR:-$HF_HOME/tmp_sv2}"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" logs
export QUALITY_BASE_PYTHON="${QUALITY_BASE_PYTHON:-/proj/cvl/users/x_fahkh2/envs/neo_vbench/bin/python}"
export CAPTION_BASE_PYTHON="${CAPTION_BASE_PYTHON:-/proj/cvl/users/x_fahkh2/envs/neo_image_data/bin/python}"
export CACHE_BASE_PYTHON="${CACHE_BASE_PYTHON:-/proj/cvl/users/x_fahkh2/LongSANA-Mobile-OV/.envs/inference/bin/python}"
INPUT="${SV2_INPUT:-/proj/cvl/users/x_fahkh2/Neo_Mobile-OV/download_data/data/univideo_stage1_expanded650}"
OUT="${SV2_OUT:-$PROJECT_ROOT/data/sv2_480p81f_v1}"
OUT="$(realpath -m "$OUT")"
NODES="${SLURM_JOB_NUM_NODES:-1}"
GPUS="${SV2_GPUS_PER_NODE:-8}"
GROUP="${SV2_CAPTION_GROUP:-2}"
STOP_AT="$(( $(date +%s) + ${SV2_MAX_SECONDS:-237600} ))"
mkdir -p "$PROJECT_ROOT/.cache/data_locks"
LOCK_KEY="$(printf '%s' "$OUT" | sha256sum | cut -d ' ' -f 1)"
exec 9>"$PROJECT_ROOT/.cache/data_locks/$LOCK_KEY.lock"
flock -n 9
srun --nodes=1 --ntasks=1 --gres="gpu:$GPUS" bash scripts/setup_data.sh
if [[ "${SV2_SETUP_ONLY:-0}" == 1 ]]; then exit 0; fi
PY="$PROJECT_ROOT/.envs/data_cache/bin/python"
srun --nodes=1 --ntasks=1 --gres="gpu:$GPUS" "$PY" -u -m sv2_data.pipeline \
  --phase plan --input "$INPUT" --output "$OUT" --limit "${SV2_LIMIT:-0}"
ASSET_REF=()
if [[ -n "${SV2_REFERENCE_SMOKE:-}" ]]; then ASSET_REF=(--reference "$SV2_REFERENCE_SMOKE"); fi
srun --nodes=1 --ntasks=1 --gres="gpu:$GPUS" "$PROJECT_ROOT/.envs/data_caption/bin/python" \
  -u -m sv2_data.assets --output "$OUT" "${ASSET_REF[@]}"
if [[ -n "${SV2_REFERENCE_SMOKE:-}" ]]; then
  srun --nodes=1 --ntasks=1 --gres="gpu:$GPUS" "$PY" -m sv2_data.check_smoke \
    --smoke "$SV2_REFERENCE_SMOKE" --output "$OUT" --budget "${SV2_CACHE_BUDGET_GIB:-600}"
fi
for PHASE in quality caption cache; do
  printf 'Starting %s on %s node(s); worker logs: %s/logs/%s\n' "$PHASE" "$NODES" "$OUT" "$PHASE"
  set +e
  srun --kill-on-bad-exit=1 --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --gres="gpu:$GPUS" \
    "$PY" -u -m sv2_data.node --phase "$PHASE" --output "$OUT" \
    --python "$PROJECT_ROOT/.envs/data_$PHASE/bin/python" --nodes "$NODES" --caption-group "$GROUP" \
    --stop-at "$STOP_AT" --budget "${SV2_CACHE_BUDGET_GIB:-600}" \
    --vbench-cache "${VBENCH_CACHE_DIR:-$HF_HOME/vbench}" \
    --vbench-repo "${VBENCH_REPO:-/proj/cvl/users/x_fahkh2/Neo_Mobile-OV/checkpoints/vbench_repo}"
  RC=$?
  set -e
  if [[ "$RC" != 0 ]]; then
    if [[ "$RC" == 75 && "${SV2_AUTO_CONTINUE:-1}" == 1 ]]; then
      export SV2_OUT="$OUT"
      sbatch --dependency="afterany:$SLURM_JOB_ID" --export=ALL "${SV2_SUBMIT_SCRIPT:?}"
      printf '%s\n' 'Queued continuation with the same output and fixed shard receipts.'
      exit 0
    fi
    exit "$RC"
  fi
done
srun --nodes=1 --ntasks=1 --gres="gpu:$GPUS" "$PY" -u -m sv2_data.pipeline --phase finalize --output "$OUT"
printf 'SV2 caches complete; inspect %s/data_summary.json and audit/ before training.\n' "$OUT"
