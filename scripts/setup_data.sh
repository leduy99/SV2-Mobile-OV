#!/usr/bin/env bash
# Run only inside an allocated data job. Existing environments are read-only bases.
set -Eeuo pipefail
trap 'printf "SV2 setup failed: role=%s base=%s line=%s\n" "${ROLE:-initialization}" "${BASE:-unset}" "$LINENO" >&2' ERR
CPU_ONLY=0
if [[ "${1:-}" == --cpu-only ]]; then CPU_ONLY=1; fi
if [[ "$CPU_ONLY" == 0 ]]; then
  : "${SLURM_JOB_ID:?GPU checks belong in a compute allocation}"
fi
: "${PROJECT_ROOT:?}"
cd "$PROJECT_ROOT"
mkdir -p .envs
exec 8>.envs/data_setup.lock
flock 8
for ROLE in quality caption cache; do
  case "$ROLE" in
    quality) BASE="${QUALITY_BASE_PYTHON:?}";;
    caption) BASE="${CAPTION_BASE_PYTHON:?}";;
    cache) BASE="${CACHE_BASE_PYTHON:?}";;
  esac
  ENV="$PROJECT_ROOT/.envs/data_$ROLE"
  "$BASE" -m sv2_data.environment --base "$BASE" --target "$ENV"
  if [[ ! -f "$ENV/.sv2_v4_ready" ]]; then
    "$ENV/bin/python" -m pip install --no-deps 'av==16.1.0' 'numpy==1.26.4' \
      'Pillow==10.4.0' 'opencv-python-headless==4.11.0.86' 'scenedetect==0.6.7.1' 'PyYAML==6.0.2'
    if [[ "$ROLE" == cache ]]; then
      "$ENV/bin/python" -m pip install 'diffusers==0.38.0' 'transformers==4.57.3' 'accelerate==1.3.0'
    fi
    if [[ "$ROLE" == caption ]]; then
      "$ENV/bin/python" -m pip install 'transformers==5.9.0' 'accelerate==1.13.0'
    fi
  fi
  CHECK_ARGS=()
  if [[ "$CPU_ONLY" == 1 ]]; then CHECK_ARGS=(--cpu-only); fi
  "$ENV/bin/python" -m sv2_data.check_environment "$ROLE" --base "$BASE" \
    --output "$ENV/sv2_preflight.json" "${CHECK_ARGS[@]}"
  touch "$ENV/.sv2_v4_ready"
done
