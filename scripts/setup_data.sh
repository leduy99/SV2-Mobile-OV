#!/usr/bin/env bash
# Run only inside an allocated data job. Existing environments are read-only bases.
set -Eeuo pipefail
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
  if [[ ! -x "$ENV/bin/python" ]]; then
    "$BASE" -m venv --system-site-packages "$ENV"
  fi
  if [[ ! -f "$ENV/.sv2_v3_ready" ]]; then
    "$ENV/bin/python" -m pip install --no-deps 'av==16.1.0' 'numpy==1.26.4' \
      'Pillow==10.4.0' 'opencv-python-headless==4.11.0.86' 'scenedetect==0.6.7.1' 'PyYAML==6.0.2'
    if [[ "$ROLE" == cache ]]; then
      "$ENV/bin/python" -m pip install 'diffusers==0.38.0' 'transformers==4.57.3' 'accelerate==1.3.0'
    fi
    if [[ "$ROLE" == caption ]]; then
      "$ENV/bin/python" -m pip install 'transformers==5.9.0' 'accelerate==1.13.0'
    fi
    "$ENV/bin/python" -c 'import av,cv2,numpy,PIL; from scenedetect.detectors import AdaptiveDetector; import torch; print("SV2 common runtime ready",torch.__version__)'
    case "$ROLE" in
      quality) "$ENV/bin/python" -c 'import clip; from pyiqa.archs.musiq_arch import MUSIQ; import easydict';;
      caption) "$ENV/bin/python" -c 'from transformers import AutoModelForMultimodalLM,AutoProcessor,AutoModel';;
      cache) "$ENV/bin/python" -c 'from diffusers.models.autoencoders import AutoencoderKLLTX2Video; from transformers import AutoModelForCausalLM; import accelerate';;
    esac
    touch "$ENV/.sv2_v3_ready"
  fi
  if [[ "$CPU_ONLY" == 0 ]]; then
    "$ENV/bin/python" -c 'import torch; assert torch.cuda.is_available(); x=torch.ones((32,32),device="cuda"); assert float((x@x).mean())==32; print("Allocated GPU check passed",torch.cuda.get_device_name())'
  fi
done
