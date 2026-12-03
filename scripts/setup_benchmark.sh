#!/usr/bin/env bash
set -Eeuo pipefail
trap 'printf "SV2 benchmark setup failed at line=%s\n" "$LINENO" >&2' ERR
CPU_ONLY=0
if [[ "${1:-}" == --cpu-only ]]; then CPU_ONLY=1; fi
if [[ "$CPU_ONLY" == 0 ]]; then : "${SLURM_JOB_ID:?Setup belongs in a compute allocation}"; fi
ROOT="${PROJECT_ROOT:?}"
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1
BASE="${SV2_INFERENCE_BASE_PYTHON:-/proj/cvl/users/x_fahkh2/LongSANA-Mobile-OV/.envs/inference/bin/python}"
export SV2_SCORE_BASE_PYTHON="${SV2_SCORE_BASE_PYTHON:-/proj/cvl/users/x_fahkh2/LongSANA-Mobile-OV/.envs/vbench/bin/python}"
mkdir -p .envs
exec 8>.envs/bench_setup.lock
flock 8
"$BASE" -m sv2_data.environment --base "$BASE" --target "$ROOT/.envs/bench_inference"
PY="$ROOT/.envs/bench_inference/bin/python"
if [[ ! -f .envs/bench_inference/.sv2_bench_v1_ready ]]; then
  "$PY" -m pip install 'diffusers==0.38.0' 'transformers==4.57.3' 'accelerate==1.3.0' 'numpy==1.26.4' 'imageio==2.37.0' 'imageio-ffmpeg==0.6.0' 'opencv-python==4.11.0.86' 'flash-linear-attention==0.4.2'
fi
"$PY" -m sv2_bench.native --source-repo "$ROOT/third_party/Sana" --check-imports
"$SV2_SCORE_BASE_PYTHON" -m sv2_data.environment --base "$SV2_SCORE_BASE_PYTHON" --target "$ROOT/.envs/bench_score"
SCORER="$ROOT/scripts/sv2_vbench_python.sh"
bash "$SCORER" -c 'import torch, detectron2._C; from sv2_bench.runtime import scoring_cpp_runtime; print("Verified scoring C++ runtime", scoring_cpp_runtime())'
if [[ "$CPU_ONLY" == 0 ]]; then
  "$PY" -c 'import torch; assert torch.cuda.is_available(); x=torch.ones((32,32),device="cuda"); assert float((x@x).mean())==32; print("SV2 allocated GPU ready",torch.cuda.get_device_name())'
fi
touch .envs/bench_inference/.sv2_bench_v1_ready
