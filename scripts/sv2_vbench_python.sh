#!/usr/bin/env bash
# Reuse the verified scoring ABI without changing the old LongSANA environment.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${SV2_SCORE_BASE_PYTHON:-/proj/cvl/users/x_fahkh2/LongSANA-Mobile-OV/.envs/vbench/bin/python}"
BASE_PREFIX="$(dirname "$(dirname "$BASE")")"
CPP="${SV2_VBENCH_CPP_RUNTIME:-$(dirname "$BASE_PREFIX")/vbench-cxx/lib/libstdc++.so.6}"
[[ -f "$CPP" && -x "$ROOT/.envs/bench_score/bin/python" ]] || { printf '%s\n' 'Missing SV2 scorer or verified C++ runtime' >&2; exit 1; }
unset PYTHONHOME
export PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1 SV2_VBENCH_CPP_RUNTIME="$CPP"
export LD_LIBRARY_PATH="$(dirname "$CPP"):${LD_LIBRARY_PATH:-}"
INHERITED_PRELOAD="${LD_PRELOAD:-}"
read -r -a PRELOADS <<< "${INHERITED_PRELOAD//:/ }"
export LD_PRELOAD="$CPP"
for library in "${PRELOADS[@]}"; do
  case "${library##*/}" in libstdc++.so*) ;; *) export LD_PRELOAD="$LD_PRELOAD:$library";; esac
done
exec "$ROOT/.envs/bench_score/bin/python" "$@"
