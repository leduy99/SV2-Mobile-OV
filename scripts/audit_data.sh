#!/usr/bin/env bash
# Read-only metadata audit. No media decode, hashing, package install or Python.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="${1:-/proj/cvl/users/x_fahkh2/Neo_Mobile-OV/download_data/data/univideo_stage1_expanded650}"
command -v jq >/dev/null
INPUT="$(realpath -e -- "$INPUT")"
test -f "$INPUT/stage1_summary.json"
test -f "$INPUT/sources.json"
jq -nc --arg input "$INPUT" --slurpfile summary "$INPUT/stage1_summary.json" \
  '{scope:"metadata_only_not_media_validation", input:$input,
    recorded_counts:$summary[0].counts, recorded_status:$summary[0].status,
    training_ready:false}'
jq -nc -L "$ROOT/scripts" '
  include "video_metadata";
  reduce inputs as $raw
    ({total:0, eligible_49f16fps_min480:0, eligible_81f16fps_min480:0};
      ($raw | validate_record) as $r |
      .total += 1 |
      if ($r | eligible(49;16;480)) then .eligible_49f16fps_min480 += 1 else . end |
      if ($r | eligible(81;16;480)) then .eligible_81f16fps_min480 += 1 else . end)
  | . + {training_ready:false, verified:"metadata_only",
          note:"Decoded timestamps, crop quality, captions and LTX caches are not verified"}
' "$INPUT/train/t2v.jsonl"
