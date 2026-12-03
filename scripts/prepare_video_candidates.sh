#!/usr/bin/env bash
# Export references only; existing media/manifests are never modified.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="${1:?Usage: bash scripts/prepare_video_candidates.sh INPUT_ROOT NEW_OUTPUT_DIR}"
OUTPUT="${2:?Usage: bash scripts/prepare_video_candidates.sh INPUT_ROOT NEW_OUTPUT_DIR}"
command -v jq >/dev/null
INPUT="$(realpath -e -- "$INPUT")"
OUTPUT="$(realpath -m -- "$OUTPUT")"
case "$OUTPUT/" in "$INPUT/"*) printf '%s\n' 'Output must be outside the source release.' >&2; exit 1;; esac
if [[ -e "$OUTPUT" || -L "$OUTPUT" ]]; then
  printf 'Refusing to overwrite existing output: %s\n' "$OUTPUT" >&2
  exit 1
fi
test -s "$INPUT/sources.json"
test -s "$INPUT/stage1_summary.json"
jq -e '.status == "raw_data_ready" and .preview_only != true' "$INPUT/stage1_summary.json" >/dev/null
mkdir -p -- "$(dirname -- "$OUTPUT")"
STAGING="$(mktemp -d "$(dirname -- "$OUTPUT")/.sv2-candidates.XXXXXXXX")"
trap 'if [[ -n "${STAGING:-}" && -d "$STAGING" ]]; then rm -rf -- "$STAGING"; fi' EXIT
mkdir -- "$STAGING/train" "$STAGING/validation"
jq --arg root "$INPUT" '
  with_entries(.value.root |= (if startswith("/") then . else $root + "/" + . end))
' "$INPUT/sources.json" > "$STAGING/sources.json"
cp -- "$ROOT/configs/data_480p81f.json" "$STAGING/requested_policy.json"
for SPLIT in train validation; do
  jq -c -L "$ROOT/scripts" --slurpfile sources "$STAGING/sources.json" '
    include "video_metadata";
    validate_record |
    . as $r |
    if ($sources[0] | has($r.target.source) | not)
    then error("Unknown source: " + $r.target.source) else . end |
    select(eligible(81;16;480)) |
    {format:"sv2_video_candidate_v1", sample_id, target,
     source_prompt_for_audit:.prompt,
     requested_view:{frames:81, fps:16, span_seconds:5, width:832, height:480},
     window_selection:"pending_decoded_timestamps_and_scene_checks",
     caption_status:"source_prompt_not_validated_for_window",
     training_ready:false}
  ' "$INPUT/$SPLIT/t2v.jsonl" > "$STAGING/$SPLIT/videos.candidates.jsonl"
  jq -r '.target.sha256' "$STAGING/$SPLIT/videos.candidates.jsonl" \
    | LC_ALL=C sort -u > "$STAGING/$SPLIT/media.keys"
done
LC_ALL=C comm -12 "$STAGING/train/media.keys" "$STAGING/validation/media.keys" > "$STAGING/overlap.keys"
if [[ -s "$STAGING/overlap.keys" ]]; then
  printf '%s\n' 'Exact media overlaps training and validation; refusing to publish candidates.' >&2
  exit 1
fi
TRAIN_COUNT="$(wc -l < "$STAGING/train/videos.candidates.jsonl")"
VALIDATION_COUNT="$(wc -l < "$STAGING/validation/videos.candidates.jsonl")"
if (( TRAIN_COUNT == 0 || VALIDATION_COUNT == 0 )); then
  printf '%s\n' 'Empty candidate split; refusing to publish.' >&2
  exit 1
fi
jq -n --arg input "$INPUT" --arg output "$OUTPUT" \
  --argjson train "$TRAIN_COUNT" --argjson validation "$VALIDATION_COUNT" \
  '{format:"sv2_metadata_candidates_v1", input:$input, output:$output,
    counts:{train_videos:$train, validation_videos:$validation},
    exact_train_validation_overlap:0, original_data_modified:false,
    checks:"metadata_only; no media decode or full archive verification",
    training_ready:false, vae_encoded:false, captions_rewritten:false,
    quality_claim:"none; candidates must pass decoded-view quality and caption checks"}' \
  > "$STAGING/candidates_report.json"
mv -T -n -- "$STAGING" "$OUTPUT"
if [[ -d "$STAGING" ]]; then
  printf '%s\n' 'Output appeared concurrently; nothing was overwritten.' >&2
  exit 1
fi
STAGING=""
printf 'Metadata candidates only: %s\n' "$OUTPUT"
printf 'Train: %s; validation: %s. NOT ready for model training.\n' "$TRAIN_COUNT" "$VALIDATION_COUNT"
