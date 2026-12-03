#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT
INPUT="$WORK/source"
mkdir -p -- "$INPUT/train" "$INPUT/validation" "$WORK/raw_video"
cp -- "$ROOT/tests/fixtures/sources.json" "$ROOT/tests/fixtures/stage1_summary.json" "$INPUT/"
cp -- "$ROOT/tests/fixtures/train.jsonl" "$INPUT/train/t2v.jsonl"
cp -- "$ROOT/tests/fixtures/validation.jsonl" "$INPUT/validation/t2v.jsonl"
BEFORE="$(sha256sum "$INPUT/train/t2v.jsonl" "$INPUT/validation/t2v.jsonl" "$INPUT/sources.json")"
bash "$ROOT/scripts/audit_data.sh" "$INPUT" > "$WORK/audit.jsonl"
jq -se '.[1].total == 5 and .[1].eligible_81f16fps_min480 == 1
  and .[1].eligible_49f16fps_min480 == 3 and .[1].training_ready == false' "$WORK/audit.jsonl" >/dev/null
bash "$ROOT/scripts/prepare_video_candidates.sh" "$INPUT" "$WORK/candidates"
jq -e '.counts.train_videos == 1 and .counts.validation_videos == 1
  and .training_ready == false and .vae_encoded == false' "$WORK/candidates/candidates_report.json" >/dev/null
jq -e '.sample_id == "video:five_seconds" and (has("prompt") | not)
  and .requested_view.frames == 81 and .requested_view.span_seconds == 5
  and .source_prompt_for_audit == "A dog runs across a field."' "$WORK/candidates/train/videos.candidates.jsonl" >/dev/null
jq -e --arg expected "$INPUT/../raw_video" '.vchitect.root == $expected' "$WORK/candidates/sources.json" >/dev/null
if bash "$ROOT/scripts/prepare_video_candidates.sh" "$INPUT" "$WORK/candidates" 2> "$WORK/overwrite.err"; then
  printf '%s\n' 'Expected existing-output rejection.' >&2
  exit 1
fi
grep -q 'Refusing to overwrite' "$WORK/overwrite.err"
if bash "$ROOT/scripts/prepare_video_candidates.sh" "$INPUT" "$INPUT/unsafe" 2> "$WORK/nested.err"; then
  printf '%s\n' 'Expected source-nested-output rejection.' >&2
  exit 1
fi
cp -- "$INPUT/train/t2v.jsonl" "$INPUT/validation/t2v.jsonl"
if bash "$ROOT/scripts/prepare_video_candidates.sh" "$INPUT" "$WORK/overlap" 2> "$WORK/overlap.err"; then
  printf '%s\n' 'Expected split-overlap rejection.' >&2
  exit 1
fi
test ! -e "$WORK/overlap"
grep -q 'overlaps training and validation' "$WORK/overlap.err"
cp -- "$ROOT/tests/fixtures/validation.jsonl" "$INPUT/validation/t2v.jsonl"
AFTER="$(sha256sum "$INPUT/train/t2v.jsonl" "$INPUT/validation/t2v.jsonl" "$INPUT/sources.json")"
test "$BEFORE" = "$AFTER"
jq '.target.fps = 0' "$ROOT/tests/fixtures/train.jsonl" > "$INPUT/train/t2v.jsonl"
if bash "$ROOT/scripts/prepare_video_candidates.sh" "$INPUT" "$WORK/invalid" 2> "$WORK/invalid.err"; then
  printf '%s\n' 'Expected malformed-metadata rejection.' >&2
  exit 1
fi
test ! -e "$WORK/invalid"
grep -q 'Invalid video metadata' "$WORK/invalid.err"
jq '.target.shard = "../escape.tar"' "$ROOT/tests/fixtures/train.jsonl" > "$INPUT/train/t2v.jsonl"
if bash "$ROOT/scripts/prepare_video_candidates.sh" "$INPUT" "$WORK/unsafe" 2> "$WORK/unsafe.err"; then
  printf '%s\n' 'Expected unsafe-archive-reference rejection.' >&2
  exit 1
fi
test ! -e "$WORK/unsafe"
grep -q 'Unsafe archive path' "$WORK/unsafe.err"
cp -- "$ROOT/tests/fixtures/train.jsonl" "$INPUT/train/t2v.jsonl"
jq '.preview_only = true' "$ROOT/tests/fixtures/stage1_summary.json" > "$INPUT/stage1_summary.json"
if bash "$ROOT/scripts/prepare_video_candidates.sh" "$INPUT" "$WORK/preview" 2> "$WORK/preview.err"; then
  printf '%s\n' 'Expected preview-release rejection.' >&2
  exit 1
fi
test ! -e "$WORK/preview"
printf '%s\n' 'Metadata boundary, split, source-integrity and overwrite checks passed.'
