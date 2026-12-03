def validate_record:
  . as $r |
  if (.task != "t2v" or .target.kind != "video"
      or (.sample_id | type) != "string" or (.sample_id | length) == 0
      or (.prompt | type) != "string" or (.prompt | length) == 0
      or (.target.source | type) != "string"
      or (.target.shard | type) != "string"
      or (.target.sha256 | type) != "string"
      or (.target.sha256 | test("^[0-9a-f]{64}$") | not))
  then error("Invalid video record: " + ($r.sample_id // "unknown"))
  else . end |
  reduce ["fps", "frame_count", "width", "height"][] as $key
    (.; if (.target[$key] | type) != "number" or .target[$key] <= 0
        then error("Invalid video metadata: " + $key) else . end) |
  if .target.frame_count < 2 or (.target.frame_count | floor) != .target.frame_count
  then error("Invalid frame count") else . end |
  if (.target.offset | type) != "number" or .target.offset < 0
      or (.target.offset | floor) != .target.offset
      or (.target.size | type) != "number" or .target.size <= 0
      or .target.size > 268435456 or (.target.size | floor) != .target.size
  then error("Invalid archive byte reference") else . end |
  if (.target.shard | startswith("/"))
      or (.target.shard | split("/") | index("..")) != null
      or (.target.shard | contains("\\"))
  then error("Unsafe archive path") else . end;

def source_span:
  (.target.frame_count - 1) / .target.fps;

def eligible($frames; $fps; $side):
  .target.fps >= $fps and source_span >= (($frames - 1) / $fps)
  and ([.target.width, .target.height] | min) >= $side;
