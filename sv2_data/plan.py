"""Stream the original release once into immutable fixed worker shards."""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3

from .common import (
    SHARDS,
    atomic_json,
    digest,
    file_sha,
    implementation,
    lock,
    source_roots,
)


def eligible(record):
    if (
        record["task"] not in {"t2i", "t2v"}
        or not isinstance(record.get("prompt"), str)
        or not record["prompt"].strip()
    ):
        raise ValueError("Invalid task or missing caption")
    r = record["target"]
    if record["task"] == "t2i":
        return min(r["width"], r["height"]) >= 256
    return (
        r["fps"] >= 16
        and (r["frame_count"] - 1) / r["fps"] >= 5
        and min(r["width"], r["height"]) >= 480
    )


def build(parent, output, policy, *, limit=0):
    from .views import validate_policy

    policy = validate_policy(policy)
    parent, output = Path(parent).resolve(), Path(output).resolve()
    roots = source_roots(parent)
    for root in [parent, *roots.values()]:
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError(
                "Output must be separate from original media and manifests"
            )
    summary = json.loads((parent / "stage1_summary.json").read_text())
    if summary["status"] != "raw_data_ready" or summary.get("preview_only"):
        raise ValueError("Use the original, non-preview raw release")
    if limit < 0:
        raise ValueError("Invalid preview limit")
    value = dict(
        format="sv2_data_v1",
        parent=str(parent),
        policy=policy,
        parent_summary_sha256=file_sha(parent / "stage1_summary.json"),
        sources_sha256=file_sha(parent / "sources.json"),
        implementation=implementation(),
        shards=SHARDS,
        limit_per_manifest=limit,
        preview_only=bool(limit),
    )
    output.mkdir(parents=True, exist_ok=True)
    with lock(output / ".plan.lock"):
        target = output / "data_contract.json"
        if target.exists():
            if json.loads(target.read_text()) != value:
                raise ValueError("Different data policy/input in this output")
            if not (output / "plan_complete.json").is_file():
                raise ValueError("Incomplete plan; choose a new output directory")
            return value
        plan = output / "plan"
        plan.mkdir(exist_ok=True)
        db_path = plan / "source_split.sqlite"
        # Only an unpublished plan's own analysis DB is replaceable.
        db_path.unlink(missing_ok=True)
        for suffix in ("-journal", "-wal", "-shm"):
            db_path.with_name(db_path.name + suffix).unlink(missing_ok=True)
        counts, hashes = {}, {}
        with sqlite3.connect(db_path) as db, ExitStack() as stack:
            db.execute(
                "CREATE TABLE seen (sha TEXT PRIMARY KEY, split TEXT, id TEXT UNIQUE)"
            )
            writers = [
                stack.enter_context((plan / f"shard_{i:02d}.jsonl").open("w"))
                for i in range(SHARDS)
            ]
            ordinal = 0
            for split in ("train", "validation"):
                for task in ("t2i", "t2v"):
                    key = f"{split}.{task}"
                    count, h = 0, hashlib.sha256()
                    with (parent / split / f"{task}.jsonl").open("rb") as stream:
                        for line in stream:
                            h.update(line)
                            record = json.loads(line)
                            if not eligible(record) or (limit and count >= limit):
                                continue
                            ref = record["target"]
                            if ref["source"] not in roots:
                                raise ValueError("Unknown archive source")
                            db.execute(
                                "INSERT INTO seen VALUES (?,?,?)",
                                (ref["sha256"], split, record["sample_id"]),
                            )
                            item = dict(ordinal=ordinal, split=split, record=record)
                            writers[ordinal % SHARDS].write(
                                json.dumps(item, allow_nan=False) + "\n"
                            )
                            ordinal += 1
                            count += 1
                    expected = summary.get("manifests", {}).get(key, {}).get("sha256")
                    if expected and expected != h.hexdigest():
                        raise ValueError(f"Parent manifest checksum mismatch: {key}")
                    if count == 0:
                        raise ValueError(f"No eligible samples in {key}")
                    counts[key], hashes[key] = count, h.hexdigest()
            db.commit()
        sources = json.loads((parent / "sources.json").read_text())
        for alias, entry in sources.items():
            entry["root"] = str(roots[alias])
        atomic_json(output / "sources.json", sources)
        atomic_json(target, value)
        atomic_json(
            output / "plan_complete.json",
            dict(
                counts=counts,
                manifest_sha256=hashes,
                shards_sha256={
                    f"shard_{i:02d}.jsonl": file_sha(plan / f"shard_{i:02d}.jsonl")
                    for i in range(SHARDS)
                },
                contract_sha256=digest(value),
            ),
        )
    return value
