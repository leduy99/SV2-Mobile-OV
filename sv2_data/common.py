"""Small durable primitives; safe to import before loading any GPU library."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
SHARDS = 16


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextlib.contextmanager
def lock(path, *, blocking=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def records(path):
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid JSON: {path}:{number}") from exc


def source_roots(parent):
    return {
        name: (Path(parent) / value["root"]).resolve()
        for name, value in json.loads(
            (Path(parent) / "sources.json").read_text()
        ).items()
    }


def media_bytes(sources, ref):
    root = sources[ref["source"]].resolve()
    name = PurePosixPath(ref["shard"])
    if name.is_absolute() or ".." in name.parts or "\\" in str(name):
        raise ValueError("Unsafe archive path")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Archive escapes its source root")
    offset, size = ref["offset"], ref["size"]
    if (
        type(offset) is not int
        or type(size) is not int
        or offset < 0
        or not 0 < size <= 256 * 1024**2
    ):
        raise ValueError("Invalid archive byte reference")
    with path.open("rb") as stream:
        stream.seek(offset)
        payload = stream.read(size)
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("Source media checksum mismatch")
    return payload


class Results:
    """One writer per shard, DELETE journal; no cross-node WAL shared memory."""

    def __init__(self, path, contract_sha):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (contract TEXT)")
        row = self.db.execute("SELECT contract FROM metadata").fetchone()
        if row and row[0] != contract_sha:
            raise ValueError("Worker data belongs to another contract")
        if not row:
            self.db.execute("INSERT INTO metadata VALUES (?)", (contract_sha,))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE, status TEXT, payload TEXT)"
        )
        self.db.commit()
        self.pending = 0

    def done(self, sample_id):
        row = self.db.execute(
            "SELECT status FROM results WHERE id=?", (sample_id,)
        ).fetchone()
        return row is not None and row[0] in {"accepted", "rejected", "quarantined"}

    def write(self, item, *, commit=False):
        self.db.execute(
            "INSERT OR REPLACE INTO results VALUES (?,?,?,?)",
            (
                item["record"]["sample_id"],
                item["ordinal"],
                item["status"],
                json.dumps(item, allow_nan=False),
            ),
        )
        self.pending += 1
        if commit or self.pending >= 16:
            self.db.commit()
            self.pending = 0

    def close(self):
        self.db.commit()
        self.db.close()


def result_path(output, phase, shard):
    return Path(output) / "work" / phase / f"shard_{shard:02d}.sqlite"


def completed_rows(output, phase, shard, contract_sha):
    path = result_path(output, phase, shard)
    marker = path.with_suffix(".complete.json")
    if not path.is_file() or not marker.is_file():
        raise RuntimeError(f"Incomplete {phase} shard {shard}")
    receipt = json.loads(marker.read_text())
    if receipt["contract_sha256"] != contract_sha or receipt["sha256"] != file_sha(
        path
    ):
        raise ValueError(f"Modified {phase} shard {shard}")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        for status, payload in db.execute(
            "SELECT status,payload FROM results ORDER BY ordinal"
        ):
            if status == "error":
                raise RuntimeError(f"Unresolved error in {path}")
            yield json.loads(payload)


def implementation():
    paths = sorted((ROOT / "sv2_data").glob("*.py")) + [
        ROOT / "third_party/Sana/diffusion/model/ltx2/causal_vae.py",
        ROOT / "third_party/Sana/configs/sana_video2/SanaVideo2_5B_480p.yaml",
    ]
    return {str(path.relative_to(ROOT)): file_sha(path) for path in paths}


def contract(output):
    value = json.loads((Path(output) / "data_contract.json").read_text())
    if value["implementation"] != implementation():
        raise ValueError("Preparation code changed: use a new release directory")
    parent = Path(value["parent"])
    if file_sha(parent / "sources.json") != value["sources_sha256"]:
        raise ValueError("Source roots changed")
    if file_sha(parent / "stage1_summary.json") != value["parent_summary_sha256"]:
        raise ValueError("Parent release changed")
    return value
