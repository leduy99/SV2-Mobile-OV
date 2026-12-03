"""Standard-library helpers shared by generation and scoring environments."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path

DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
    "temporal_flickering",
    "object_class",
    "multiple_objects",
    "color",
    "spatial_relationship",
    "scene",
    "temporal_style",
    "overall_consistency",
    "human_action",
    "appearance_style",
)
SCORE_COSTS = (
    3.3,
    1.4,
    5.4,
    9.6,
    1.8,
    5.6,
    0.8,
    16.5,
    18.9,
    22,
    18,
    5.2,
    1.6,
    1.5,
    2.4,
    7.2,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".benchmark.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another benchmark owns {output}") from error
        yield


def load_prompt_rows(path, max_prompts=0):
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError("VBench full-info must be a list")
    prompts, seen = [], set()
    for row in rows:
        value = row.get("prompt_en")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Missing prompt_en")
        prompt = " ".join(value.split())
        if any(char in prompt for char in ("/", "\\", "\0")):
            raise ValueError(f"Unsafe VBench filename: {prompt!r}")
        if prompt not in seen:
            seen.add(prompt)
            prompts.append(prompt)
    if not prompts:
        raise ValueError("Empty prompt list")
    if max_prompts:
        prompts = prompts[:max_prompts]
    selected = set(prompts)
    filtered = [
        {**row, "prompt_en": " ".join(row["prompt_en"].split())}
        for row in rows
        if " ".join(row["prompt_en"].split()) in selected
    ]
    return prompts, filtered


def sample_items(prompts, samples, seed):
    if len(prompts) >= 1_000_003:
        raise ValueError("Too many prompts for the fixed seed stride")
    for index, prompt in enumerate(prompts):
        for sample in range(samples):
            filename = f"{prompt}-{sample}.mp4"
            if len(filename.encode("utf-8")) > 255:
                raise ValueError(
                    f"VBench filename exceeds filesystem limit: {filename}"
                )
            yield dict(
                prompt=prompt,
                prompt_index=index,
                sample_index=sample,
                video_seed=seed + index + sample * 1_000_003,
                filename=filename,
                key=f"{index:04d}_{sample}",
            )


def bind_contract(output, contract):
    target = output / "run_contract.json"
    if target.exists():
        previous = read_json(target)
        if previous != contract:
            changed = sorted(
                key
                for key in set(previous) | set(contract)
                if previous.get(key) != contract.get(key)
            )
            raise ValueError(f"Resume contract differs: {changed}. Use a new RUN_ROOT.")
    else:
        if any(output.glob("*/videos/*.mp4")) or any(output.glob("*/scores/**/*.json")):
            raise ValueError("Cannot reuse results without their run contract")
        atomic_json(target, contract)
    return fingerprint(contract)
