"""Pinned assets and CPU-only contracts for the released multi-step SV2 model."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess

from .common import (
    DIMENSIONS,
    SCORE_COSTS,
    atomic_json,
    fingerprint,
    read_json,
    sample_items,
    sha256,
)

SOURCE_COMMIT = "1920740ae3b16d82f89b8592a2c3677068ebe956"
VBENCH_COMMIT = "40e965bb183d44db976cba7d39eeb0eff85fb349"
CONFIG = "configs/sana_video2/SanaVideo2_5B_720p.yaml"
MODEL = (
    "Efficient-Large-Model/SANA-Video_2.0_5B_720p",
    "f2d95fa06400f186fd1b077d12c69c8ac58aba48",
    "checkpoints/SANA_Video_2.0_5B_720p.pth",
)
VAE = (
    "Efficient-Large-Model/LTX-2.3-Diffusers",
    "362acdf779d42e785fb26910c32254e9458e78c2",
)
GEMMA = (
    "Efficient-Large-Model/gemma-2-2b-it",
    "569d9809d0c8b6722d4d31b5a77a2ec7a400650a",
)
VAE_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
GEMMA_FILES = (
    "config.json",
    "generation_config.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)
GEMMA_OPTIONAL_FILES = ("added_tokens.json", "chat_template.jinja")
RESOLUTIONS = {"832x480": (832, 480), "512x288": (512, 288)}
PARAMETERS = 4_466_980_960
SAMPLER = dict(
    name="flow_dpm-solver",
    cfg=8.0,
    flow_shift=12.0,
    steps=50,
    order=2,
    skip_type="time_uniform_flow",
    method="multistep",
    motion_score=20,
)
PAPER81_SAMPLER = {
    **SAMPLER,
    "cfg": 6.0,
    "flow_shift": 6.0,
    "steps": 40,
    "motion_score": 30,
}


def sampler_profile(name):
    if name not in ("release", "paper81"):
        raise ValueError(f"Unknown inference profile: {name}")
    return dict(SAMPLER if name == "release" else PAPER81_SAMPLER)


def sampler_for_contract(contract):
    name = contract.get("inference_profile", "release")
    expected = sampler_profile(name)
    generation = contract.get("generation")
    if generation is None and name == "release":
        return expected
    if generation is None or any(
        generation.get(key) != value for key, value in expected.items()
    ):
        raise ValueError(
            "Generation settings differ from the declared inference profile"
        )
    return expected


def validate_profile(name, resolutions, seed):
    sampler_profile(name)
    if name == "paper81" and (list(resolutions) != ["832x480"] or seed != 0):
        raise ValueError("Paper81 requires only 832x480 and base seed 0")


def git_pin(repo, expected):
    repo = Path(repo).resolve()
    actual = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip()
    if actual != expected or dirty:
        raise ValueError(
            f"Need clean pinned source {expected}: {repo}; got {actual}, dirty={bool(dirty)}"
        )
    return actual


def file_record(path):
    path = Path(path).absolute()
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path))


def negative_prompt(repo):
    tree = ast.parse(
        (Path(repo) / "inference_video_scripts/inference_sana_video.py").read_text()
    )
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SanaInference"
    )
    field = next(
        node
        for node in cls.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "negative_prompt"
    )
    value = ast.literal_eval(field.value)
    if not isinstance(value, str) or not value:
        raise ValueError("Missing native negative prompt")
    return value


def assets(cache_dir=None, offline=False):
    from huggingface_hub import hf_hub_download, snapshot_download

    model = hf_hub_download(
        MODEL[0],
        filename=MODEL[2],
        revision=MODEL[1],
        cache_dir=cache_dir,
        local_files_only=offline,
    )
    vae = Path(
        snapshot_download(
            VAE[0],
            revision=VAE[1],
            allow_patterns=list(VAE_FILES),
            cache_dir=cache_dir,
            local_files_only=offline,
        )
    )
    gemma = Path(
        snapshot_download(
            GEMMA[0],
            revision=GEMMA[1],
            allow_patterns=[*GEMMA_FILES, *GEMMA_OPTIONAL_FILES],
            cache_dir=cache_dir,
            local_files_only=offline,
        )
    )
    return dict(
        manifest_format="sv2_native_inference_assets_v2",
        model=file_record(model),
        vae_dir=str(vae),
        gemma_dir=str(gemma),
        vae_files=[file_record(vae / name) for name in sorted(VAE_FILES)],
        # Other jobs can populate metadata in the same pinned HF snapshot.
        # Only inference inputs, including optional tokenizer files, belong here.
        gemma_files=[
            file_record(gemma / name)
            for name in sorted(
                [
                    *GEMMA_FILES,
                    *(
                        name
                        for name in GEMMA_OPTIONAL_FILES
                        if (gemma / name).is_file()
                    ),
                ]
            )
        ],
        hub_revisions=dict(model=list(MODEL[:2]), vae=list(VAE), gemma=list(GEMMA)),
    )


def validate_settings(frames, resolutions, samples, max_prompts):
    if frames != 81:
        raise ValueError("This matched benchmark requires exactly 81 frames at 16 FPS")
    if (
        not resolutions
        or len(set(resolutions)) != len(resolutions)
        or any(r not in RESOLUTIONS for r in resolutions)
    ):
        raise ValueError("Select each supported resolution once")
    if not 1 <= samples <= 5 or max_prompts < 0 or (not max_prompts and samples != 5):
        raise ValueError(
            "Full VBench requires 5 samples; use a prompt limit for generation-only diagnostics"
        )


def plan(prompts, samples, seed):
    return list(sample_items(prompts, samples, seed))


def jobs(resolutions, workers):
    groups, costs = [[] for _ in range(workers)], [0.0] * workers
    tasks = [
        (resolution, index)
        for resolution in resolutions
        for index in range(len(DIMENSIONS))
    ]
    for task in sorted(tasks, key=lambda task: -SCORE_COSTS[task[1]]):
        rank = min(range(workers), key=lambda i: (costs[i], i))
        groups[rank].append(task)
        costs[rank] += SCORE_COSTS[task[1]]
    return groups


def validate_trace(trace, frames, resolution, sampler=None):
    w, h = RESOLUTIONS[resolution]
    sampler = SAMPLER if sampler is None else sampler
    if len(trace) != sampler["steps"]:
        raise ValueError(f"Unexpected native DPM evaluation count: {len(trace)}")
    previous = float("inf")
    for row in trace:
        t = row["timestep"]
        if not math.isfinite(t) or not 0 <= t <= 1001 or t > previous:
            raise ValueError("Invalid native DPM timestep sequence")
        previous = t
        if row["shape"][0] not in (1, 2) or row["shape"][1:] != [
            128,
            (frames - 1) // 8 + 1,
            h // 32,
            w // 32,
        ]:
            raise ValueError("Native SV2 latent/CFG geometry differs")


def receipt_matches(receipt, item, contract_sha, video):
    try:
        value = read_json(receipt)
        return (
            value["contract_sha256"] == contract_sha
            and value["sample"] == item
            and value["video_sha256"] == sha256(video)
        )
    except (OSError, KeyError, ValueError):
        return False


def check_video(path, width, height, frames, fps=16):
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        actual_fps, count = reader.get(cv2.CAP_PROP_FPS), 0
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if frame.shape != (height, width, 3):
                raise ValueError(f"Wrong video shape: {path}: {frame.shape}")
            count += 1
        if count != frames or not math.isclose(actual_fps, fps, abs_tol=0.05):
            raise ValueError(
                f"Incomplete/wrong-FPS video: {path}: {count} frames, {actual_fps} FPS"
            )
    finally:
        reader.release()


def verify_generation(output, contract):
    output = Path(output)
    digest = fingerprint(contract)
    sampler = sampler_for_contract(contract)
    items = read_json(output / "sample_plan.json")
    if items != plan(
        contract["prompts"], contract["samples_per_prompt"], contract["seed"]
    ):
        raise ValueError("Sample plan differs from contract")
    for resolution in contract["resolutions"]:
        folder = output / resolution
        actual = {
            p.name
            for p in (folder / "videos").glob("*.mp4")
            if not p.name.startswith(".")
        }
        if actual != {item["filename"] for item in items}:
            raise ValueError(f"Incomplete or extra video coverage: {resolution}")
        hashes = []
        for item in items:
            receipt = folder / "receipts" / f"{item['key']}.json"
            if not receipt_matches(
                receipt, item, digest, folder / "videos" / item["filename"]
            ):
                raise ValueError(f"Missing/stale receipt: {receipt}")
            value = read_json(receipt)
            validate_trace(
                value["forward_trace"], contract["frames"], resolution, sampler
            )
            if value["model_parameters"] != PARAMETERS:
                raise ValueError("Wrong native teacher parameter count")
            hashes.append(dict(sample=item["key"], sha256=value["video_sha256"]))
        generation = dict(contract_sha256=digest, videos=hashes)
        target = folder / "verified_generation.json"
        if target.exists() and read_json(target) != generation:
            raise ValueError("Video bytes changed after scoring; use a new output")
        atomic_json(target, generation)
    return items
