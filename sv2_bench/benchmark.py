#!/usr/bin/env python
"""Native SV2-5B: generate once per resolution, then score all VBench dimensions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys

from .runtime import gpu_tokens, run_processes, warm_scores
from .protocol import (
    CONFIG,
    DIMENSIONS,
    RESOLUTIONS,
    SOURCE_COMMIT,
    VBENCH_COMMIT,
    assets,
    atomic_json,
    file_record,
    fingerprint,
    git_pin,
    jobs,
    plan,
    read_json,
    sampler_profile,
    validate_profile,
    validate_settings,
    verify_generation,
)
from .common import bind_contract, load_prompt_rows, output_lock

ROOT = Path(__file__).resolve().parents[1]


def prepare(args):
    profile = getattr(args, "profile", "release")
    validate_profile(profile, args.resolutions, args.seed)
    sampler = sampler_profile(profile)
    git_pin(args.source_repo, SOURCE_COMMIT)
    git_pin(args.vbench_repo, VBENCH_COMMIT)
    prompts, rows = load_prompt_rows(args.vbench_info, args.max_prompts)
    if not args.max_prompts and len(prompts) != 944:
        raise ValueError(f"Expected 944 unique VBench prompts, got {len(prompts)}")
    from .native import versions
    from .protocol import negative_prompt

    model_assets = assets(args.hub_cache, args.offline)
    contract = {
        "format": "native_sv2_matched_vbench_v1",
        "model": "released SV2-5B multi-step ReFL; no pruning or DMD",
        "inference_profile": profile,
        "source_repo": str(args.source_repo),
        "source_commit": SOURCE_COMMIT,
        "native_config": file_record(args.source_repo / CONFIG),
        "assets": model_assets,
        "runtime": versions(),
        "prompts": prompts,
        "samples_per_prompt": args.samples_per_prompt,
        "seed": args.seed,
        "seed_policy": "seed + global_prompt_index + sample_index * 1000003; reset all RNGs per video",
        "resolutions": args.resolutions,
        "frames": args.frames,
        "fps": 16,
        "generation": {
            **sampler,
            "negative_prompt": negative_prompt(args.source_repo),
            "initial_noise_dtype": "float32",
            "dit_dtype": "bfloat16",
            "vae_dtype": "bfloat16",
            "prompt_policy": f"literal VBench prompt + motion score {sampler['motion_score']} + native CHI encoding; no generated rewrite",
            "quicksr": False,
            "external_anchor": False,
            "tf32": False,
            "batch_size_per_gpu": 1,
        },
        "vbench_info": file_record(args.vbench_info),
        "vbench_commit": VBENCH_COMMIT,
        "code": [
            file_record(ROOT / "sv2_bench" / name)
            for name in (
                "native.py",
                "protocol.py",
                "benchmark.py",
                "common.py",
                "runtime.py",
                "score.py",
                "comparison.py",
            )
        ],
        "scope": (
            "Full 16-dimension VBench, 944 prompts x 5 samples, 81 frames at 16 FPS. "
            "Released 720p/8s weights tested at 480p/288p for matched LongSANA comparison; not paper/native-profile reproduction. "
            "No comparison claim against old 49-frame/24-FPS NeoDragon runs."
            if not args.max_prompts
            else "Generation-only subset diagnostic; NOT a full VBench score."
        ),
    }
    if profile == "paper81":
        contract["paper_reference"] = {
            "url": "https://arxiv.org/html/2607.21553v1#A4.SS1",
            "section": "Appendix D.1; Table 2 / Table 8, 81-frame operating point",
            "expected_percent": {
                "quality_score": 85.61,
                "semantic_score": 79.05,
                "total_score": 84.30,
            },
            "checkpoint_identity": "Public 720p ReFL release; identity with the paper's 81-frame checkpoint is unverified",
            "seed_caveat": "Base seed 0; per-video deterministic offsets recorded above. Paper does not specify the complete per-video RNG stream.",
        }
        contract["scope"] = (
            "Paper81 sampling settings on the public checkpoint: 832x480, 81 frames/16 FPS, "
            "40 flow-DPM steps, CFG6, shift6, motion30, base seed0. "
            "Not an exact score reproduction: author 81-frame checkpoint identity and per-video RNG mapping are unverified. "
            "No first-frame anchor or SR. "
            + (
                "Full 944 prompts x 5 samples, all 16 VBench dimensions."
                if not args.max_prompts
                else "Generation-only subset diagnostic, NOT a VBench score."
            )
        )
    bind_contract(args.output_dir, contract)
    atomic_json(args.output_dir / "vbench_info.json", rows)
    atomic_json(
        args.output_dir / "sample_plan.json",
        plan(prompts, args.samples_per_prompt, args.seed),
    )
    print(
        f"Prepared {len(prompts)} prompts x {args.samples_per_prompt} samples x {len(args.resolutions)} resolutions",
        flush=True,
    )
    return contract


def verify_score_inputs(args, resolution):
    folder = args.output_dir / resolution
    value = {
        "generation": read_json(folder / "verified_generation.json"),
        "scorer_assets": read_json(args.output_dir / "score_assets.json"),
        "scorer_environment": read_json(args.output_dir / "score_environment.json"),
    }
    target = folder / "score_contract.json"
    if target.exists() and read_json(target) != value:
        raise ValueError("Scorer inputs changed; old scores cannot be reused")
    if not target.exists() and any((folder / "scores").rglob("*_eval_results.json")):
        raise ValueError("Orphaned scores without their score contract")
    atomic_json(target, value)


def score_worker(args):
    contract = read_json(args.output_dir / "run_contract.json")
    for resolution, index in jobs(contract["resolutions"], args.workers)[args.rank]:
        dimension = DIMENSIONS[index]
        folder = args.output_dir / resolution
        print(f"Scoring {resolution}/{dimension}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sv2_bench.score",
                "--videos",
                str(folder / "videos"),
                "--full-info",
                str(args.output_dir / "vbench_info.json"),
                "--output",
                str(folder / "scores" / dimension),
                "--expected-samples-per-prompt",
                "5",
                "--start",
                str(index),
                "--end",
                str(index + 1),
            ],
            cwd=args.vbench_repo,
            check=True,
        )


def performance(output, contract):
    results = {}
    for resolution in contract["resolutions"]:
        values = [
            read_json(path)
            for path in sorted((output / resolution / "receipts").glob("*.json"))
        ]
        # Exclude each worker's cold first sample from steady-state statistics where possible.
        warm = [row for row in values if not row["cold_first_sample"]]
        rows = warm or values
        results[resolution] = {
            "video_count": len(values),
            "timing_samples": len(rows),
            "warm_samples_available": bool(warm),
            "median_text_seconds": statistics.median(
                row["text_seconds"] for row in rows
            ),
            "median_denoise_seconds": statistics.median(
                row["denoise_seconds"] for row in rows
            ),
            "median_vae_decode_and_to_cpu_seconds": statistics.median(
                row["vae_decode_and_to_cpu_seconds"] for row in rows
            ),
            "median_generate_decode_seconds": statistics.median(
                row["generate_decode_seconds"] for row in rows
            ),
            "median_generate_decode_fps": statistics.median(
                contract["frames"] / row["generate_decode_seconds"] for row in rows
            ),
            "max_peak_allocated_gib": max(row["peak_allocated_gib"] for row in values),
            "gpus": sorted({row["gpu"] for row in values}),
        }
    atomic_json(output / "performance.json", results)
    return results


def summarize(args):
    from .score import tabulate

    contract = read_json(args.output_dir / "run_contract.json")
    verify_generation(args.output_dir, contract)
    summaries = {}
    for resolution in contract["resolutions"]:
        verify_score_inputs(args, resolution)
        folder = args.output_dir / resolution
        merged = folder / "scores/vbench"
        merged.mkdir(parents=True, exist_ok=True)
        for dimension in DIMENSIONS:
            source = (
                folder
                / "scores"
                / dimension
                / "vbench"
                / f"{dimension}_eval_results.json"
            )
            value = read_json(source)
            if dimension not in value or not isinstance(
                value[dimension][0], (int, float)
            ):
                raise ValueError(f"Missing/invalid dimension score: {source}")
            shutil.copyfile(source, merged / source.name)
        summaries[resolution] = tabulate(merged)
    timing = performance(args.output_dir, contract)
    atomic_json(
        args.output_dir / "result.json",
        {
            "status": "complete",
            "contract_sha256": fingerprint(contract),
            "scores": summaries,
            "performance": timing,
            "scope": contract["scope"],
        },
    )
    names = contract["resolutions"]
    lines = [
        "# Native SV2-5B Baseline",
        "",
        contract["scope"],
        "",
        "| Score (%) | " + " | ".join(names) + " |",
        "| --- | " + " | ".join("---:" for _ in names) + " |",
    ]
    for metric in ("quality_score", "semantic_score", "total_score") + DIMENSIONS:
        values = [
            summaries[name][metric]
            if metric not in DIMENSIONS
            else summaries[name]["raw"][metric]
            for name in names
        ]
        lines.append(
            f"| {metric} | "
            + " | ".join(f"{100 * value:.2f}" for value in values)
            + " |"
        )
    (args.output_dir / "result.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    if args.longsana_result:
        from .comparison import compare

        compare(args.output_dir, args.longsana_result)
    if contract.get("inference_profile") == "paper81":
        reference = contract["paper_reference"]["expected_percent"]
        measured = summaries["832x480"]
        lines = [
            "# Public SV2 Checkpoint Under Paper81 Settings",
            "",
            contract["scope"],
            "",
            "| Score (%) | Paper 81-frame | This run | Change (pp) |",
            "| --- | ---: | ---: | ---: |",
        ]
        for metric in ("quality_score", "semantic_score", "total_score"):
            score = 100 * measured[metric]
            lines.append(
                f"| {metric} | {reference[metric]:.2f} | {score:.2f} | {score - reference[metric]:+.2f} |"
            )
        lines += [
            "",
            "Paper source: " + contract["paper_reference"]["url"],
            "",
            contract["paper_reference"]["checkpoint_identity"],
            contract["paper_reference"]["seed_caveat"],
        ]
        (args.output_dir / "paper_reference_comparison.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    print("Completed: " + str(args.output_dir / "result.md"), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("run", "prepare", "warm-scores", "score-worker", "summarize"),
        default="run",
    )
    parser.add_argument("--source-repo", type=Path, default=ROOT / "third_party/Sana")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/vbench_sv2_5b_matched_5x_v2"
    )
    parser.add_argument("--vbench-repo", type=Path, default=ROOT / "third_party/VBench")
    parser.add_argument("--vbench-info", type=Path)
    parser.add_argument(
        "--vbench-python", default=str(ROOT / "scripts/sv2_vbench_python.sh")
    )
    parser.add_argument("--hub-cache", type=str)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--reference-smoke", type=Path)
    parser.add_argument("--profile", choices=("release", "paper81"), default="release")
    parser.add_argument("--longsana-result", type=Path)
    parser.add_argument(
        "--resolutions", choices=RESOLUTIONS, nargs="+", default=list(RESOLUTIONS)
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--samples-per-prompt", type=int, default=5)
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    try:
        validate_settings(
            args.frames, args.resolutions, args.samples_per_prompt, args.max_prompts
        )
        validate_profile(args.profile, args.resolutions, args.seed)
        if args.profile == "paper81" and args.longsana_result:
            raise ValueError(
                "Paper81 seed0 is not paired with the old seed2026 LongSANA run; compare paper reports separately"
            )
        if (
            not 1 <= args.workers <= 8
            or not 0 <= args.rank < args.workers
            or args.seed < 0
        ):
            raise ValueError("Invalid worker rank/count or seed")
    except ValueError as error:
        parser.error(str(error))
    for name in ("source_repo", "output_dir", "vbench_repo"):
        setattr(args, name, getattr(args, name).resolve())
    args.vbench_info = (
        args.vbench_info or args.vbench_repo / "vbench/VBench_full_info.json"
    ).resolve()
    return args


def main():
    args = parse_args()
    os.environ["VBENCH_REPO"] = str(args.vbench_repo)
    if args.phase == "warm-scores":
        warm_scores(args)
        return
    if args.phase == "score-worker":
        score_worker(args)
        return
    if args.phase == "summarize":
        summarize(args)
        return
    with output_lock(args.output_dir):
        contract = prepare(args)
        if args.phase == "prepare":
            return
        devices = gpu_tokens(args.workers)
        if not Path(args.vbench_python).is_file():
            raise FileNotFoundError(args.vbench_python)
        subprocess.run(
            [
                args.vbench_python,
                "-m",
                "sv2_bench.benchmark",
                "--phase",
                "warm-scores",
                "--output-dir",
                str(args.output_dir),
            ],
            cwd=args.vbench_repo,
            check=True,
        )
        if args.reference_smoke:
            from .comparison import check_smoke

            check_smoke(args.reference_smoke, args.output_dir, contract)
        previous = signal.signal(
            signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())
        )
        try:
            for resolution in args.resolutions:
                commands = [
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "sv2_bench.native",
                        "--source-repo",
                        str(args.source_repo),
                        "--output-dir",
                        str(args.output_dir),
                        "--resolution",
                        resolution,
                        "--workers",
                        str(args.workers),
                        "--rank",
                        str(rank),
                    ]
                    for rank in range(args.workers)
                ]
                print(
                    f"Generating {resolution}: logs in {args.output_dir}/logs/{resolution}",
                    flush=True,
                )
                run_processes(
                    commands,
                    devices,
                    args.output_dir / "logs" / resolution,
                    cwd=args.source_repo,
                )
            verify_generation(args.output_dir, contract)
            performance(args.output_dir, contract)
            if args.max_prompts:
                print(
                    "Generation-only smoke passed; no VBench score claimed.", flush=True
                )
                return
            for resolution in args.resolutions:
                verify_score_inputs(args, resolution)
            commands = [
                [
                    args.vbench_python,
                    "-m",
                    "sv2_bench.benchmark",
                    "--phase",
                    "score-worker",
                    "--output-dir",
                    str(args.output_dir),
                    "--vbench-repo",
                    str(args.vbench_repo),
                    "--workers",
                    str(args.workers),
                    "--rank",
                    str(rank),
                ]
                for rank in range(args.workers)
            ]
            run_processes(
                commands,
                devices,
                args.output_dir / "logs/scoring",
                cwd=args.vbench_repo,
            )
            subprocess.run(
                [
                    args.vbench_python,
                    "-m",
                    "sv2_bench.benchmark",
                    "--phase",
                    "summarize",
                    "--output-dir",
                    str(args.output_dir),
                ]
                + (
                    ["--longsana-result", str(args.longsana_result)]
                    if args.longsana_result
                    else []
                ),
                cwd=args.vbench_repo,
                check=True,
            )
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
