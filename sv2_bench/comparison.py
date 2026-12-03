"""Only compare verified, matched prompt/seed/frame/scorer protocols."""

from pathlib import Path
from .common import DIMENSIONS, atomic_json, fingerprint, read_json


def check_smoke(smoke, output, contract):
    from .protocol import verify_generation

    previous = read_json(Path(smoke) / "run_contract.json")
    if len(previous["prompts"]) != 2 or previous["samples_per_prompt"] != 1:
        raise ValueError("Expected the two-prompt real-model validation")
    for key in (
        "assets",
        "runtime",
        "source_commit",
        "native_config",
        "code",
        "frames",
        "fps",
        "generation",
        "resolutions",
    ):
        if previous[key] != contract[key]:
            raise ValueError(f"Validation/full contracts differ: {key}")
    verify_generation(smoke, previous)
    if not (Path(smoke) / "performance.json").is_file():
        raise ValueError("Real model smoke did not complete")
    # Ignore paths in these records: weights and metric runtime must still match.
    for name in ("score_assets.json", "score_environment.json"):
        if read_json(Path(smoke) / name) != read_json(Path(output) / name):
            raise ValueError("Validation/full scoring runtime or assets differ")


def compare(output, reference):
    output, reference = Path(output), Path(reference)
    current, old = read_json(output / "result.json"), read_json(reference)
    a, b = (
        read_json(output / "run_contract.json"),
        read_json(reference.parent / "run_contract.json"),
    )
    if current["status"] != "complete" or old["status"] != "complete":
        raise ValueError("Both evaluations must be complete")
    if old["contract_sha256"] != fingerprint(b) or current[
        "contract_sha256"
    ] != fingerprint(a):
        raise ValueError("Result/contract mismatch")
    for key in (
        "prompts",
        "samples_per_prompt",
        "seed",
        "frames",
        "fps",
        "resolutions",
        "vbench_commit",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Not a matched LongSANA comparison: {key}")
    if read_json(output / "score_assets.json") != read_json(
        reference.parent / "score_assets.json"
    ):
        raise ValueError("SV2 and LongSANA were scored with different metric assets")
    if read_json(output / "score_environment.json") != read_json(
        reference.parent / "score_environment.json"
    ):
        raise ValueError("SV2 and LongSANA scoring runtimes differ")
    lines = [
        "# SV2-5B vs LongSANA-2B",
        "",
        "Identical literal prompts, seeds, 81 frames/16 FPS, output sizes and scoring assets. "
        "Each uses its native sampler: SV2 CFG8/50 steps/shift12/motion20; "
        "LongSANA CFG1/4 steps/motion10. No anchor or QuickSR. "
        "SV2 uses released 720p weights outside their native 720p/8s profile.",
        "",
    ]
    for resolution in a["resolutions"]:
        lines.extend(
            [
                f"## {resolution}",
                "",
                "| Score (%) | LongSANA-2B | SV2-5B | SV2 - LongSANA (pp) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for metric in ("quality_score", "semantic_score", "total_score", *DIMENSIONS):
            x = old["scores"][resolution]
            y = current["scores"][resolution]
            if metric in DIMENSIONS:
                x, y = x["raw"][metric], y["raw"][metric]
            else:
                x, y = x[metric], y[metric]
            lines.append(
                f"| {metric} | {100 * x:.2f} | {100 * y:.2f} | {100 * (y - x):+.2f} |"
            )
        lines.append("")
    (output / "vs_longsana.md").write_text("\n".join(lines))
    atomic_json(
        output / "vs_longsana.json",
        dict(
            reference=str(reference),
            reference_contract_sha256=fingerprint(b),
            sv2_contract_sha256=fingerprint(a),
        ),
    )
