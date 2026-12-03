"""Fail before large-scale processing if the reference smoke/budget is invalid."""

import argparse
import json
from pathlib import Path
import shutil
from .common import contract, digest, records
from .reader import read_cached_sample
from .assets import read_assets


def check(smoke, output, budget):
    smoke, output = Path(smoke), Path(output)
    summary = json.loads((smoke / "data_summary.json").read_text())
    parent = json.loads((output / "plan_complete.json").read_text())
    sc, full = contract(smoke), contract(output)
    if sc["policy"] != full["policy"] or sc["implementation"] != full["implementation"]:
        raise ValueError("Smoke did not test this policy/code")
    if (
        summary["status"] != "cache_complete_pending_human_review"
        or not summary["preview_only"]
    ):
        raise ValueError("Reference smoke did not complete")
    if summary["contract_sha256"] != digest(sc):
        raise ValueError("Smoke contract mismatch")
    sm, fu = read_assets(smoke), read_assets(output)
    if {k: (v["model"], v["revision"]) for k, v in sm.items()} != {
        k: (v["model"], v["revision"]) for k, v in fu.items()
    }:
        raise ValueError("Smoke and production resolved different model snapshots")
    projected = 0
    for task in ("t2i", "t2v"):
        n = sum(
            summary["counts"][f"{split}.{task}"] for split in ("train", "validation")
        )
        if n <= 0:
            raise ValueError("Smoke has no survivors of a required modality")
        planned = sum(
            parent["counts"][f"{split}.{task}"] for split in ("train", "validation")
        )
        projected += summary["cache_bytes_by_task"][task] / n * planned * 1.3
        for split in ("train", "validation"):
            for row in records(smoke / split / f"{task}.jsonl"):
                read_cached_sample(smoke, row)
    gib = projected / 1024**3
    print(
        json.dumps(
            dict(
                projected_cache_upper_gib=gib,
                cache_budget_gib=budget,
                note="small-smoke projection, not a guarantee; per-shard hard limits also apply",
            )
        ),
        flush=True,
    )
    if gib > budget - 8:
        raise ValueError("Smoke projects a cache larger than the configured budget")
    if shutil.disk_usage(output).free < projected + 20 * 1024**3:
        raise ValueError(
            "Insufficient filesystem free space; user/project quota may be tighter"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget", type=float, default=600)
    args = p.parse_args()
    check(args.smoke, args.output, args.budget)
