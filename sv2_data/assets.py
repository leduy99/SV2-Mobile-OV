"""Resolve model snapshots once inside a compute allocation, never per worker."""

import argparse
import json
from pathlib import Path
from .common import atomic_json, contract, digest, file_sha


def read_assets(output):
    output = Path(output)
    value = contract(output)
    receipt = json.loads((output / "model_assets_receipt.json").read_text())
    if receipt["contract_sha256"] != digest(value) or receipt["sha256"] != file_sha(
        output / "model_assets.json"
    ):
        raise ValueError("Resolved model assets changed")
    return json.loads((output / "model_assets.json").read_text())


def prepare(output, reference=None):
    from huggingface_hub import snapshot_download

    value = contract(output)
    path = Path(output) / "model_assets.json"
    if path.is_file():
        assets = json.loads(path.read_text())
        for item in assets.values():
            for name, size in item["files"].items():
                p = Path(item["path"]) / name
                if not p.is_file() or p.stat().st_size != size:
                    raise ValueError(f"Missing/changed model asset: {p}")
        if not (Path(output) / "model_assets_receipt.json").exists():
            atomic_json(
                Path(output) / "model_assets_receipt.json",
                dict(sha256=file_sha(path), contract_sha256=digest(value)),
            )
        return read_assets(output)
    pinned = read_assets(reference) if reference is not None else None
    assets = {}
    for name in ("qwen", "siglip", "vae", "gemma"):
        root = Path(
            snapshot_download(
                value["policy"][f"{name}_model"],
                revision=pinned[name]["revision"]
                if pinned is not None
                else value["policy"][f"{name}_revision"],
                allow_patterns=["vae/*"] if name == "vae" else None,
            )
        )
        scope = root / "vae" if name == "vae" else root
        files = {
            str(p.relative_to(root)): p.stat().st_size
            for p in scope.rglob("*")
            if p.is_file()
        }
        if not any(n.endswith(".safetensors") or n.endswith(".bin") for n in files):
            raise ValueError(f"No complete weights for {name}")
        assets[name] = dict(
            model=value["policy"][f"{name}_model"],
            revision=root.name,
            path=str(root),
            files=files,
        )
    atomic_json(path, assets)
    atomic_json(
        Path(output) / "model_assets_receipt.json",
        dict(sha256=file_sha(path), contract_sha256=digest(value)),
    )
    print(
        json.dumps(
            {
                k: {"revision": v["revision"], "files": len(v["files"])}
                for k, v in assets.items()
            }
        ),
        flush=True,
    )
    return assets


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    prepare(args.output, args.reference)
