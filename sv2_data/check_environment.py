"""Preflight every role in its real interpreter before starting data work."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys

from .common import atomic_json


def check(role, base_python, *, gpu=True):
    import av
    import cv2
    import numpy
    import PIL
    import torch
    import yaml
    from scenedetect.detectors import AdaptiveDetector  # noqa: F401

    modules = dict(av=av, cv2=cv2, numpy=numpy, PIL=PIL, torch=torch, yaml=yaml)
    if role == "quality":
        import clip
        import easydict
        from pyiqa.archs.musiq_arch import MUSIQ  # noqa: F401

        modules.update(
            clip=clip, easydict=easydict, pyiqa=importlib.import_module("pyiqa")
        )
    elif role == "caption":
        from transformers import (  # noqa: F401
            AutoModel,
            AutoModelForMultimodalLM,
            AutoProcessor,
            AutoTokenizer,
        )

        modules["transformers"] = importlib.import_module("transformers")
    elif role == "cache":
        from diffusers.models.autoencoders import AutoencoderKLLTX2Video  # noqa: F401
        from transformers import AutoModelForCausalLM  # noqa: F401
        import accelerate

        modules.update(
            diffusers=importlib.import_module("diffusers"),
            transformers=importlib.import_module("transformers"),
            accelerate=accelerate,
        )
    else:
        raise ValueError("Unknown data role")
    parent = subprocess.run(
        [
            str(base_python),
            "-I",
            "-c",
            "import json, torch; print(json.dumps(dict(version=torch.__version__, file=torch.__file__)))",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    native = json.loads(parent.stdout)
    if (
        native["version"] != torch.__version__
        or Path(native["file"]).resolve() != Path(torch.__file__).resolve()
    ):
        raise ValueError(
            "Overlay must reuse the selected base's PyTorch, not another runtime"
        )
    result = dict(
        role=role,
        python=sys.executable,
        torch_version=torch.__version__,
        modules={
            name: str(Path(module.__file__).resolve())
            for name, module in modules.items()
        },
        versions={
            name: metadata.version(name)
            for name in ("av", "numpy", "Pillow", "scenedetect")
        },
        gpu_verified=False,
    )
    if gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable inside the data allocation")
        x = torch.ones((32, 32), device="cuda")
        if float((x @ x).mean()) != 32:
            raise RuntimeError("Allocated GPU arithmetic failed")
        result.update(gpu_verified=True, gpu=torch.cuda.get_device_name())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("quality", "caption", "cache"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    result = check(args.role, args.base, gpu=not args.cpu_only)
    atomic_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
