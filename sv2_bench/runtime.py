"""GPU worker orchestration; model/scorer imports happen only in their own env."""

from contextlib import ExitStack
import fcntl
import importlib
from importlib.metadata import version
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .common import DIMENSIONS, atomic_json, read_json
from .protocol import file_record


def scoring_cpp_runtime(prefix=None, maps_path="/proc/self/maps"):
    library = (
        Path(os.environ["SV2_VBENCH_CPP_RUNTIME"])
        if os.environ.get("SV2_VBENCH_CPP_RUNTIME")
        else Path(prefix or sys.prefix).with_name("vbench-cxx") / "lib/libstdc++.so.6"
    )
    if not library.is_file():
        raise RuntimeError(
            "VBench C++ runtime missing; run bash scripts/setup.sh vbench"
        )
    loaded = {
        Path(line.split(None, 5)[5]).resolve()
        for line in Path(maps_path).read_text().splitlines()
        if "/libstdc++.so.6" in line
    }
    if loaded != {library.resolve()}:
        raise RuntimeError(
            f"Wrong loaded C++ runtime: {sorted(map(str, loaded))}; expected {library.resolve()}. "
            "Use scripts/vbench_python.sh, not the unwrapped scoring Python."
        )
    return file_record(library)


def gpu_tokens(workers):
    import torch

    if torch.cuda.device_count() < workers:
        raise RuntimeError(
            f"Requested {workers} workers but only {torch.cuda.device_count()} visible CUDA devices"
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = (
        visible.split(",")
        if visible
        else [str(index) for index in range(torch.cuda.device_count())]
    )
    if len(tokens) < workers or len(set(tokens[:workers])) != workers:
        raise ValueError(
            f"Cannot assign independent GPUs from CUDA_VISIBLE_DEVICES={visible!r}"
        )
    return tokens[:workers]


def run_processes(commands, devices, log_dir, *, cwd):
    log_dir.mkdir(parents=True, exist_ok=True)
    children = []
    with ExitStack() as stack:
        try:
            for rank, command in enumerate(commands):
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = devices[rank]
                env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "4"
                log = stack.enter_context((log_dir / f"rank_{rank}.log").open("a"))
                child = subprocess.Popen(
                    command,
                    env=env,
                    cwd=cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                children.append(child)
            while True:
                statuses = [child.poll() for child in children]
                failed = [
                    (rank, status)
                    for rank, status in enumerate(statuses)
                    if status not in (None, 0)
                ]
                if failed:
                    for rank, _ in failed:
                        tail = (
                            (log_dir / f"rank_{rank}.log")
                            .read_text(errors="replace")
                            .splitlines()[-30:]
                        )
                        print(f"Failed worker {rank}:\n" + "\n".join(tail), flush=True)
                    raise RuntimeError(f"Worker failed: {failed}; inspect {log_dir}")
                if all(status == 0 for status in statuses):
                    return
                time.sleep(0.5)
        finally:
            for child in children:
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for child in children:
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def warm_scores(args):
    cpp_runtime = scoring_cpp_runtime()
    sys.path.insert(0, str(args.vbench_repo))
    backend = importlib.import_module("vbench")
    for dimension in DIMENSIONS:
        try:
            importlib.import_module(f"vbench.{dimension}")
        except ImportError as error:
            raise RuntimeError(
                f"Incomplete VBench backend at {backend.__file__}: {dimension}"
            ) from error
    from vbench.utils import CACHE_DIR, init_submodules
    from vbench.aesthetic_quality import get_aesthetic_model

    cache = Path(CACHE_DIR)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".longsana_download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        submodules = init_submodules(list(DIMENSIONS), local=True, read_frame=False)
        get_aesthetic_model(submodules["aesthetic_quality"][1])
        paths = set()

        def inspect(value):
            if isinstance(value, dict):
                for item in value.values():
                    inspect(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    inspect(item)
            elif isinstance(value, str) and value.endswith((".pt", ".pth")):
                path = Path(value)
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"VBench model download is incomplete: {path}")
                paths.add(path)

        inspect(submodules)
        paths.add(
            Path(submodules["aesthetic_quality"][1]) / "sa_0_4_vit_l_14_linear.pth"
        )
        records = [file_record(path) for path in sorted(paths)]
        target = args.output_dir / "score_assets.json"
        if target.exists() and read_json(target) != records:
            raise ValueError("Evaluation model assets changed; use a new RUN_ROOT")
        environment = {
            name: version(name)
            for name in (
                "torch",
                "torchvision",
                "numpy",
                "transformers",
                "timm",
                "pyiqa",
                "openai-clip",
                "decord",
                "detectron2",
                "opencv-python",
            )
        }
        environment["cpp_runtime"] = cpp_runtime
        env_path = args.output_dir / "score_environment.json"
        if env_path.exists() and read_json(env_path) != environment:
            raise ValueError("Scoring environment changed; old scores cannot be reused")
        atomic_json(env_path, environment)
        atomic_json(target, records)
    print("VBench model cache ready before parallel scoring.", flush=True)
