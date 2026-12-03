"""Launch disjoint workers on one allocated node; no distributed Python backend."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import time


def layout(devices, phase, caption_group=2):
    width = caption_group if phase == "caption" else 1
    if not devices or len(devices) % width:
        raise ValueError("Invalid visible-GPU partition")
    return [devices[i : i + width] for i in range(0, len(devices), width)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("quality", "caption", "cache"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--caption-group", type=int, default=2)
    p.add_argument("--stop-at", default="0")
    p.add_argument("--budget", default="600")
    p.add_argument("--vbench-cache", required=True)
    p.add_argument("--vbench-repo", required=True)
    a = p.parse_args()
    if float(a.stop_at) > 0 and time.time() >= float(a.stop_at):
        return 75
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    groups = layout([x for x in devices if x], a.phase, a.caption_group)
    node = int(os.environ.get("SLURM_PROCID", "0"))
    if not 0 <= node < a.nodes:
        raise ValueError("Wrong Slurm node rank")
    workers = len(groups) * a.nodes
    print(
        f"SV2 phase={a.phase} node={node}/{a.nodes} workers={workers}; GPUs per worker={len(groups[0])}",
        flush=True,
    )
    logs = a.output / "logs" / a.phase
    logs.mkdir(parents=True, exist_ok=True)
    processes = []
    handles = []
    stopped = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
    try:
        for i, group in enumerate(groups):
            rank = node * len(groups) + i
            log = logs / f"worker_{rank:02d}.log"
            handle = log.open("a", buffering=1)
            handles.append(handle)
            command = [
                a.python,
                "-u",
                "-m",
                "sv2_data.pipeline",
                "--phase",
                a.phase,
                "--output",
                str(a.output),
                "--rank",
                str(rank),
                "--workers",
                str(workers),
                "--stop-at",
                a.stop_at,
                "--cache-budget-gib",
                a.budget,
                "--vbench-cache",
                a.vbench_cache,
                "--vbench-repo",
                a.vbench_repo,
            ]
            handle.write(
                f"START {time.strftime('%Y-%m-%dT%H:%M:%S')} rank={rank} devices={group}\n"
            )
            processes.append(
                subprocess.Popen(
                    command,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(group)),
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            )
        while True:
            codes = [proc.poll() for proc in processes]
            failed = [i for i, c in enumerate(codes) if c not in (None, 0)]
            if failed:
                for i in failed:
                    handles[i].flush()
                    print(
                        f"Worker {node * len(groups) + i} failed; log={handles[i].name}",
                        flush=True,
                    )
                    with Path(handles[i].name).open("rb") as stream:
                        stream.seek(0, 2)
                        stream.seek(max(0, stream.tell() - 16000))
                        print(stream.read().decode(errors="replace"), flush=True)
                return 75 if all(codes[i] == 75 for i in failed) else 1
            if all(c == 0 for c in codes):
                return 0
            if stopped[0]:
                return 75
            time.sleep(2)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
