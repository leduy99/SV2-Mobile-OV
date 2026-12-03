"""Read-only inheritance of an explicitly selected Python environment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from .common import atomic_json


PROBE = """
import json, pathlib, sys
paths = [str(pathlib.Path(p).resolve()) for p in sys.path if p and
         {'site-packages', 'dist-packages'}.intersection(pathlib.Path(p).parts)]
print(json.dumps(dict(prefix=str(pathlib.Path(sys.prefix).resolve()),
                     python=list(sys.version_info[:2]),
                     package_paths=list(dict.fromkeys(paths)))))
"""


def describe(python):
    result = subprocess.run(
        [str(python), "-I", "-c", PROBE],
        check=True,
        text=True,
        capture_output=True,
    )
    info = json.loads(result.stdout)
    if not info["package_paths"]:
        raise ValueError(f"No package directories in the selected base: {python}")
    return info


def create_overlay(base_python, target):
    # Do not resolve the interpreter symlink: that would bypass its pyvenv.cfg.
    base_python = Path(os.path.abspath(base_python))
    target = Path(target).resolve()
    base = describe(base_python)
    if target == Path(base["prefix"]) or any(
        Path(p).is_relative_to(target) for p in base["package_paths"]
    ):
        raise ValueError("Refusing to modify a base environment")
    cfg = target / "pyvenv.cfg"
    python = target / "bin/python"
    if target.exists() and not cfg.is_file():
        raise ValueError("Existing destination is not a virtual environment")
    receipt = dict(format="sv2_overlay_v1", base_python=str(base_python), **base)
    receipt_path = target / "sv2_base_environment.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
        raise ValueError("Selected base changed; use a separate environment prefix")
    if (
        not python.is_file()
        or "include-system-site-packages = false" not in cfg.read_text()
    ):
        subprocess.run([str(base_python), "-I", "-m", "venv", str(target)], check=True)
    site_dir = (
        target / f"lib/python{base['python'][0]}.{base['python'][1]}/site-packages"
    )
    if not site_dir.is_dir():
        raise ValueError("Unexpected virtualenv site-packages layout")
    inherited = base["package_paths"]
    if any("\n" in path or "\r" in path for path in inherited):
        raise ValueError("Unsafe base package path")
    # Child packages stay first; addsitedir also activates the parent's .pth files.
    code = (
        "import site; "
        + "; ".join(f"site.addsitedir({path!r})" for path in inherited)
        + "\n"
    )
    path = site_dir / "zz_sv2_base.pth"
    temp = path.with_suffix(".pth.tmp")
    temp.write_text(code)
    temp.replace(path)
    actual = describe(python)
    if actual["prefix"] != str(target) or actual["python"] != base["python"]:
        raise ValueError("Overlay selected the wrong interpreter")
    if actual["package_paths"][0] != str(site_dir):
        raise ValueError("Overlay packages must take precedence over the base")
    if not set(inherited).issubset(actual["package_paths"]):
        raise ValueError("Overlay failed to inherit the selected base packages")
    atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(create_overlay(args.base, args.target)), flush=True)


if __name__ == "__main__":
    main()
