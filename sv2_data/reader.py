"""Verified, lazy cache reader for subsequent recovery training."""

import hashlib
import io
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np


def read_cached_sample(root, record):
    root = Path(root).resolve()
    ref = record["cache"]
    name = PurePosixPath(ref["shard"])
    if name.is_absolute() or ".." in name.parts or "\\" in str(name):
        raise ValueError("Unsafe cache reference")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Cache reference escapes release")
    with zipfile.ZipFile(path) as archive:
        payload = archive.read(ref["member"])
    if hashlib.sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("Cached tensor checksum mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as values:
        latent, condition = values["latent"], values["condition"]
    expected = record["cache_info"]["latent_shape"]
    if (
        list(latent.shape) != expected
        or latent.shape[0] != 128
        or latent.shape[1] not in (1, 11)
    ):
        raise ValueError("Invalid LTX tensor geometry")
    if "task" in record and latent.shape[1] != (11 if record["task"] == "t2v" else 1):
        raise ValueError("Cached temporal geometry differs from task")
    if (
        condition.ndim != 2
        or condition.shape[1] != 2304
        or not 1 <= len(condition) <= 300
    ):
        raise ValueError("Invalid native Gemma tensor geometry")
    if not np.isfinite(latent).all() or not np.isfinite(condition).all():
        raise ValueError("Non-finite cached tensor")
    return latent, condition
