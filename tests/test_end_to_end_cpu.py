"""Real media IO and complete phase orchestration; GPU models are explicit doubles."""

import argparse
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image, ImageDraw

from sv2_data.plan import build
from sv2_data.common import atomic_json, digest, file_sha
from sv2_data.pipeline import finalize, run_worker
from sv2_data.reader import read_cached_sample

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "configs/prepare_480p81f.json").read_text())


class FakeQuality:
    def __init__(self, *_):
        pass

    def score(self, frames, policy):
        return dict(musiq_mean=60, aesthetic_mean=6, motion_mean_pixels=0)


class FakeCaption:
    def __init__(self, *_):
        pass

    def caption(self, frames, policy):
        return dict(
            accepted=True,
            caption_short="A checkerboard pattern",
            caption_long="A checkerboard pattern is visible across the view.",
            motion_observation="static" if len(frames) > 1 else "not_applicable",
        )

    def caption_images(self, images, policy):
        return [self.caption([image], policy) for image in images]


class FakeCache:
    def __init__(self, *_):
        pass

    def encode(self, frames, *_, **__):
        shape = [
            128,
            (len(frames) - 1) // 8 + 1,
            frames[0].height // 32,
            frames[0].width // 32,
        ]
        out = io.BytesIO()
        np.savez_compressed(
            out,
            latent=np.zeros(shape, np.float16),
            condition=np.zeros((5, 2304), np.float16),
        )
        return out.getvalue(), dict(latent_shape=shape, condition_tokens=5)


def patterned(size, shade):
    image = Image.new("RGB", size, (shade, shade, shade))
    draw = ImageDraw.Draw(image)
    for x in range(0, size[0], 16):
        for y in range(0, size[1], 16):
            if (x // 16 + y // 16) % 2:
                draw.rectangle((x, y, x + 15, y + 15), fill=(180, 160, 140))
    return image


def media(kind, shade):
    stream = io.BytesIO()
    image = patterned((512, 512) if kind == "t2i" else (832, 480), shade)
    if kind == "t2i":
        image.save(stream, format="PNG")
    else:
        with av.open(stream, "w", format="mp4") as container:
            video = container.add_stream("mpeg4", rate=24)
            video.width, video.height, video.pix_fmt = 832, 480, "yuv420p"
            for i in range(145):
                frame = av.VideoFrame.from_image(image)
                frame.pts, frame.time_base = i, Fraction(1, 24)
                for packet in video.encode(frame):
                    container.mux(packet)
            for packet in video.encode():
                container.mux(packet)
    return stream.getvalue()


class EndToEnd(unittest.TestCase):
    def test_plan_quality_caption_cache_finalize_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, raw, output = root / "parent", root / "raw", root / "release"
            parent.mkdir()
            raw.mkdir()
            entries = {}
            with tarfile.open(raw / "media.tar", "w") as archive:
                for split, shade in (("train", 80), ("validation", 100)):
                    for task in ("t2i", "t2v"):
                        payload = media(task, shade)
                        key = f"{split}-{task}"
                        entry = tarfile.TarInfo(key)
                        entry.size = len(payload)
                        archive.addfile(entry, io.BytesIO(payload))
                        entries[key] = (payload, task, split)
            with tarfile.open(raw / "media.tar") as archive:
                for key, (payload, task, split) in entries.items():
                    member = archive.getmember(key)
                    target = dict(
                        source="test",
                        kind="image" if task == "t2i" else "video",
                        shard="media.tar",
                        offset=member.offset_data,
                        size=len(payload),
                        sha256=hashlib.sha256(payload).hexdigest(),
                        width=512 if task == "t2i" else 832,
                        height=512 if task == "t2i" else 480,
                    )
                    if task == "t2v":
                        target.update(fps=24, frame_count=145)
                    (parent / split).mkdir(exist_ok=True)
                    (parent / split / f"{task}.jsonl").write_text(
                        json.dumps(
                            dict(
                                sample_id=key,
                                task=task,
                                prompt="Original full-source prompt, never passed to the caption model",
                                target=target,
                            )
                        )
                        + "\n"
                    )
            (parent / "sources.json").write_text(
                json.dumps(dict(test=dict(root=str(raw))))
            )
            (parent / "stage1_summary.json").write_text(
                json.dumps(dict(status="raw_data_ready"))
            )
            plan = build(parent, output, POLICY, limit=1)
            (output / "model_assets.json").write_text("{}")
            atomic_json(
                output / "model_assets_receipt.json",
                dict(
                    sha256=file_sha(output / "model_assets.json"),
                    contract_sha256=digest(plan),
                ),
            )
            args = argparse.Namespace(
                output=output,
                rank=0,
                workers=1,
                stop_at=0,
                cache_budget_gib=600,
                vbench_cache=root,
                vbench_repo=root,
            )
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch(
                    "importlib.metadata.version", return_value="explicit-test-double"
                ),
                patch("sv2_data.quality.QualityModels", FakeQuality),
                patch("sv2_data.models.CaptionModels", FakeCaption),
                patch("sv2_data.models.CacheModels", FakeCache),
            ):
                for phase in ("quality", "caption", "cache"):
                    args.phase = phase
                    self.assertEqual(run_worker(args), 0)
                    self.assertEqual(run_worker(args), 0)
            finalize(output)
            result = json.loads((output / "data_summary.json").read_text())
            self.assertEqual(sum(result["counts"].values()), 4)
            self.assertFalse(result["training_ready"])
            self.assertTrue(result["preview_only"])
            for split in ("train", "validation"):
                for task in ("t2i", "t2v"):
                    item = json.loads((output / split / f"{task}.jsonl").read_text())
                    latent, condition = read_cached_sample(output, item)
                    self.assertEqual(latent.shape[1], 1 if task == "t2i" else 11)
                    self.assertNotIn("Original full-source", item["prompt"])


if __name__ == "__main__":
    unittest.main()
