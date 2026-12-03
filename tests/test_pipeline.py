import io
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image

from sv2_data.common import Results
from sv2_data.node import layout
from sv2_data.pipeline import CacheWriter, pixel_sha
from sv2_data.plan import build
from sv2_data.reader import read_cached_sample
from sv2_data.views import (
    RejectedSample,
    apply_spatial,
    caption_instruction,
    choose_window,
    spatial_spec,
    validate_caption,
    validate_policy,
    make_view,
    decode_selected,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "configs/prepare_480p81f.json").read_text())


class ViewsTest(unittest.TestCase):
    def test_native_profile_and_contiguous_grid(self):
        validate_policy(POLICY)
        times = [i / 24 for i in range(193)]
        result = choose_window(times, [], POLICY, "video-a", "train")
        self.assertEqual(len(set(result["frame_indices"])), 81)
        self.assertAlmostEqual(result["grid_times"][-1] - result["grid_times"][0], 5)
        self.assertTrue(
            all(
                abs(t - g) <= POLICY["max_timestamp_error_seconds"]
                for t, g in zip(result["source_frame_times"], result["grid_times"])
            )
        )
        self.assertEqual(result, choose_window(times, [], POLICY, "video-a", "train"))

    def test_exact_16fps_endpoint(self):
        result = choose_window(
            [i / 16 for i in range(81)], [], POLICY, "video-a", "train"
        )
        self.assertEqual(result["frame_indices"], list(range(81)))

    def test_reject_short_cut_and_low_fps(self):
        for times, cuts in (
            ([i / 24 for i in range(120)], []),
            ([i / 24 for i in range(193)], [96]),
            ([i / 8 for i in range(81)], []),
        ):
            with self.assertRaises(RejectedSample):
                choose_window(times, cuts, POLICY, "v", "train")

    def test_spatial_not_stretch_and_stable(self):
        policy = dict(POLICY, buckets=[[832, 480]])
        spec = spatial_spec(1280, 720, policy, "v", "train")
        self.assertLess(
            abs(spec["resized_size"][0] / spec["resized_size"][1] - 1280 / 720), 0.01
        )
        image = Image.new("RGB", (1280, 720), (100, 120, 130))
        view = apply_spatial(image, spec)
        self.assertEqual(view.size, (832, 480))
        self.assertEqual(pixel_sha([view]), pixel_sha([apply_spatial(image, spec)]))

    def test_prompt_and_caption(self):
        self.assertIn("five-second", caption_instruction(video=True))
        result = dict(
            usable=True,
            caption_supported=True,
            confidence=0.9,
            caption_short="A red car drives",
            caption_long="A red car drives along the road.",
            text_overlay="none",
            reason="Visible evidence",
            motion_observation="object_motion",
        )
        self.assertTrue(validate_caption(result, POLICY, video=True)["accepted"])
        with self.assertRaises(ValueError):
            validate_caption(dict(result, caption_short="car"), POLICY, video=True)

    def test_real_pyav_roundtrip_and_view_identity(self):
        import av

        payload = io.BytesIO()
        with av.open(payload, "w", format="mp4") as container:
            stream = container.add_stream("mpeg4", rate=24)
            stream.width, stream.height, stream.pix_fmt = 128, 72, "yuv420p"
            for i in range(145):
                frame = av.VideoFrame.from_image(
                    Image.new("RGB", (128, 72), (90 + i // 10, 120, 150))
                )
                frame.pts = i
                frame.time_base = Fraction(1, 24)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        record = dict(
            task="t2v",
            sample_id="real-av",
            target=dict(width=128, height=72, frame_count=145),
        )
        spec, frames = make_view(
            record, payload.getvalue(), dict(POLICY, video_buckets=[[64, 64]]), "train"
        )
        self.assertEqual(len(frames), 81)
        self.assertEqual(len(set(spec["temporal"]["frame_indices"])), 81)
        self.assertEqual(
            pixel_sha(frames),
            pixel_sha(
                decode_selected(payload.getvalue(), spec["temporal"], spec["spatial"])
            ),
        )


class DurableTest(unittest.TestCase):
    def test_worker_layout(self):
        self.assertEqual(len(layout(list(range(8)), "quality")), 8)
        self.assertEqual(len(layout(list(range(8)), "caption")), 4)
        for workers in (4, 8, 16):
            assigned = [s for r in range(workers) for s in range(r, 16, workers)]
            self.assertEqual(sorted(assigned), list(range(16)))

    def test_cache_publish_read_resume_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Results(root / "results.sqlite", "contract")
            payload = io.BytesIO()
            np.savez_compressed(
                payload,
                latent=np.zeros((128, 11, 2, 2), np.float16),
                condition=np.zeros((5, 2304), np.float16),
            )
            item = dict(
                record={"sample_id": "one"},
                ordinal=0,
                status="accepted",
                cache_info={"latent_shape": [128, 11, 2, 2]},
            )
            writer = CacheWriter(root, 0, store, 600)
            writer.write([(item, payload.getvalue())])
            latent, cond = read_cached_sample(root, item)
            self.assertEqual(latent.shape, (128, 11, 2, 2))
            self.assertEqual(cond.shape, (5, 2304))
            self.assertTrue(store.done("one"))
            resumed = CacheWriter(root, 0, store, 600)
            self.assertEqual(resumed.number, 1)
            with self.assertRaises(ValueError):
                read_cached_sample(
                    root, dict(item, cache=dict(item["cache"], sha256="bad"))
                )
            store.close()
            with self.assertRaises(ValueError):
                Results(root / "results.sqlite", "different")

    def test_budget_failure_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Results(Path(tmp) / "db", "contract")
            writer = CacheWriter(tmp, 0, store, 0)
            item = dict(record={"sample_id": "one"}, ordinal=0, status="accepted")
            with self.assertRaises(RuntimeError):
                writer.write([(item, b"data")])
            self.assertFalse(store.done("one"))
            self.assertFalse(list(Path(tmp).rglob("*.zip")))
            store.close()

    def test_plan_safe_and_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "source"
            parent.mkdir()
            (root / "raw_video").mkdir()
            (parent / "sources.json").write_text(
                (ROOT / "tests/fixtures/sources.json").read_text()
            )
            (parent / "stage1_summary.json").write_text(
                (ROOT / "tests/fixtures/stage1_summary.json").read_text()
            )
            for i, split in enumerate(("train", "validation")):
                (parent / split).mkdir()
                video = json.loads(
                    (ROOT / f"tests/fixtures/{split}.jsonl").read_text().splitlines()[0]
                )
                image = dict(
                    video,
                    task="t2i",
                    sample_id=f"image-{i}",
                    target=dict(video["target"], kind="image", sha256=str(i + 8) * 64),
                )
                (parent / split / "t2v.jsonl").write_text(json.dumps(video) + "\n")
                (parent / split / "t2i.jsonl").write_text(json.dumps(image) + "\n")
            before = (parent / "train/t2v.jsonl").read_bytes()
            value = build(parent, root / "output", POLICY)
            self.assertEqual(value, build(parent, root / "output", POLICY))
            self.assertFalse(value["preview_only"])
            self.assertEqual((parent / "train/t2v.jsonl").read_bytes(), before)
            with self.assertRaises(ValueError):
                build(parent, parent / "nested", POLICY)
            with self.assertRaises(ValueError):
                build(parent, root / "output", dict(POLICY, min_musiq=50))


if __name__ == "__main__":
    unittest.main()
