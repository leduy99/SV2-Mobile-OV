"""Regression: concurrent metadata downloads must not change inference manifests."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sv2_bench.benchmark import parse_args
from sv2_bench.common import atomic_json
from sv2_bench.comparison import check_smoke
from sv2_bench.protocol import GEMMA, GEMMA_FILES, VAE, VAE_FILES, assets


class AssetManifestTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gemma, self.vae = self.root / "gemma", self.root / "vae"
        self.model = self.root / "teacher.pth"
        self.model.write_bytes(b"mock model; no pretrained-weight claim")
        for folder, names in ((self.gemma, GEMMA_FILES), (self.vae, VAE_FILES)):
            for name in names:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture:" + name)

    def manifest(self):
        def snapshot(repo, **kwargs):
            if repo == GEMMA[0]:
                self.assertEqual(kwargs["revision"], GEMMA[1])
                self.assertIn("tokenizer.json", kwargs["allow_patterns"])
                return str(self.gemma)
            self.assertEqual(repo, VAE[0])
            self.assertEqual(kwargs["revision"], VAE[1])
            return str(self.vae)

        with (
            patch("huggingface_hub.hf_hub_download", return_value=str(self.model)),
            patch("huggingface_hub.snapshot_download", side_effect=snapshot),
        ):
            return assets(offline=True)

    def test_metadata_and_unused_weight_additions_are_ignored(self):
        before = self.manifest()
        for folder in (self.gemma, self.vae / "vae"):
            for name in ("README.md", ".gitattributes"):
                (folder / name).write_text(
                    "Added by another job using this shared snapshot"
                )
        (self.gemma / "gemma-2-2b-it.safetensors").write_bytes(
            b"unused alternate export"
        )
        self.assertEqual(before, self.manifest())
        self.assertEqual(len(before["gemma_files"]), len(GEMMA_FILES))

    def test_weight_config_and_tokenizer_changes_remain_detected(self):
        for name in (
            "model-00001-of-00002.safetensors",
            "config.json",
            "tokenizer.json",
        ):
            with self.subTest(name=name):
                before = self.manifest()
                path = self.gemma / name
                old = path.read_bytes()
                path.write_bytes(old + b" changed")
                self.assertNotEqual(before, self.manifest())
                path.write_bytes(old)
        before = self.manifest()
        (self.vae / VAE_FILES[0]).write_text("Changed VAE configuration")
        self.assertNotEqual(before, self.manifest())

    def test_required_files_cannot_silently_disappear(self):
        (self.gemma / "tokenizer_config.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.manifest()

    def test_optional_tokenizer_inputs_are_not_treated_as_documentation(self):
        before = self.manifest()
        path = self.gemma / "added_tokens.json"
        path.write_text('{"new_token": 256000}')
        after = self.manifest()
        self.assertNotEqual(before, after)
        self.assertIn(str(path), [row["path"] for row in after["gemma_files"]])

    def test_smoke_gate_survives_shared_cache_growth_but_rejects_weight_change(self):
        smoke, output = self.root / "smoke", self.root / "full"
        previous = dict(
            prompts=["A cat", "A dog"],
            samples_per_prompt=1,
            assets=self.manifest(),
            runtime={},
            source_commit="pin",
            native_config={},
            code=[],
            frames=81,
            fps=16,
            generation={},
            resolutions=["832x480", "512x288"],
        )
        atomic_json(smoke / "run_contract.json", previous)
        atomic_json(smoke / "performance.json", {})
        for folder in (smoke, output):
            atomic_json(folder / "score_assets.json", [])
            atomic_json(folder / "score_environment.json", {})
        (self.gemma / "README.md").write_text("Concurrent cache addition")
        full = dict(previous, samples_per_prompt=5, assets=self.manifest())
        with patch("sv2_bench.protocol.verify_generation") as verify:
            check_smoke(smoke, output, full)
            verify.assert_called_once_with(smoke, previous)
        changed = copy.deepcopy(full)
        changed["assets"]["gemma_files"][0]["sha256"] = "different weight/config bytes"
        with self.assertRaisesRegex(ValueError, "assets"):
            check_smoke(smoke, output, changed)

    def test_default_output_and_scorer_use_current_job_paths(self):
        args = parse_args([])
        self.assertEqual(args.output_dir.name, "vbench_sv2_5b_matched_5x_v2")
        self.assertTrue(Path(args.vbench_python).is_file())


if __name__ == "__main__":
    unittest.main()
