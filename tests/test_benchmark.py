"""CPU protocol checks; no full pretrained-weight or GPU quality claims."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from sv2_bench.common import (
    DIMENSIONS,
    atomic_json,
    fingerprint,
    load_prompt_rows,
    sample_items,
)
from sv2_bench.comparison import compare
from sv2_bench.native import normalize_state, sample
from sv2_bench.protocol import (
    SAMPLER,
    jobs,
    negative_prompt,
    validate_settings,
    validate_trace,
)

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTest(unittest.TestCase):
    def test_matched_prompts_seeds_and_coverage(self):
        prompts, _ = load_prompt_rows(
            ROOT / "third_party/VBench/vbench/VBench_full_info.json"
        )
        self.assertEqual(len(prompts), 944)
        rows = list(sample_items(prompts, 5, 2026))
        self.assertEqual(len(rows), 4720)
        self.assertEqual(len({x["video_seed"] for x in rows}), 4720)
        self.assertEqual(rows[1]["video_seed"], 2026 + 1000003)
        self.assertEqual(rows[5]["video_seed"], 2027)
        tasks = [task for group in jobs(["832x480", "512x288"], 8) for task in group]
        self.assertEqual(len(tasks), 32)
        self.assertEqual(len(set(tasks)), 32)

    def test_native_protocol_cannot_silently_become_dmd(self):
        validate_settings(81, ["832x480", "512x288"], 5, 0)
        with self.assertRaises(ValueError):
            validate_settings(49, ["832x480"], 5, 0)
        with self.assertRaises(ValueError):
            validate_settings(81, ["832x480"], 1, 0)
        self.assertIn("misshapen", negative_prompt(ROOT / "third_party/Sana"))
        with self.assertRaises(ValueError):
            normalize_state(dict(generator={}))
        self.assertEqual(
            normalize_state(dict(state_dict={"model.x": 1, "pos_embed": 0})), {"x": 1}
        )

    def test_sampler_arguments_match_native_cli(self):
        received = {}

        class Solver:
            def sample(self, z, **kwargs):
                received.update(kwargs)
                return z

        def create(model, **kwargs):
            received.update(kwargs)
            return Solver()

        self.assertEqual(
            sample(dict(DPMS=create), "model", "noise", "cond", "neg", "mask", "hw"),
            "noise",
        )
        self.assertEqual(received["cfg_scale"], 8)
        self.assertEqual(received["flow_shift"], 12)
        self.assertEqual(received["steps"], 50)
        self.assertEqual(received["model_type"], "flow")
        self.assertEqual(received["schedule"], "FLOW")
        self.assertEqual(received["model_kwargs"]["mask"], "mask")

    def test_trace_rejects_wrong_steps_or_latent_geometry(self):
        trace = [
            dict(timestep=999 - i * 10, shape=[2, 128, 11, 15, 26])
            for i in range(SAMPLER["steps"])
        ]
        validate_trace(trace, 81, "832x480")
        with self.assertRaises(ValueError):
            validate_trace(trace[:4], 81, "832x480")
        broken = copy.deepcopy(trace)
        broken[2]["shape"][1] = 16
        with self.assertRaises(ValueError):
            validate_trace(broken, 81, "832x480")

    def test_comparison_requires_matching_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            current, old = root / "sv2", root / "longsana"
            contract = dict(
                prompts=["A cat"],
                samples_per_prompt=5,
                seed=2026,
                frames=81,
                fps=16,
                resolutions=["832x480"],
                vbench_commit="pin",
            )
            scores = dict(
                quality_score=0.8,
                semantic_score=0.7,
                total_score=0.78,
                raw={name: 0.5 for name in DIMENSIONS},
            )
            for out in (current, old):
                atomic_json(out / "run_contract.json", contract)
                atomic_json(out / "score_assets.json", [dict(sha256="asset")])
                atomic_json(out / "score_environment.json", dict(torch="fixed"))
                atomic_json(
                    out / "result.json",
                    dict(
                        status="complete",
                        contract_sha256=fingerprint(contract),
                        scores={"832x480": scores},
                    ),
                )
            compare(current, old / "result.json")
            self.assertIn("SV2-5B", (current / "vs_longsana.md").read_text())
            bad = dict(contract, fps=24)
            atomic_json(old / "run_contract.json", bad)
            result = json.loads((old / "result.json").read_text())
            result["contract_sha256"] = fingerprint(bad)
            atomic_json(old / "result.json", result)
            with self.assertRaisesRegex(ValueError, "fps"):
                compare(current, old / "result.json")


if __name__ == "__main__":
    unittest.main()
