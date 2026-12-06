"""Paper81 uses its declared sampler at generation AND verification time."""

import unittest
from unittest.mock import patch

from sv2_bench.benchmark import parse_args
from sv2_bench.native import sample
from sv2_bench.protocol import (
    SAMPLER,
    sampler_for_contract,
    sampler_profile,
    validate_profile,
    validate_trace,
)


class Paper81Test(unittest.TestCase):
    def test_fixed_protocol_and_legacy_default_are_separate(self):
        paper = sampler_profile("paper81")
        self.assertEqual(
            (paper["steps"], paper["cfg"], paper["flow_shift"], paper["motion_score"]),
            (40, 6, 6, 30),
        )
        self.assertEqual(
            (
                SAMPLER["steps"],
                SAMPLER["cfg"],
                SAMPLER["flow_shift"],
                SAMPLER["motion_score"],
            ),
            (50, 8, 12, 20),
        )
        paper["steps"] = 4
        self.assertEqual(sampler_profile("paper81")["steps"], 40)
        with self.assertRaises(ValueError):
            sampler_profile("unknown")

    def test_contract_profile_mismatch_is_rejected(self):
        paper = sampler_profile("paper81")
        self.assertEqual(
            sampler_for_contract({"inference_profile": "paper81", "generation": paper}),
            paper,
        )
        self.assertEqual(sampler_for_contract({"generation": dict(SAMPLER)}), SAMPLER)
        for contract in (
            {"inference_profile": "paper81", "generation": SAMPLER},
            {"generation": paper},
            {"inference_profile": "paper81"},
        ):
            with self.assertRaises(ValueError):
                sampler_for_contract(contract)

    def test_cli_prevents_wrong_resolution_seed_and_unpaired_comparison(self):
        args = parse_args(
            ["--profile", "paper81", "--seed", "0", "--resolutions", "832x480"]
        )
        self.assertEqual(args.profile, "paper81")
        validate_profile("paper81", args.resolutions, args.seed)
        for tail in (
            ["--seed", "2026", "--resolutions", "832x480"],
            ["--seed", "0", "--resolutions", "832x480", "512x288"],
            [
                "--seed",
                "0",
                "--resolutions",
                "832x480",
                "--longsana-result",
                "old.json",
            ],
        ):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args(["--profile", "paper81", *tail])

    def test_sampler_receives_paper_cfg_shift_and_steps(self):
        received = {}

        class Solver:
            def sample(self, z, **kwargs):
                received.update(kwargs)
                return z

        def factory(model, **kwargs):
            received.update(kwargs)
            return Solver()

        result = sample(
            {"DPMS": factory},
            "model",
            "noise",
            "cond",
            "neg",
            "mask",
            "hw",
            sampler_profile("paper81"),
        )
        self.assertEqual(result, "noise")
        self.assertEqual(
            (received["steps"], received["cfg_scale"], received["flow_shift"]),
            (40, 6, 6),
        )
        trace = [
            dict(timestep=999 - i * 20, shape=[2, 128, 11, 15, 26]) for i in range(40)
        ]
        validate_trace(trace, 81, "832x480", sampler_profile("paper81"))
        with self.assertRaises(ValueError):
            validate_trace(trace, 81, "832x480")
        with self.assertRaises(ValueError):
            validate_trace(
                trace + trace[-1:], 81, "832x480", sampler_profile("paper81")
            )


if __name__ == "__main__":
    unittest.main()
