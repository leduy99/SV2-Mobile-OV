"""Real native SV2/solver code on CPU; tiny random weights are not quality evidence."""

import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(
    importlib.util.find_spec("fla") is None, "Run native tests in .envs/bench_inference"
)
class NativeBenchmarkCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sv2_bench.native import imports

        cls.native = imports(ROOT / "third_party/Sana")

    def test_released_architecture_parameter_count_on_meta(self):
        from sv2_bench.native import config_from
        from sv2_bench.protocol import PARAMETERS

        native = self.native
        config = config_from(native, ROOT / "third_party/Sana")
        with native["init_empty_weights"]():
            model = native["build_model"](
                config.model.model,
                **native["model_video_init_config"](config, latent_size=720 // 32),
            )
        self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS)
        self.assertEqual(model.softmax_layer_indices, list(range(3, 32, 4)))
        self.assertTrue(all(p.is_meta for p in model.parameters()))

    def test_native_fifty_step_solver_trace(self):
        from sv2_bench.native import sample

        torch = self.native["torch"]

        class ZeroFlow(torch.nn.Module):
            def forward(self, x, timestep, y, **kwargs):
                calls.append(float(timestep.flatten()[0]))
                return torch.zeros_like(x)

        calls = []
        z = torch.randn(1, 4, 1, 2, 2)
        condition = torch.zeros(1, 1, 4, 16)
        with torch.inference_mode():
            output = sample(
                self.native,
                ZeroFlow(),
                z,
                condition,
                condition,
                torch.ones(2, 4),
                torch.tensor([[64, 64]]),
            )
        self.assertEqual(len(calls), 50)
        self.assertEqual(calls, sorted(calls, reverse=True))
        torch.testing.assert_close(output, z, rtol=1e-4, atol=1e-4)

    def test_native_paper_forty_step_solver_trace(self):
        from sv2_bench.native import sample
        from sv2_bench.protocol import sampler_profile

        torch = self.native["torch"]
        calls = []

        class ZeroFlow(torch.nn.Module):
            def forward(self, x, timestep, y, **kwargs):
                calls.append(float(timestep.flatten()[0]))
                return torch.zeros_like(x)

        z = torch.randn(1, 4, 1, 2, 2)
        condition = torch.zeros(1, 1, 4, 16)
        with torch.inference_mode():
            output = sample(
                self.native,
                ZeroFlow(),
                z,
                condition,
                condition,
                torch.ones(2, 4),
                torch.tensor([[64, 64]]),
                sampler_profile("paper81"),
            )
        self.assertEqual(len(calls), 40)
        self.assertEqual(calls, sorted(calls, reverse=True))
        torch.testing.assert_close(output, z, rtol=1e-4, atol=1e-4)

    def test_native_tiny_forward_and_strict_checkpoint_loading(self):
        from diffusion.model.nets.sana_video2 import SanaVideo2
        from sv2_bench.native import load_dit

        torch = self.native["torch"]
        previous = torch.get_num_threads()
        torch.set_num_threads(2)
        try:

            def build(*args, **kwargs):
                return SanaVideo2(
                    input_size=2,
                    in_channels=4,
                    hidden_size=32,
                    depth=2,
                    num_heads=4,
                    caption_channels=16,
                    model_max_length=4,
                    class_dropout_prob=0.0,
                    linear_head_dim=8,
                    softmax_head_dim=16,
                    softmax_ratio=0.5,
                )

            model = build().eval()
            model.set_cross_attention_xformers(False)
            z, y = torch.randn(1, 4, 11, 2, 2), torch.randn(1, 1, 4, 16)
            mask = torch.ones(1, 1, 1, 4)
            with torch.inference_mode():
                expected = model(z, torch.tensor([317.0]), y, mask=mask)
            self.assertEqual(expected.shape, z.shape)
            self.assertTrue(torch.isfinite(expected).all())
            config = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    model="tiny", fp32_attention=False, image_size=64
                )
            )
            native = dict(
                self.native,
                build_model=build,
                model_video_init_config=lambda *a, **k: {},
            )
            with tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / "tiny.pt"
                state = model.state_dict()
                torch.save(dict(state_dict=state), checkpoint)
                with patch(
                    "sv2_bench.native.PARAMETERS",
                    sum(p.numel() for p in model.parameters()),
                ):
                    loaded = load_dit(native, config, checkpoint)
                    loaded.set_cross_attention_xformers(False)
                    with torch.inference_mode():
                        actual = loaded(z, torch.tensor([317.0]), y, mask=mask)
                    torch.testing.assert_close(actual, expected)
                    state.pop("attn_res.attn_proj.weight")
                    torch.save(dict(state_dict=state), checkpoint)
                    with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                        load_dit(native, config, checkpoint)
        finally:
            torch.set_num_threads(previous)


if __name__ == "__main__":
    unittest.main()
