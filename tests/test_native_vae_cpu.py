"""Real Diffusers/native encoder compatibility on a tiny random CPU model."""

from pathlib import Path
import tempfile
import unittest
import torch
from diffusers.models.autoencoders import AutoencoderKLLTX2Video
from sv2_data.models import load_causal_encoder, normalized_pixels
from PIL import Image


class NativeVAE(unittest.TestCase):
    def test_float_normalization_precedes_bfloat_cast(self):
        image = Image.new("RGB", (2, 2), (128, 127, 255))
        actual = normalized_pixels([image], "cpu", torch.bfloat16)
        expected = torch.tensor([128, 127, 255]).float() / 127.5 - 1
        self.assertTrue(torch.equal(actual[0, :, 0, 0, 0], expected.to(torch.bfloat16)))

    def test_strict_weight_conversion_and_temporal_prefix(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                native = AutoencoderKLLTX2Video(
                    block_out_channels=(32, 64, 128, 128),
                    decoder_block_out_channels=(32, 64, 64, 128),
                    layers_per_block=(1, 1, 1, 1, 1),
                    decoder_layers_per_block=(1, 1, 1, 1, 1),
                    latent_channels=128,
                    patch_size=4,
                    downsample_type=(
                        "spatial",
                        "temporal",
                        "spatiotemporal",
                        "spatiotemporal",
                    ),
                    upsample_type=(
                        "spatiotemporal",
                        "spatiotemporal",
                        "temporal",
                        "spatial",
                    ),
                    spatio_temporal_scaling=(True, True, True, True),
                    decoder_spatio_temporal_scaling=(True, True, True, True),
                    upsample_factor=(2, 2, 1, 2),
                    upsample_residual=(False, False, False, False),
                    decoder_inject_noise=(False, False, False, False, False),
                    encoder_causal=True,
                    decoder_causal=False,
                )
                native.save_pretrained(Path(tmp) / "vae")
                encoder, decoder = load_causal_encoder(
                    tmp, device="cpu", dtype=torch.float32
                )
                with torch.inference_mode():
                    x = torch.randn(1, 3, 81, 64, 64)
                    z = encoder.encode(x, causal=True).latent_dist.mode()
                    prefix = encoder.encode(x[:, :, :1], causal=True).latent_dist.mode()
                    self.assertEqual(tuple(z.shape), (1, 128, 11, 2, 2))
                    self.assertTrue(
                        torch.allclose(z[:, :, :1], prefix, rtol=1e-5, atol=1e-5)
                    )
                    reconstructed = decoder.decode(z[:, :, :1]).sample
                    self.assertEqual(tuple(reconstructed.shape), (1, 3, 1, 64, 64))
                    self.assertTrue(torch.isfinite(reconstructed).all())
        finally:
            torch.set_num_threads(previous)


if __name__ == "__main__":
    unittest.main()
