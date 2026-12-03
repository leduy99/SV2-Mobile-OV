"""Native model adapters, isolated from the old training repository."""

from __future__ import annotations
import importlib.util
import io
import json
from pathlib import Path
import sys
import numpy as np
import torch
from .common import ROOT
from .views import (
    CaptionOutputError,
    caption_instruction,
    subset_frames,
    validate_caption,
)


def normalized_pixels(frames, device, dtype):
    pixels = np.stack([np.asarray(im) for im in frames])
    # Match image transforms: normalize in FP32 before casting to VAE dtype.
    x = torch.from_numpy(pixels).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    return x.to(device=device, dtype=dtype)


def extract_json(text):
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    raise ValueError("No JSON caption object")


class CaptionModels:
    def __init__(self, assets):
        from transformers import (
            AutoModelForMultimodalLM,
            AutoModel,
            AutoProcessor,
            AutoTokenizer,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("Captioning requires a GPU allocation")
        count = torch.cuda.device_count()
        if (
            count == 1
            and torch.cuda.get_device_properties(0).total_memory < 100 * 1024**3
        ):
            raise RuntimeError("Qwen requires two GPUs, or a single >=100-GiB GPU")
        self.processor = AutoProcessor.from_pretrained(
            assets["qwen"]["path"], local_files_only=True
        )
        self.model = (
            AutoModelForMultimodalLM.from_pretrained(
                assets["qwen"]["path"],
                dtype=torch.bfloat16,
                device_map="balanced",
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
        )
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
        self.image_batch_size = (
            4
            if min(
                torch.cuda.get_device_properties(i).total_memory for i in range(count)
            )
            >= 70 * 1024**3
            else 2
        )
        self.sig_processor = AutoProcessor.from_pretrained(
            assets["siglip"]["path"], local_files_only=True
        )
        self.siglip = (
            AutoModel.from_pretrained(
                assets["siglip"]["path"], dtype=torch.bfloat16, local_files_only=True
            )
            .to("cuda:0")
            .eval()
            .requires_grad_(False)
        )
        self.native_tokenizer = AutoTokenizer.from_pretrained(
            assets["gemma"]["path"], local_files_only=True
        )

    def native_caption_budget(self, result, policy):
        for key in ("caption_short", "caption_long"):
            text = result[key] + f" motion score: {policy['native_motion_score']}."
            if len(self.native_tokenizer.encode(text)) > 280:
                raise ValueError(f"{key} exceeds safe native Gemma budget")

    @torch.inference_mode()
    def caption_images(self, images, policy):
        """Batch independent images; retry only malformed rows individually."""
        from PIL import Image

        messages = []
        for image in images:
            view = image.copy()
            view.thumbnail((512, 512), Image.Resampling.LANCZOS)
            messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": caption_instruction(video=False)},
                            {"type": "image", "image": view},
                        ],
                    }
                ]
            )
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
            enable_thinking=False,
        )
        device = self.model.get_input_embeddings().weight.device
        inputs = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()
        }
        generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=512)
        texts = self.processor.batch_decode(
            generated[:, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
        )
        del inputs, generated
        annotations = []
        for image, text in zip(images, texts):
            try:
                result = validate_caption(extract_json(text), policy, video=False)
                self.native_caption_budget(result, policy)
            except ValueError as invalid:
                first = dict(validation_error=str(invalid), raw_response=text)
                if policy["caption_max_attempts"] == 1:
                    result = CaptionOutputError([first])
                else:
                    try:
                        result = self.caption(
                            [image],
                            dict(
                                policy,
                                caption_max_attempts=policy["caption_max_attempts"] - 1,
                            ),
                        )
                        result["attempts"].insert(0, dict(raw=text, error=str(invalid)))
                    except CaptionOutputError as exc:
                        result = CaptionOutputError([first, *exc.caption_attempts])
            else:
                result["attempts"] = [dict(raw=text, error=None)]
                if result["accepted"]:
                    batch = self.sig_processor(
                        text=[result["caption_short"]],
                        images=[image],
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    )
                    batch = {k: v.to("cuda:0") for k, v in batch.items()}
                    batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
                    score = float(self.siglip(**batch).logits_per_image[0, 0])
                    result.update(siglip_logits=[score], siglip_logit_mean=score)
                    if (
                        policy["siglip_min_logit"] is not None
                        and score < policy["siglip_min_logit"]
                    ):
                        result["accepted"] = False
            annotations.append(result)
        return annotations

    @torch.inference_mode()
    def caption(self, frames, policy):
        from PIL import Image

        video = len(frames) > 1
        indices = (
            np.linspace(0, len(frames) - 1, min(len(frames), policy["caption_frames"]))
            .round()
            .astype(int)
        )
        content = [{"type": "text", "text": caption_instruction(video=video)}]
        for i in indices:
            if video:
                content.append(
                    {
                        "type": "text",
                        "text": f"Time {i / policy['video_fps']:.3f} seconds:",
                    }
                )
            image = frames[i].copy()
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            content.append({"type": "image", "image": image})
        attempts = []
        device = self.model.get_input_embeddings().weight.device
        for _ in range(policy["caption_max_attempts"]):
            retry = (
                []
                if not attempts
                else [
                    {
                        "type": "text",
                        "text": f"Previous JSON failed validation: {attempts[-1]['error']}. "
                        "Return complete JSON for the SAME view. Short: 2-20 words; long: 5-100 words. "
                        "Do not change usability merely to pass validation.",
                    }
                ]
            )
            inputs = self.processor.apply_chat_template(
                [{"role": "user", "content": content + retry}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            inputs = {
                k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()
            }
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=512)
            raw = self.processor.batch_decode(
                output[:, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
            )[0]
            del inputs, output
            try:
                annotation = validate_caption(extract_json(raw), policy, video=video)
                self.native_caption_budget(annotation, policy)
            except ValueError as exc:
                attempts.append(dict(raw=raw, error=str(exc)))
                continue
            attempts.append(dict(raw=raw, error=None))
            annotation["attempts"] = attempts
            if annotation["accepted"]:
                picked = subset_frames(frames, policy["quality_frames"])
                batch = self.sig_processor(
                    text=[annotation["caption_short"]],
                    images=picked,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                batch = {k: v.to("cuda:0") for k, v in batch.items()}
                batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
                logits = (
                    self.siglip(**batch).logits_per_image[:, 0].float().cpu().tolist()
                )
                annotation["siglip_logits"] = logits
                annotation["siglip_logit_mean"] = float(np.mean(logits))
                threshold = policy["siglip_min_logit"]
                if (
                    threshold is not None
                    and annotation["siglip_logit_mean"] < threshold
                ):
                    annotation["accepted"] = False
            return annotation
        raise CaptionOutputError(
            [dict(validation_error=x["error"], raw_response=x["raw"]) for x in attempts]
        )


def load_causal_encoder(vae_path, *, device="cuda:0", dtype=torch.bfloat16):
    """Mirror pinned Sana builder conversion without importing its training stack."""
    from accelerate import init_empty_weights
    from diffusers.models.autoencoders import AutoencoderKLLTX2Video

    config = AutoencoderKLLTX2Video.load_config(vae_path, subfolder="vae")
    override = {}
    if "upsample_type" not in config and "decoder_upsample_type" in config:
        override["upsample_type"] = tuple(reversed(config["decoder_upsample_type"]))
    native = AutoencoderKLLTX2Video.from_pretrained(
        vae_path, subfolder="vae", torch_dtype=dtype, local_files_only=True, **override
    )
    name = "sv2_pinned_native_causal_vae"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "third_party/Sana/diffusion/model/ltx2/causal_vae.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    config = {k: v for k, v in dict(native.config).items() if not k.startswith("_")}
    if "upsample_type" in config:
        config["decoder_upsample_type"] = config.pop("upsample_type")
    config = {k: tuple(v) if isinstance(v, list) else v for k, v in config.items()}
    with init_empty_weights():
        causal = sys.modules[name].AutoencoderKLCausalLTX2Video(**config)
    causal.decoder = None
    state = {
        k: v
        for k, v in native.state_dict().items()
        if k.startswith("encoder.") or k in {"latents_mean", "latents_std"}
    }
    causal.load_state_dict(state, strict=True, assign=True)
    return causal.to(device=device, dtype=dtype).eval().requires_grad_(False), native


class CacheModels:
    def __init__(self, assets):
        import yaml
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.vae, self.decoder = load_causal_encoder(assets["vae"]["path"])
        self.decoder.eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(
            assets["gemma"]["path"], local_files_only=True
        )
        self.tokenizer.padding_side = "right"
        self.text = (
            AutoModelForCausalLM.from_pretrained(
                assets["gemma"]["path"], dtype=torch.bfloat16, local_files_only=True
            )
            .get_decoder()
            .to("cuda:0")
            .eval()
            .requires_grad_(False)
        )
        config = yaml.safe_load(
            (
                ROOT / "third_party/Sana/configs/sana_video2/SanaVideo2_5B_480p.yaml"
            ).read_text()
        )
        self.chi = "\n".join(config["text_encoder"]["chi_prompt"])
        self.maximum = len(self.tokenizer.encode(self.chi)) + 300 - 2
        self.selection = [0] + list(range(-299, 0))
        self.checked_buckets = set()

    @torch.inference_mode()
    def encode(self, frames, caption, policy, *, preview_dir=None, key="sample"):
        x = normalized_pixels(frames, "cuda:0", torch.bfloat16)
        z = self.vae.encode(x, causal=True).latent_dist.mode()
        expected = (
            1,
            128,
            (len(frames) - 1) // 8 + 1,
            frames[0].height // 32,
            frames[0].width // 32,
        )
        if tuple(z.shape) != expected:
            raise ValueError(f"LTX shape mismatch: {tuple(z.shape)} != {expected}")
        mean = self.vae.latents_mean.view(1, -1, 1, 1, 1).to(z.device, z.dtype)
        std = self.vae.latents_std.view(1, -1, 1, 1, 1).to(z.device, z.dtype)
        normalized = (z - mean) * self.vae.config.scaling_factor / std
        prompt = caption + f" motion score: {policy['native_motion_score']}."
        text_tokens = len(self.tokenizer.encode(prompt))
        if text_tokens > 298:
            raise ValueError("Recaption exceeds native text budget")
        tokens = self.tokenizer(
            [self.chi + prompt],
            max_length=self.maximum,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to("cuda:0")
        y = self.text(tokens.input_ids, tokens.attention_mask, use_cache=False)[0][
            :, self.selection
        ]
        mask = tokens.attention_mask[:, self.selection].bool()
        condition = y[0, mask[0]]
        if condition.shape[1] != 2304 or not 1 <= len(condition) <= 300:
            raise ValueError("Native Gemma shape mismatch")
        if not torch.isfinite(normalized).all() or not torch.isfinite(condition).all():
            raise ValueError("Non-finite cache")
        bucket = tuple(expected[2:])
        if preview_dir is not None and bucket not in self.checked_buckets:
            from PIL import Image

            self.decoder.to("cuda:0")
            if len(frames) > 1:
                prefix = self.vae.encode(x[:, :, :1], causal=True).latent_dist.mode()
                if not torch.allclose(prefix, z[:, :, :1], rtol=1e-3, atol=1e-3):
                    raise ValueError(
                        "Causal encoder frame-zero prefix differs from image encoding"
                    )
            decoded = self.decoder.decode(z[:, :, :1]).sample
            if (
                tuple(decoded.shape) != tuple(x[:, :, :1].shape)
                or not torch.isfinite(decoded).all()
            ):
                raise ValueError("Native VAE decode geometry/values mismatch")
            preview_dir = Path(preview_dir)
            preview_dir.mkdir(parents=True, exist_ok=True)
            image = (
                ((decoded[0, :, 0].float() + 1) * 127.5)
                .clamp(0, 255)
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            Image.fromarray(image).save(preview_dir / f"{key}_reconstruction.png")
            frames[0].save(preview_dir / f"{key}_source.png")
            del decoded
            self.decoder.to("cpu")
            self.checked_buckets.add(bucket)
        buffer = io.BytesIO()
        with np.errstate(over="raise", invalid="raise"):
            arrays = dict(
                latent=normalized[0].float().cpu().numpy().astype(np.float16),
                condition=condition.float().cpu().numpy().astype(np.float16),
            )
        if any(not np.isfinite(array).all() for array in arrays.values()):
            raise ValueError("Non-finite FP16 cache")
        np.savez_compressed(buffer, **arrays)
        return buffer.getvalue(), dict(
            latent_shape=list(expected[1:]),
            condition_tokens=len(condition),
            native_prompt=prompt,
            caption_tokens=text_tokens,
            latent_normalization="(posterior.mode-mean)*scaling_factor/std",
            gemma_normalization="raw_hidden_states; y_norm_is_in_DiT",
            padding="valid_Gemma_tokens_only; batch_padding_required",
        )
