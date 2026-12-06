"""Released SV2-5B, native Gemma, native DPM solver, and native LTX decoder."""

from __future__ import annotations

import argparse
import gc
from importlib.metadata import version
import os
from pathlib import Path
import random
import sys
import time

from .protocol import (
    CONFIG,
    PARAMETERS,
    RESOLUTIONS,
    SAMPLER,
    SOURCE_COMMIT,
    atomic_json,
    check_video,
    fingerprint,
    git_pin,
    read_json,
    receipt_matches,
    sampler_for_contract,
    sha256,
    validate_trace,
)


def versions():
    return {
        name: version(name)
        for name in (
            "torch",
            "torchvision",
            "transformers",
            "diffusers",
            "xformers",
            "pyrallis",
            "mmcv",
            "timm",
            "numpy",
            "imageio",
            "imageio-ffmpeg",
            "sentencepiece",
            "tokenizers",
            "accelerate",
            "opencv-python",
            "flash-linear-attention",
            "fla-core",
            "triton",
        )
    }


def imports(repo):
    git_pin(repo, SOURCE_COMMIT)
    sys.path.insert(0, str(repo))
    import torch
    import diffusion.model.nets  # noqa: F401
    from diffusion.model.builder import build_model, get_vae, vae_decode
    from diffusion.scheduler.dpm_solver import DPMS
    from diffusion.utils.config import SanaVideoConfig, model_video_init_config
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from accelerate import init_empty_weights
    import pyrallis
    import imageio.v2 as imageio

    return dict(
        torch=torch,
        build_model=build_model,
        get_vae=get_vae,
        vae_decode=vae_decode,
        DPMS=DPMS,
        SanaVideoConfig=SanaVideoConfig,
        model_video_init_config=model_video_init_config,
        AutoModelForCausalLM=AutoModelForCausalLM,
        AutoTokenizer=AutoTokenizer,
        init_empty_weights=init_empty_weights,
        pyrallis=pyrallis,
        imageio=imageio,
    )


def config_from(native, repo):
    with (repo / CONFIG).open() as stream:
        config = native["pyrallis"].load(native["SanaVideoConfig"], stream)
    if config.model.model != "SanaVideo2_5B" or config.vae.vae_latent_dim != 128:
        raise ValueError("Wrong SV2 release config")
    config.vae.use_causal_encode = False
    return config


def normalize_state(payload):
    if "generator" in payload:
        raise ValueError("Do not substitute LongSANA or DMD generator checkpoints")
    if "state_dict_ema" in payload:
        payload = payload["state_dict_ema"]
    if "state_dict" in payload:
        payload = payload["state_dict"]
    return {
        name.removeprefix("model."): value
        for name, value in payload.items()
        if name.removeprefix("model.") != "pos_embed"
    }


def load_dit(native, config, checkpoint):
    with native["init_empty_weights"]():
        model = native["build_model"](
            config.model.model,
            use_fp32_attention=config.model.fp32_attention,
            **native["model_video_init_config"](
                config, latent_size=config.model.image_size // 32
            ),
        )
    # Legacy SANA stores an nn.Parameter as a buffer. assign=True would promote
    # it into a trainable parameter; preserve the native buffer registration.
    for module in model.modules():
        for name, value in list(module.named_buffers(recurse=False)):
            if isinstance(value, native["torch"].nn.Parameter):
                module.register_buffer(
                    name,
                    value.detach(),
                    persistent=name not in module._non_persistent_buffers_set,
                )
    state = native["torch"].load(
        checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    missing, unexpected = model.load_state_dict(
        normalize_state(state), strict=False, assign=True
    )
    if (
        set(missing) - {"pos_embed"}
        or unexpected
        or any(p.is_meta for p in model.parameters())
    ):
        raise ValueError(
            f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    count = sum(p.numel() for p in model.parameters())
    if count != PARAMETERS:
        raise ValueError(f"Wrong teacher architecture: {count:,} parameters")
    return model.eval().requires_grad_(False)


def sample(native, model, z, condition, uncondition, mask, hw, sampler=None):
    sampler = SAMPLER if sampler is None else sampler
    solver = native["DPMS"](
        model,
        condition=condition,
        uncondition=uncondition,
        cfg_scale=sampler["cfg"],
        model_type="flow",
        guidance_type="classifier-free",
        model_kwargs=dict(data_info=dict(img_hw=hw), mask=mask),
        schedule="FLOW",
        apg=None,
        stg_applied_layers=[],
        stg_scale=0.0,
    )
    return solver.sample(
        z,
        steps=sampler["steps"],
        order=sampler["order"],
        skip_type=sampler["skip_type"],
        method=sampler["method"],
        flow_shift=sampler["flow_shift"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-repo", type=Path, required=True)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--resolution", choices=RESOLUTIONS)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--check-imports", action="store_true")
    args = p.parse_args()
    native = imports(args.source_repo.resolve())
    config = config_from(native, args.source_repo.resolve())
    if args.check_imports:
        print(versions(), flush=True)
        return
    if (
        args.output_dir is None
        or args.resolution is None
        or not 0 <= args.rank < args.workers
    ):
        p.error("Generation requires output, resolution and valid rank")
    output = args.output_dir.resolve()
    contract = read_json(output / "run_contract.json")
    sampler = sampler_for_contract(contract)
    if contract["runtime"] != versions():
        raise ValueError("Inference environment changed")
    digest = fingerprint(contract)
    folder = output / args.resolution
    pending = [
        item
        for item in read_json(output / "sample_plan.json")[args.rank :: args.workers]
        if not receipt_matches(
            folder / "receipts" / f"{item['key']}.json",
            item,
            digest,
            folder / "videos" / item["filename"],
        )
    ]
    if not pending:
        print(f"{args.resolution} rank {args.rank}: already verified", flush=True)
        return
    if (folder / "verified_generation.json").exists():
        raise ValueError("Do not overwrite verified/scored videos")
    torch, imageio = native["torch"], native["imageio"]
    import numpy as np

    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires an allocated GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    start = time.perf_counter()
    model = load_dit(native, config, contract["assets"]["model"]["path"]).to(
        device=device, dtype=torch.bfloat16
    )
    tokenizer = native["AutoTokenizer"].from_pretrained(
        contract["assets"]["gemma_dir"], local_files_only=True
    )
    tokenizer.padding_side = "right"
    text_encoder = (
        native["AutoModelForCausalLM"]
        .from_pretrained(
            contract["assets"]["gemma_dir"],
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .get_decoder()
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    config.vae.vae_pretrained = contract["assets"]["vae_dir"]
    vae = native["get_vae"](
        config.vae.vae_type,
        config.vae.vae_pretrained,
        device=device,
        dtype=torch.bfloat16,
        config=config.vae,
    )
    negative = tokenizer(
        contract["generation"]["negative_prompt"],
        max_length=300,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        uncondition = text_encoder(
            negative.input_ids, negative.attention_mask, use_cache=False
        )[0][:, None]
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    width, height = RESOLUTIONS[args.resolution]
    hw = torch.tensor([[height, width]], dtype=torch.float, device=device)
    chi = "\n".join(config.text_encoder.chi_prompt)
    maximum = len(tokenizer.encode(chi)) + 300 - 2
    selection = [0] + list(range(-299, 0))
    (folder / "videos").mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(pending):
        seed = item["video_seed"]
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        generator = torch.Generator(device=device).manual_seed(seed)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prompt = item["prompt"] + f" motion score: {sampler['motion_score']}."
        with torch.inference_mode():
            tokens = tokenizer(
                [chi + prompt],
                max_length=maximum,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(device)
            condition = text_encoder(
                tokens.input_ids, tokens.attention_mask, use_cache=False
            )[0][:, None, selection]
            mask = torch.cat(
                [negative.attention_mask, tokens.attention_mask[:, selection]], dim=0
            )
            torch.cuda.synchronize()
            text_seconds = time.perf_counter() - t0
            z = torch.randn(
                1,
                128,
                11,
                height // 32,
                width // 32,
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            trace = []

            def observe(_model, inputs, _result):
                trace.append(
                    (inputs[1].flatten()[0].detach().clone(), list(inputs[0].shape))
                )

            hook = model.register_forward_hook(observe)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            try:
                latent = sample(
                    native, model, z, condition, uncondition, mask, hw, sampler
                )
            finally:
                hook.remove()
            torch.cuda.synchronize()
            denoise_seconds = time.perf_counter() - t1
            trace = [dict(timestep=float(t.item()), shape=shape) for t, shape in trace]
            validate_trace(trace, 81, args.resolution, sampler)
            if not torch.isfinite(latent).all():
                raise ValueError("Non-finite SV2 output")
            t2 = time.perf_counter()
            decoded = native["vae_decode"](
                config.vae.vae_type, vae, latent.to(torch.bfloat16)
            )
            if (
                tuple(decoded.shape) != (1, 3, 81, height, width)
                or not torch.isfinite(decoded).all()
            ):
                raise ValueError("Native VAE decode geometry/values differ")
            video = (
                (127.5 * decoded + 127.5)
                .clamp(0, 255)
                .permute(0, 2, 3, 4, 1)
                .to("cpu", torch.uint8)[0]
                .numpy()
            )
            torch.cuda.synchronize()
            decode_seconds = time.perf_counter() - t2
            generation_seconds = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30
        target = folder / "videos" / item["filename"]
        temporary = target.with_name(f".{item['key']}.{os.getpid()}.partial.mp4")
        try:
            with imageio.get_writer(
                temporary, fps=16, codec="libx264", quality=8, macro_block_size=None
            ) as writer:
                for frame in video:
                    writer.append_data(frame)
            check_video(temporary, width, height, 81)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        atomic_json(
            folder / "receipts" / f"{item['key']}.json",
            dict(
                contract_sha256=digest,
                sample=item,
                video_sha256=sha256(target),
                conditioned_prompt=prompt,
                forward_trace=trace,
                gpu=torch.cuda.get_device_name(),
                model_parameters=PARAMETERS,
                model_load_seconds=load_seconds,
                cold_first_sample=index == 0,
                text_seconds=text_seconds,
                denoise_seconds=denoise_seconds,
                vae_decode_and_to_cpu_seconds=decode_seconds,
                generate_decode_seconds=generation_seconds,
                wall_seconds_including_encode_and_check=time.perf_counter() - t0,
                peak_allocated_gib=peak,
                frames=81,
                fps=16,
            ),
        )
        print(
            f"{args.resolution} rank {args.rank}: {index + 1}/{len(pending)} {item['key']} "
            f"denoise={denoise_seconds:.2f}s decode={decode_seconds:.2f}s peak={peak:.2f}GiB",
            flush=True,
        )
        del tokens, condition, mask, z, latent, decoded, video


if __name__ == "__main__":
    main()
