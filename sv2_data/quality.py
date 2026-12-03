"""GPU quality adapters reused from the validated Mobile-OV preparation pipeline."""

from pathlib import Path
import importlib.metadata
import sys
import numpy as np
import torch
from .common import file_sha
from .views import subset_frames

ASSETS = {
    "clip": "clip_model/ViT-L-14.pt",
    "aesthetic": "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
    "musiq": "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
    "raft": "raft_model/models/raft-things.pth",
}


class QualityModels:
    def __init__(self, cache, repo, device="cuda:0"):
        import clip
        from pyiqa.archs.musiq_arch import MUSIQ
        from easydict import EasyDict

        sys.path.insert(0, str(Path(repo).resolve()))
        from vbench.third_party.RAFT.core.raft import RAFT
        from vbench.third_party.RAFT.core.utils_core.utils import InputPadder

        paths = {k: Path(cache) / v for k, v in ASSETS.items()}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Reuse the VBench cache; missing {path}")
        self.device, self.padder = device, InputPadder
        self.clip, self.clip_preprocess = clip.load(str(paths["clip"]), device=device)
        self.clip.eval()
        self.aesthetic = torch.nn.Linear(768, 1).to(device)
        self.aesthetic.load_state_dict(
            torch.load(paths["aesthetic"], map_location="cpu", weights_only=True)
        )
        self.aesthetic.eval()
        self.musiq = MUSIQ(pretrained_model_path=str(paths["musiq"])).to(device).eval()
        self.raft = RAFT(
            EasyDict(small=False, mixed_precision=False, alternate_corr=False)
        )
        state = torch.load(paths["raft"], map_location="cpu", weights_only=True)
        self.raft.load_state_dict(
            {k.removeprefix("module."): v for k, v in state.items()}
        )
        self.raft.to(device).eval()
        self.provenance = dict(
            weights={
                key: dict(sha256=file_sha(path), bytes=path.stat().st_size)
                for key, path in paths.items()
            },
            runtime={
                name: importlib.metadata.version(name)
                for name in ("torch", "pyiqa", "scenedetect")
            },
            raft_code_sha256=file_sha(
                Path(repo) / "vbench/third_party/RAFT/core/raft.py"
            ),
        )

    @torch.inference_mode()
    def score(self, frames, policy):
        picked = subset_frames(frames, policy["quality_frames"])
        batch = torch.stack([self.clip_preprocess(im) for im in picked]).to(self.device)
        features = torch.nn.functional.normalize(
            self.clip.encode_image(batch).float(), dim=-1
        )
        aesthetic = self.aesthetic(features).flatten().cpu().tolist()
        musiq = []
        for im in picked:
            pixels = (
                torch.from_numpy(np.asarray(im).copy())
                .permute(2, 0, 1)[None]
                .float()
                .to(self.device)
                / 255
            )
            musiq.append(float(self.musiq(pixels).item()))
        motion = []
        if len(frames) > 1:
            # Adjacent target-FPS pairs, not sparse pairs that overstate velocity.
            starts = (
                np.linspace(0, len(frames) - 2, policy["quality_frames"])
                .round()
                .astype(int)
            )
            for start in starts:
                pair = []
                for im in frames[start : start + 2]:
                    im = im.copy()
                    im.thumbnail((320, 320))
                    pair.append(
                        torch.from_numpy(np.asarray(im).copy())
                        .permute(2, 0, 1)[None]
                        .float()
                        .to(self.device)
                    )
                pad = self.padder(pair[0].shape)
                first, second = pad.pad(*pair)
                _, flow = self.raft(first, second, iters=12, test_mode=True)
                motion.append(float(pad.unpad(flow).norm(dim=1).mean().item()))
        return dict(
            musiq_mean=float(np.mean(musiq)),
            musiq_frames=musiq,
            aesthetic_mean=float(np.mean(aesthetic)),
            aesthetic_frames=aesthetic,
            motion_mean_pixels=float(np.mean(motion)) if motion else None,
            motion_pairs=motion,
            motion_grid_fps=policy["video_fps"],
            motion_analysis_long_side=320,
        )
