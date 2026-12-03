# SV2-Mobile-OV

Independent workspace for recovering an approximately 2B SANA-Video 2.0
student from the released 5B multi-step teacher. This is not the LongSANA
benchmark repository. No training has been launched.

## Scope

- Preserve native Gemma conditioning and LTX-2.3 latents for teacher and student.
- Start with depth pruning; measure the actual parameter count before choosing
  the final student depth. Do not change width, conditioning and sampler together.
- Recovery will compare teacher/student flow predictions at the same noisy
  latent, timestep and text condition, with a separate ground-truth flow loss.
- No SmolVLM2, causal conversion, DMD or understanding training in this phase.
- Preserve linear/softmax block-type compatibility and audit Attention Residuals
  when mapping teacher layers to the student. Simply taking every second block
  is not a validated pruning recipe.

Upstream is a pinned git submodule at
`1920740ae3b16d82f89b8592a2c3677068ebe956`.
The public multi-step 5B checkpoint has undergone ReFL; it is not a clean
pretraining checkpoint. Do not substitute the four-step DMD checkpoint.

## Local Development and Berzelius Sync

Develop and test locally before pushing changes to
`https://github.com/leduy99/SV2-Mobile-OV`. Sync Berzelius through Git, not by
overwriting its working tree or copying local environments.

First checkout on Berzelius:

```bash
cd /proj/cvl/users/x_fahkh2
git clone --recurse-submodules https://github.com/leduy99/SV2-Mobile-OV.git
cd SV2-Mobile-OV
bash tests/test_metadata_tools.sh
```

Subsequent updates, from that repository:

```bash
git pull --ff-only
git submodule update --init --recursive
bash tests/test_metadata_tools.sh
```

The current tests exercise metadata tools only. They do not download weights,
decode media, allocate GPUs or validate model training.

## Current Data Readiness

The read-only Berzelius audit on 2026-12-03 found:

| Source | Available training records | 81 frames / 16 FPS candidates |
| --- | ---: | ---: |
| BLIP3o long-caption images | 984,636 | Image preprocessing still needed |
| Vchitect DataVerse videos | 529,902 | 181,397 |

Video candidates require source FPS >= 16, metadata frame span >= 5 seconds,
and minimum source side >= 480. This does not guarantee correct decoded PTS,
a cut-free five-second shot, adequate crop resolution or a matching caption.
The count can decrease after decoding and quality checks.

The existing recaptioned release is only a 16-record-per-manifest preview at
49 frames / 24 FPS for NeoDragon. It is not an SV2 training dataset. Existing
Wan/NeoDragon latents cannot replace LTX-2.3 caches.

The chosen profile is **81 frames, 16 FPS**, not multi-length 49/81 frames.
Do not repeat frames or spread 81 samples across a longer source clip.

## Metadata Tools

Only shell and jq are needed; these commands do not invoke Python or GPUs.
They never alter the original media or manifests.

```bash
bash scripts/audit_data.sh /proj/cvl/users/x_fahkh2/Neo_Mobile-OV/download_data/data/univideo_stage1_expanded650

bash scripts/prepare_video_candidates.sh \
  /proj/cvl/users/x_fahkh2/Neo_Mobile-OV/download_data/data/univideo_stage1_expanded650 \
  "$PWD/data/sv2_480p81f_candidates"
```

The exporter refuses to overwrite an output, preserves the original train and
validation splits, checks exact cross-split media hashes, and resolves archive
roots so references remain valid outside the NeoDragon repository. It exports
references, not copies of the raw videos. It does not promote the added heldout
set into training.

Candidate files intentionally have **no `prompt` field** and are marked
`training_ready: false`. Source captions are saved only for audit. They must
not be passed to an existing training data loader.

## Required Before Recovery Training

1. Verify real frame timestamps and scene boundaries; choose one deterministic
   valid five-second window per source without changing playback speed.
2. Resize with aspect ratio preserved and crop once. Use exactly that view for
   quality checks, recaptioning and VAE encoding. Check source enlargement and
   whether relevant content was cut away.
3. Reuse the available quality/Qwen models, not the NeoDragon reader's hardcoded
   49-frame/24-FPS contract. Generate short/long captions from the selected view.
4. Encode LTX-2.3 latents and Gemma conditions with pinned model revisions and
   native normalization; verify encode/decode and actual tokenizer lengths.
5. Test the unmodified teacher and pruned initialization on heldout samples,
   then enable recovery with EMA, scheduled LR and full optimizer-state resume.

The GPU preparation job, checkpoint surgery, recovery trainer and full
training-ready release are **not implemented or validated yet**. Metadata
availability must not be reported as a completed data pipeline.

## Local Checks

```bash
bash tests/test_metadata_tools.sh
```
