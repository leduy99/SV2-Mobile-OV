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

The shell checks above exercise metadata only. The Python tests described
below also check real media decoding and a tiny native VAE on CPU. Neither
test suite replaces pretrained-model validation in an allocated GPU job.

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

The GPU preparation pipeline is implemented below. Checkpoint surgery and
recovery training are not implemented yet. A cache-complete release still
requires human review; metadata availability is not a quality claim.

## GPU Preparation

The selected profile is contiguous 81 frames at 16 FPS, with decoded timestamps,
scene-cut guards and no repeated source indices. Training crops are seeded once;
validation uses a center crop. Video crops are 832x480; image buckets are
832x480, 480x832 and 640x640. No source archive is copied or changed.

Preparation has three parallel phases:

| Phase | 8 GPUs | 16 GPUs | Work |
| --- | ---: | ---: | --- |
| Quality | 8 workers | 16 workers | CPU decode/prefetch, scene checks, CLIP aesthetic, MUSIQ, RAFT |
| Caption | 4 workers | 8 workers | Two GPUs per Qwen3.6 instance; image batching, single-video captioning; SigLIP |
| Cache | 8 workers | 16 workers | Native causal LTX-2.3 encoder and Gemma hidden states |

Each phase uses the whole allocation. Two bounded CPU prefetch threads per
worker overlap media reads/decode with GPU inference. Sixteen immutable plan
shards allow an interrupted run to resume at either GPU count. Separate shard
databases prevent multiple nodes from writing one SQLite database; WAL is not
used. The output lock prevents two jobs from processing the same release.

The models are reused from project caches. Dedicated `.envs/data_*` virtual
environments explicitly register the selected base's package directories,
including when the base is itself a virtualenv. Packages installed in the
new prefix take precedence; original environments stay read-only. Every setup
rechecks all three roles and verifies that PyTorch comes from the intended
base, even if a readiness marker already exists. The batch job performs
dependency installation and GPU checks on compute nodes, never the Berzelius
login node.

Qwen sees only the selected crop/window, with explicit 16-FPS timestamps and
13 ordered frames for videos. It emits short/long captions plus usability,
overlay and motion judgments. Source captions are retained for audit only.
Malformed JSON gets at most two attempts, then is quarantined rather than
silently accepted. A high quarantine fraction blocks publication. Runtime,
checksum and model errors fail the job rather than masquerading as bad samples.

Initial thresholds are MUSIQ >=30, aesthetic >=4 and RAFT motion <=20 pixels
per adjacent frame at analysis long-side 320. These are initial filters, not
validated optimal thresholds. Static clips are not automatically discarded.
RAFT values are metadata, not a calibrated native motion score. The Gemma
prompt uses the native CHI prefix and a fixed native `motion score: 20.` suffix.

LTX caches use the pinned upstream causal encoder, posterior mode, and
`(latent - mean) * scaling_factor / std`. The first video latent is checked
against separate image encoding. Decode previews check frame-zero geometry.
Gemma caches contain raw hidden states with padding removed, not pre-applied
DiT `y_norm`. A training collator must pad conditions and supply a valid mask.

Compressed tensors are grouped into ZIP shards, avoiding millions of loose
files. Every member has a SHA256 checked by `sv2_data.reader`. The default
cache cap is 600 GiB, partitioned across workers with scratch headroom; it can
be changed through `SV2_CACHE_BUDGET_GIB` without changing data semantics.
The projected cache size is checked against the completed smoke before full
processing. Filesystem free space is checked too, but project quota may be
tighter. Cache limits do not include environment/model-download storage.

### Submit on Berzelius

After local checks and Git synchronization, run only this shell submitter:

```bash
bash scripts/submit_data_pair.sh
```

It queues an 8-GPU, 8-record-per-input-manifest validation job, then a 16-GPU
full job with `afterok` dependency. Both perform the same real model stages.
The full job will not start if validation fails. Neither job starts training.
Data output defaults to `data/sv2_480p81f_v1`; validation output is separate.
Expected Git commit checks catch a checkout changed while jobs were queued.

At a controlled runtime limit, a continuation is submitted with the same
output and per-sample receipts. Policy/code changes require a new output;
changing 8/16-GPU parallelism does not. To resume manually with eight GPUs:

```bash
sbatch scripts/prepare_data_1node8gpu.sbatch
```

Inspect `data_summary.json`, `audit/caption_*` contact sheets/annotations and
`audit/cache_*` source/reconstruction pairs. The summary is deliberately marked
`training_ready: false` until review. The image/video train/validation splits
are inherited; the added heldout pool is never promoted into training.

### Local Validation

```bash
bash tests/test_metadata_tools.sh
.envs/data_cache/bin/python -m unittest discover -s tests -p 'test_*.py' -v
sbatch scripts/smoke_data_local_1gpu.sbatch
```

CPU tests include actual PyAV encode/decode and a complete resumable phase run
with explicit GPU-model doubles. They are not evidence of real GPU model
inference. The local GPU smoke requires a legitimately allocated >=100-GiB GPU;
it never runs outside Slurm. `scripts/setup_data.sh --cpu-only` can install/test
dependencies locally without accessing CUDA; use batch setup on Berzelius.

## Local Checks

```bash
bash tests/test_metadata_tools.sh
```

## Native SV2 Teacher Benchmark

The benchmark uses the released **multi-step ReFL 5B** checkpoint, not the
4-step DMD export. Native model code, 50-step flow DPM solver, CFG 8, flow
shift 12, motion score 20, negative prompt and Gemma CHI encoding are preserved.
All weights and upstream source revisions are pinned. No bridge, image anchor,
QuickSR, pruning or training is involved.

The matched comparison with LongSANA uses 944 literal prompts x 5 seeds,
81 frames at 16 FPS, at 832x480 and 512x288. **These are lower-resolution,
shorter-duration tests of the released 720p/8-second SV2 weights, not a
reproduction of its native 736x1280/193-frame/24-FPS profile.** Each model keeps
its own sampler; LongSANA uses four steps and motion score 10. Do not describe
this as an architecture-only or equal-compute comparison.

Benchmark generation/scoring environments live in `.envs/bench_*`, reusing
the existing LongSANA environments read-only. New dependencies are installed
only into the SV2 prefixes. The scorer preloads the same verified C++ runtime
that fixed Detectron2 for LongSANA. VBench and the scoring/aggregation helpers
are pinned/reused from that benchmark (helper source commit
`4078b38924a6c602e23ec0ed7584f343b28a1bc0`); the old repository is not edited.

**Do not pull a new commit into the checkout used by queued/running data jobs.**
Those jobs intentionally verify the commit they were submitted from. Sync a
separate benchmark checkout on Berzelius while data preparation runs:

```bash
cd /proj/cvl/users/x_fahkh2
git clone --recurse-submodules https://github.com/leduy99/SV2-Mobile-OV.git SV2-Mobile-OV-benchmark
cd SV2-Mobile-OV-benchmark
bash scripts/submit_benchmark_pair.sh
```

The shell submitter queues a one-GPU validation (two prompts, both sizes),
then the full eight-GPU job after successful validation. Every Python command,
model download and environment setup runs inside compute allocations. Full
evaluation verifies the validation's exact source, assets, runtime and sampler.
Model-load errors, incomplete clips and changed outputs invalidate scores.
Generation and individual metric scoring can resume from verified outputs.

Results are saved under `output/vbench_sv2_5b_matched_5x_v2/`:

- `result.md` and `result.json`: aggregate and all 16 dimension scores.
- `performance.json`: generation/decode timings and peak GPU allocation.
- `vs_longsana.md`: a comparison produced only after prompt/seed/frame/FPS,
  scorer-version and metric-weight equality checks against the existing report.
- `run_contract.json` and per-video receipts: exact assets, code and sampler trace.

Local checks without using a GPU:

```bash
CUDA_VISIBLE_DEVICES= .envs/bench_inference/bin/python -m unittest discover -s tests -p 'test_benchmark*.py' -v
```

The native CPU tests cover the actual 5B architecture on meta tensors, native
50-step solver calls, and strict loading/forward parity on a tiny random SV2.
They do not claim real pretrained generation; the submitted GPU validation
checks that before the full benchmark is allowed to start.

The v2 asset manifest hashes only the pinned model, VAE and Gemma inference
files. Shared-cache additions such as `README.md` and `.gitattributes` no
longer invalidate validation; weight/config/tokenizer changes still do.
The failed v1 output and its original contracts remain untouched. Resubmit
the pair for a fresh small validation before the full benchmark.

## Paper81 Evaluation on the Public Checkpoint

The previous matched-release run used CFG8, shift12, motion20 and 50 steps.
It was not the paper's 81-frame sampling configuration. Keep its scores as a
separate historical experiment, not a reproduction or proof that SV2 is weaker.

The `paper81` inference profile follows Appendix D.1 of
[SANA-Video 2.0](https://arxiv.org/html/2607.21553v1): **832x480, 81 frames,
16 FPS, 40 flow-DPM-Solver steps, CFG6, shift6, motion30, base seed0**.
It uses all 944 VBench prompts, five samples per prompt and all 16 dimensions.
Gemma CHI encoding, the upstream negative prompt and LTX decoder are retained.
There is no anchor, QuickSR, prompt-rewriting generation or model training.

```bash
mkdir -p logs
export SV2_BENCH_COMMIT="$(git rev-parse HEAD)"
sbatch scripts/vbench_sv2_paper81_1node8gpu.sbatch
```

One eight-GPU allocation first generates a two-prompt validation, then runs
the full suite only if generation, decoding and sampler traces pass. Source,
weights, tokenizer and metric assets are bound to matching smoke/full contracts.
The job requests 12 hours, not the old 72-hour default. New outputs go to
`output/vbench_sv2_paper81_public_5x_v1/`, with `result.md`, `performance.json`
and `paper_reference_comparison.md`. The 832x480 operating point is the paper
comparison; 512x288 is intentionally not mixed into this profile.

**Reproduction limits:** the public 720p ReFL checkpoint is used unchanged.
The paper states that its 81-frame checkpoint differs from the one used for
121/193 frames; identity of the public file with that 81-frame checkpoint has
not been established. The paper specifies seed0 but not the full per-video RNG
mapping; this benchmark records deterministic prompt/sample offsets from seed0.
Therefore this is a sampling-settings reproduction on the public checkpoint,
not a guaranteed reproduction of 84.30. Do not call it a paired comparison
with the old seed2026 LongSANA run. A changed run requires a fresh output.
