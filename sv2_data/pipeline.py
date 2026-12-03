"""Phase-sharded preparation; only finalization exports latent-cache manifests."""

from __future__ import annotations
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import chain
import hashlib
import json
from pathlib import Path
import signal
import time
import zipfile

from .common import (
    SHARDS,
    Results,
    atomic_json,
    completed_rows,
    contract,
    digest,
    file_sha,
    lock,
    media_bytes,
    records,
    result_path,
    source_roots,
)


def pixel_sha(frames):
    h = hashlib.sha256()
    for image in frames:
        h.update(str(image.size).encode())
        h.update(image.tobytes())
    return h.hexdigest()


def load_view(value, sources):
    import io
    from PIL import Image
    from .views import apply_spatial, decode_selected

    payload = media_bytes(sources, value["record"]["target"])
    spec = value["transform"]
    if spec["temporal"] is not None:
        frames = decode_selected(payload, spec["temporal"], spec["spatial"])
    else:
        with Image.open(io.BytesIO(payload)) as image:
            frames = [apply_spatial(image.convert("RGB"), spec["spatial"])]
    if pixel_sha(frames) != value["pixel_sha256"]:
        raise ValueError("Quality/caption/cache workers produced different pixels")
    return frames


def quality_view(item, sources, policy):
    from .views import (
        RejectedSample,
        cheap_rejections,
        make_view,
        quality_stats,
        subset_frames,
    )

    value = dict(item)
    try:
        spec, frames = make_view(
            item["record"],
            media_bytes(sources, item["record"]["target"]),
            policy,
            item["split"],
        )
        stats = quality_stats(subset_frames(frames, policy["quality_frames"]))
        reasons = cheap_rejections(stats, policy)
        value.update(
            transform=spec,
            cheap_quality=stats,
            pixel_sha256=pixel_sha(frames),
            reasons=reasons,
        )
        return value, frames
    except RejectedSample as exc:
        value.update(status="rejected", reasons=[str(exc)])
        return value, None


def prefetched(iterator, operation):
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue = deque()
        for _ in range(2):
            item = next(iterator, None)
            if item is not None:
                queue.append((item, pool.submit(operation, item)))
        while queue:
            item, future = queue.popleft()
            result = future.result()
            nxt = next(iterator, None)
            if nxt is not None:
                queue.append((nxt, pool.submit(operation, nxt)))
            yield item, result


def prepared_batches(iterator, phase, image_batch_size=2):
    batch = []
    for item, prepared in iterator:
        if phase == "caption" and item["record"]["task"] == "t2i":
            batch.append((item, prepared))
            if len(batch) == image_batch_size:
                yield batch
                batch = []
        else:
            if batch:
                yield batch
                batch = []
            yield [(item, prepared)]
    if batch:
        yield batch


def caption_stream(iterator, policy, get_model):
    iterator = iter(iterator)
    first = next(iterator, None)
    if first is None:
        return
    size = getattr(get_model(), "image_batch_size", 2)
    for batch in prepared_batches(chain([first], iterator), "caption", size):
        annotations = (
            get_model().caption_images([frames[0] for _, frames in batch], policy)
            if len(batch) > 1
            else [None]
        )
        if len(annotations) != len(batch):
            raise ValueError("Caption batch lost rows")
        for (item, frames), annotation in zip(batch, annotations):
            yield item, (frames, annotation)


def audited_view(output, shard, result, frames):
    from PIL import Image, ImageOps
    from .views import subset_frames

    folder = Path(output) / "audit" / f"caption_{shard:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    key = digest(result["record"]["sample_id"])[:16]
    picked = subset_frames(frames, 9)
    sheet = Image.new("RGB", (3 * 256, ((len(picked) + 2) // 3) * 160), (25, 25, 25))
    for i, frame in enumerate(picked):
        thumb = ImageOps.contain(frame, (256, 160))
        sheet.paste(thumb, ((i % 3) * 256, (i // 3) * 160))
    sheet.save(folder / f"{key}.jpg", quality=92)
    atomic_json(
        folder / f"{key}.json",
        dict(
            sample_id=result["record"]["sample_id"],
            status=result["status"],
            source_prompt_for_audit=result["record"]["prompt"],
            annotation=result.get("annotation"),
            transform=result["transform"],
            pixel_sha256=result["pixel_sha256"],
        ),
    )


class CacheWriter:
    def __init__(self, output, shard, store, budget_gib):
        self.output, self.store = Path(output), store
        self.folder = self.output / "cache" / f"shard_{shard:02d}"
        self.folder.mkdir(parents=True, exist_ok=True)
        names = {
            json.loads(row[0])["cache"]["shard"]
            for row in store.db.execute(
                "SELECT payload FROM results WHERE status='accepted'"
            )
        }
        for path in self.folder.glob("*.part"):
            path.unlink()
        for path in self.folder.glob("*.zip"):
            if str(path.relative_to(self.output)) not in names:
                path.unlink()  # Unindexed output of this shard's interrupted transaction.
        self.used = sum((self.output / name).stat().st_size for name in names)
        self.number = len(names)
        self.limit = int(max(0, budget_gib - 8) * 1024**3 / SHARDS)

    def write(self, items):
        if not items:
            return
        target = self.folder / f"block_{self.number:06d}.zip"
        temp = target.with_suffix(".part")
        if target.exists():
            raise ValueError("Refusing to overwrite a committed cache shard")
        try:
            with zipfile.ZipFile(
                temp, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as archive:
                for value, payload in items:
                    member = digest(value["record"]["sample_id"]) + ".npz"
                    archive.writestr(member, payload)
                    value["cache"] = dict(
                        shard=str(target.relative_to(self.output)),
                        member=member,
                        sha256=hashlib.sha256(payload).hexdigest(),
                        bytes=len(payload),
                    )
            size = temp.stat().st_size
            if self.used + size > self.limit:
                raise RuntimeError(
                    "Cache budget reached; increase runtime budget or choose a smaller release, then resume"
                )
            temp.replace(target)
            for value, _ in items:
                self.store.write(value)
            self.store.db.commit()
            self.store.pending = 0
            self.used += size
            self.number += 1
        finally:
            temp.unlink(missing_ok=True)


def run_worker(args):
    import importlib.metadata as metadata
    import torch
    from .views import CaptionOutputError, fraction

    if not torch.cuda.is_available():
        raise RuntimeError("Data workers must run in a GPU allocation")
    torch.set_num_threads(2)
    value = contract(args.output)
    policy = value["policy"]
    sha = digest(value)
    sources = source_roots(args.output)
    from .assets import read_assets

    assets = read_assets(args.output)
    stop = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    model = None

    def get_model():
        nonlocal model
        if model is None:
            if args.phase == "quality":
                from .quality import QualityModels

                model = QualityModels(args.vbench_cache, args.vbench_repo)
                with lock(args.output / ".quality_model.lock", blocking=True):
                    provenance = args.output / "quality_model_provenance.json"
                    info = getattr(model, "provenance", {})
                    if (
                        provenance.exists()
                        and json.loads(provenance.read_text()) != info
                    ):
                        raise ValueError("Quality model weights/code changed")
                    atomic_json(provenance, info)
            elif args.phase == "caption":
                from .models import CaptionModels

                model = CaptionModels(assets)
            else:
                from .models import CacheModels

                model = CacheModels(assets)
        return model

    runtime = {k: metadata.version(k) for k in ("torch", "av", "Pillow", "numpy")}
    for package in (
        ("pyiqa", "scenedetect")
        if args.phase == "quality"
        else ("transformers",)
        if args.phase == "caption"
        else ("transformers", "diffusers", "accelerate")
    ):
        runtime[package] = metadata.version(package)
    with lock(args.output / f".{args.phase}_runtime.lock", blocking=True):
        path = args.output / f"{args.phase}_runtime.json"
        if path.exists() and json.loads(path.read_text()) != runtime:
            raise ValueError("Worker environment changed during preparation")
        atomic_json(path, runtime)
    for shard in range(args.rank, SHARDS, args.workers):
        plan_name = f"shard_{shard:02d}.jsonl"
        plan_receipt = json.loads((args.output / "plan_complete.json").read_text())
        if (
            file_sha(args.output / "plan" / plan_name)
            != plan_receipt["shards_sha256"][plan_name]
        ):
            raise ValueError("Worker plan changed after publication")
        path = result_path(args.output, args.phase, shard)
        marker = path.with_suffix(".complete.json")
        if marker.exists():
            receipt = json.loads(marker.read_text())
            if receipt["contract_sha256"] != sha or receipt["sha256"] != file_sha(path):
                raise ValueError("Completed results changed")
            continue
        with lock(path.with_suffix(".lock")):
            store = Results(path, sha)
            writer = (
                CacheWriter(args.output, shard, store, args.cache_budget_gib)
                if args.phase == "cache"
                else None
            )
            batch = []
            seen = 0
            try:
                iterator = (
                    records(args.output / "plan" / f"shard_{shard:02d}.jsonl")
                    if args.phase == "quality"
                    else completed_rows(
                        args.output,
                        "quality" if args.phase == "caption" else "caption",
                        shard,
                        sha,
                    )
                )
                iterator = (
                    x
                    for x in iterator
                    if (args.phase == "quality" or x["status"] == "accepted")
                    and not store.done(x["record"]["sample_id"])
                )
                operation = (
                    (lambda x: quality_view(x, sources, policy))
                    if args.phase == "quality"
                    else (lambda x: load_view(x, sources))
                )
                ready = prefetched(iter(iterator), operation)
                if args.phase == "caption":
                    ready = caption_stream(ready, policy, get_model)
                for item, prepared in ready:
                    if stop[0] or (args.stop_at and time.time() >= args.stop_at):
                        if writer:
                            writer.write(batch)
                            batch = []
                        return 75
                    model = get_model()
                    started = time.monotonic()
                    result = dict(item)
                    try:
                        if args.phase == "quality":
                            result, frames = prepared
                            if frames is not None and not result["reasons"]:
                                scores = model.score(frames, policy)
                                result["quality"] = scores
                                for key, threshold, lower in (
                                    ("musiq_mean", policy["min_musiq"], True),
                                    ("aesthetic_mean", policy["min_aesthetic"], True),
                                    (
                                        "motion_mean_pixels",
                                        policy["max_motion_pixels"],
                                        False,
                                    ),
                                ):
                                    if (
                                        threshold is not None
                                        and scores[key] is not None
                                        and (
                                            scores[key] < threshold
                                            if lower
                                            else scores[key] > threshold
                                        )
                                    ):
                                        result["reasons"].append(
                                            key + "_outside_policy"
                                        )
                            result["status"] = (
                                "rejected" if result["reasons"] else "accepted"
                            )
                        elif args.phase == "caption":
                            frames, annotation = prepared
                            if isinstance(annotation, CaptionOutputError):
                                raise annotation
                            if annotation is None:
                                annotation = model.caption(frames, policy)
                            result.update(
                                annotation=annotation,
                                status="accepted"
                                if annotation["accepted"]
                                else "rejected",
                            )
                            if annotation["accepted"]:
                                short = (
                                    fraction(
                                        item["record"]["sample_id"],
                                        policy["seed"],
                                        "caption",
                                    )
                                    < policy["short_caption_fraction"]
                                )
                                result["caption"] = annotation[
                                    "caption_short" if short else "caption_long"
                                ]
                                result["caption_length"] = "short" if short else "long"
                        else:
                            payload, info = model.encode(
                                prepared,
                                item["caption"],
                                policy,
                                preview_dir=args.output
                                / "audit"
                                / f"cache_{shard:02d}",
                                key=digest(item["record"]["sample_id"])[:16],
                            )
                            result.update(cache_info=info, status="accepted")
                            batch.append((result, payload))
                    except CaptionOutputError as exc:
                        result.update(
                            status="quarantined", caption_attempts=exc.caption_attempts
                        )
                    except Exception as exc:
                        result.update(
                            status="error", error=f"{type(exc).__name__}: {exc}"
                        )
                        store.write(result, commit=True)
                        raise
                    result["processing_seconds"] = time.monotonic() - started
                    if args.phase == "caption" and (
                        seen < 2
                        or fraction(
                            item["record"]["sample_id"], policy["seed"], "audit"
                        )
                        < 0.001
                    ):
                        audited_view(args.output, shard, result, prepared[0])
                    if writer:
                        if len(batch) >= policy["cache_items_per_shard"]:
                            writer.write(batch)
                            batch = []
                    else:
                        store.write(result)
                    seen += 1
                    if seen % 25 == 0:
                        print(
                            json.dumps(
                                dict(
                                    phase=args.phase,
                                    rank=args.rank,
                                    shard=shard,
                                    processed=seen,
                                )
                            ),
                            flush=True,
                        )
                if writer:
                    writer.write(batch)
            finally:
                store.close()
            atomic_json(marker, dict(sha256=file_sha(path), contract_sha256=sha))
    return 0


def finalize(output):
    output = Path(output)
    cfg = contract(output)
    sha = digest(cfg)
    counts, rejected, metrics = Counter(), Counter(), {}
    caption_total, quarantine, quality_total, quality_accepted, caption_accepted = (
        0,
        0,
        0,
        0,
        0,
    )
    for shard in range(SHARDS):
        for row in completed_rows(output, "quality", shard, sha):
            quality_total += 1
            quality_accepted += row["status"] == "accepted"
            if row["status"] != "accepted":
                rejected.update(row.get("reasons", ["quality"]))
            for key in ("musiq_mean", "aesthetic_mean", "motion_mean_pixels"):
                score = row.get("quality", {}).get(key)
                if score is not None:
                    # Small scalar arrays, not full per-sample receipt dictionaries.
                    metrics.setdefault(key, []).append(score)
        for row in completed_rows(output, "caption", shard, sha):
            caption_total += 1
            quarantine += row["status"] == "quarantined"
            caption_accepted += row["status"] == "accepted"
    if caption_total != quality_accepted:
        raise ValueError("Caption coverage differs from quality survivors")
    if (
        caption_total == 0
        or quarantine / caption_total
        > cfg["policy"]["max_caption_schema_failure_fraction"]
    ):
        raise ValueError(
            "Too many quarantined Qwen responses; inspect errors before publishing"
        )
    plan = json.loads((output / "plan_complete.json").read_text())
    if quality_total != sum(plan["counts"].values()):
        raise ValueError("Quality coverage differs from plan")
    cache_bytes = 0
    cache_by_task = Counter()
    with lock(output / ".finalize.lock"), ExitStack() as stack:
        writers = {}
        for split in ("train", "validation"):
            (output / split).mkdir(exist_ok=True)
            for task in ("t2i", "t2v"):
                writers[split, task] = stack.enter_context(
                    (output / split / f"{task}.jsonl.tmp").open("w")
                )
        for shard in range(SHARDS):
            for row in completed_rows(output, "cache", shard, sha):
                record = row["record"]
                split, task = row["split"], record["task"]
                p = output / row["cache"]["shard"]
                if not p.is_file():
                    raise ValueError("Missing cache archive")
                item = dict(
                    sample_id=record["sample_id"],
                    task=task,
                    split=split,
                    target=record["target"],
                    prompt=row["caption"],
                    caption_length=row["caption_length"],
                    caption_short=row["annotation"]["caption_short"],
                    caption_long=row["annotation"]["caption_long"],
                    transform=row["transform"],
                    pixel_sha256=row["pixel_sha256"],
                    cache=row["cache"],
                    cache_info=row["cache_info"],
                    format="sv2_cached_sample_v1",
                )
                writers[split, task].write(json.dumps(item, allow_nan=False) + "\n")
                counts[f"{split}.{task}"] += 1
                cache_bytes += row["cache"]["bytes"]
                cache_by_task[task] += row["cache"]["bytes"]
        if any(
            counts[f"{s}.{t}"] == 0
            for s in ("train", "validation")
            for t in ("t2i", "t2v")
        ):
            raise ValueError("Empty image/video split after filtering")
        if sum(counts.values()) != caption_accepted:
            raise ValueError("Cache coverage differs from caption survivors")
        for writer in writers.values():
            writer.flush()
    artifacts = {}
    for split in ("train", "validation"):
        for task in ("t2i", "t2v"):
            path = output / split / f"{task}.jsonl"
            path.with_suffix(".jsonl.tmp").replace(path)
            artifacts[f"{split}.{task}"] = dict(
                path=str(path.relative_to(output)), sha256=file_sha(path)
            )
    for key, values in metrics.items():
        values.sort()
        metrics[key] = {
            name: values[round((len(values) - 1) * q)]
            for name, q in (("p01", 0.01), ("median", 0.5), ("p99", 0.99))
        }
    summary = dict(
        format="sv2_cached_release_v1",
        status="cache_complete_pending_human_review",
        counts=dict(counts),
        rejected=dict(rejected),
        metrics=metrics,
        manifests=artifacts,
        cache_gib=cache_bytes / 1024**3,
        quarantined_captions=quarantine,
        caption_samples=caption_total,
        cache_bytes_by_task=dict(cache_by_task),
        input_counts=plan["counts"],
        contract_sha256=sha,
        preview_only=cfg["preview_only"],
        training_ready=False,
        quality_claim="none; inspect exact crops, reconstructions, score distributions and captions",
        vae="LTX-2.3 causal encoder, posterior.mode; native latent normalization",
        condition="native Gemma raw hidden states; native CHI; padding removed, no y_norm pre-applied",
    )
    atomic_json(output / "data_summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase",
        choices=("plan", "quality", "caption", "cache", "finalize"),
        required=True,
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--policy", type=Path, default=Path("configs/prepare_480p81f.json"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--stop-at", type=float, default=0)
    p.add_argument("--cache-budget-gib", type=float, default=600)
    p.add_argument("--vbench-cache", type=Path)
    p.add_argument("--vbench-repo", type=Path)
    args = p.parse_args()
    if args.phase == "plan":
        from .plan import build

        build(
            args.input,
            args.output,
            json.loads(args.policy.read_text()),
            limit=args.limit,
        )
    elif args.phase == "finalize":
        finalize(args.output)
    else:
        if not 0 <= args.rank < args.workers or args.workers > SHARDS:
            p.error("Invalid worker partition")
        raise SystemExit(run_worker(args))


if __name__ == "__main__":
    main()
