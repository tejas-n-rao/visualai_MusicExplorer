"""Extract spectrogram images and reusable retrieval descriptors; resume existing images."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import psutil

from music_genome.dataset import load_manifest
from music_genome.similarity import normalise
from music_genome.spectro import descriptors, pca, store, transforms


def log_failure(rows, track_id, stage, error):
    rows.append({"track_id": track_id, "stage": stage, "error": str(error)})


def compute(path):
    """Decode once and build all three feature images."""
    began = time.perf_counter()
    try:
        images, valid_s = transforms.feature_images(path)
        return images, valid_s, time.perf_counter() - began, None
    except (ValueError, OSError, RuntimeError) as exc:
        return None, None, None, str(exc)


def prepare_images(tracks, rebuild, workers):
    """Resume image checkpoints before computing and publishing missing images."""
    journal = store.ImageJournal()
    images = {name: {} for name in transforms.TRANSFORMS}
    valid, failures, pending, timings = {}, [], [], []
    resumed, peak_rss = 0, psutil.Process().memory_info().rss

    def keep(track, cached):
        for name in transforms.TRANSFORMS:
            images[name][track.track_id] = cached[0][name]
        valid[track.track_id] = cached[1]

    for track in tracks:
        try:
            cached = None if rebuild else journal.load(track)
        except (ValueError, OSError) as exc:
            cached = None
            print(f"Ignoring bad checkpoint for {track.track_id}: {exc}", flush=True)
        if cached is None:
            pending.append(track)
        else:
            resumed += 1
            keep(track, cached)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        paths = [track.audio_path for track in pending]
        results = pool.map(compute, paths, chunksize=4) if pool else map(compute, paths)
        for index, (track, (found, seconds, elapsed, error)) in enumerate(zip(pending, results), 1):
            if error:
                log_failure(failures, track.track_id, "transform", error)
            else:
                journal.save(track, found, seconds)
                keep(track, (found, seconds))
                timings.append(elapsed)
            peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
            if len(pending) <= 50 or index % 200 == 0 or index == len(pending):
                print(f"images {index}/{len(pending)} new · {resumed} resumed · {len(failures)} failed", flush=True)
    finally:
        if pool:
            pool.shutdown()
    for name in transforms.TRANSFORMS:
        ids = [track.track_id for track in tracks if track.track_id in images[name]]
        stack = np.stack([images[name][i] for i in ids]) if ids else np.zeros((0, *transforms.IMAGE_SHAPE), np.uint8)
        store.save_transform_images(name, ids, stack, [valid[i] for i in ids], tracks)
    return images, failures, resumed, timings, peak_rss


def extract(rebuild=False, tracks=None, workers=1, descriptor_names=None, features_only=False):
    tracks = tracks if tracks is not None else load_manifest()
    names = tuple(descriptor_names or descriptors.DESCRIPTORS)
    requested = {f"{transform}_{name}" for transform in transforms.TRANSFORMS for name in names}
    start = time.perf_counter()
    if features_only:
        # New descriptors reuse existing numerical images without decoding or overwriting them.
        cached = {name: store.load_images(name, tracks) for name in transforms.TRANSFORMS}
        images = {name: {key: pair[0] for key, pair in rows.items()} for name, rows in cached.items()}
        old = store.ROOT / "failures.jsonl"
        failures = [json.loads(line) for line in old.read_text().splitlines()] if old.exists() else []
        failures = [row for row in failures if row["stage"] not in requested]
        resumed, timings, peak_rss = len(cached["stft"]), [], psutil.Process().memory_info().rss
    else:
        images, failures, resumed, timings, peak_rss = prepare_images(tracks, rebuild, workers)
    descriptor_seconds = {}
    for transform in transforms.TRANSFORMS:
        for name in names:
            representation = f"{transform}_{name}"
            began = time.perf_counter()
            ids = [track.track_id for track in tracks if track.track_id in images[transform]]
            projected = None
            if name == "pca":
                # Fit on complete, flattened reference tensors; never fit on an uploaded query.
                raw = np.empty((len(ids), np.prod(transforms.IMAGE_SHAPE)), dtype=np.float32)
                for index, track_id in enumerate(ids):
                    raw[index] = images[transform][track_id].ravel() / np.float32(255)
                print(f"Fitting {representation}: {raw.shape}", flush=True)
                model = pca.fit_reference(raw)
                store.save_pca(transform, model, tracks, ids)
                projected = pca.project(raw, model)
                del raw, model
            rows, successful = [], []
            for index, track_id in enumerate(ids):
                try:
                    vector = normalise(projected[index]) if projected is not None else descriptors.describe(images[transform][track_id], name)
                    rows.append(vector)
                    successful.append(track_id)
                except ValueError as exc:
                    log_failure(failures, track_id, representation, exc)
            if not rows:
                raise ValueError(f"No valid {representation} features.")
            store.save_features(representation, successful, np.stack(rows), tracks)
            descriptor_seconds[representation] = time.perf_counter() - began
            print(f"{representation}: {len(successful)} tracks · {rows[0].shape[0]} dimensions", flush=True)
    store.write_atomic(store.ROOT / "failures.jsonl", lambda stream: stream.write("".join(json.dumps(row) + "\n" for row in failures).encode()))
    sizes = {path.relative_to(store.ROOT).as_posix(): path.stat().st_size for path in store.ROOT.rglob("*.npy")}
    report = {"tracks": len(tracks), "failures": len(failures), "resumed_tracks": resumed,
              "elapsed_seconds": time.perf_counter() - start, "features_only": features_only,
              "image_seconds_per_new_track": float(np.mean(timings)) if timings else None,
              "descriptor_seconds": descriptor_seconds, "sampled_peak_rss_mb": peak_rss / 1024**2,
              "cache_bytes": sizes, "checkpoint_bytes": sum(path.stat().st_size for path in store.ImageJournal().root.glob("*.npz")),
              "device": "cpu", "workers": workers, "transform_config": transforms.TRANSFORM_CONFIG,
              "dependency_versions": store.dependency_versions()}
    filename = "benchmark_features_" + "_".join(names) + ".json" if features_only else "benchmark.json"
    store.write_json(store.ROOT / filename, report)
    print(json.dumps({key: value for key, value in report.items() if key not in ("transform_config", "cache_bytes")}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Recompute every image instead of resuming.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel decoding processes.")
    parser.add_argument("--descriptors", nargs="+", choices=descriptors.DESCRIPTORS, default=None)
    parser.add_argument("--features-only", action="store_true", help="Build selected descriptors from existing image caches.")
    arguments = parser.parse_args()
    extract(arguments.rebuild, workers=arguments.workers, descriptor_names=arguments.descriptors, features_only=arguments.features_only)
