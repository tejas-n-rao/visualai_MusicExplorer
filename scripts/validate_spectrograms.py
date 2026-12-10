"""Validate full-catalog spectrogram coverage, images, descriptors and query consistency."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome.dataset import load_manifest
from music_genome.similarity import rank
from music_genome.spectro import store, transforms


def validate(tracks):
    catalog = {track.track_id: track for track in tracks}
    failures = [json.loads(line) for line in (store.ROOT / "failures.jsonl").read_text().splitlines()]
    transform_failures = {row["track_id"] for row in failures if row["stage"] == "transform"}
    report = {"catalog_tracks": len(tracks), "failures": failures, "transforms": {}, "representations": {}}
    # Every source ID must have an image or an explicit transform failure.
    for name in transforms.TRANSFORMS:
        images = store.load_images(name, tracks)
        assert set(images) | transform_failures == set(catalog), name
        assert not set(images) & transform_failures, name
        for track_id, (image, seconds) in images.items():
            assert image.shape == transforms.IMAGE_SHAPE and image.dtype == np.uint8, track_id
            assert 0 < seconds <= transforms.DURATION_S, track_id
        report["transforms"][name] = {"images": len(images), "shape": list(transforms.IMAGE_SHAPE)}
    # Check each feature space separately; do not allocate an all-pairs score matrix.
    for name in store.REPRESENTATIONS:
        matrix, config = store.load_features(name, tracks)
        ids = config["track_ids"]
        transform = store.split(name)[0]
        failed_ids = transform_failures | {row["track_id"] for row in failures if row["stage"] == name}
        assert set(ids) | failed_ids == set(catalog), name
        assert set(ids) <= set(store.load_images(transform, tracks)), name
        assert np.isfinite(matrix).all() and np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5), name
        assert config["csls_offsets"].shape == (len(ids),), name
        pca_summary = None
        if store.split(name)[1] == "pca":
            model, metadata = store.load_pca(transform)
            assert metadata["retained_variance"] >= .95 - 1e-6, name
            assert set(metadata["fit_track_ids"]) == set(store.load_images(transform, tracks)), name
            assert metadata["components"] == matrix.shape[1] and metadata["input_dimensions"] == 128 * 256, name
            pca_summary = {key: metadata[key] for key in ("input_dimensions", "components", "retained_variance", "model_sha256")}
        checks = []
        for index in (0, len(ids) // 2, len(ids) - 1):
            track_id = ids[index]
            query = store.SpectrogramEncoder(name).encode_audio(catalog[track_id].audio_path)
            cosine = float(np.clip(matrix[index] @ query, -1, 1))
            assert cosine > .9999, (name, track_id, cosine)
            # Stored hub correction must match this row's nearest corpus neighbours.
            scores = matrix @ matrix[index]
            scores[index] = -np.inf
            neighbours = min(store.HUBNESS_CORRECTION["neighbours"], len(ids) - 1)
            expected = np.partition(scores, -neighbours)[-neighbours:].mean()
            assert np.isclose(config["csls_offsets"][index], expected, atol=1e-5), (name, track_id)
            ranked = rank(matrix, query, ids, len(ids), exclude_id=track_id, offsets=config["csls_offsets"])
            assert track_id not in dict(ranked) and len(ranked) == len(ids) - 1
            checks.append({"track_id": track_id, "reencoded_cosine": cosine})
        report["representations"][name] = {"tracks": len(ids), "dimensions": matrix.shape[1], "queries": checks}
        if pca_summary:
            report["representations"][name]["pca"] = pca_summary
        print(f"Validated {name}: {len(ids):,} tracks, {matrix.shape[1]:,} dimensions", flush=True)
    store.write_json(store.ROOT / "validation.json", report)
    return report


if __name__ == "__main__":
    result = validate(load_manifest())
    print(json.dumps(result, indent=2))
