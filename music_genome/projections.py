"""Versioned 2D layouts; querying keeps using the original representation."""
import hashlib
import json
import time
from importlib.metadata import version

import numpy as np

from .dataset import manifest_fingerprint
from .settings import CACHE
from .atlas_sources import REPRESENTATIONS


def projection_spec(tracks, matrix, config, method, seed=42, neighbors=15, min_dist=.1, perplexity=30):
    """Tie coordinates to exact vectors, IDs, algorithm settings and dependencies."""
    if config.get("model") not in REPRESENTATIONS or method not in ("UMAP", "t-SNE"):
        raise ValueError("Choose UMAP or t-SNE for a registered Atlas representation.")
    if len(tracks) < 4 or matrix.ndim != 2 or matrix.shape[0] != len(tracks) or not np.isfinite(matrix).all():
        raise ValueError("A projection needs at least four aligned, finite feature rows.")
    params = {"neighbors": min(int(neighbors), len(tracks) - 1), "min_dist": float(min_dist)} if method == "UMAP" else {
        "perplexity": min(float(perplexity), (len(tracks) - 1) / 3), "max_iter": 1000}
    if method == "UMAP" and (params["neighbors"] < 2 or not 0 <= min_dist <= 1):
        raise ValueError("Use at least two UMAP neighbors and a minimum distance between 0 and 1.")
    if method == "t-SNE" and params["perplexity"] <= 0:
        raise ValueError("t-SNE perplexity must be positive.")
    spec = {"schema": 1, "model": config["model"], "checkpoint": config["checkpoint"], "revision": config["revision"],
            "manifest_sha256": manifest_fingerprint(tracks),
            "vectors_sha256": hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest(),
            "method": method, "metric": config.get("projection_metric", "cosine"), "seed": int(seed), "parameters": params,
            "dependencies": {name: version(name) for name in
                ("numpy", "scikit-learn", "umap-learn")}}
    if "representation_config" in config:
        spec["representation_config"] = config["representation_config"]
    return spec


def projection_path(spec, directory=None):
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
    return (directory or CACHE / "projections") / f"{spec['model'].lower()}_{spec['method'].lower().replace('-', '')}_{key}.npz"


def load_projection(path, tracks, spec):
    """Reject stale layouts and align coordinates by stable ID."""
    with np.load(path, allow_pickle=False) as data:
        ids, xy = data["track_ids"].tolist(), data["xy"]
        saved = json.loads(str(data["config"]))
    expected = [track.track_id for track in tracks]
    if saved != spec or len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError("Projection identity or settings changed. Recompute this layout.")
    if xy.shape != (len(ids), 2) or not np.isfinite(xy).all():
        raise ValueError("Projection contains invalid coordinates.")
    lookup = {track_id: i for i, track_id in enumerate(ids)}
    return xy[[lookup[track_id] for track_id in expected]]


def compute_projection(tracks, matrix, spec, directory=None):
    """Compute once and publish a complete coordinate cache atomically."""
    path = projection_path(spec, directory)
    if path.exists():
        return load_projection(path, tracks, spec)
    start = time.perf_counter()
    if spec["method"] == "UMAP":
        from umap import UMAP
        reducer = UMAP(n_components=2, metric=spec["metric"], random_state=spec["seed"], n_jobs=1,
                       n_neighbors=spec["parameters"]["neighbors"], min_dist=spec["parameters"]["min_dist"],
                       n_epochs=300, low_memory=True, compatibility_layout=True)
    else:
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, metric=spec["metric"], random_state=spec["seed"], init="pca",
                       perplexity=spec["parameters"]["perplexity"], max_iter=spec["parameters"]["max_iter"],
                       learning_rate="auto", method="barnes_hut", n_jobs=4)
    xy = np.asarray(reducer.fit_transform(np.array(matrix, dtype=np.float32, copy=True)), dtype=np.float32)
    if xy.shape != (len(tracks), 2) or not np.isfinite(xy).all():
        raise ValueError("Projection failed to produce finite 2D coordinates.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, track_ids=[track.track_id for track in tracks], xy=xy,
                            config=json.dumps(spec), elapsed_seconds=time.perf_counter() - start)
    temporary.replace(path)
    return xy
