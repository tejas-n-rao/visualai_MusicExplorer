"""Exact cosine retrieval in one model's feature space."""
import numpy as np


def normalise(vectors):
    """Reject unusable features before cosine scoring."""
    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(array).all() or np.any(norms < 1e-10):
        raise ValueError("Embedding contains invalid values or has zero length.")
    return array / norms


def csls_offsets(matrix, neighbours=10, block=512):
    """Each row's mean cosine to its nearest corpus neighbours (self excluded), for CSLS.

    A corpus smaller than neighbours + 1 uses every other row instead.
    """
    matrix = normalise(matrix)
    neighbours = min(int(neighbours), len(matrix) - 1)
    if neighbours < 1:
        raise ValueError("CSLS needs at least two tracks and one neighbour.")
    offsets = np.empty(len(matrix), dtype=np.float32)
    for start in range(0, len(matrix), block):
        scores = matrix[start:start + block] @ matrix.T
        scores[np.arange(len(scores)), np.arange(start, start + len(scores))] = -np.inf
        top = np.partition(scores, -neighbours, axis=1)[:, -neighbours:]
        offsets[start:start + block] = top.mean(axis=1)
    return offsets


def rank(matrix, query, track_ids, k, exclude_id=None, allowed_ids=None, offsets=None):
    """Return stable (track ID, cosine) pairs, highest similarity first.

    With per-row CSLS offsets the order follows 2*cos - offset (hub-corrected), while the
    reported score stays the raw cosine so it keeps its meaning across spaces.
    """
    matrix, query = normalise(matrix), normalise(query).reshape(-1)
    if matrix.ndim != 2 or matrix.shape != (len(track_ids), len(query)):
        raise ValueError("Query dimensions or track IDs do not match the feature cache.")
    if k < 1:
        raise ValueError("K must be positive.")
    scores = np.clip(matrix @ query, -1, 1)
    order = scores
    if offsets is not None:
        offsets = np.asarray(offsets, dtype=np.float32)
        if offsets.shape != scores.shape:
            raise ValueError("CSLS offsets do not match the feature cache.")
        order = 2 * scores - offsets
    indices = np.argsort(-order, kind="stable")
    return [(track_ids[i], float(scores[i])) for i in indices
            if track_ids[i] != exclude_id and
            (allowed_ids is None or track_ids[i] in allowed_ids)][:k]


def score_baseline(matrix, pairs=4096, seed=42):
    """Describe different-track cosines without changing retrieval scores."""
    matrix = normalise(matrix)
    if len(matrix) < 2:
        return None
    rng = np.random.default_rng(seed)
    count = min(pairs, len(matrix) * (len(matrix) - 1))
    first = rng.integers(len(matrix), size=count)
    second = (first + rng.integers(1, len(matrix), size=count)) % len(matrix)
    scores = np.sum(matrix[first] * matrix[second], axis=1)
    low, median, high = np.quantile(scores, [.05, .5, .95])
    return {"sampled_pairs": count, "seed": seed, "p05": float(low), "median": float(median),
            "p95": float(high), "mean_direction_norm": float(np.linalg.norm(matrix.mean(axis=0)))}

