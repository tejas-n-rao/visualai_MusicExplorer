"""Bounded-memory diagnostics on original CLAP/MERT vectors, never plotting coordinates."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit


def labels_for(tracks):
    return np.array([(track.genre_tags or ("Unknown",))[0] for track in tracks])


def geometry(matrix, seed=42):
    """Measure common direction, sampled pair cosines and centred covariance spectrum."""
    rng = np.random.default_rng(seed)
    a = rng.integers(len(matrix), size=20000)
    b = (a + rng.integers(1, len(matrix), size=len(a))) % len(matrix)
    cosine = (matrix[a] * matrix[b]).sum(1)
    sample = matrix[np.sort(rng.choice(len(matrix), min(1500, len(matrix)), replace=False))].astype(float)
    values = np.linalg.svd(sample - sample.mean(0), compute_uv=False) ** 2
    probability = values / max(values.sum(), 1e-12)
    effective = float(np.exp(-np.sum(probability * np.log(np.maximum(probability, 1e-15)))))
    mean = matrix.mean(0)
    return {"tracks": len(matrix), "dimensions": matrix.shape[1], "mean_direction_norm": float(np.linalg.norm(mean)),
            "max_norm_error": float(np.max(np.abs(np.linalg.norm(matrix, axis=1) - 1))),
            "pair_quantiles": dict(zip(["p05", "median", "p95"], map(float, np.quantile(cosine, [.05, .5, .95])))),
            "pair_histogram": np.histogram(cosine, bins=np.linspace(-1, 1, 41))[0].tolist(),
            "spectrum_sample": len(sample), "effective_rank": effective,
            "variance_ratios": probability[:100].tolist(), "dimension_std": matrix.std(0).tolist()}


def neighbourhoods(matrix, tracks, k=10):
    """Exact full-corpus top-k in blocks; self and same-artist exclusion are separate tests."""
    labels = labels_for(tracks)
    artists = np.array([t.artist.strip().casefold() for t in tracks])
    k = min(k, len(matrix) - 1)
    neighbours, scores, cross_artist = [], [], []
    for start in range(0, len(matrix), 128):
        stop = min(start + 128, len(matrix))
        cosine = matrix[start:stop] @ matrix.T
        cosine[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        order = np.argsort(-cosine, axis=1, kind="stable")[:, :k]
        neighbours.extend(order.tolist())
        scores.extend(np.take_along_axis(cosine, order, axis=1).mean(1).tolist())
        for row, index in enumerate(range(start, stop)):
            if artists[index]:
                cosine[row, artists == artists[index]] = -np.inf
        other = np.argsort(-cosine, axis=1, kind="stable")[:, :k]
        valid = np.isfinite(np.take_along_axis(cosine, other, axis=1)) & (labels[other] != "Unknown")
        correct = (labels[other] == labels[start:stop, None]) & valid
        cross_artist.extend(np.divide(correct.sum(1), valid.sum(1), out=np.full(stop-start, np.nan), where=valid.sum(1)>0).tolist())
    neighbours = np.asarray(neighbours)
    precision = (labels[neighbours] == labels[:, None]).mean(1)
    known = labels != "Unknown"
    genres = sorted(set(labels[known]))
    per_genre = {g: float(precision[labels == g].mean()) for g in genres}
    occurrences = np.bincount(neighbours.ravel(), minlength=len(matrix))
    _, counts = np.unique(labels[known], return_counts=True)
    chance = float(np.sum(counts * (counts - 1)) / (known.sum() * (len(labels) - 1)))
    return {"k": k, "macro_precision": float(np.mean(list(per_genre.values()))),
            "micro_precision": float(precision[known].mean()), "chance_micro": chance,
            "per_genre": per_genre, "different_artist_precision": float(np.nanmean(np.array(cross_artist)[known])),
            "never_retrieved_fraction": float(np.mean(occurrences == 0)),
            "hub_p95": float(np.quantile(occurrences, .95)), "hub_max": int(occurrences.max()),
            "top_hubs": [{"track_id": tracks[i].track_id, "title": tracks[i].label, "count": int(occurrences[i])}
                         for i in np.argsort(-occurrences)[:15]], "mean_neighbour_cosine": float(np.mean(scores))}, neighbours


def artist_probe(matrix, tracks):
    """A fixed artist-disjoint split tests genre prediction beyond artist memorisation."""
    labels = labels_for(tracks)
    keep = np.where(labels != "Unknown")[0]
    groups = np.array([t.artist.strip().casefold() or t.track_id for t in tracks])[keep]
    if len(set(groups)) < 3 or len(set(labels[keep])) < 2:
        return {"unavailable": "Not enough known genres and distinct artists."}
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42).split(matrix[keep], labels[keep], groups))
    if len(set(labels[keep][train])) < 2:
        return {"unavailable": "Training split contains only one genre."}
    clf = LogisticRegression(C=1, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(matrix[keep][train], labels[keep][train])
    predicted = clf.predict(matrix[keep][test])
    names = sorted(set(labels[keep]))
    return {"train_tracks": len(train), "test_tracks": len(test),
            "artist_overlap": len(set(groups[train]) & set(groups[test])),
            "balanced_accuracy": float(balanced_accuracy_score(labels[keep][test], predicted)),
            "macro_f1": float(f1_score(labels[keep][test], predicted, labels=names, average="macro", zero_division=0)),
            "genres": names, "confusion": confusion_matrix(labels[keep][test], predicted, labels=names).tolist(),
            "missing_training_genres": sorted(set(names) - set(clf.classes_))}
