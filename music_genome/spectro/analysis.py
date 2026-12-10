"""Meta-analysis metrics for the six spectrogram spaces. Pure functions; no UI, no caching.

Relevance = same top-level FMA genre (the first genre tag). Every metric reports a chance level.
"""
import numpy as np


def retrieval_metrics(matrix, labels, artists=None, k=10, block=512, offsets=None):
    """Per-query P@k, AP and chance levels; optionally exclude the query's own artist.

    With CSLS offsets the ranking uses 2*cos - offset, exactly as the apps do.

    Returns arrays of length N plus the top-k neighbour indices (self excluded).
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    labels, n = np.asarray(labels), len(matrix)
    artists = np.asarray(artists) if artists is not None else None
    precision, average, chance = np.zeros(n), np.zeros(n), np.zeros(n)
    neighbours = np.zeros((n, k), dtype=np.int64)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        scores = matrix[rows] @ matrix.T
        if offsets is not None:
            scores = 2 * scores - np.asarray(offsets, dtype=np.float32)[None, :]
        scores[np.arange(len(rows)), rows] = -np.inf  # never retrieve the query itself
        if artists is not None:
            scores[artists[rows][:, None] == artists[None, :]] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")
        for i, row in enumerate(rows):
            ranked = order[i]
            valid = np.isfinite(scores[i, ranked])
            relevant = (labels[ranked] == labels[row]) & valid
            candidates = valid.sum()
            neighbours[row] = ranked[:k]
            precision[row] = relevant[:k].mean()
            hits = np.flatnonzero(relevant)
            average[row] = np.mean((np.arange(len(hits)) + 1) / (hits + 1)) if len(hits) else 0.0
            chance[row] = relevant.sum() / max(candidates, 1)
    return {"p_at_k": precision, "ap": average, "chance": chance, "neighbours": neighbours}


def bootstrap_ci(values, resamples=1000, seed=42):
    """Mean with a percentile 95% interval over queries."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "ci95": [float(low), float(high)]}


def paired_difference(first, second, resamples=1000, seed=42):
    """Paired bootstrap of mean(first - second); 'separated' when the interval excludes 0."""
    result = bootstrap_ci(np.asarray(first) - np.asarray(second), resamples, seed)
    result["separated"] = result["ci95"][0] > 0 or result["ci95"][1] < 0
    return result


def jaccard_overlap(neighbours_a, neighbours_b):
    """Mean Jaccard similarity of two spaces' top-k neighbour sets, per query."""
    scores = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(neighbours_a, neighbours_b)]
    return np.asarray(scores)


def random_jaccard(n, k):
    """Expected Jaccard of two independent random k-subsets of n - 1 candidates."""
    overlap = k * k / (n - 1)
    return overlap / (2 * k - overlap)


def sample_pairs(n, count=200_000, seed=42):
    """Random distinct (i, j) pairs, identical for every space."""
    rng = np.random.default_rng(seed)
    first = rng.integers(0, n, size=count)
    second = (first + rng.integers(1, n, size=count)) % n
    return first, second


def pair_cosines(matrix, pairs):
    first, second = pairs
    return np.sum(matrix[first] * matrix[second], axis=1)


def hubness(neighbours, n):
    """k-occurrence: how often each track appears in others' top-k lists."""
    from scipy.stats import skew
    counts = np.bincount(np.asarray(neighbours).ravel(), minlength=n)
    return {"skewness": float(skew(counts)), "max_occurrence": int(counts.max()),
            "never_retrieved_fraction": float(np.mean(counts == 0)),
            "top1pct_share": float(np.sort(counts)[::-1][:max(1, n // 100)].sum() / counts.sum())}, counts


def per_group_mean(values, groups):
    """Mean of a per-query value within each label (e.g. P@10 per genre)."""
    groups = np.asarray(groups)
    return {str(g): float(np.mean(np.asarray(values)[groups == g])) for g in sorted(set(groups))}


# ---- robustness perturbations on a decoded 22,050 Hz waveform ------------------------

def perturb(audio, name, rate=22050, seed=0):
    """Return a transformed copy of the waveform; names encode the strength."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    audio = np.asarray(audio, dtype=np.float32)
    kind, _, value = name.partition(":")
    if kind == "pitch":
        return librosa.effects.pitch_shift(audio, sr=rate, n_steps=float(value))
    if kind == "tempo":
        return librosa.effects.time_stretch(audio, rate=float(value))
    if kind == "noise":
        power = float(np.mean(audio ** 2))
        noise = np.random.default_rng(seed).normal(0, np.sqrt(power / 10 ** (float(value) / 10)), len(audio))
        return (audio + noise).astype(np.float32)
    if kind == "lowpass":
        sos = butter(8, float(value), btype="low", fs=rate, output="sos")
        return sosfiltfilt(sos, audio).astype(np.float32)
    if kind == "gain":
        return (audio * 10 ** (float(value) / 20)).astype(np.float32)
    raise ValueError(f"Unknown perturbation: {name}")


def rank_of(matrix, query, target, offsets=None):
    """1-based rank of the target row when the corpus is ranked against a query vector."""
    scores = matrix @ query
    if offsets is not None:
        scores = 2 * scores - offsets
    return int(np.sum(scores > scores[target]) + 1)
