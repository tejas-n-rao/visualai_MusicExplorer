"""Cross-representation meta-analysis: agreement, what each space notices, and fusion.

Pure functions only (no file access, no UI). The script scripts/meta_analysis.py loads the caches,
calls these functions and writes results, figures and the report numbers.

Every space is turned into a "similarity score" where larger means more alike:
cosine for the vector spaces, minus the weighted group distance for handcrafted.
"""
import itertools
from math import factorial

import numpy as np

RRF_K = 60  # standard reciprocal rank fusion constant (Cormack et al., 2009)


# ---------- scoring ----------

def handcrafted_scores(z_rows, z_all, groups, scales, weights=None):
    """Minus Person 2's weighted calibrated group RMS distance, for a block of query rows.

    distance = sum_g w_g * sqrt(mean_j (q_j - x_j)^2 over group g) / scale_g, with w summing to 1.
    Identical to music_genome.handcrafted.weighted_rank, computed for many queries at once.
    """
    names = list(groups)
    w = np.array([1.0 if weights is None else float(weights[g]) for g in names])
    w = w / w.sum()
    total = np.zeros((len(z_rows), len(z_all)))
    for weight, g in zip(w, names):
        idx = groups[g]
        a, b = z_rows[:, idx], z_all[:, idx]
        squared = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        total += weight * np.sqrt(np.maximum(squared, 0) / len(idx)) / scales[g]
    return -total


def group_closeness(z_rows, z_all, groups, scales):
    """Minus the calibrated distance inside each handcrafted group: {group: [rows, N]}."""
    out = {}
    for g, idx in groups.items():
        a, b = z_rows[:, idx], z_all[:, idx]
        squared = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        out[g] = -np.sqrt(np.maximum(squared, 0) / len(idx)) / scales[g]
    return out


def mask_scores(scores, rows, artists=None):
    """Never retrieve the query itself; optionally never retrieve the query's own artist."""
    scores = np.array(scores, dtype=np.float64, copy=True)
    scores[np.arange(len(rows)), rows] = -np.inf
    if artists is not None:
        scores[artists[rows][:, None] == artists[None, :]] = -np.inf
    return scores


def ranks(scores):
    """1-based rank of every candidate per row (1 = most similar). Masked items rank last."""
    order = np.argsort(-scores, axis=1, kind="stable")
    out = np.empty_like(order)
    rows = np.arange(len(scores))[:, None]
    out[rows, order] = np.arange(1, scores.shape[1] + 1)[None, :]
    return out


def concatenation_scores(cosines):
    """Joining unit-length vectors side by side and taking the cosine of the long vectors.

    For unit vectors a1..am and b1..bm, cos([a1..am], [b1..bm]) = (sum_i a_i.b_i) / m,
    i.e. the plain average of the per-space cosines. Computed that way here to save memory.
    """
    return np.mean(np.stack(cosines), axis=0)


def rrf_scores(rank_list, k=RRF_K):
    """Reciprocal rank fusion: each space gives a song 1 / (k + its rank); add the points."""
    return np.sum([1.0 / (k + r) for r in rank_list], axis=0)


# ---------- retrieval quality ----------

def precision_at_k(scores, relevant, k=10):
    """Fraction of the top-k results that are relevant, per row. scores already masked."""
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    return np.take_along_axis(relevant, top, axis=1).mean(axis=1)


def average_precision(scores, relevant):
    """Average precision per row over the full ranking of eligible (finite-score) items."""
    order = np.argsort(-scores, axis=1, kind="stable")
    rel = np.take_along_axis(relevant & np.isfinite(scores), order, axis=1)
    hits = np.cumsum(rel, axis=1)
    precision = hits / np.arange(1, rel.shape[1] + 1)[None, :]
    count = rel.sum(axis=1)
    return np.where(count > 0, (precision * rel).sum(axis=1) / np.maximum(count, 1), 0.0)


def top_k(scores, k=10):
    """Indices of the k highest scores per row, best first."""
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1)


def jaccard_rows(top_a, top_b):
    """Top-k overlap per row: shared songs / songs in either list."""
    out = np.empty(len(top_a))
    for i, (a, b) in enumerate(zip(top_a, top_b)):
        a, b = set(a.tolist()), set(b.tolist())
        out[i] = len(a & b) / len(a | b)
    return out


def spearman_rows(scores_a, scores_b):
    """Spearman rank correlation per row between two score vectors over the same candidates."""
    out = np.empty(len(scores_a))
    for i in range(len(scores_a)):
        keep = np.isfinite(scores_a[i]) & np.isfinite(scores_b[i])
        ra = _rank1(scores_a[i][keep])
        rb = _rank1(scores_b[i][keep])
        out[i] = np.corrcoef(ra, rb)[0, 1]
    return out


def _rank1(values):
    """Average ranks with ties, as Spearman requires."""
    from scipy.stats import rankdata
    return rankdata(values)


# ---------- statistics ----------

def bootstrap_ci(values, resamples=1000, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "ci95": [float(low), float(high)]}


def paired_test(first, second, resamples=2000, seed=42):
    """Paired bootstrap of mean(first - second) with a two-sided bootstrap p-value."""
    diff = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"mean": float(diff.mean()), "ci95": [float(low), float(high)], "p": float(min(max(p, 1 / resamples), 1.0))}


def holm(pvalues):
    """Holm step-down adjustment; returns adjusted p-values in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, (len(p) - position) * p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def shapley(values, players):
    """Shapley value of each player for a set function given as {frozenset: value}.

    phi_i = sum over teams S without i of |S|! (n-|S|-1)! / n! * (v(S + i) - v(S)).
    The values add up to v(everyone) - v(nobody).
    """
    n = len(players)
    out = {}
    for player in players:
        others = [p for p in players if p != player]
        total = 0.0
        for size in range(n):
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            for team in itertools.combinations(others, size):
                team = frozenset(team)
                total += weight * (values[team | {player}] - values[team])
        out[player] = total
    return out


def stratified_queries(labels, count=50, seed=42):
    """Seeded query sample spread as evenly as possible across genres."""
    rng = np.random.default_rng(seed)
    genres = sorted(set(labels.tolist()))
    base, extra = divmod(count, len(genres))
    bonus = set(rng.choice(genres, size=extra, replace=False).tolist())
    chosen = []
    for g in genres:
        pool = np.flatnonzero(labels == g)
        chosen.extend(rng.choice(pool, size=base + (g in bonus), replace=False).tolist())
    return np.array(sorted(chosen))


def subsets(players):
    """Every non-empty team of players, smallest first."""
    return [frozenset(c) for size in range(1, len(players) + 1) for c in itertools.combinations(players, size)]
