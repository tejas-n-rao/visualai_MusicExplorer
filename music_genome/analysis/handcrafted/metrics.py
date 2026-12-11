"""Person 2 (Aryan): ablation study of the handcrafted descriptor groups.

Question: which musical ingredient (rhythm, harmony, timbre, ...) finds same-genre songs best?
Score = genre precision@k: for every song, the share of its k nearest neighbours (itself excluded)
that have the same primary genre. Pure functions, no Streamlit, so the numbers are testable.
"""
import numpy as np

from music_genome import handcrafted as hc

UNKNOWN = "Unknown"


def primary_genres(tracks, ids):
    """First genre tag per track (FMA lists the top-level genre first)."""
    lookup = {t.track_id: t for t in tracks}
    return np.array([(lookup[i].genre_tags or (UNKNOWN,))[0] for i in ids])


def labelled(labels, min_per_genre=2):
    """Mask of tracks whose genre is known and has enough members to compare."""
    names, counts = np.unique(labels, return_counts=True)
    ok = {n for n, c in zip(names, counts) if c >= min_per_genre and n != UNKNOWN}
    return np.array([label in ok for label in labels])


def subsample(n, limit=1500, seed=42):
    # ponytail: pairwise matrices are O(n^2); a seeded 1,500-track sample keeps this ~110 MB. Chunk if exact full-corpus numbers matter.
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


def group_distance_matrices(z, scales):
    """[groups, N, N] calibrated RMS distance per group (same metric as the search)."""
    out = []
    for g in hc.GROUPS:
        x = z[:, hc.group_indices()[g]].astype(np.float64)  # float32 cancellation breaks near-zero distances
        sq = (x * x).sum(1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0) / x.shape[1]
        out.append(np.sqrt(d2) / scales[g])
    return np.stack(out)


def precision_at_k(distance, labels, k):
    """Leave-one-out share of each track's k nearest neighbours that share its genre."""
    d = distance.astype(np.float64, copy=True)
    np.fill_diagonal(d, np.inf)
    k = min(k, len(d) - 1)
    nearest = np.argpartition(d, k - 1, axis=1)[:, :k]
    return float((labels[nearest] == labels[:, None]).mean())


def chance_precision(labels):
    """Expected precision@k of a random ranking: P(random other track shares the genre)."""
    _, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    return float((counts * (counts - 1)).sum() / (n * (n - 1)))


def combine(mats, weights):
    w = np.array([weights.get(g, 0.0) for g in hc.GROUPS])
    return np.tensordot(w / w.sum(), mats, axes=1)


def ablation(mats, labels, k=10):
    """All groups together, each group alone, and the change when each group is removed."""
    together = precision_at_k(combine(mats, {g: 1 for g in hc.GROUPS}), labels, k)
    rows = [{"group": g,
             "alone": precision_at_k(mats[i], labels, k),
             "removed_change": precision_at_k(combine(mats, {h: float(h != g) for h in hc.GROUPS}), labels, k) - together}
            for i, g in enumerate(hc.GROUPS)]
    return together, rows


# ---------- comparing representations ----------

def cosine_distance(matrix):
    """1 - cosine similarity between all rows (rows need not be pre-normalised)."""
    x = np.asarray(matrix, dtype=np.float64)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.clip(1 - x @ x.T, 0, 2)


def silhouette(distance, labels):
    """Mean genre silhouette under a precomputed distance: -1..1, above 0 = genres form their own groups."""
    from sklearn.metrics import silhouette_score
    if not 2 <= len(set(labels)) < len(labels):
        return float("nan")
    d = np.array(distance, dtype=np.float64)
    np.fill_diagonal(d, 0)
    return float(silhouette_score(d, labels, metric="precomputed"))


def best_possible(labels, k):
    """Highest precision@k any ranking can reach when a genre has fewer than k other members."""
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    k = min(k, len(labels) - 1)
    return float(np.mean(np.minimum(counts[inverse] - 1, k) / k))


def cluster_agreement(distance, labels):
    """Cluster into as many groups as there are genres (average linkage), then compare with genre labels.

    ARI and AMI: 0 = no better than random grouping, 1 = clusters match genres exactly.
    """
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    d = np.array(distance, dtype=np.float64)
    np.fill_diagonal(d, 0)
    clusters = AgglomerativeClustering(n_clusters=len(set(labels)), metric="precomputed",
                                       linkage="average").fit_predict((d + d.T) / 2)
    return float(adjusted_rand_score(labels, clusters)), float(adjusted_mutual_info_score(labels, clusters))


def compare(distances, labels, k=10):
    """Same scores for every representation on the same tracks, best precision first."""
    rows = []
    for name, d in distances.items():
        ari, ami = cluster_agreement(d, labels)
        rows.append({"name": name, "precision": precision_at_k(d, labels, k), "silhouette": silhouette(d, labels),
                     "ari": ari, "ami": ami})
    return sorted(rows, key=lambda r: -r["precision"])
