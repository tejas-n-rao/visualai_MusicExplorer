"""Separate vector displacement, song identity, and genre structure."""
import json
from collections import Counter

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from music_genome import handcrafted as hc
from music_genome.atlas_sources import REPRESENTATIONS, load_representation
from music_genome.dataset import manifest_fingerprint
from music_genome.settings import CACHE
from music_genome.spectro.analysis import bootstrap_ci
from .extraction import SEED, RANGES


def distances(query, reference, scales=None):
    """Use cosine distance or the six equally weighted, calibrated handcrafted distances."""
    if scales is not None:
        return np.stack([hc.group_distances(reference, row, scales).mean(axis=1) for row in query])
    return np.maximum(0, 1 - query @ reference.T)


def off_diagonal(matrix):
    result = matrix.copy()
    np.fill_diagonal(result, np.inf)
    return result


def paired_scores(clean, changed, labels, k=10):
    """Rank the same clean gallery twice, excluding self only for neighbourhood measures."""
    n = len(labels)
    baseline = off_diagonal(clean)
    old = np.argsort(baseline, kind="stable")[:, :k]
    new = np.argsort(off_diagonal(changed), kind="stable")[:, :k]
    clean_p = (labels[old] == labels[:, None]).mean(axis=1)
    changed_p = (labels[new] == labels[:, None]).mean(axis=1)
    typical = np.median(clean[~np.eye(n, dtype=bool)].reshape(n, n-1), axis=1)
    return {"relative_drift": np.diag(changed) / np.maximum(typical, 1e-10),
            "identity": (changed.argmin(axis=1) == np.arange(n)).astype(float),
            "overlap": np.array([len(set(a) & set(b)) / k for a, b in zip(old, new)]),
            "clean_precision": clean_p, "changed_precision": changed_p,
            "precision_change": changed_p - clean_p}


def clusters(distance, count):
    """Use the same average-linkage method and number of groups in both conditions."""
    symmetric = (distance + distance.T) / 2
    np.fill_diagonal(symmetric, 0)
    return AgglomerativeClustering(n_clusters=count, metric="precomputed", linkage="average").fit_predict(symmetric)


def summarize(tracks, plan, folder):
    ids = [r["track_id"] for r in plan]
    lookup = {t.track_id: t for t in tracks}
    genres = np.array([lookup[i].genre_tags[0] for i in ids])
    kinds = np.array([r["treatment"] for r in plan])
    scales = json.loads((CACHE / "handcrafted_v1/preprocessing.json").read_text())["group_scales"]
    results, clustering, shams, examples = [], [], {}, []
    for name in REPRESENTATIONS:
        source, matrix, _ = load_representation(name, tracks)
        positions = {t.track_id: j for j, t in enumerate(source)}
        clean = matrix[[positions[i] for i in ids]]
        del matrix
        def load_rows(track_ids, suffix):
            rows = []
            for track_id in track_ids:
                with np.load(folder / (track_id + suffix + ".npz"), allow_pickle=False) as saved:
                    rows.append(saved[name])
            return np.stack(rows)
        changed = load_rows(ids, "")
        calibration = scales if name == "Handcrafted" else None
        base = distances(clean, clean, calibration)
        edits = distances(changed, clean, calibration)
        scores = paired_scores(base, edits, genres)
        for kind in ["All", *RANGES]:
            mask = np.ones(len(ids), dtype=bool) if kind == "All" else kinds == kind
            row = {"space": name, "edit": kind, "songs": int(mask.sum())}
            row.update({key: float(np.mean(values[mask])) for key, values in scores.items()})
            row["change_ci95"] = bootstrap_ci(scores["precision_change"][mask])["ci95"]
            results.append(row)
            if kind != "All":
                # Show the largest relative movement in this treatment, with its actual nearest match.
                candidates = np.flatnonzero(mask)
                i = candidates[np.argmax(scores["relative_drift"][candidates])]
                nearest = lookup[ids[edits[i].argmin()]]
                original = lookup[ids[i]]
                examples.append({"space": name, "Edit": kind, "Song": original.label,
                                 "Track ID": original.track_id, "Genre": genres[i],
                                 "Closest clean song": nearest.label, "Closest clean ID": nearest.track_id,
                                 "Relative drift": float(scores["relative_drift"][i]),
                                 "Edit strength": plan[i]["value"]})
        before = clusters(base, len(set(genres)))
        after = clusters(distances(changed, changed, calibration), len(set(genres)))
        clustering.append({"space": name, "clean_ari": adjusted_rand_score(genres, before),
                           "edited_ari": adjusted_rand_score(genres, after),
                           "partition_agreement": adjusted_rand_score(before, after),
                           "largest_clean_cluster": int(np.bincount(before).max()),
                           "largest_edited_cluster": int(np.bincount(after).max())})
        sham = distances(load_rows(ids[:5], "_sham"), clean, calibration)
        different = ~np.eye(len(ids), dtype=bool)
        typical = np.median(base[different].reshape(len(ids), -1)[:5], axis=1)
        shams[name] = float(np.mean(np.diag(sham) / np.maximum(typical, 1e-10)))
    counts = Counter(genres.tolist())
    return {"seed": SEED, "manifest": manifest_fingerprint(tracks), "genre_counts": counts,
            "chance_precision": sum(n*(n-1) for n in counts.values())/(len(ids)*(len(ids)-1)),
            "sample": [{**r, "genre": g} for r, g in zip(plan, genres)],
            "examples": examples, "paired": results, "clusters": clustering, "sham_relative_drift": shams}
