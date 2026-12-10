"""Person 3 meta-analysis of the six spectrogram spaces (reads caches; never re-extracts the corpus).

  python scripts/fma.py spectro-analysis                 # retrieval, agreement, structure, hubness
  python scripts/fma.py spectro-analysis --robustness 200  # plus perturbation robustness on 200 queries

Writes CACHE/spectrogram/analysis/{results.json, per_query.npz, robustness.json} and figures to --figures.
"""
import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome.audio import load_audio  # noqa: E402
from music_genome.dataset import load_manifest  # noqa: E402
from music_genome.spectro import analysis, descriptors, store, transforms  # noqa: E402

PERTURBATIONS = ["none", "gain:-12", "noise:20", "noise:10", "lowpass:2000",
                 "pitch:-2", "pitch:2", "tempo:0.9", "tempo:1.1"]
PERTURBATION_LABELS = {"none": "unchanged", "gain:-12": "gain -12 dB", "noise:20": "noise 20 dB SNR",
                       "noise:10": "noise 10 dB SNR", "lowpass:2000": "low-pass 2 kHz",
                       "pitch:-2": "pitch -2 st", "pitch:2": "pitch +2 st",
                       "tempo:0.9": "tempo x0.9", "tempo:1.1": "tempo x1.1"}
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


# ---- data ---------------------------------------------------------------------------------

def common_spaces(tracks):
    """Load all six spaces restricted to the IDs every space holds, in manifest order."""
    loaded = {rep: store.load_features(rep, tracks) for rep in store.REPRESENTATIONS}
    shared = set.intersection(*(set(config["track_ids"]) for _, config in loaded.values()))
    ids = [t.track_id for t in tracks if t.track_id in shared]
    spaces, offsets = {}, {}
    for rep, (matrix, config) in loaded.items():
        row = {track_id: i for i, track_id in enumerate(config["track_ids"])}
        rows = [row[i] for i in ids]
        spaces[rep], offsets[rep] = matrix[rows], config["csls_offsets"][rows]
    return ids, spaces, offsets


def describe_corpus(tracks, ids):
    lookup = {t.track_id: t for t in tracks}
    genres = [lookup[i].genre_tags[0] for i in ids]
    artists = [lookup[i].artist for i in ids]
    per_artist = np.bincount(np.unique(artists, return_inverse=True)[1])
    return {"tracks": len(ids), "manifest_tracks": len(tracks),
            "genres": {g: genres.count(g) for g in sorted(set(genres))},
            "artists": int(len(per_artist)), "tracks_per_artist_median": float(np.median(per_artist)),
            "tracks_per_artist_max": int(per_artist.max()),
            "tracks_sharing_artist_fraction": float(np.mean(per_artist[np.unique(artists, return_inverse=True)[1]] > 1))}


# ---- core analyses --------------------------------------------------------------------------

def run_core(tracks, out, k=10):
    started = time.perf_counter()
    ids, spaces, offsets = common_spaces(tracks)
    lookup = {t.track_id: t for t in tracks}
    labels = np.array([lookup[i].genre_tags[0] for i in ids])
    artists = np.array([lookup[i].artist for i in ids])
    results = {"corpus": describe_corpus(tracks, ids), "k": k, "relevance": "same top-level genre",
               "spaces": {}, "pairwise": {}}
    per_query, neighbours = {}, {}
    for rep, matrix in spaces.items():
        plain = analysis.retrieval_metrics(matrix, labels, None, k)
        filtered = analysis.retrieval_metrics(matrix, labels, artists, k)
        neighbours[rep] = plain["neighbours"]
        per_query[f"{rep}_p_at_k"], per_query[f"{rep}_ap"] = filtered["p_at_k"], filtered["ap"]
        hub, _ = analysis.hubness(plain["neighbours"], len(ids))
        from sklearn.metrics import silhouette_score
        results["spaces"][rep] = {
            "label": store.label(rep), "dimensions": int(matrix.shape[1]),
            "artist_filtered": {"p_at_k": analysis.bootstrap_ci(filtered["p_at_k"]),
                                "map": analysis.bootstrap_ci(filtered["ap"]),
                                "chance": float(filtered["chance"].mean()),
                                "p_at_k_by_genre": analysis.per_group_mean(filtered["p_at_k"], labels)},
            "unfiltered": {"p_at_k": analysis.bootstrap_ci(plain["p_at_k"]),
                           "map": analysis.bootstrap_ci(plain["ap"]), "chance": float(plain["chance"].mean())},
            "silhouette_genre_cosine": float(silhouette_score(matrix, labels, metric="cosine")),
            "hubness": hub,
            "different_track_cosine": dict(zip(["p05", "median", "p95"], map(float, np.quantile(
                analysis.pair_cosines(matrix, analysis.sample_pairs(len(ids), 20_000)), [.05, .5, .95])))),
        }
        # The apps rank with CSLS; measure what that changes against the raw cosine above.
        csls_plain = analysis.retrieval_metrics(matrix, labels, None, k, offsets=offsets[rep])
        csls_filtered = analysis.retrieval_metrics(matrix, labels, artists, k, offsets=offsets[rep])
        results["spaces"][rep]["csls"] = {
            "correction": store.HUBNESS_CORRECTION,
            "artist_filtered": {"p_at_k": analysis.bootstrap_ci(csls_filtered["p_at_k"]),
                                "map": analysis.bootstrap_ci(csls_filtered["ap"])},
            "unfiltered": {"p_at_k": analysis.bootstrap_ci(csls_plain["p_at_k"]),
                           "map": analysis.bootstrap_ci(csls_plain["ap"])},
            "p_at_k_change": analysis.paired_difference(csls_filtered["p_at_k"], filtered["p_at_k"]),
            "map_change": analysis.paired_difference(csls_filtered["ap"], filtered["ap"]),
            "hubness": analysis.hubness(csls_plain["neighbours"], len(ids))[0],
            "jaccard_with_raw": float(analysis.jaccard_overlap(csls_plain["neighbours"], plain["neighbours"]).mean())}
        print(f"{rep}: P@{k} {results['spaces'][rep]['artist_filtered']['p_at_k']['mean']:.3f} raw, "
              f"{results['spaces'][rep]['csls']['artist_filtered']['p_at_k']['mean']:.3f} CSLS", flush=True)

    # Pairwise comparison: paired P@k difference, neighbour overlap and distance-structure correlation.
    from scipy.stats import spearmanr
    pairs = analysis.sample_pairs(len(ids))
    cosines = {rep: analysis.pair_cosines(m, pairs) for rep, m in spaces.items()}
    for a, b in itertools.combinations(store.REPRESENTATIONS, 2):
        results["pairwise"][f"{a}|{b}"] = {
            "p_at_k_difference": analysis.paired_difference(per_query[f"{a}_p_at_k"], per_query[f"{b}_p_at_k"]),
            "map_difference": analysis.paired_difference(per_query[f"{a}_ap"], per_query[f"{b}_ap"]),
            "jaccard_at_k": float(analysis.jaccard_overlap(neighbours[a], neighbours[b]).mean()),
            "spearman_pair_cosines": float(spearmanr(cosines[a], cosines[b]).statistic)}
    results["random_jaccard_at_k"] = analysis.random_jaccard(len(ids), k)
    results["elapsed_seconds"] = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "per_query.npz", track_ids=np.array(ids), genres=labels, **per_query)
    store.write_json(out / "results.json", results)
    return results


# ---- robustness -----------------------------------------------------------------------------

def perturbed_vectors(path):
    """Project each perturbation through the same frozen reference representations."""
    audio, _ = load_audio(path, transforms.SAMPLE_RATE, duration_s=transforms.DURATION_S)
    vectors = {}
    for name in PERTURBATIONS:
        changed = audio if name == "none" else analysis.perturb(audio, name, seed=len(audio))
        images, _ = transforms.images_from_waveform(changed)
        for rep in store.REPRESENTATIONS:
            transform, descriptor = store.split(rep)
            model = store.load_pca(transform)[0] if descriptor == "pca" else None
            vectors[(name, rep)] = descriptors.describe(images[transform], descriptor, model)
    return vectors


def run_robustness(tracks, out, queries=200, workers=4):
    started = time.perf_counter()
    ids, spaces, offsets = common_spaces(tracks)
    lookup = {t.track_id: t for t in tracks}
    # Stratified, seeded sample: the same count from each genre.
    rng = np.random.default_rng(42)
    by_genre = {}
    for i, track_id in enumerate(ids):
        by_genre.setdefault(lookup[track_id].genre_tags[0], []).append(i)
    per_genre = max(1, queries // len(by_genre))
    chosen = sorted(int(i) for rows in by_genre.values() for i in rng.choice(rows, min(per_genre, len(rows)), replace=False))
    ranks = {(p, rep, m): [] for p in PERTURBATIONS for rep in store.REPRESENTATIONS for m in ("raw", "csls")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (row, vectors) in enumerate(zip(chosen, pool.map(perturbed_vectors,
                                                                    [lookup[ids[i]].audio_path for i in chosen])), 1):
            for (name, rep), vector in vectors.items():
                ranks[(name, rep, "raw")].append(analysis.rank_of(spaces[rep], vector, row))
                ranks[(name, rep, "csls")].append(analysis.rank_of(spaces[rep], vector, row, offsets[rep]))
            if done % 20 == 0 or done == len(chosen):
                print(f"robustness {done}/{len(chosen)}", flush=True)
    summary = {"queries": len(chosen), "corpus": len(ids), "perturbations": PERTURBATIONS,
               "results": {}, "csls": {}}
    for (name, rep, mode), values in ranks.items():
        values = np.asarray(values)
        summary["results" if mode == "raw" else "csls"].setdefault(rep, {})[name] = {
            "recall_at_1": float(np.mean(values == 1)), "recall_at_10": float(np.mean(values <= 10)),
            "mrr": float(np.mean(1 / values)), "median_rank": float(np.median(values))}
    summary["elapsed_seconds"] = time.perf_counter() - started
    store.write_json(out / "robustness.json", summary)
    return summary


# ---- figures (static, light theme, one hue per job) -----------------------------------------

def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def figure_retrieval(results, folder):
    """P@k and mAP with 95% CIs, artist-filtered vs unfiltered, against the chance line."""
    from matplotlib.figure import Figure
    reps = list(store.REPRESENTATIONS)
    figure = Figure(figsize=(10, 3.8), layout="constrained")
    for axis, metric, title in zip(figure.subplots(1, 2, sharey=True), ["p_at_k", "map"],
                                   [f"Precision@{results['k']}", "Mean average precision"]):
        y = np.arange(len(reps))
        for offset, mode, colour, name in [(-0.17, "unfiltered", ORANGE, "same artist allowed"),
                                           (0.17, "artist_filtered", BLUE, "same artist excluded")]:
            stats = [results["spaces"][r][mode][metric] for r in reps]
            means = [s["mean"] for s in stats]
            errors = np.array([[s["mean"] - s["ci95"][0], s["ci95"][1] - s["mean"]] for s in stats]).T
            axis.errorbar(means, y + offset, xerr=errors, fmt="o", color=colour, markersize=6,
                          elinewidth=2, capsize=0, label=name)
        chance = results["spaces"][reps[0]]["artist_filtered"]["chance"]
        axis.axvline(chance, color=MUTED, linestyle="--", linewidth=1)
        axis.annotate(" chance", xy=(chance, 0.01), xycoords=("data", "axes fraction"),
                      color=MUTED, fontsize=8, va="bottom")
        axis.set_yticks(y, [store.label(r) for r in reps], color=INK)
        axis.invert_yaxis()
        axis.set_title(title, loc="left", fontsize=11, color=INK)
        style(axis)
    handles, names = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, names, frameon=False, fontsize=8, loc="outside upper right", ncols=2)
    figure.savefig(folder / "spectro_analysis_retrieval.png", dpi=150)


def figure_hubness(results, folder):
    """Hub concentration before (raw cosine) and after CSLS ranking, one row per space."""
    from matplotlib.figure import Figure
    reps = list(store.REPRESENTATIONS)
    y = np.arange(len(reps))
    figure = Figure(figsize=(10, 3.8), layout="constrained")
    panels = [("never_retrieved_fraction", 100, f"Tracks in no one's top {results['k']} (%)"),
              ("max_occurrence", 1, f"Most top-{results['k']} lists one track appears in")]
    for axis, (key, scale, title) in zip(figure.subplots(1, 2, sharey=True), panels):
        raw = np.array([results["spaces"][r]["hubness"][key] for r in reps]) * scale
        fixed = np.array([results["spaces"][r]["csls"]["hubness"][key] for r in reps]) * scale
        axis.hlines(y, fixed, raw, color=GRID, linewidth=2)
        axis.plot(raw, y, "o", color=ORANGE, markersize=7, label="raw cosine")
        axis.plot(fixed, y, "o", color=BLUE, markersize=7, label=f"CSLS (k={store.HUBNESS_CORRECTION['neighbours']})")
        axis.set_xlim(left=0)
        axis.set_yticks(y, [store.label(r) for r in reps], color=INK)
        axis.invert_yaxis()
        axis.set_title(title, loc="left", fontsize=11, color=INK)
        style(axis)
    handles, names = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, names, frameon=False, fontsize=8, loc="outside upper right", ncols=2)
    figure.savefig(folder / "spectro_analysis_hubness.png", dpi=150)


def heatmap(values, rows, columns, title, path, fmt="{:.2f}", vmin=None, vmax=None):
    """Single-hue sequential heatmap with every cell labelled (identity never colour-only)."""
    from matplotlib.figure import Figure
    values = np.asarray(values, dtype=float)
    figure = Figure(figsize=(1.1 * len(columns) + 2.6, 0.45 * len(rows) + 1.4), layout="constrained")
    axis = figure.subplots()
    image = axis.imshow(values, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            dark = (value - image.norm.vmin) / max(image.norm.vmax - image.norm.vmin, 1e-9) > 0.6
            axis.text(j, i, fmt.format(value), ha="center", va="center", fontsize=8,
                      color="#ffffff" if dark else INK)
    axis.set_xticks(range(len(columns)), columns, rotation=30, ha="right", fontsize=8, color=INK)
    axis.set_yticks(range(len(rows)), rows, fontsize=8, color=INK)
    axis.set_title(title, loc="left", fontsize=11, color=INK)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.colorbar(image, ax=axis, shrink=0.8).outline.set_visible(False)
    figure.savefig(path, dpi=150)


def figures(results, robustness, folder):
    folder.mkdir(parents=True, exist_ok=True)
    reps = list(store.REPRESENTATIONS)
    labels = [store.label(r) for r in reps]
    figure_retrieval(results, folder)
    if all("csls" in results["spaces"][r] for r in reps):
        figure_hubness(results, folder)
    genres = list(results["corpus"]["genres"])
    heatmap([[results["spaces"][r]["artist_filtered"]["p_at_k_by_genre"][g] for g in genres] for r in reps],
            labels, genres, f"Precision@{results['k']} by query genre (artist excluded)",
            folder / "spectro_analysis_genres.png", vmin=0)
    for key, title, name in [("jaccard_at_k", f"Neighbour overlap (Jaccard@{results['k']})", "overlap"),
                             ("spearman_pair_cosines", "Agreement of pairwise similarities (Spearman)", "agreement")]:
        grid = np.full((len(reps), len(reps)), np.nan)
        for (i, a), (j, b) in itertools.product(enumerate(reps), repeat=2):
            if i != j:
                pair = results["pairwise"].get(f"{a}|{b}") or results["pairwise"][f"{b}|{a}"]
                grid[i, j] = pair[key]
        heatmap(grid, labels, labels, title, folder / f"spectro_analysis_{name}.png", vmin=0)
    if robustness:
        heatmap([[robustness["results"][r][p]["recall_at_10"] for p in PERTURBATIONS] for r in reps],
                labels, [PERTURBATION_LABELS[p] for p in PERTURBATIONS], "Robustness: original track in top 10 after the change (Recall@10)",
                folder / "spectro_analysis_robustness.png", vmin=0, vmax=1)
        if robustness.get("csls"):
            heatmap([[robustness["csls"][r][p]["recall_at_10"] for p in PERTURBATIONS] for r in reps],
                    labels, [PERTURBATION_LABELS[p] for p in PERTURBATIONS],
                    "Robustness with CSLS ranking (Recall@10)",
                    folder / "spectro_analysis_robustness_csls.png", vmin=0, vmax=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robustness", type=int, default=0, help="Number of stratified robustness queries (0 = skip).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--figures", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "images")
    parser.add_argument("--skip-core", action="store_true", help="Reuse results.json; only run robustness/figures.")
    args = parser.parse_args()
    catalog = load_manifest()
    folder = store.ROOT / "analysis"
    core = (json.loads((folder / "results.json").read_text(encoding="utf-8")) if args.skip_core
            else run_core(catalog, folder))
    robust = run_robustness(catalog, folder, args.robustness, args.workers) if args.robustness else (
        json.loads((folder / "robustness.json").read_text(encoding="utf-8")) if (folder / "robustness.json").exists() else None)
    figures(core, robust, args.figures)
    print(json.dumps({"tracks": core["corpus"]["tracks"], "elapsed": core["elapsed_seconds"]}))
