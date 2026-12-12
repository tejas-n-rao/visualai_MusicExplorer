"""Cross-representation meta-analysis over five spaces (reads caches; never re-extracts the corpus).

  python scripts/fma.py meta-analysis              # Q1 agreement, Q2 what each space notices, Q3 fusion
  python scripts/fma.py meta-analysis --skip-core  # redraw figures from saved results

Spaces: STFT+PCA, Mel+PCA, CQT+PCA (Person 3), CLAP (Person 1), Handcrafted (Person 2).
Writes CACHE/meta_analysis/{results.json, per_query.npz} and figures to --figures.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome import handcrafted, meta  # noqa: E402
from music_genome.dataset import load_manifest  # noqa: E402
from music_genome.features import load_features  # noqa: E402
from music_genome.settings import CACHE  # noqa: E402
from music_genome.spectro import store  # noqa: E402

SPACES = ["stft_pca", "mel_pca", "cqt_pca", "CLAP", "Handcrafted"]
LABELS = {"stft_pca": "STFT+PCA", "mel_pca": "Mel+PCA", "cqt_pca": "CQT+PCA", "CLAP": "CLAP",
          "Handcrafted": "Handcrafted"}
SPECTRO = {"stft_pca", "mel_pca", "cqt_pca"}
NAMED_FEATURES = {"tempo": "rhythm.tempo_bpm", "onset rate": "rhythm.onset_rate",
                  "brightness": "timbre.centroid_hz_mean", "loudness range": "dynamics.rms_db_range_p05_p95"}
METHODS = {"concat": "Joined vectors", "rrf": "Rank fusion"}
K = 10
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
OUT = CACHE / "meta_analysis"


# ---- data ---------------------------------------------------------------------------------

def load_spaces(tracks):
    """All five spaces on the songs every space holds, in manifest order."""
    rows, vectors = {}, {}
    for rep in ("stft_pca", "mel_pca", "cqt_pca"):
        matrix, config = store.load_features(rep, tracks)
        rows[rep], vectors[rep] = config["track_ids"], matrix
    matrix, _ = load_features("CLAP", tracks)
    rows["CLAP"], vectors["CLAP"] = [t.track_id for t in tracks], matrix
    hand = handcrafted.HandcraftedStore(tracks)
    rows["Handcrafted"], vectors["Handcrafted"] = hand.ids, hand.z
    shared = set.intersection(*(set(r) for r in rows.values()))
    ids = [t.track_id for t in tracks if t.track_id in shared]
    for rep in SPACES:
        lookup = {track_id: i for i, track_id in enumerate(rows[rep])}
        vectors[rep] = np.asarray(vectors[rep][[lookup[i] for i in ids]], dtype=np.float64)
    groups = handcrafted.group_indices()
    scales = hand.prep["group_scales"]
    names = handcrafted.FEATURE_NAMES
    named = {label: names.index(column) for label, column in NAMED_FEATURES.items()}
    return ids, vectors, groups, scales, named


def unit(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def native_scores(vectors, rows, groups, scales):
    """Each space's own similarity (cosine; minus weighted group distance for Handcrafted)."""
    out = {}
    for rep in SPACES:
        if rep == "Handcrafted":
            out[rep] = meta.handcrafted_scores(vectors[rep][rows], vectors[rep], groups, scales)
        else:
            out[rep] = vectors[rep][rows] @ vectors[rep].T
    return out


# ---- Q1 + Q2: 50 queries ------------------------------------------------------------------

def run_agreement(ids, vectors, groups, scales, named, labels, queries):
    """Pairwise Spearman (full ranking) and top-10 overlap, plus what each space notices."""
    scores = {rep: meta.mask_scores(s, queries) for rep, s in native_scores(vectors, queries, groups, scales).items()}
    tops = {rep: meta.top_k(s, K) for rep, s in scores.items()}
    pairs = {}
    per_query_spearman, per_query_jaccard = {}, {}
    for a, b in itertools.combinations(SPACES, 2):
        rho = meta.spearman_rows(scores[a], scores[b])
        jac = meta.jaccard_rows(tops[a], tops[b])
        per_query_spearman[f"{a}|{b}"], per_query_jaccard[f"{a}|{b}"] = rho, jac
        pairs[f"{a}|{b}"] = {"spearman": meta.bootstrap_ci(rho), "jaccard_at_10": meta.bootstrap_ci(jac)}
    # Same-prong (spectrogram with spectrogram) versus cross-prong pairs, paired over queries.
    within = [p for p in pairs if set(p.split("|")) <= SPECTRO]
    cross = [p for p in pairs if p not in within]
    prong = {}
    for metric, table in (("spearman", per_query_spearman), ("jaccard_at_10", per_query_jaccard)):
        w = np.mean([table[p] for p in within], axis=0)
        c = np.mean([table[p] for p in cross], axis=0)
        prong[metric] = {"within_spectrogram": meta.bootstrap_ci(w), "cross_prong": meta.bootstrap_ci(c),
                         "difference": meta.paired_test(w, c)}
    # What each space notices: Spearman between its similarity and closeness in one musical aspect.
    closeness = meta.group_closeness(vectors["Handcrafted"][queries], vectors["Handcrafted"], groups, scales)
    for label, column in named.items():
        z = vectors["Handcrafted"][:, column]
        closeness[label] = -np.abs(z[queries][:, None] - z[None, :])
    notices = {}
    for rep in SPACES:
        notices[rep] = {}
        for aspect, close in closeness.items():
            close = close.copy()
            close[np.arange(len(queries)), queries] = -np.inf
            notices[rep][aspect] = meta.bootstrap_ci(meta.spearman_rows(scores[rep], close))
    genres = labels[queries]
    return {"queries": len(queries), "query_ids": [ids[i] for i in queries],
            "query_genres": {g: int((genres == g).sum()) for g in sorted(set(genres))},
            "pairs": pairs, "prong": prong, "within_pairs": within, "cross_pairs": cross,
            "random_jaccard_at_10": float(K * K / (len(ids) - 1) / (2 * K - K * K / (len(ids) - 1))),
            "notices": notices, "aspects": list(closeness)}


# ---- Q3: every query, every team, both fusion methods --------------------------------------

def run_fusion(ids, vectors, groups, scales, labels, artists, block=256):
    """Artist-excluded P@10 and AP for every team of spaces under both fusion methods."""
    n = len(ids)
    teams = meta.subsets(SPACES)
    cosine_vectors = {rep: unit(vectors[rep]) for rep in SPACES}  # Handcrafted joins as a unit vector
    p10 = {m: {t: np.zeros(n) for t in teams} for m in METHODS}
    ap = {m: {t: np.zeros(n) for t in teams} for m in METHODS}
    chance = np.zeros(n)
    tops = {rep: np.zeros((n, K), dtype=np.int64) for rep in SPACES}
    started = time.perf_counter()
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        native = {rep: meta.mask_scores(s, rows, artists) for rep, s in native_scores(vectors, rows, groups, scales).items()}
        joined = {rep: meta.mask_scores(cosine_vectors[rep][rows] @ cosine_vectors[rep].T, rows, artists) for rep in SPACES}
        rank = {rep: meta.ranks(s) for rep, s in native.items()}
        relevant = labels[rows][:, None] == labels[None, :]
        eligible = np.isfinite(native[SPACES[0]])
        chance[rows] = (relevant & eligible).sum(1) / eligible.sum(1)
        for rep in SPACES:
            tops[rep][rows] = meta.top_k(native[rep], K)
        for team in teams:
            members = [r for r in SPACES if r in team]
            for method in METHODS:
                if len(members) == 1 and (method == "rrf" or members[0] != "Handcrafted"):
                    s = native[members[0]]  # a single space keeps its own ranking
                elif method == "concat":
                    s = meta.concatenation_scores([joined[r] for r in members])
                else:
                    s = meta.rrf_scores([rank[r] for r in members])
                    s[~eligible] = -np.inf
                p10[method][team][rows] = meta.precision_at_k(s, relevant & eligible, K)
                ap[method][team][rows] = meta.average_precision(s, relevant & eligible)
        print(f"fusion: {rows[-1] + 1}/{n} queries, {time.perf_counter() - started:.0f}s", flush=True)
    return teams, p10, ap, chance, tops


def team_name(team):
    return "+".join(LABELS[r] for r in SPACES if r in team)


TEAM_BY_NAME = {team_name(t): t for t in meta.subsets(SPACES)}
PAIR_KINDS = {"two spectrogram spaces": (BLUE, "o"), "spectrogram + CLAP": (ORANGE, "s"),
              "spectrogram + Handcrafted": ("#3a9b5c", "^"), "CLAP + Handcrafted": (INK, "D")}


def pair_kind(pair):
    a, b = pair.split(" + ")
    spectro = {LABELS[r] for r in SPECTRO}
    if a in spectro and b in spectro:
        return "two spectrogram spaces"
    if "CLAP" in (a, b) and "Handcrafted" in (a, b):
        return "CLAP + Handcrafted"
    return "spectrogram + CLAP" if "CLAP" in (a, b) else "spectrogram + Handcrafted"


def summarise_fusion(ids, teams, p10, ap, chance, tops, labels, artists, seed=42):
    singles = {rep: frozenset([rep]) for rep in SPACES}
    everyone = frozenset(SPACES)
    result = {"k": K, "chance_p_at_10": float(chance.mean()), "rrf_k": meta.RRF_K}
    result["singles"] = {rep: {"p_at_10": meta.bootstrap_ci(p10["rrf"][t]), "map": meta.bootstrap_ci(ap["rrf"][t])}
                         for rep, t in singles.items()}
    result["teams"] = {m: {team_name(t): {"p_at_10": float(p10[m][t].mean()), "map": float(ap[m][t].mean()),
                                          "size": len(t)} for t in teams} for m in METHODS}
    best_single = max(SPACES, key=lambda r: p10["rrf"][singles[r]].mean())
    result["best_single"] = best_single

    # Artist-disjoint split: pick the best team on half A, report it on unseen artists in half B.
    rng = np.random.default_rng(seed)
    unique_artists = np.unique(artists)
    half_a = set(rng.choice(unique_artists, size=len(unique_artists) // 2, replace=False).tolist())
    in_a = np.array([a in half_a for a in artists])
    best_single_a = max(SPACES, key=lambda r: p10["rrf"][singles[r]][in_a].mean())
    comparisons, raw_p = [], []
    for method in METHODS:
        fused = p10[method][everyone]
        test = meta.paired_test(fused, p10["rrf"][singles[best_single]])
        comparisons.append({"method": method, "team": "all five", "queries": "all",
                            "p_at_10": meta.bootstrap_ci(fused), "map": meta.bootstrap_ci(ap[method][everyone]),
                            "versus": LABELS[best_single], "difference": test})
        raw_p.append(test["p"])
        candidates = [t for t in teams if len(t) > 1]
        chosen = max(candidates, key=lambda t: p10[method][t][in_a].mean())
        test = meta.paired_test(p10[method][chosen][~in_a], p10["rrf"][singles[best_single_a]][~in_a])
        comparisons.append({"method": method, "team": team_name(chosen), "queries": "held-out artists",
                            "p_at_10": meta.bootstrap_ci(p10[method][chosen][~in_a]),
                            "map": meta.bootstrap_ci(ap[method][chosen][~in_a]),
                            "versus": LABELS[best_single_a],
                            "versus_p_at_10": float(p10["rrf"][singles[best_single_a]][~in_a].mean()),
                            "difference": test})
        raw_p.append(test["p"])
    for row, adjusted in zip(comparisons, meta.holm(raw_p)):
        row["difference"]["p_holm"] = adjusted
        row["difference"]["real_gain"] = adjusted < 0.05 and row["difference"]["ci95"][0] > 0
    result["comparisons"] = comparisons
    result["split"] = {"artists_a": int(in_a.sum()), "queries_b": int((~in_a).sum())}

    # 3b: Shapley credit on mean P@10, nobody = chance.
    result["shapley"] = {}
    for method in METHODS:
        values = {frozenset(): float(chance.mean())}
        values.update({t: float(p10[method][t].mean()) for t in teams})
        credit = meta.shapley(values, SPACES)
        result["shapley"][method] = {"credit": credit, "team_p_at_10": values[everyone], "nobody": values[frozenset()]}

    # 3c: disagreement versus fusion gain for every pair of spaces.
    from scipy.stats import spearmanr
    result["disagreement"] = {}
    for method in METHODS:
        pair_rows, per_query = [], []
        for a, b in itertools.combinations(SPACES, 2):
            jac = meta.jaccard_rows(tops[a], tops[b])
            better = max((a, b), key=lambda r: p10["rrf"][singles[r]].mean())
            gain = p10[method][frozenset([a, b])] - p10["rrf"][singles[better]]
            pair_rows.append({"pair": f"{LABELS[a]} + {LABELS[b]}", "disagreement": float(1 - jac.mean()),
                              "gain": float(gain.mean()), "better": LABELS[better],
                              "gain_test": meta.paired_test(p10[method][frozenset([a, b])], p10["rrf"][singles[better]])})
            per_query.append(float(spearmanr(1 - jac, gain).statistic))
        for row, adjusted in zip(pair_rows, meta.holm([r["gain_test"]["p"] for r in pair_rows])):
            row["gain_test"]["p_holm"] = adjusted
        rho = spearmanr([r["disagreement"] for r in pair_rows], [r["gain"] for r in pair_rows])
        result["disagreement"][method] = {"pairs": pair_rows, "pair_level_spearman": float(rho.statistic),
                                          "pair_level_p": float(rho.pvalue),
                                          "per_query_spearman_mean": float(np.mean(per_query)),
                                          "per_query_spearman_by_pair": per_query}

    # 3d: per-genre P@10 for the best single and both all-five fusions.
    result["by_genre"], genre_tests = {}, []
    for g in sorted(set(labels.tolist())):
        mask = labels == g
        result["by_genre"][g] = {"queries": int(mask.sum()), "chance": float(chance[mask].mean()),
                                 **{LABELS[r]: float(p10["rrf"][singles[r]][mask].mean()) for r in SPACES},
                                 **{f"{METHODS[m]} (all five)": float(p10[m][everyone][mask].mean()) for m in METHODS}}
        # Inside one genre, is all-five fusion better than the best single space overall?
        result["by_genre"][g]["versus_best_single"] = {}
        for m in METHODS:
            test = meta.paired_test(p10[m][everyone][mask], p10["rrf"][singles[best_single]][mask])
            result["by_genre"][g]["versus_best_single"][m] = test
            genre_tests.append(test)
    for test, adjusted in zip(genre_tests, meta.holm([t["p"] for t in genre_tests])):
        test["p_holm"] = adjusted
    return result


# ---- 3d cost --------------------------------------------------------------------------------

def time_encoders(tracks, ids, songs=12, seed=7):
    """Seconds to describe one new song from audio, on this machine (after one warm-up song)."""
    rng = np.random.default_rng(seed)
    lookup = {t.track_id: t for t in tracks}
    sample = [lookup[ids[i]].audio_path for i in rng.choice(len(ids), size=songs + 1, replace=False)]
    hand = handcrafted.HandcraftedStore(tracks)
    encoders = {rep: store.SpectrogramEncoder(rep).encode_audio for rep in ("stft_pca", "mel_pca", "cqt_pca")}
    encoders["Handcrafted"] = lambda path: handcrafted.apply_preprocessing(handcrafted.describe_file(path), hand.prep)
    seconds = {}
    for rep, encode in encoders.items():
        encode(sample[0])
        started = time.perf_counter()
        for path in sample[1:]:
            encode(path)
        seconds[rep] = (time.perf_counter() - started) / songs
    # CLAP is not installed on this machine; use the repository's recorded CPU pilot time
    # (docs/FMA_PILOT.md: 15.88 s for 32 tracks including model loading), so it is an upper bound.
    seconds["CLAP"] = 15.88 / 32
    return {"seconds_per_song": seconds, "songs_timed": songs,
            "clap_source": "docs/FMA_PILOT.md CPU pilot (32 tracks, includes model loading)",
            "fusion_cost_rule": "sum of member spaces (no shared decoding assumed), so an upper bound"}


# ---- figures --------------------------------------------------------------------------------

def style(axis, grid="x"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=9)
    if grid:
        axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def matrix_plot(axis, values, names, title, vmin, vmax, cmap="Blues", aspect="equal"):
    image = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect=aspect)
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            strong = abs(value - (vmin + vmax) / 2) / ((vmax - vmin) / 2) > 0.55 if cmap != "Blues" else (value - vmin) / (vmax - vmin) > 0.6
            axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                      color="#ffffff" if strong else INK)
    axis.set_xticks(range(len(names[1])), names[1], rotation=30, ha="right", fontsize=8, color=INK)
    axis.set_yticks(range(len(names[0])), names[0], fontsize=8, color=INK)
    axis.set_title(title, loc="left", fontsize=11, color=INK)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def figures(results, folder):
    from matplotlib.figure import Figure
    folder.mkdir(parents=True, exist_ok=True)
    names = [LABELS[r] for r in SPACES]
    q1, q3, cost = results["agreement"], results["fusion"], results["cost"]

    # Q1: two agreement matrices.
    figure = Figure(figsize=(10, 4.3), layout="constrained")
    for axis, metric, title, vmax in zip(figure.subplots(1, 2), ["spearman", "jaccard_at_10"],
                                         ["Same order? (Spearman)", "Same top 10? (overlap)"], [1, 1]):
        values = np.full((5, 5), np.nan)
        for i, a in enumerate(SPACES):
            for j, b in enumerate(SPACES):
                key = f"{a}|{b}" if f"{a}|{b}" in q1["pairs"] else f"{b}|{a}"
                values[i, j] = 1.0 if a == b else q1["pairs"][key][metric]["mean"]
        matrix_plot(axis, values, (names, names), title, 0, vmax)
    figure.savefig(folder / "meta_q1_agreement.png", dpi=150)

    # Q2: what each space notices (signed correlation, diverging).
    aspects = q1["aspects"]
    values = np.array([[q1["notices"][r][a]["mean"] for a in aspects] for r in SPACES])
    figure = Figure(figsize=(10, 3.4), layout="constrained")
    axis = figure.subplots()
    limit = float(np.ceil(np.nanmax(np.abs(values)) * 10) / 10)
    image = matrix_plot(axis, values, (names, aspects),
                        "Does the space call songs similar when they are close in this aspect?", -limit, limit, "RdBu",
                        aspect="auto")
    figure.colorbar(image, ax=axis, shrink=0.8, label="Spearman (0 = ignores it)")
    figure.savefig(folder / "meta_q2_notices.png", dpi=150)

    # Q3a: singles and fusions with 95% intervals and chance.
    rows = [(LABELS[r], q3["singles"][r]["p_at_10"], MUTED) for r in SPACES]
    rows += [(f"{METHODS[c['method']]}: {c['team']}" + (" (held-out artists)" if c["queries"] != "all" else ""),
              c["p_at_10"], BLUE if c["method"] == "concat" else ORANGE) for c in q3["comparisons"]]
    figure = Figure(figsize=(10, 4.2), layout="constrained")
    axis = figure.subplots()
    for y, (label, stat, colour) in enumerate(rows):
        axis.errorbar(stat["mean"], y, xerr=[[stat["mean"] - stat["ci95"][0]], [stat["ci95"][1] - stat["mean"]]],
                      fmt="o", color=colour, markersize=7, elinewidth=2, capsize=0)
        axis.annotate(f" {stat['mean']:.3f}", (stat["ci95"][1], y), fontsize=8, color=INK, va="center")
    axis.axvline(q3["chance_p_at_10"], color=MUTED, linestyle="--", linewidth=1)
    axis.annotate(" chance", xy=(q3["chance_p_at_10"], 0.01), xycoords=("data", "axes fraction"), fontsize=8, color=MUTED)
    axis.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8, color=INK)
    axis.invert_yaxis()
    axis.set_xlabel("Precision@10, same artist excluded (higher is better)", color=MUTED, fontsize=9)
    axis.set_title("Single spaces versus fusion", loc="left", fontsize=11, color=INK)
    style(axis)
    figure.savefig(folder / "meta_q3_fusion.png", dpi=150)

    # Q3b: Shapley credit per space for both methods.
    figure = Figure(figsize=(9, 3.6), layout="constrained")
    axis = figure.subplots()
    y = np.arange(len(SPACES))
    for offset, method, colour in [(-0.18, "concat", BLUE), (0.18, "rrf", ORANGE)]:
        credit = [q3["shapley"][method]["credit"][r] for r in SPACES]
        axis.barh(y + offset, credit, height=0.34, color=colour, label=METHODS[method])
        for yy, value in zip(y + offset, credit):
            axis.annotate(f" {value:+.3f}", (max(value, 0), yy), fontsize=8, color=INK, va="center")
    axis.axvline(0, color=MUTED, linewidth=0.8)
    axis.set_yticks(y, names, fontsize=9, color=INK)
    axis.invert_yaxis()
    axis.set_xlabel("Average gain in Precision@10 the space adds to a team", color=MUTED, fontsize=9)
    axis.set_title("Which spaces earn their place? (Shapley credit)", loc="left", fontsize=11, color=INK)
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    style(axis)
    figure.savefig(folder / "meta_q3_shapley.png", dpi=150)

    # Q3c: disagreement versus gain, one point per pair.
    figure = Figure(figsize=(10, 4), layout="constrained")
    for axis, method, colour in zip(figure.subplots(1, 2, sharey=True), METHODS, [BLUE, ORANGE]):
        data = q3["disagreement"][method]
        x = [p["disagreement"] for p in data["pairs"]]
        g = [p["gain"] for p in data["pairs"]]
        kinds = [pair_kind(p["pair"]) for p in data["pairs"]]
        for kind, (kind_colour, marker) in PAIR_KINDS.items():
            points = [(xx, gg) for xx, gg, kk in zip(x, g, kinds) if kk == kind]
            if points:
                axis.scatter(*zip(*points), s=70, color=kind_colour, marker=marker, edgecolor="#ffffff",
                             linewidth=2, zorder=3, label=kind)
        axis.axhline(0, color=MUTED, linewidth=0.8)
        axis.set_xlabel("Disagreement (1 - top-10 overlap)", color=MUTED, fontsize=9)
        axis.set_title(f"{METHODS[method]}: Spearman = {data['pair_level_spearman']:.2f}", loc="left",
                       fontsize=11, color=INK)
        style(axis, grid="y")
    figure.axes[0].set_ylabel("Gain over the better space (P@10)", color=MUTED, fontsize=9)
    handles, names_ = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, names_, frameon=False, fontsize=8, loc="outside lower center", ncols=4)
    figure.savefig(folder / "meta_q3_disagreement.png", dpi=150)

    # Q3d: quality against cost for every team, both methods.
    seconds = cost["seconds_per_song"]
    figure = Figure(figsize=(10, 4.2), layout="constrained")
    axis = figure.subplots()
    for method, colour, marker in [("concat", BLUE, "o"), ("rrf", ORANGE, "s")]:
        for name, stat in q3["teams"][method].items():
            members = [r for r in SPACES if r in TEAM_BY_NAME[name]]
            if len(members) == 1:
                continue
            axis.scatter(sum(seconds[r] for r in members), stat["p_at_10"], s=22, color=colour, marker=marker,
                         alpha=0.75, edgecolor="#ffffff", linewidth=0.8)
        axis.scatter([], [], color=colour, marker=marker, label=METHODS[method])
    for r in SPACES:
        axis.scatter(seconds[r], q3["singles"][r]["p_at_10"]["mean"], s=60, color=INK, marker="D", zorder=3)
        if r not in SPECTRO:
            axis.annotate(f"  {LABELS[r]}", (seconds[r], q3["singles"][r]["p_at_10"]["mean"]), fontsize=8, color=INK, va="center")
    spectro_x = np.mean([seconds[r] for r in SPECTRO])
    axis.annotate("  STFT / Mel / CQT + PCA", (spectro_x, min(q3["singles"][r]["p_at_10"]["mean"] for r in SPECTRO)),
                  fontsize=8, color=INK, va="top", xytext=(0, -6), textcoords="offset points")
    axis.scatter([], [], color=INK, marker="D", label="single space")
    axis.set_xlabel("Seconds to describe one new song (fusion = sum of its spaces)", color=MUTED, fontsize=9)
    axis.set_ylabel("Precision@10", color=MUTED, fontsize=9)
    axis.set_title("Is the gain worth the extra time?", loc="left", fontsize=11, color=INK)
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    style(axis, grid="both")
    figure.savefig(folder / "meta_q3_cost.png", dpi=150)

    # Q3d: per genre.
    genres = list(q3["by_genre"])
    best = LABELS[q3["best_single"]]
    series = [(best, MUTED), (f"{METHODS['concat']} (all five)", BLUE), (f"{METHODS['rrf']} (all five)", ORANGE)]
    figure = Figure(figsize=(10, 3.8), layout="constrained")
    axis = figure.subplots()
    x = np.arange(len(genres))
    for offset, (key, colour) in zip([-0.27, 0, 0.27], series):
        axis.bar(x + offset, [q3["by_genre"][g][key] for g in genres], width=0.25, color=colour,
                 label=key if key != best else f"{best} (best single)")
    axis.scatter(x, [q3["by_genre"][g]["chance"] for g in genres], marker="_", s=400, color=INK, label="chance", zorder=3)
    axis.set_xticks(x, genres, fontsize=9, color=INK)
    axis.set_ylabel("Precision@10", color=MUTED, fontsize=9)
    axis.set_ylim(0, 0.95)
    axis.set_title("Where does fusion help? Precision@10 by genre", loc="left", fontsize=11, color=INK)
    axis.legend(frameon=False, fontsize=8, ncols=4, loc="upper left")
    style(axis, grid="y")
    figure.savefig(folder / "meta_q3_genre.png", dpi=150)


# ---- main ---------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=50, help="Genre-stratified queries for Q1/Q2.")
    parser.add_argument("--figures", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "images")
    parser.add_argument("--skip-core", action="store_true", help="Reuse results.json; only redraw figures.")
    args = parser.parse_args()
    if args.skip_core:
        results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    else:
        started = time.perf_counter()
        tracks = load_manifest()
        ids, vectors, groups, scales, named = load_spaces(tracks)
        lookup = {t.track_id: t for t in tracks}
        labels = np.array([lookup[i].genre_tags[0] for i in ids])
        artists = np.array([lookup[i].artist for i in ids])
        queries = meta.stratified_queries(labels, args.queries)
        results = {"spaces": {r: {"label": LABELS[r], "dimensions": int(vectors[r].shape[1])} for r in SPACES},
                   "tracks": len(ids), "manifest_tracks": len(tracks),
                   "scoring": {"vector spaces": "plain cosine (no CSLS), so every space is ranked the same way",
                               "Handcrafted": "minus Person 2's weighted group distance, equal weights",
                               "joined vectors": "unit vectors side by side; Handcrafted joins as its unit-scaled standardised vector"}}
        results["agreement"] = run_agreement(ids, vectors, groups, scales, named, labels, queries)
        print("Q1/Q2 done", flush=True)
        teams, p10, ap, chance, tops = run_fusion(ids, vectors, groups, scales, labels, artists)
        results["fusion"] = summarise_fusion(ids, teams, p10, ap, chance, tops, labels, artists)
        results["cost"] = time_encoders(tracks, ids)
        results["elapsed_seconds"] = time.perf_counter() - started
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "per_query.npz", track_ids=np.array(ids), genres=labels, chance=chance,
                            **{f"{m}_{team_name(t)}_p10": p10[m][t] for m in METHODS for t in teams})
        store.write_json(OUT / "results.json", results)
    figures(results, args.figures)
    print(json.dumps({"tracks": results["tracks"], "elapsed": results.get("elapsed_seconds")}))


if __name__ == "__main__":
    main()
