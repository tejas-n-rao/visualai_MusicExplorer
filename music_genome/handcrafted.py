"""Person 2: interpretable handcrafted descriptors, frozen preprocessing and weighted group distance.

Pipeline: audio -> raw descriptors (6 named groups) -> median impute -> log for skewed columns
-> standardise with reference statistics -> per-group RMS distance / calibration -> weighted sum.
Smaller distance ranks first. Preprocessing is fitted once on the corpus and reused for uploads.
"""
import hashlib
import json
import multiprocessing
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import librosa
import numpy as np

from .audio import load_audio
from .dataset import manifest_fingerprint
from .settings import CACHE

REPRESENTATION = "handcrafted_v1"
CONFIG = {"representation": REPRESENTATION, "version": 1, "sample_rate": 22050, "mono": True,
          "n_fft": 2048, "hop_length": 512, "n_mfcc": 20, "n_chroma": 12, "n_mels": 128,
          "tempogram_win": 384, "tempogram_bins": 8, "repetition_step_s": 0.25, "repetition_max_lag": 16,
          "min_duration_s": 3.0}
GROUPS = ["rhythm", "harmony", "timbre", "dynamics", "texture", "repetition"]
# Strictly nonnegative, right-skewed columns get log1p before scaling.
LOG_COLUMNS = {"rhythm.onset_rate", "rhythm.onset_strength_mean", "rhythm.onset_strength_std",
               "dynamics.rms_mean", "dynamics.rms_std"}


def _feature_names():
    """Fixed column order; corpus and uploads always produce exactly this list."""
    names = ["rhythm.tempo_bpm", "rhythm.onset_rate", "rhythm.onset_strength_mean", "rhythm.onset_strength_std"]
    names += [f"rhythm.tempogram_bin{i}" for i in range(CONFIG["tempogram_bins"])]
    names += [f"harmony.chroma{i:02d}_{s}" for s in ("mean", "std") for i in range(12)]
    names += [f"harmony.tonnetz{i}_{s}" for s in ("mean", "std") for i in range(6)]
    names += [f"timbre.mfcc{i:02d}_{s}" for s in ("mean", "std") for i in range(CONFIG["n_mfcc"])]
    names += [f"timbre.{f}_{s}" for f in ("centroid_hz", "bandwidth_hz", "rolloff_hz") for s in ("mean", "std")]
    names += ["dynamics.rms_mean", "dynamics.rms_std", "dynamics.rms_db_range_p05_p95"]
    names += [f"texture.contrast_band{i}_{s}" for s in ("mean", "std") for i in range(7)]
    names += ["texture.zcr_mean", "texture.zcr_std"]
    names += ["repetition.lag_profile_mean", "repetition.lag_profile_max"]
    return names


FEATURE_NAMES = _feature_names()
UNITS = {"rhythm.tempo_bpm": "BPM", "rhythm.onset_rate": "onsets/s", "dynamics.rms_mean": "RMS amplitude",
         "dynamics.rms_std": "RMS amplitude", "dynamics.rms_db_range_p05_p95": "dB",
         "repetition.lag_profile_mean": "cosine", "repetition.lag_profile_max": "cosine"}
# Raw descriptors exposed for attribute range queries.
ATTRIBUTES = {"Tempo (BPM)": "rhythm.tempo_bpm", "Loudness (RMS mean)": "dynamics.rms_mean",
              "Onset rate (onsets/s)": "rhythm.onset_rate", "Brightness (centroid Hz)": "timbre.centroid_hz_mean",
              "Local repetition (cosine)": "repetition.lag_profile_mean"}


def group_of(name):
    return name.split(".", 1)[0]


def unit_of(name):
    return UNITS.get(name, "Hz" if "_hz" in name else "unitless")


# ---------- extraction ----------

def describe(y, sr):
    """Raw descriptors for one mono signal; NaN marks an estimate that is unavailable."""
    c = CONFIG
    if len(y) < c["min_duration_s"] * sr:
        raise ValueError(f"Audio shorter than {c['min_duration_s']} s.")
    hop, nfft = c["hop_length"], c["n_fft"]
    f = {}
    # Rhythm: tempo estimate, onset density/strength, tempogram summarised in fixed log-spaced lag bins.
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=hop))[0])
    f["rhythm.tempo_bpm"] = tempo if tempo > 0 else np.nan
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop)
    f["rhythm.onset_rate"] = len(onsets) / (len(y) / sr)
    f["rhythm.onset_strength_mean"], f["rhythm.onset_strength_std"] = float(env.mean()), float(env.std())
    profile = librosa.feature.tempogram(onset_envelope=env, sr=sr, hop_length=hop, win_length=c["tempogram_win"]).mean(axis=1)
    edges = np.unique(np.geomspace(1, len(profile), c["tempogram_bins"] + 1).astype(int))
    bins = [profile[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]
    bins += [np.nan] * (c["tempogram_bins"] - len(bins))
    for i, v in enumerate(bins):
        f[f"rhythm.tempogram_bin{i}"] = float(v)
    # Harmony: pitch-class energy and tonal centroids (not chord or key labels).
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, n_chroma=c["n_chroma"])
    tonnetz = librosa.feature.tonnetz(chroma=chroma, sr=sr)
    for i in range(12):
        f[f"harmony.chroma{i:02d}_mean"], f[f"harmony.chroma{i:02d}_std"] = float(chroma[i].mean()), float(chroma[i].std())
    for i in range(6):
        f[f"harmony.tonnetz{i}_mean"], f[f"harmony.tonnetz{i}_std"] = float(tonnetz[i].mean()), float(tonnetz[i].std())
    # Timbre: MFCCs and spectral shape in Hz.
    S = np.abs(librosa.stft(y, n_fft=nfft, hop_length=hop))
    mel = librosa.power_to_db(librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=c["n_mels"]))
    mfcc = librosa.feature.mfcc(S=mel, n_mfcc=c["n_mfcc"])
    for i in range(c["n_mfcc"]):
        f[f"timbre.mfcc{i:02d}_mean"], f[f"timbre.mfcc{i:02d}_std"] = float(mfcc[i].mean()), float(mfcc[i].std())
    for name, values in (("centroid_hz", librosa.feature.spectral_centroid(S=S, sr=sr)[0]),
                         ("bandwidth_hz", librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]),
                         ("rolloff_hz", librosa.feature.spectral_rolloff(S=S, sr=sr)[0])):
        f[f"timbre.{name}_mean"], f[f"timbre.{name}_std"] = float(values.mean()), float(values.std())
    # Dynamics: recording-level RMS (not calibrated loudness).
    rms = librosa.feature.rms(S=S, frame_length=nfft)[0]
    db = librosa.amplitude_to_db(rms + 1e-10, ref=1.0)
    f["dynamics.rms_mean"], f["dynamics.rms_std"] = float(rms.mean()), float(rms.std())
    f["dynamics.rms_db_range_p05_p95"] = float(np.percentile(db, 95) - np.percentile(db, 5))
    # Texture: per-band spectral contrast and zero-crossing rate.
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    for i in range(7):
        f[f"texture.contrast_band{i}_mean"], f[f"texture.contrast_band{i}_std"] = float(contrast[i].mean()), float(contrast[i].std())
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=nfft, hop_length=hop)[0]
    f["texture.zcr_mean"], f["texture.zcr_std"] = float(zcr.mean()), float(zcr.std())
    # Local repetition: 0.25 s chroma blocks, mean cosine at lags 1..L (self-diagonal excluded).
    step = max(1, int(round(c["repetition_step_s"] * sr / hop)))
    blocks = np.stack([chroma[:, i:i + step].mean(axis=1) for i in range(0, chroma.shape[1] - step + 1, step)], axis=1)
    blocks = blocks / np.maximum(np.linalg.norm(blocks, axis=0, keepdims=True), 1e-10)
    lags = range(1, min(c["repetition_max_lag"], blocks.shape[1] - 1) + 1)
    lag_profile = [float((blocks[:, :-lag] * blocks[:, lag:]).sum(axis=0).mean()) for lag in lags]
    f["repetition.lag_profile_mean"] = float(np.mean(lag_profile)) if lag_profile else np.nan
    f["repetition.lag_profile_max"] = float(np.max(lag_profile)) if lag_profile else np.nan
    return np.array([f[name] for name in FEATURE_NAMES], dtype=np.float64)


def describe_file(path, start_s=0.0, duration_s=30.0):
    """Corpus tracks and uploads share this decoder and excerpt rule."""
    y, sr = load_audio(path, CONFIG["sample_rate"], start_s, duration_s)
    return describe(y, sr)


# ---------- preprocessing (fitted once on the reference corpus) ----------

def fit_preprocessing(raw, seed=42, pairs=4000):
    """Medians, log columns, mean/std scaling and per-group calibration scale s_g."""
    medians = np.nanmedian(raw, axis=0)
    if np.isnan(medians).any():
        bad = [FEATURE_NAMES[i] for i in np.where(np.isnan(medians))[0]]
        raise ValueError(f"Descriptors missing for every track: {bad}")
    logged = _transform_columns(np.where(np.isnan(raw), medians, raw))
    mean, std = logged.mean(axis=0), logged.std(axis=0)
    constant = std < 1e-12
    std[constant] = 1.0  # constant columns become 0 everywhere and cannot divide by zero
    prep = {"medians": medians.tolist(), "mean": mean.tolist(), "std": std.tolist(),
            "constant_columns": [FEATURE_NAMES[i] for i in np.where(constant)[0]],
            "log1p_columns": sorted(LOG_COLUMNS), "calibration_seed": seed}
    z = apply_preprocessing(raw, prep)
    rng = np.random.default_rng(seed)
    n = len(z)
    count = min(pairs, n * (n - 1))
    a = rng.integers(n, size=count)
    b = (a + rng.integers(1, n, size=count)) % n
    scales = {}
    for group in GROUPS:
        idx = group_indices()[group]
        d = np.sqrt(np.mean((z[a][:, idx] - z[b][:, idx]) ** 2, axis=1))
        d = d[d > 0]
        scales[group] = float(np.median(d)) if len(d) else 1.0  # safe fallback for degenerate groups
    prep["group_scales"] = scales
    return prep


def _transform_columns(values):
    out = values.copy()
    for i, name in enumerate(FEATURE_NAMES):
        if name in LOG_COLUMNS:
            out[..., i] = np.log1p(np.maximum(out[..., i], 0))
    return out


def apply_preprocessing(raw, prep):
    """Same frozen transform for corpus rows and uploaded queries."""
    raw = np.atleast_2d(np.asarray(raw, dtype=np.float64))
    filled = np.where(np.isnan(raw), np.asarray(prep["medians"]), raw)
    z = (_transform_columns(filled) - np.asarray(prep["mean"])) / np.asarray(prep["std"])
    if not np.isfinite(z).all():
        raise ValueError("Preprocessed descriptors contain invalid values.")
    return z


def group_indices():
    return {g: [i for i, n in enumerate(FEATURE_NAMES) if group_of(n) == g] for g in GROUPS}


# ---------- distance ----------

def check_weights(weights):
    """Finite, nonnegative, at least one positive; returns normalised effective weights."""
    w = np.array([float(weights.get(g, 0.0)) for g in GROUPS])
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, nonnegative and not all zero.")
    return dict(zip(GROUPS, (w / w.sum()).tolist()))


def group_distances(z, q, scales):
    """Calibrated RMS distance per group: d_g / s_g, shape [N, groups]."""
    q = np.asarray(q).reshape(-1)
    cols = []
    for g in GROUPS:
        idx = group_indices()[g]
        cols.append(np.sqrt(np.mean((z[:, idx] - q[idx]) ** 2, axis=1)) / scales[g])
    return np.stack(cols, axis=1)


def weighted_rank(z, q, ids, weights, scales, exclude_id=None, allowed_ids=None, k=None):
    """Return (ranked [(id, distance)], per-result group contributions); ties broken by ID."""
    eff = check_weights(weights)
    parts = group_distances(z, q, scales) * np.array([eff[g] for g in GROUPS])
    total = parts.sum(axis=1)
    order = sorted(range(len(ids)), key=lambda i: (total[i], ids[i]))
    keep = [i for i in order if ids[i] != exclude_id and (allowed_ids is None or ids[i] in allowed_ids)]
    keep = keep[:k] if k else keep
    ranked = [(ids[i], float(total[i])) for i in keep]
    contributions = {ids[i]: dict(zip(GROUPS, parts[i].tolist())) for i in keep}
    return ranked, contributions


def attribute_filter(raw, ids, ranges):
    """IDs whose raw values fall in every given [low, high]; missing values never match."""
    mask = np.ones(len(ids), dtype=bool)
    for name, (low, high) in ranges.items():
        col = raw[:, FEATURE_NAMES.index(name)]
        mask &= ~np.isnan(col) & (col >= low) & (col <= high)
    return [ids[i] for i in np.where(mask)[0]]


# ---------- cache ----------

def cache_dir():
    return CACHE / REPRESENTATION


def extract_track(track):
    """Resume one descriptor row, tied to its audio, excerpt and settings."""
    identity = [CONFIG, track.audio_sha256, track.excerpt_start_s, track.excerpt_duration_s]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    point = cache_dir() / "checkpoints" / f"{key}.npy"
    try:
        if point.exists():
            vector = np.load(point, allow_pickle=False)
        else:
            vector = describe_file(track.audio_path, track.excerpt_start_s, track.excerpt_duration_s)
        if vector.shape != (len(FEATURE_NAMES),) or np.isinf(vector).any():
            raise ValueError("Invalid descriptor row; rebuild this cache.")
        if not point.exists():
            # Publish complete checkpoints so interrupted runs can resume safely.
            with tempfile.NamedTemporaryFile(dir=point.parent, suffix=".npy", delete=False) as target:
                np.save(target, vector, allow_pickle=False)
                temporary = target.name
            Path(temporary).replace(point)
        return vector, None
    except (ValueError, OSError, RuntimeError) as exc:
        return None, {"track_id": track.track_id, "stage": "handcrafted extraction", "error": str(exc)}


def build_cache(tracks, log=print, workers=1):
    """Extract every track, record failures, fit preprocessing and write the versioned cache."""
    root = cache_dir()
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    rows, ids, failures = [], [], []
    start = time.perf_counter()
    if workers < 1:
        raise ValueError("Use at least one extraction worker.")
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    try:
        results = pool.map(extract_track, tracks, chunksize=4) if pool else map(extract_track, tracks)
        for n, (track, (vector, failure)) in enumerate(zip(tracks, results), 1):
            if failure:
                failures.append(failure)
            else:
                rows.append(vector)
                ids.append(track.track_id)
            if n % 25 == 0 or n == len(tracks):
                log(f"handcrafted {n}/{len(tracks)} · {len(failures)} failed")
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    with (root / "failures.jsonl").open("w") as stream:
        for failure in failures:
            stream.write(json.dumps(failure) + "\n")
    if len(ids) < 2:
        raise ValueError("Fewer than two tracks extracted; see failures.jsonl.")
    raw = np.stack(rows)
    prep = fit_preprocessing(raw)
    z = apply_preprocessing(raw, prep)
    elapsed = time.perf_counter() - start
    np.save(root / "features_raw.npy", raw.astype(np.float32), allow_pickle=False)
    np.save(root / "missing_mask.npy", np.isnan(raw), allow_pickle=False)
    np.save(root / "features.npy", z.astype(np.float32), allow_pickle=False)
    (root / "track_ids.json").write_text(json.dumps(ids))
    (root / "feature_names.json").write_text(json.dumps(
        [{"name": n, "group": group_of(n), "unit": unit_of(n)} for n in FEATURE_NAMES], indent=1))
    (root / "group_spec.json").write_text(json.dumps(
        {"groups": group_indices(), "default_weights": {g: 1.0 for g in GROUPS},
         "calibration_scales": prep["group_scales"]}, indent=1))
    (root / "preprocessing.json").write_text(json.dumps(prep))
    spec = {"representation_id": REPRESENTATION, "cache_schema_version": 1, "config": CONFIG,
            "dimensions": len(FEATURE_NAMES), "metric": "weighted calibrated group RMS distance",
            "score_order": "ascending (smaller = more similar)",
            "manifest_sha256": manifest_fingerprint(tracks), "valid_tracks": len(ids),
            "failed_tracks": len(failures), "extraction_seconds": round(elapsed, 2),
            "workers": workers,
            "dependency_versions": {p: version(p) for p in ("librosa", "numpy", "scipy", "soundfile")}}
    (root / "spec.json").write_text(json.dumps(spec, indent=2))
    log(f"handcrafted cache: {len(ids)} tracks, {len(failures)} failures, {elapsed:.1f} s")
    return spec


def validate_cache(tracks):
    """Check reference coverage, frozen preprocessing and self-query exclusion."""
    store = HandcraftedStore(tracks)
    catalog = {track.track_id for track in tracks}
    failures = [json.loads(line) for line in (cache_dir() / "failures.jsonl").read_text().splitlines()]
    failed_ids = {item["track_id"] for item in failures}
    if set(store.ids) & failed_ids or set(store.ids) | failed_ids != catalog:
        raise ValueError("Feature rows and recorded failures must cover the catalog exactly.")
    if np.isinf(store.raw).any() or not np.array_equal(store.missing, np.isnan(store.raw)):
        raise ValueError("Raw descriptors or missing-value flags are invalid.")
    if not np.allclose(store.z, apply_preprocessing(store.raw, store.prep), atol=1e-4, rtol=1e-4):
        raise ValueError("Cached features do not match the frozen corpus preprocessing.")
    weights = {group: 1.0 for group in GROUPS}
    for track_id in (store.ids[0], store.ids[len(store.ids) // 2], store.ids[-1]):
        query = {"kind": "example", "value": track_id}
        values, raw, missing = store.query_fingerprint(query)
        expected, _, _ = store.fingerprint(track_id)
        if not np.array_equal(values, expected) or not np.array_equal(missing, np.isnan(raw)):
            raise ValueError("Query and reference fingerprints do not use the same scale.")
        ranked, _ = store.cached_search(query, weights)
        if track_id in dict(ranked) or not all(np.isfinite(distance) for _, distance in ranked):
            raise ValueError("Library queries must exclude themselves and return finite distances.")
    report = {"catalog_tracks": len(tracks), "valid_tracks": len(store.ids), "failed_tracks": len(failures),
              "dimensions": len(FEATURE_NAMES), "frozen_preprocessing": True, "query_fingerprints": True}
    (cache_dir() / "validation.json").write_text(json.dumps(report, indent=2))
    return report


class HandcraftedStore:
    """Loaded cache: raw table, scaled matrix, frozen preprocessing; aligned by track ID."""

    def __init__(self, tracks):
        root = cache_dir()
        if not (root / "spec.json").exists():
            raise ValueError("No handcrafted cache. Run python scripts/handcrafted.py extract --dataset <name>.")
        spec = json.loads((root / "spec.json").read_text())
        if spec["config"] != CONFIG or [f["name"] for f in json.loads((root / "feature_names.json").read_text())] != FEATURE_NAMES:
            raise ValueError("Handcrafted settings changed. Run python scripts/handcrafted.py extract --dataset <name> --rebuild.")
        if spec["manifest_sha256"] != manifest_fingerprint(tracks):
            raise ValueError("Manifest changed. Run python scripts/handcrafted.py extract --dataset <name> --rebuild.")
        self.ids = json.loads((root / "track_ids.json").read_text())
        self.raw = np.load(root / "features_raw.npy", allow_pickle=False).astype(np.float64)
        self.z = np.load(root / "features.npy", allow_pickle=False).astype(np.float64)
        self.missing = np.load(root / "missing_mask.npy", allow_pickle=False)
        self.prep = json.loads((root / "preprocessing.json").read_text())
        self.spec = spec
        shape = (len(self.ids), len(FEATURE_NAMES))
        if (len(self.ids) != len(set(self.ids)) or not set(self.ids) <= {track.track_id for track in tracks}
                or any(values.shape != shape for values in (self.raw, self.z, self.missing))
                or not np.isfinite(self.z).all()):
            raise ValueError("Handcrafted cache rows and IDs do not align. Rebuild it.")
        self.row = {track_id: i for i, track_id in enumerate(self.ids)}

    def query_vector(self, kind, value):
        """Library tracks reuse cached rows; uploads go through the same extractor and frozen scaler."""
        if kind == "example":
            if value not in self.row:
                raise ValueError("This track has no handcrafted descriptors (see failures.jsonl).")
            return self.z[self.row[value]], self.raw[self.row[value]], value
        if kind == "audio":
            from .dataset import file_hash
            key = file_hash(value)
            memo = self.__dict__.setdefault("_audio_queries", {})
            if key not in memo:
                if len(memo) >= 8:
                    memo.pop(next(iter(memo)))
                raw = describe_file(value)
                memo[key] = apply_preprocessing(raw, self.prep)[0], raw, None
            return memo[key]
        raise ValueError("Handcrafted search supports library songs and audio uploads, not text.")

    def search(self, kind, value, weights, allowed_ids=None, k=None):
        q, raw, exclude = self.query_vector(kind, value)
        ranked, parts = weighted_rank(self.z, q, self.ids, weights, self.prep["group_scales"],
                                      exclude_id=exclude, allowed_ids=allowed_ids, k=k)
        return ranked, parts, raw

    def cached_search(self, query, weights):
        """Full ranking for a query + weights, memoised (uploads keyed by file hash)."""
        from .dataset import file_hash
        kind, value = query["kind"], query["value"]
        key = (kind, file_hash(value) if kind == "audio" else value, tuple(sorted(weights.items())))
        memo = self.__dict__.setdefault("_memo", {})
        if key not in memo:
            if len(memo) >= 32:
                memo.pop(next(iter(memo)))  # bound memory for repeated uploads
            ranked, parts, _ = self.search(kind, value, weights)
            memo[key] = (ranked, parts)
        return memo[key]

    def attributes(self, ranges, allowed_ids=None):
        """Filter-only result on raw descriptors, in stable ID order."""
        ids = attribute_filter(self.raw, self.ids, {ATTRIBUTES[k]: v for k, v in ranges.items()})
        return sorted(i for i in ids if allowed_ids is None or i in allowed_ids)

    def fingerprint(self, track_id):
        """Standardised row clipped to +/-3 for display only, plus raw values and missing flags."""
        i = self.row[track_id]
        return np.clip(self.z[i], -3, 3), self.raw[i], self.missing[i]

    def query_fingerprint(self, query):
        """Display the active query using the same corpus scale as result fingerprints."""
        z, raw, _ = self.query_vector(query["kind"], query["value"])
        return np.clip(z, -3, 3), raw, np.isnan(raw)


# ---------- collection view (uses the shared filter/ordering functions, unchanged) ----------

def collection(tracks, store, state):
    """Metadata filter -> raw attribute ranges -> optional weighted query -> shared ordered_ids."""
    from .dataset import filter_tracks
    from .grid import ordered_ids
    filtered = filter_tracks(tracks, state["metadata_filter"], state["tag_group"], state["tag"])
    allowed = {t.track_id for t in filtered}
    if state["attribute_ranges"]:
        allowed &= set(store.attributes(state["attribute_ranges"]))
    ids = [t.track_id for t in filtered if t.track_id in allowed]
    matches, parts = None, {}
    if state["query"]:
        ranked, parts = store.cached_search(state["query"], state["weights"])
        matches = [(i, d) for i, d in ranked if i in allowed][:int(state["k"])]
    return ordered_ids(ids, state["order"], state["seed"], matches), matches, parts


def results_csv(lookup, ids, matches, state):
    """Export the displayed collection with ranks, distances, weights and ranges."""
    import csv
    import io
    ranks = {i: (n + 1, d) for n, (i, d) in enumerate(matches or [])}
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["view_position", "track_id", "title", "artist", "genre_tags", "similarity_rank",
                     "weighted_distance", "query_type", "weights", "attribute_ranges", "licence"])
    for position, track_id in enumerate(ids, 1):
        track = lookup[track_id]
        rank, distance = ranks.get(track_id, ("", ""))
        writer.writerow([position, track_id, track.title, track.artist, " | ".join(track.genre_tags or ()), rank,
                         distance, (state["query"] or {}).get("kind", "none"), json.dumps(state["weights"]),
                         json.dumps(state["attribute_ranges"]), track.licence])
    return buffer.getvalue()


def fingerprint_image(values, missing, cell=6, height=46):
    """Grouped heatmap strip: fixed column order, global -3..+3 scale (blue low, red high), grey = imputed."""
    from PIL import Image, ImageDraw, ImageFont
    groups = group_indices()
    gap = 4
    # Reserve room for short groups' labels without changing descriptor widths.
    font = ImageFont.load_default()
    widths = {g: max(len(groups[g]) * cell, int(font.getlength(g)) + 1) for g in GROUPS}
    width = sum(widths.values()) + gap * (len(GROUPS) - 1)
    image = Image.new("RGB", (width, height + 16), "#101824")
    draw = ImageDraw.Draw(image)
    x = 0
    for g in GROUPS:
        start = x
        for i in groups[g]:
            t = (float(values[i]) + 3) / 6            # 0 = -3 sd, 1 = +3 sd
            colour = (128, 128, 128) if missing[i] else (
                (int(255 * min(1, 2 * t)), int(255 * min(1, 2 * t, 2 - 2 * t)), int(255 * min(1, 2 - 2 * t))))
            draw.rectangle((x, 0, x + cell - 1, height), fill=colour)
            x += cell
        draw.text((start, height + 3), g, fill="#c0cede", font=font)
        x = start + widths[g] + gap
    return image
