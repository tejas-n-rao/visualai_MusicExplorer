"""Versioned caches for spectrogram feature images and their descriptor spaces.

Layout under CACHE/spectrogram/:
  checkpoints/<signature>/<hash>.npz   per-track images (resumable extraction)
  transforms/<stft|mel|cqt>/           images.npy [N,128,256] uint8, track_ids.json, spec.json
  <transform>_<descriptor>/            features.npy [N,D] float32, csls_offsets.npy [N] float32,
                                       track_ids.json, spec.json
  failures.jsonl                       one line per failed track and stage
"""
import hashlib
import json
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from ..dataset import file_hash, manifest_fingerprint
from ..settings import CACHE
from ..similarity import csls_offsets, normalise
from . import descriptors, transforms

SCHEMA_VERSION = 2
# CSLS (Conneau et al. 2018): rank by 2*cos(q, x) - r_x, where r_x is x's mean cosine to its
# k nearest corpus neighbours. It demotes hub tracks; see docs/SPECTROGRAM_ANALYSIS.md.
HUBNESS_CORRECTION = {"method": "CSLS", "neighbours": 10,
                      "applies_to": "ranking order only; reported scores stay raw cosine"}
ROOT = CACHE / "spectrogram"
REPRESENTATIONS = tuple(f"{t}_{d}" for t in transforms.TRANSFORMS for d in descriptors.DESCRIPTORS)


def split(representation):
    """Split a declared transform/descriptor pair."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown spectrogram representation: {representation}")
    return tuple(representation.split("_"))


def label(representation):
    transform, descriptor = split(representation)
    return f"{transforms.LABELS[transform]} + {descriptors.LABELS[descriptor]}"


def representation_config(representation):
    """Everything that must match between the corpus cache and a new query."""
    transform, descriptor = split(representation)
    return {"representation_id": representation, "transform": transform, "descriptor": descriptor,
            "transform_config": transforms.TRANSFORM_CONFIG, "descriptor_config": descriptors.CONFIG[descriptor],
            "metric": "cosine similarity", "score_order": "descending",
            "hubness_correction": HUBNESS_CORRECTION, "version": SCHEMA_VERSION}


def dependency_versions():
    result = {}
    for name in ("numpy", "scipy", "librosa", "scikit-image", "soundfile"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def write_atomic(path, writer):
    """Write to a temporary file, then replace, so readers never see half a cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        writer(stream)
    temporary.replace(path)


def write_json(path, value):
    write_atomic(path, lambda stream: stream.write((json.dumps(value, indent=2) + "\n").encode()))


class ImageJournal:
    """Checkpoint each track's three feature images so long runs can resume."""

    def __init__(self):
        signature = hashlib.sha256(json.dumps(transforms.TRANSFORM_CONFIG, sort_keys=True).encode()).hexdigest()[:16]
        self.root = ROOT / "checkpoints" / signature

    @staticmethod
    def identity(track):
        return {"track_id": track.track_id, "audio_sha256": track.audio_sha256,
                "start": track.excerpt_start_s, "duration": track.excerpt_duration_s}

    def path(self, track):
        # Hash the identity instead of using arbitrary IDs as file names.
        key = hashlib.sha256(json.dumps(self.identity(track), sort_keys=True).encode()).hexdigest()
        return self.root / f"{key}.npz"

    def load(self, track):
        path = self.path(track)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["identity"])) != self.identity(track):
                raise ValueError(f"Wrong checkpoint identity for {track.track_id}")
            return {name: data[name] for name in transforms.TRANSFORMS}, float(data["valid_s"])

    def save(self, track, images, valid_s):
        write_atomic(self.path(track), lambda stream: np.savez_compressed(
            stream, identity=json.dumps(self.identity(track)), valid_s=valid_s, **images))


def save_transform_images(transform, ids, stack, valid, tracks):
    folder = ROOT / "transforms" / transform
    write_atomic(folder / "images.npy", lambda stream: np.save(stream, stack))
    write_json(folder / "track_ids.json", ids)
    write_json(folder / "valid_seconds.json", valid)
    write_json(folder / "spec.json", {"transform": transform, "cache_schema_version": SCHEMA_VERSION,
                                      "transform_config": transforms.TRANSFORM_CONFIG,
                                      "manifest_sha256": manifest_fingerprint(tracks), "valid_items": len(ids),
                                      "shape": list(stack.shape), "dependency_versions": dependency_versions()})


def save_features(representation, ids, matrix, tracks):
    folder = ROOT / representation
    offsets = csls_offsets(matrix, HUBNESS_CORRECTION["neighbours"])
    write_atomic(folder / "features.npy", lambda stream: np.save(stream, matrix.astype(np.float32)))
    write_atomic(folder / "csls_offsets.npy", lambda stream: np.save(stream, offsets))
    write_json(folder / "track_ids.json", ids)
    config = representation_config(representation)
    if split(representation)[1] == "pca":
        _, metadata = load_pca(split(representation)[0])
        config.update(pca_model_sha256=metadata["model_sha256"], pca_retained_variance=metadata["retained_variance"])
    write_json(folder / "spec.json", {**config,
                                      "cache_schema_version": SCHEMA_VERSION, "dimensions": int(matrix.shape[1]),
                                      "manifest_sha256": manifest_fingerprint(tracks), "valid_items": len(ids),
                                      "normalisation": "L2", "dependency_versions": dependency_versions()})


def save_pca(transform, model, tracks, ids):
    """Persist numerical PCA parameters, separate from query state and images."""
    folder = ROOT / f"{transform}_pca"
    path = folder / "pca_model.npz"
    write_atomic(path, lambda stream: np.savez(stream, **model))
    write_json(folder / "pca.json", {"descriptor_config": descriptors.PCA,
        "manifest_sha256": manifest_fingerprint(tracks), "fit_track_ids": ids,
        "input_dimensions": len(model["mean"]), "components": len(model["components"]),
        "retained_variance": float(model["explained_variance_ratio"].sum()),
        "model_sha256": file_hash(path)})


@lru_cache(maxsize=3)
def _pca(folder_name, model_mtime, metadata_mtime):
    folder = Path(folder_name)
    metadata = json.loads((folder / "pca.json").read_text())
    path = folder / "pca_model.npz"
    if metadata["descriptor_config"] != descriptors.PCA or file_hash(path) != metadata["model_sha256"]:
        raise ValueError("PCA configuration/model changed. Rebuild this representation.")
    with np.load(path, allow_pickle=False) as data:
        model = {name: data[name] for name in ("mean", "components", "explained_variance_ratio")}
    if (model["components"].shape != (metadata["components"], metadata["input_dimensions"])
            or model["mean"].shape != (metadata["input_dimensions"],)
            or model["explained_variance_ratio"].shape != (metadata["components"],)
            or not all(np.isfinite(value).all() for value in model.values())
            or not np.isclose(model["explained_variance_ratio"].sum(dtype=np.float64), metadata["retained_variance"], atol=1e-6)
            or metadata["retained_variance"] < descriptors.PCA["retained_variance"] - 1e-6):
        raise ValueError("Invalid fitted PCA model.")
    for value in model.values():
        value.flags.writeable = False
    return model, metadata


def load_pca(transform):
    folder = ROOT / f"{transform}_pca"
    try:
        return _pca(str(folder), (folder / "pca_model.npz").stat().st_mtime_ns,
                    (folder / "pca.json").stat().st_mtime_ns)
    except FileNotFoundError as exc:
        raise ValueError("No fitted PCA model. Extract the PCA descriptors first.") from exc


def read_checked(folder, tracks, expected):
    """Read spec + IDs and reject caches built from another manifest or configuration."""
    rebuild = "Run python extract_spectrograms.py to rebuild the spectrogram caches."
    if not (folder / "spec.json").exists():
        raise ValueError(f"No spectrogram cache at {folder.name}. {rebuild}")
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    ids = json.loads((folder / "track_ids.json").read_text(encoding="utf-8"))
    if spec.get("cache_schema_version") != SCHEMA_VERSION or any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{folder.name} cache uses different settings. {rebuild}")
    if spec.get("manifest_sha256") != manifest_fingerprint(tracks):
        raise ValueError(f"Audio or manifest changed since {folder.name} was built. {rebuild}")
    known = {t.track_id for t in tracks}
    if len(set(ids)) != len(ids) or not set(ids) <= known or len(ids) != spec.get("valid_items"):
        raise ValueError(f"{folder.name} track IDs do not match the manifest. {rebuild}")
    return spec, ids


def manifest_order(ids, tracks):
    """Reorder cache rows to manifest order; never assume caches share row order."""
    position = {track_id: i for i, track_id in enumerate(ids)}
    ordered = [t.track_id for t in tracks if t.track_id in position]
    return ordered, [position[track_id] for track_id in ordered]


def load_features(representation, tracks):
    """Return (unit matrix, config) where config['track_ids'] names each row."""
    expected = {key: value for key, value in representation_config(representation).items()}
    spec, ids = read_checked(ROOT / representation, tracks, expected)
    if split(representation)[1] == "pca":
        _, metadata = load_pca(split(representation)[0])
        if (metadata["manifest_sha256"] != manifest_fingerprint(tracks)
                or spec.get("pca_model_sha256") != metadata["model_sha256"]):
            raise ValueError("PCA features and fitted reference model differ. Rebuild this representation.")
    matrix = np.load(ROOT / representation / "features.npy", allow_pickle=False)
    if matrix.shape != (len(ids), spec["dimensions"]):
        raise ValueError(f"{representation} feature cache has an invalid shape.")
    offsets = np.load(ROOT / representation / "csls_offsets.npy", allow_pickle=False)
    if offsets.shape != (len(ids),) or not np.isfinite(offsets).all():
        raise ValueError(f"{representation} CSLS offsets are invalid. Run python extract_spectrograms.py.")
    ordered, rows = manifest_order(ids, tracks)
    return normalise(matrix[rows]), {**spec, "track_ids": ordered, "csls_offsets": offsets[rows]}


@lru_cache(maxsize=8)
def _images(transform, fingerprint, mtime):
    folder = ROOT / "transforms" / transform
    ids = json.loads((folder / "track_ids.json").read_text(encoding="utf-8"))
    valid = json.loads((folder / "valid_seconds.json").read_text(encoding="utf-8"))
    stack = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
    return {track_id: (stack[i], valid[i]) for i, track_id in enumerate(ids)}


def load_images(transform, tracks):
    """Map track ID -> (uint8 feature image, valid seconds) for thumbnails."""
    folder = ROOT / "transforms" / transform
    read_checked(folder, tracks, {"transform": transform, "transform_config": transforms.TRANSFORM_CONFIG})
    return _images(transform, manifest_fingerprint(tracks), (folder / "images.npy").stat().st_mtime_ns)


class SpectrogramEncoder:
    """Query adapter: the same waveform, transform, resize and descriptor as the corpus."""

    def __init__(self, representation):
        self.representation = representation
        self.transform, self.descriptor = split(representation)

    @property
    def config(self):
        config = representation_config(self.representation)
        if self.descriptor == "pca":
            config["pca_model_sha256"] = load_pca(self.transform)[1]["model_sha256"]
        return config

    def encode_image(self, path):
        images, valid_s = transforms.feature_images(path, (self.transform,))
        return images[self.transform], valid_s

    def encode_audio(self, path):
        model = load_pca(self.transform)[0] if self.descriptor == "pca" else None
        return descriptors.describe(self.encode_image(path)[0], self.descriptor, model)
