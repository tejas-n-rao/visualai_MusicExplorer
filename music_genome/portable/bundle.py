"""Package validated reference features, pictures and analyses without recordings."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import zipfile
import zlib

import numpy as np

from .database import APPLICATION_ID, SCHEMA_VERSION, connect, read_asset

SCHEMA = """
CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE tracks (track_id TEXT PRIMARY KEY, title TEXT, artist TEXT, album TEXT, genre TEXT,
                     metadata_json TEXT NOT NULL);
CREATE TABLE assets (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, size INTEGER NOT NULL,
                     codec TEXT NOT NULL, content BLOB NOT NULL);
CREATE TABLE representations (name TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, metric TEXT NOT NULL,
    matrix_path TEXT NOT NULL REFERENCES assets(path), array_key TEXT, normalisation TEXT NOT NULL,
    config_json TEXT NOT NULL);
CREATE TABLE representation_tracks (representation TEXT REFERENCES representations(name),
    track_id TEXT REFERENCES tracks(track_id), row_index INTEGER NOT NULL,
    PRIMARY KEY (representation, track_id), UNIQUE (representation, row_index));
CREATE INDEX representation_track_ids ON representation_tracks(track_id, representation);
"""


def asset_sources(data, cache):
    """Include every handcrafted file; omit duplicate foundation/spectrogram extraction journals."""
    for name in ("metadata.csv", "inventory.csv", "preparation_report.json", "download_report.json"):
        path = data / name
        if path.exists():
            yield "data/" + name, path
    for name in ("clap_embeddings.npz", "mert_embeddings.npz", "similarity_diagnostics.json"):
        path = cache / name
        if path.exists():
            yield "cache/" + name, path
    for folder in ("handcrafted_v1", "spectrogram", "projections", "analysis"):
        for path in sorted((cache / folder).rglob("*")):
            relative = path.relative_to(cache)
            if (not path.is_file() or path.suffix == ".tmp"
                    or (folder == "spectrogram" and "checkpoints" in relative.parts)):
                continue
            yield "cache/" + relative.as_posix(), path


def add_asset(connection, name, content):
    """Store compressed bytes and their original checksum, not Python pickles."""
    compressed = zlib.compress(content, level=1)
    codec, stored = ("zlib", compressed) if len(compressed) < len(content) else ("raw", content)
    connection.execute("INSERT INTO assets VALUES (?,?,?,?,?)",
                       (name, hashlib.sha256(content).hexdigest(), len(content), codec, stored))


def build(output, data, cache, names=None):
    """Validate each registered space, then publish one complete database atomically."""
    from ..atlas_sources import REPRESENTATIONS, load_representation
    from ..dataset import load_manifest, manifest_fingerprint

    output, data, cache = Path(output), Path(data), Path(cache)
    names = list(REPRESENTATIONS if names is None else names)
    if not names or len(names) != len(set(names)) or not set(names) <= set(REPRESENTATIONS):
        raise ValueError("Choose distinct registered representations.")
    if output.exists():
        raise ValueError("Output already exists. Choose a new filename to preserve it.")
    tracks = load_manifest(data / "metadata.csv", verify_audio=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".building")
    if temporary.exists():
        raise ValueError(f"An incomplete build exists: {temporary}. Choose another output filename.")
    connection = sqlite3.connect(temporary)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(SCHEMA)
    connection.execute(f"PRAGMA application_id={APPLICATION_ID}")
    connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    coverage, common = {}, set(t.track_id for t in tracks)
    try:
        # Preserve exact files so collaborators can recover their usual cache paths.
        for index, (name, path) in enumerate(asset_sources(data, cache)):
            add_asset(connection, name, path.read_bytes())
            if index % 1000 == 0:
                print(f"Stored {index + 1:,} assets ({name})", flush=True)
        for track in tracks:
            row = asdict(track)
            # Audio paths are unavailable placeholders in the portable catalog.
            for field in ("audio_path", "source_audio_path"):
                row[field] = "audio/" + Path(row[field]).name
            connection.execute("INSERT INTO tracks VALUES (?,?,?,?,?,?)", (track.track_id, track.title,
                track.artist, track.album, (track.genre_tags or ("Unknown",))[0], json.dumps(row)))
        for name in names:
            aligned, matrix, config = load_representation(name, tracks)
            if name in ("CLAP", "MERT"):
                matrix_path, key, norm = f"cache/{name.lower()}_embeddings.npz", "embeddings", "l2"
                with np.load(cache / f"{name.lower()}_embeddings.npz", allow_pickle=False) as saved:
                    ids = saved["track_ids"].tolist()
            else:
                folder = "handcrafted_v1" if name == "Handcrafted" else f"spectrogram/{name}"
                matrix_path, key = f"cache/{folder}/features.npy", ""
                norm = "identity" if name == "Handcrafted" else "l2"
                ids = json.loads((cache / folder / "track_ids.json").read_text())
            if set(ids) != {t.track_id for t in aligned} or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid coverage or values: {name}")
            metric = config.get("projection_metric", "cosine")
            connection.execute("INSERT INTO representations VALUES (?,?,?,?,?,?,?)", (name, matrix.shape[1],
                metric, matrix_path, key, norm, json.dumps(config)))
            connection.executemany("INSERT INTO representation_tracks VALUES (?,?,?)",
                                   ((name, track_id, i) for i, track_id in enumerate(ids)))
            coverage[name] = {"tracks": len(ids), "dimensions": matrix.shape[1],
                              "missing_ids": sorted(set(t.track_id for t in tracks) - set(ids))}
            common &= set(ids)
            print(f"Validated {name}: {matrix.shape}", flush=True)
            del matrix
        report = {"schema": SCHEMA_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "catalog_tracks": len(tracks), "manifest_sha256": manifest_fingerprint(tracks),
                  "audio_included": False, "model_weights_included": False, "representations": coverage,
                  "common_track_ids": sorted(common)}
        connection.executemany("INSERT INTO info VALUES (?,?)", [(k, json.dumps(v)) for k, v in report.items()])
        add_asset(connection, "data/representation_coverage.json", json.dumps(report, indent=2).encode())
        if connection.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Representation IDs do not belong to the catalog.")
        connection.commit()
    except BaseException:
        connection.close()
        # Leave the incomplete file named .building; never publish it as a usable bundle.
        raise
    connection.close()
    temporary.replace(output)
    return report


def collaborator_zip(database, output):
    """Export exactly the requested CLAP/handcrafted assets plus catalog and coverage."""
    with connect(database) as connection, zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for (name,) in connection.execute("SELECT path FROM assets ORDER BY path"):
            if (name == "cache/clap_embeddings.npz" or name.startswith("cache/handcrafted_v1/")
                    or name in ("data/metadata.csv", "data/inventory.csv", "data/preparation_report.json",
                                "data/representation_coverage.json")):
                target = name.replace("cache/", "cache/fma_small/", 1) if name.startswith("cache/") else name.replace("data/", "data/fma_small/", 1)
                archive.writestr(target, read_asset(connection, name))
