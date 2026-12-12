"""Read a portable SQLite bundle and restore the existing cache contract."""
import hashlib
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import sqlite3
import zlib

SCHEMA_VERSION = 1
APPLICATION_ID = 0x4D474442  # MGDB


@contextmanager
def connect(path):
    """Open read-only, so browsing cannot change the distributed database."""
    path = Path(path).resolve()
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    if (connection.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID
            or connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION):
        connection.close()
        raise ValueError("Unsupported Music Genome SQLite database.")
    try:
        yield connection
    finally:
        connection.close()


def decode_asset(content, codec, size, digest):
    """Check the exact original bytes before using an asset."""
    if codec not in ("raw", "zlib"):
        raise ValueError("Unknown asset compression.")
    content = zlib.decompress(content) if codec == "zlib" else content
    if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("Database asset checksum mismatch.")
    return content


def read_asset(connection, path):
    row = connection.execute("SELECT content, codec, size, sha256 FROM assets WHERE path=?", (path,)).fetchone()
    if row is None:
        raise ValueError(f"Missing database asset: {path}")
    return decode_asset(*row)


def read_representation(connection, name):
    """Return matrix, row IDs and configuration; never infer alignment by row number."""
    import numpy as np

    row = connection.execute("SELECT matrix_path, array_key, normalisation, config_json, dimensions FROM representations WHERE name=?",
                             (name,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown representation: {name}")
    path, key, normalisation, config, dimensions = row
    loaded = np.load(io.BytesIO(read_asset(connection, path)), allow_pickle=False)
    if key:
        with loaded:
            matrix = loaded[key]
    else:
        matrix = loaded
    ids = [r[0] for r in connection.execute(
        "SELECT track_id FROM representation_tracks WHERE representation=? ORDER BY row_index", (name,))]
    if matrix.shape != (len(ids), dimensions) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid matrix shape or values: {name}")
    if normalisation == "l2":
        from ..similarity import normalise
        matrix = normalise(matrix)
    return matrix, ids, json.loads(config)


def safe_path(root, name):
    """Only restore relative data/cache paths inside the chosen folder."""
    relative = PurePosixPath(name)
    if (relative.is_absolute() or ".." in relative.parts or "\\" in name
            or not relative.parts or relative.parts[0] not in ("data", "cache")):
        raise ValueError(f"Unsafe asset path: {name}")
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Asset path escapes destination: {name}")
    return target


def materialize(database, destination):
    """Restore byte-identical caches once; keep downloaded audio entirely separate."""
    database, destination = Path(database).resolve(), Path(destination).resolve()
    identity = {"database": str(database), "size": database.stat().st_size,
                "mtime_ns": database.stat().st_mtime_ns, "schema": SCHEMA_VERSION}
    marker = destination / "ready.json"
    with connect(database) as connection:
        if marker.exists() and json.loads(marker.read_text()) == identity:
            return destination / "data", destination / "cache"
        destination.mkdir(parents=True, exist_ok=True)
        for name, content, codec, size, digest in connection.execute(
                "SELECT path, content, codec, size, sha256 FROM assets ORDER BY path"):
            target = safe_path(destination, name)
            content = decode_asset(content, codec, size, digest)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
            temporary.write_bytes(content)
            temporary.replace(target)
        temporary = marker.with_name(f"ready.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(identity))
        temporary.replace(marker)
    return destination / "data", destination / "cache"
