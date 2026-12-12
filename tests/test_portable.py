"""Check portable feature identity, ID alignment and operation without audio."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import zipfile
import zlib

import numpy as np
import pytest

from music_genome import features
from music_genome.dataset import load_manifest, manifest_fingerprint
from music_genome.portable.bundle import build, collaborator_zip
from music_genome.portable.database import connect, materialize, read_asset, read_representation, safe_path
from music_genome.settings import MODELS, REVISIONS
from music_genome.similarity import normalise


@pytest.fixture
def portable_bundle(tmp_path, tracks, monkeypatch):
    data, cache = tmp_path / "source/data", tmp_path / "source/cache"
    data.mkdir(parents=True)
    cache.mkdir()
    rows = [asdict(track) for track in tracks[:3]]
    for row in rows:
        for field in ("genre_tags", "instrument_tags", "mood_tags"):
            row[field] = json.dumps(row[field])
        row["audio_path"] = "audio/absent.mp3"
        row["source_audio_path"] = "audio/absent.mp3"
    with (data / "metadata.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    catalog = load_manifest(data / "metadata.csv", verify_audio=False)
    expected = normalise(np.array([[1, 2], [3, 1], [-1, 2]], dtype=np.float32))
    for model in ("CLAP", "MERT"):
        config = {"model": model, "checkpoint": MODELS[model], "revision": REVISIONS[model], "version": 1,
                  "manifest_sha256": manifest_fingerprint(catalog), "dimensions": 2}
        # Save out of catalog order; readers must use the associated IDs.
        np.savez_compressed(cache / f"{model.lower()}_embeddings.npz", embeddings=expected[::-1],
                            track_ids=[t.track_id for t in catalog][::-1], config=json.dumps(config))
    (cache / "handcrafted_v1").mkdir()
    (cache / "handcrafted_v1/preprocessing.json").write_text('{"frozen":true}')
    monkeypatch.setattr(features, "CACHE", cache)
    output = tmp_path / "bundle.sqlite"
    report = build(output, data, cache, names=["CLAP", "MERT"])
    return output, data, cache, catalog, expected, report


def test_roundtrip_preserves_original_caches_and_id_alignment(portable_bundle, tmp_path):
    database, source_data, source_cache, catalog, expected, report = portable_bundle
    with connect(database) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        matrix, ids, _ = read_representation(connection, "CLAP")
        rows = {track_id: row for track_id, row in zip(ids, matrix)}
        np.testing.assert_allclose([rows[t.track_id] for t in catalog], expected, atol=1e-7)
        assert read_asset(connection, "cache/clap_embeddings.npz") == (source_cache / "clap_embeddings.npz").read_bytes()
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM tracks")
    data, cache = materialize(database, tmp_path / "restored")
    assert (data / "metadata.csv").read_bytes() == (source_data / "metadata.csv").read_bytes()
    assert (cache / "mert_embeddings.npz").read_bytes() == (source_cache / "mert_embeddings.npz").read_bytes()
    restored = load_manifest(data / "metadata.csv", verify_audio=False)
    assert all(not Path(t.audio_path).exists() for t in restored)
    assert manifest_fingerprint(restored) == report["manifest_sha256"]
    assert len(report["common_track_ids"]) == 3
    first_modified = (cache / "clap_embeddings.npz").stat().st_mtime_ns
    materialize(database, tmp_path / "restored")
    assert (cache / "clap_embeddings.npz").stat().st_mtime_ns == first_modified


def test_collaborator_zip_contains_exact_requested_files(portable_bundle, tmp_path):
    database, _, cache, *_ = portable_bundle
    output = tmp_path / "collaborator.zip"
    collaborator_zip(database, output)
    with zipfile.ZipFile(output) as archive:
        assert archive.read("cache/fma_small/clap_embeddings.npz") == (cache / "clap_embeddings.npz").read_bytes()
        assert archive.read("cache/fma_small/handcrafted_v1/preprocessing.json") == b'{"frozen":true}'
        assert "data/fma_small/representation_coverage.json" in archive.namelist()
        assert not any(name.endswith(".mp3") for name in archive.namelist())


def test_corrupt_asset_and_path_escape_are_rejected(portable_bundle, tmp_path):
    database, *_ = portable_bundle
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE assets SET content=? WHERE path='cache/clap_embeddings.npz'", (b"corrupt",))
    with connect(database) as connection, pytest.raises((ValueError, zlib.error)):
        read_asset(connection, "cache/clap_embeddings.npz")
    for name in ("../escape", "/tmp/escape", "cache/../../escape", "cache\\escape", "other/file"):
        with pytest.raises(ValueError):
            safe_path(tmp_path, name)


def test_audio_free_queries_do_not_construct_an_encoder(tracks, monkeypatch):
    from music_genome import playback, settings
    from music_genome.explorer import Explorer
    from music_genome.portable import prompts

    monkeypatch.setattr(settings, "AUDIO_ENABLED", False)
    monkeypatch.setattr(playback, "AUDIO_ENABLED", False)
    explorer = Explorer(tracks[:3])
    matrix = normalise(np.array([[1, 2], [3, 1], [-1, 2]], dtype=np.float32))
    explorer.features["CLAP"] = matrix, {}
    monkeypatch.setattr(prompts, "text_bank", lambda tracks: {"Saved prompt": matrix[0]})
    monkeypatch.setattr(explorer, "encoder", lambda model: pytest.fail("Model construction in audio-free mode"))
    assert explorer.query_preview({"kind": "example", "value": tracks[0].track_id}) is None
    assert tracks[0].track_id not in dict(explorer.retrieve("CLAP", {"kind": "example", "value": tracks[0].track_id}))
    assert explorer.retrieve("CLAP", {"kind": "text", "value": "Saved prompt"})[0][0] == tracks[0].track_id
    with pytest.raises(ValueError, match="saved CLAP prompt"):
        explorer.retrieve("CLAP", {"kind": "text", "value": "Uncached prompt"})
