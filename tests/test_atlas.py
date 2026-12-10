"""Check projection provenance and lazy, ID-bound Atlas media."""
import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from music_genome.atlas_media import media_handler
from music_genome.projections import compute_projection, load_projection, projection_path, projection_spec
from music_genome.similarity import normalise
from music_genome.ui.atlas import atlas_frame, atlas_state


@pytest.mark.parametrize("model, metric", [("CLAP", "cosine"), ("MERT", "cosine"),
                                          ("stft_pca", "cosine"), ("Handcrafted", "euclidean")])
def test_projection_uses_vectors_preserves_ids_and_rejects_stale_settings(tracks, tmp_path, model, metric):
    matrix = normalise(np.random.default_rng(42).normal(size=(len(tracks), 8)))
    original = matrix.copy()
    config = {"model": model, "checkpoint": "test fixture", "revision": "test fixture", "projection_metric": metric}
    spec = projection_spec(tracks, matrix, config, "t-SNE")
    xy = compute_projection(tracks, matrix, spec, tmp_path)
    assert xy.shape == (20, 2) and np.isfinite(xy).all()
    np.testing.assert_array_equal(matrix, original)
    path = projection_path(spec, tmp_path)
    assert spec["metric"] == metric and path.name.startswith(model.lower() + "_tsne_")
    np.testing.assert_array_equal(load_projection(path, tracks[::-1], spec), xy[::-1])
    np.testing.assert_array_equal(compute_projection(tracks, matrix, spec, tmp_path), xy)
    with pytest.raises(ValueError, match="settings changed"):
        load_projection(path, tracks, {**spec, "seed": 7})
    changed = [replace(tracks[0], audio_sha256="changed"), *tracks[1:]]
    assert projection_spec(changed, matrix, config, "t-SNE") != spec
    frame = atlas_frame(tracks, xy, "http://127.0.0.1:1234")
    assert frame.track_id.tolist() == [track.track_id for track in tracks]
    assert frame.iloc[-1].audio.endswith("/audio/" + tracks[-1].track_id)
    assert frame.iloc[-1].thumbnail.endswith("/thumbnail/" + tracks[-1].track_id)


def test_atlas_groups_by_primary_genre_and_retains_full_tags(tracks):
    catalog = [replace(tracks[0], genre_tags=("Rock", "Indie Rock")), replace(tracks[1], genre_tags=None)]
    frame = atlas_frame(catalog, np.zeros((2, 2)), "http://127.0.0.1:1234")
    assert frame.genre.tolist() == ["Rock", "Unknown"]
    assert frame.iloc[0].genre_tags == "Rock, Indie Rock"
    assert "Indie Rock" in frame.iloc[0].description
    state = atlas_state({})
    assert state["charts"]["1"]["data"]["category"] == "genre"


def test_handcrafted_atlas_reuses_frozen_features_and_aligns_ids(tracks, monkeypatch):
    from types import SimpleNamespace
    from music_genome import handcrafted
    from music_genome.atlas_sources import load_representation

    matrix = np.arange(len(tracks) * 8, dtype=np.float32).reshape(len(tracks), 8)
    store = SimpleNamespace(ids=[track.track_id for track in reversed(tracks)], z=matrix,
                            prep={"mean": [1], "std": [2]},
                            spec={"config": {"version": 1}, "representation_id": "handcrafted_v1"})
    monkeypatch.setattr(handcrafted, "HandcraftedStore", lambda catalog: store)
    aligned, actual, config = load_representation("Handcrafted", tracks)
    assert [track.track_id for track in aligned] == store.ids
    np.testing.assert_array_equal(actual, matrix)
    assert config["projection_metric"] == "euclidean"
    assert config["representation_config"]["preprocessing"] == store.prep
    revision = config["revision"]
    store.prep = {"mean": [2], "std": [2]}
    assert load_representation("Handcrafted", tracks)[2]["revision"] != revision


def test_spectrogram_atlas_aligns_subset_and_records_fitted_model(tracks, monkeypatch):
    from music_genome.atlas_sources import load_representation
    from music_genome.spectro import store

    ids = [tracks[7].track_id, tracks[1].track_id, tracks[4].track_id, tracks[3].track_id]
    matrix = normalise(np.arange(1, 33, dtype=np.float32).reshape(4, 8))
    config = {"track_ids": ids, "csls_offsets": np.ones(4), "pca_model_sha256": "original-model"}
    monkeypatch.setattr(store, "load_features", lambda name, catalog: (matrix, config))
    aligned, actual, source = load_representation("stft_pca", tracks)
    assert [track.track_id for track in aligned] == ids
    np.testing.assert_array_equal(actual, matrix)
    first = projection_spec(aligned, actual, source, "UMAP")
    config["pca_model_sha256"] = "different-model"
    aligned, actual, source = load_representation("stft_pca", tracks)
    assert projection_spec(aligned, actual, source, "UMAP") != first


def test_lazy_media_is_bounded_and_cannot_read_outside_catalog(tracks):
    handler_type = media_handler(tracks)
    handler = handler_type.__new__(handler_type)
    statuses, headers = [], {}
    handler.send_response = statuses.append
    handler.send_header = lambda name, value: headers.update({name: value})
    handler.end_headers = lambda: None
    handler.send_error = statuses.append
    handler.path = "/audio/" + tracks[0].track_id
    handler.headers = {"Range": "bytes=2-5"}
    handler.wfile = io.BytesIO()
    handler.do_GET()
    assert statuses == [206]
    assert headers["Content-Length"] == "4"
    assert handler.wfile.getvalue() == open(tracks[0].audio_path, "rb").read()[2:6]
    handler.path, handler.headers, handler.wfile = "/thumbnail/" + tracks[-1].track_id, {}, io.BytesIO()
    handler.do_GET()
    assert Image.open(io.BytesIO(handler.wfile.getvalue())).size == (208, 208)
    handler.path = "/audio/not_in_the_catalog"
    handler.do_GET()
    assert statuses[-1] == 404
    handler.path = "/audio/../../private"
    handler.do_GET()
    assert statuses[-1] == 404
