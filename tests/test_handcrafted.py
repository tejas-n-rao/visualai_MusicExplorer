"""Person 2 handcrafted descriptors: synthetic fixtures only, no dataset needed."""
import numpy as np
import pytest

from music_genome import handcrafted as hc

SR = 22050


def clicks(bpm, seconds=12, tone=None):
    """Click track at a fixed tempo, optionally over a sine tone."""
    n = SR * seconds
    y = np.zeros(n)
    for t in np.arange(0, seconds, 60 / bpm):
        i = int(t * SR)
        y[i:i + 200] += np.hanning(400)[200:][: len(y[i:i + 200])]
    if tone:
        y += 0.2 * np.sin(2 * np.pi * tone * np.arange(n) / SR)
    return y.astype(np.float32)


@pytest.fixture(scope="module")
def corpus():
    """Six controlled signals with known tempo and brightness differences."""
    signals = [clicks(120, tone=220), clicks(120, tone=3520), clicks(90, tone=220),
               clicks(90, tone=3520), clicks(140, tone=440), clicks(70, tone=880)]
    raw = np.stack([hc.describe(y, SR) for y in signals])
    return raw, hc.fit_preprocessing(raw)


def test_t1_descriptors_finite_and_sensible(corpus):
    raw, _ = corpus
    names = hc.FEATURE_NAMES
    assert raw.shape == (6, len(names)) and np.isfinite(raw).all()
    tempo, centroid = names.index("rhythm.tempo_bpm"), names.index("timbre.centroid_hz_mean")
    assert raw[0, tempo] == pytest.approx(120, abs=8)
    assert raw[1, centroid] > 2 * raw[0, centroid]   # 3520 Hz tone is brighter than 220 Hz


def test_t1_short_and_silent_rejected():
    with pytest.raises(ValueError):
        hc.describe(np.zeros(SR), SR)                   # 1 s < minimum duration


def test_t2_fixed_order_and_groups():
    assert len(hc.FEATURE_NAMES) == len(set(hc.FEATURE_NAMES))
    groups = hc.group_indices()
    assert set(groups) == set(hc.GROUPS) and all(groups[g] for g in hc.GROUPS)
    assert sum(len(v) for v in groups.values()) == len(hc.FEATURE_NAMES)


def test_t3_preprocessing_frozen_and_safe(corpus):
    raw, prep = corpus
    broken = raw.copy()
    broken[0, 0] = np.nan                               # missing tempo is imputed, never zero
    z = hc.apply_preprocessing(broken, prep)
    assert np.isfinite(z).all()
    assert np.allclose(hc.apply_preprocessing(raw[:1], prep), hc.apply_preprocessing(raw, prep)[:1])


def test_t4_hand_calculated_distance():
    dims = len(hc.FEATURE_NAMES)
    z = np.zeros((2, dims))
    z[1, hc.group_indices()["dynamics"]] = [2.0, 2.0, 2.0]   # RMS distance 2 in dynamics only
    scales = {g: 1.0 for g in hc.GROUPS} | {"dynamics": 0.5}
    d = hc.group_distances(z, np.zeros(dims), scales)
    assert d[1, hc.GROUPS.index("dynamics")] == pytest.approx(4.0)   # 2 / 0.5
    ranked, _ = hc.weighted_rank(z, np.zeros(dims), ["a", "b"], {"dynamics": 1.0}, scales)
    assert ranked == [("a", 0.0), ("b", pytest.approx(4.0))]


def test_t4_t5_weights(corpus):
    raw, prep = corpus
    z = hc.apply_preprocessing(raw, prep)
    ids = [f"t{i}" for i in range(len(z))]
    base = {g: 1.0 for g in hc.GROUPS}
    a, _ = hc.weighted_rank(z, z[0], ids, base, prep["group_scales"], exclude_id="t0")
    b, _ = hc.weighted_rank(z, z[0], ids, {g: 7.0 for g in hc.GROUPS}, prep["group_scales"], exclude_id="t0")
    assert [i for i, _ in a] == [i for i, _ in b] and "t0" not in [i for i, _ in a]
    for bad in ({g: 0 for g in hc.GROUPS}, {**base, "rhythm": -1}, {**base, "timbre": np.inf}):
        with pytest.raises(ValueError):
            hc.check_weights(bad)
    _, parts = hc.weighted_rank(z, z[0], ids, {**base, "harmony": 0}, prep["group_scales"])
    assert all(p["harmony"] == 0 for p in parts.values())
    # Rhythm-only vs timbre-only rankings differ on this fixture (same tone vs same tempo).
    only = lambda g: [i for i, _ in hc.weighted_rank(z, z[0], ids, {x: float(x == g) for x in hc.GROUPS},
                                                     prep["group_scales"], exclude_id="t0")[0]]
    assert only("rhythm") != only("timbre")


def test_t6_attribute_ranges(corpus):
    raw, _ = corpus
    ids = [f"t{i}" for i in range(len(raw))]
    hit = hc.attribute_filter(raw, ids, {"rhythm.tempo_bpm": (110, 130)})
    assert "t0" in hit and "t2" not in hit
    with_nan = raw.copy()
    with_nan[0, 0] = np.nan
    assert "t0" not in hc.attribute_filter(with_nan, ids, {"rhythm.tempo_bpm": (0, 1000)})
    assert hc.attribute_filter(raw, ids, {}) == ids     # no ranges = no constraint


def test_t8_contributions_sum_to_distance(corpus):
    raw, prep = corpus
    z = hc.apply_preprocessing(raw, prep)
    ids = [f"t{i}" for i in range(len(z))]
    ranked, parts = hc.weighted_rank(z, z[2], ids, {g: 1.0 for g in hc.GROUPS}, prep["group_scales"])
    for track_id, distance in ranked:
        assert sum(parts[track_id].values()) == pytest.approx(distance)
    assert ranked[0] == ("t2", 0.0)                     # identical vector ranks first at distance 0


def test_collection_filters_before_ranking_and_exports_distances():
    """Ranges remove candidates before ranking; the CSV carries distances and weights."""
    from types import SimpleNamespace as T

    class Store:
        def attributes(self, ranges):
            return ["b", "c"]

        def cached_search(self, query, weights):
            return [("a", 0.1), ("b", 0.2), ("c", 0.3)], {}

    tracks = [T(track_id=i, title=i, artist="", album="", genre_tags=("Rock",), instrument_tags=None,
                mood_tags=None, licence="") for i in "abcd"]
    state = {"metadata_filter": "", "tag_group": "Genre", "tag": "", "attribute_ranges": {"Tempo (BPM)": (0, 1)},
             "query": {"kind": "example", "value": "d"}, "weights": {"rhythm": 1.0}, "k": 8,
             "order": "Similarity", "seed": 42}
    ids, matches, _ = hc.collection(tracks, Store(), state)
    assert ids == ["b", "c"] and matches == [("b", 0.2), ("c", 0.3)]
    text = hc.results_csv({t.track_id: t for t in tracks}, ids, matches, state)
    assert "weighted_distance" in text.splitlines()[0] and ",1,0.2," in text


@pytest.fixture
def feature_store(corpus, tracks):
    """A small real descriptor table without loading a corpus from disk."""
    raw, prep = corpus
    catalog = tracks[:len(raw)]
    store = hc.HandcraftedStore.__new__(hc.HandcraftedStore)
    store.ids = [track.track_id for track in catalog]
    store.row = {track_id: index for index, track_id in enumerate(store.ids)}
    store.raw, store.prep = raw.copy(), prep
    store.z = hc.apply_preprocessing(raw, prep)
    store.missing = np.isnan(raw)
    store.spec = {"failed_tracks": 0}
    return store, catalog


def test_query_fingerprint_shares_corpus_scale_and_upload_measurement(feature_store, tmp_path, monkeypatch):
    store, catalog = feature_store
    query = {"kind": "example", "value": catalog[0].track_id}
    actual = store.query_fingerprint(query)
    expected = store.fingerprint(catalog[0].track_id)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    # Upload fingerprints and rankings reuse the same measured row across weight changes.
    path = tmp_path / "query.wav"
    path.write_bytes(b"fixture identity one")
    measured = store.raw[1].copy()
    measured[0] = np.nan
    calls = []
    monkeypatch.setattr(hc, "describe_file", lambda value: (calls.append(value), measured.copy())[1])
    query = {"kind": "audio", "value": str(path)}
    store.cached_search(query, {group: 1 for group in hc.GROUPS})
    values, raw, missing = store.query_fingerprint(query)
    store.cached_search(query, {"timbre": 1})
    assert calls == [str(path)] and missing[0]
    np.testing.assert_allclose(values, np.clip(hc.apply_preprocessing(measured, store.prep)[0], -3, 3))
    path.write_bytes(b"fixture identity two")
    store.query_fingerprint(query)
    assert len(calls) == 2  # A changed file must not reuse the old fingerprint.


def test_extraction_resumes_valid_rows_and_validates_store(corpus, tracks, tmp_path, monkeypatch):
    raw, _ = corpus
    catalog = tracks[:len(raw)]
    monkeypatch.setattr(hc, "CACHE", tmp_path)
    lookup = {track.audio_path: row for track, row in zip(catalog, raw)}
    calls = []
    monkeypatch.setattr(hc, "describe_file", lambda path, *args: (calls.append(path), lookup[path].copy())[1])
    hc.build_cache(catalog, log=lambda message: None)
    assert len(calls) == len(catalog)
    hc.build_cache(catalog, log=lambda message: None)
    assert len(calls) == len(catalog)
    report = hc.validate_cache(catalog)
    assert report["valid_tracks"] == len(catalog) and report["failed_tracks"] == 0
    assert report["query_fingerprints"] and report["frozen_preprocessing"]


def test_query_fingerprint_stays_with_query_and_reset_clears_controls(feature_store, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import music_genome.dataset as dataset
    from music_genome.settings import ROOT

    store, catalog = feature_store
    st.cache_resource.clear()
    monkeypatch.setattr(dataset, "load_manifest", lambda: catalog)
    monkeypatch.setattr(hc, "HandcraftedStore", lambda tracks: store)
    app = AppTest.from_file(str(ROOT / "app_streamlit.py"))
    app.session_state["main_tab"] = "Querying / Exploring"
    app.session_state["representation_tab"] = "Handcrafted"
    app.run(timeout=30)
    assert not app.exception
    app.selectbox(key="hc_song").select(catalog[0].track_id)
    next(button for button in app.button if button.label == "Find similar").click().run()
    assert not app.exception
    assert "**Query fingerprint**" in [item.value for item in app.markdown]
    app.session_state["hc_view"]["selected_id"] = catalog[1].track_id
    app.run()
    assert app.session_state["hc_view"]["query"]["value"] == catalog[0].track_id
    assert "**Selected song fingerprint**" in [item.value for item in app.markdown]
    assert any(catalog[0].label in item.value for item in app.caption)
    app.slider(key="hc_w_rhythm").set_value(3.0)
    next(button for button in app.button if button.label == "Apply weights").click().run()
    assert app.session_state["hc_view"]["weights"]["rhythm"] == 3
    assert app.session_state["hc_preset"] is None  # hand-tuned weights are not a preset
    for g in hc.GROUPS:
        app.slider(key=f"hc_w_{g}").set_value(0.0)
    next(button for button in app.button if button.label == "Apply weights").click().run()
    assert app.error and app.session_state["hc_view"]["weights"]["rhythm"] == 3  # all-zero is rejected
    app.button(key="hc_reset").click().run()
    assert not app.exception and app.session_state["hc_view"]["query"] is None
    assert app.slider(key="hc_w_rhythm").value == 1
    assert app.session_state["hc_view"]["weights"]["rhythm"] == 1
    assert "**Query fingerprint**" not in [item.value for item in app.markdown]
    st.cache_resource.clear()


def test_presets_and_match_reason():
    from music_genome.ui import handcrafted as ui
    for weights in ui.PRESETS.values():
        hc.check_weights(weights)
    weights = {**ui.PRESETS["Beat"], "repetition": 0.0}
    # Rhythm contributes most only because it is weighted most; per unit of weight it is the closest.
    parts = {"rhythm": 0.3, "harmony": 0.2, "timbre": 0.1, "dynamics": 0.4, "texture": 0.5, "repetition": 0.0}
    assert ui.closest_groups(parts, weights) == ["rhythm", "timbre", "harmony", "dynamics", "texture"]
    assert ui.why(parts, weights) == "beat, tone"
