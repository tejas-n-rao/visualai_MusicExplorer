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
