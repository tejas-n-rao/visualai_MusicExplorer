"""Person 2 analysis: synthetic descriptor tables with planted structure, no dataset needed."""
import numpy as np
import pytest

from music_genome import handcrafted as hc
from music_genome import handcrafted_eda as eda


@pytest.fixture(scope="module")
def planted():
    """Three genres separated only in the timbre group; every other column is noise."""
    rng = np.random.default_rng(0)
    labels = np.repeat(["A", "B", "C"], 20)
    raw = rng.normal(size=(60, len(hc.FEATURE_NAMES)))
    timbre = hc.group_indices()["timbre"]
    raw[:, timbre] += np.repeat([0.0, 4.0, 8.0], 20)[:, None]
    prep = hc.fit_preprocessing(raw)
    z = hc.apply_preprocessing(raw, prep)
    return labels, raw, z, eda.group_distance_matrices(z, prep["group_scales"])


def test_distance_matrices_match_search_metric(planted):
    _, _, z, mats = planted
    prep_scales = {g: 1.0 for g in hc.GROUPS}
    direct = hc.group_distances(z, z[3], prep_scales)
    assert np.allclose(eda.group_distance_matrices(z, prep_scales)[:, 3].T, direct, atol=1e-4)
    assert np.allclose(np.diagonal(mats, axis1=1, axis2=2), 0, atol=1e-3)


def test_ablation_finds_the_informative_group(planted):
    labels, _, _, mats = planted
    together, parts = eda.ablation(mats, labels, k=5)
    rows = {r["group"]: r for r in parts}
    assert rows["timbre"]["alone"] == pytest.approx(1.0)
    assert rows["timbre"]["removed_change"] < 0          # removing the only informative group hurts
    assert rows["rhythm"]["alone"] < 0.6 and together > eda.chance_precision(labels)
    assert eda.chance_precision(labels) == pytest.approx(19 / 59)


def test_primary_genres_and_unknown():
    class T:
        def __init__(self, i, g):
            self.track_id, self.genre_tags = i, g
    tracks = [T("a", ("Rock", "Punk")), T("b", None), T("c", ("Rock",))]
    labels = eda.primary_genres(tracks, ["a", "b", "c"])
    assert labels.tolist() == ["Rock", eda.UNKNOWN, "Rock"]
    assert eda.labelled(labels).tolist() == [True, False, True]


def test_compare_ranks_informative_space_first(planted):
    labels, raw, _, mats = planted
    timbre = raw[:, hc.group_indices()["timbre"]]
    noise = np.random.default_rng(1).normal(size=timbre.shape)
    rows = eda.compare({"noise": eda.cosine_distance(noise), "timbre": mats[hc.GROUPS.index("timbre")]}, labels, k=5)
    assert [r["name"] for r in rows] == ["timbre", "noise"]
    assert rows[0]["silhouette"] > 0.3 > rows[1]["silhouette"]
    assert np.allclose(np.diag(eda.cosine_distance(noise)), 0, atol=1e-9)
    assert rows[0]["ari"] == pytest.approx(1.0) and rows[0]["ami"] == pytest.approx(1.0)
    assert abs(rows[1]["ari"]) < 0.2 and abs(rows[1]["ami"]) < 0.2
    assert eda.best_possible(np.array(["a"] * 4 + ["b"] * 4), 7) == pytest.approx(3 / 7)
