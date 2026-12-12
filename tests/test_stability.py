"""Regression checks for paired identity and genre measurements."""
import numpy as np
from music_genome.analysis.stability.metrics import clusters, distances, paired_scores


def test_identity_and_genre_are_distinct_with_self_excluded():
    # Swapping two songs of the same genre loses identity but keeps their genre neighbours.
    points = np.array([0., .1, 1., 1.1])
    clean = abs(points[:, None] - points)
    edited = clean[[1, 0, 2, 3]]
    labels = np.array(["A", "A", "B", "B"])
    rows = paired_scores(clean, edited, labels, k=1)
    np.testing.assert_array_equal(rows["identity"], [0, 0, 1, 1])
    np.testing.assert_array_equal(rows["clean_precision"], np.ones(4))
    np.testing.assert_array_equal(rows["precision_change"], np.zeros(4))
    assert np.all(rows["relative_drift"][:2] > 0)
    assert clusters(clean, 2)[0] == clusters(clean, 2)[1]


def test_exact_control_has_zero_change():
    clean = distances(np.eye(4), np.eye(4))
    rows = paired_scores(clean, clean, np.array(["A", "B", "A", "B"]), k=2)
    np.testing.assert_array_equal(rows["identity"], np.ones(4))
    np.testing.assert_array_equal(rows["overlap"], np.ones(4))
    np.testing.assert_array_equal(rows["relative_drift"], np.zeros(4))
