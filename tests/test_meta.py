"""Cross-representation meta-analysis: scoring, fusion and statistics on small synthetic data."""
import numpy as np
import pytest

from music_genome import handcrafted, meta


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_handcrafted_scores_match_person_2_ranking():
    rng = np.random.default_rng(0)
    groups = handcrafted.group_indices()
    scales = {g: 1.0 + 0.1 * i for i, g in enumerate(groups)}
    z = rng.normal(size=(40, len(handcrafted.FEATURE_NAMES)))
    ids = [str(i) for i in range(40)]
    ranked, _ = handcrafted.weighted_rank(z, z[3], ids, {g: 1 for g in groups}, scales, exclude_id="3")
    scores = meta.mask_scores(meta.handcrafted_scores(z[[3]], z, groups, scales), np.array([3]))
    order = [ids[i] for i in np.argsort(-scores[0], kind="stable")[:39]]
    assert order == [i for i, _ in ranked]
    assert np.allclose(-scores[0][[int(i) for i, _ in ranked]], [d for _, d in ranked])


def test_joined_unit_vectors_equal_average_cosine():
    rng = np.random.default_rng(1)
    a, b = unit(rng.normal(size=(6, 5))), unit(rng.normal(size=(6, 9)))
    joined = unit(np.hstack([a, b]))
    assert np.allclose(joined @ joined.T, meta.concatenation_scores([a @ a.T, b @ b.T]))


def test_ranks_and_rank_fusion():
    scores = np.array([[0.9, 0.1, 0.5, -np.inf]])
    r = meta.ranks(scores)
    assert r.tolist() == [[1, 3, 2, 4]]
    fused = meta.rrf_scores([r, np.array([[2, 1, 3, 4]])])
    assert np.isclose(fused[0, 0], 1 / 61 + 1 / 62)
    assert fused[0].argmax() == 0


def test_precision_and_average_precision():
    scores = np.array([[0.9, 0.8, 0.7, 0.6, -np.inf]])
    relevant = np.array([[True, False, True, False, True]])
    assert meta.precision_at_k(scores, relevant, 2)[0] == 0.5
    # hits at ranks 1 and 3; the masked relevant item never counts.
    assert np.isclose(meta.average_precision(scores, relevant)[0], (1 + 2 / 3) / 2)


def test_agreement_measures():
    assert meta.jaccard_rows(np.array([[1, 2, 3]]), np.array([[2, 3, 4]]))[0] == 0.5
    x = np.array([[1.0, 2, 3, 4, -np.inf]])
    assert np.isclose(meta.spearman_rows(x, x)[0], 1)
    assert np.isclose(meta.spearman_rows(np.array([[1.0, 2, 3]]), np.array([[3.0, 2, 1]]))[0], -1)


def test_shapley_adds_up_and_is_fair():
    players = ["a", "b", "c"]
    # a adds 0.2 to any team, b adds 0.1, c adds nothing: credit must say exactly that.
    values = {frozenset(t): 0.1 + 0.2 * ("a" in t) + 0.1 * ("b" in t)
              for t in [(), *meta.subsets(players)]}
    credit = meta.shapley(values, players)
    assert credit == pytest.approx({"a": 0.2, "b": 0.1, "c": 0.0})
    assert sum(credit.values()) == pytest.approx(values[frozenset(players)] - values[frozenset()])


def test_holm_and_paired_test():
    assert meta.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    better = meta.paired_test(np.full(200, 0.5) + np.linspace(0, 0.01, 200), np.full(200, 0.4))
    assert better["ci95"][0] > 0 and better["p"] < 0.01


def test_stratified_queries_spread_over_genres():
    labels = np.array(["a"] * 30 + ["b"] * 30 + ["c"] * 30)
    chosen = meta.stratified_queries(labels, 10, seed=3)
    counts = sorted(np.unique(labels[chosen], return_counts=True)[1].tolist())
    assert len(set(chosen.tolist())) == 10 and counts == [3, 3, 4]
    assert np.array_equal(chosen, meta.stratified_queries(labels, 10, seed=3))
