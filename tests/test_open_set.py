import numpy as np
import pytest

from kumite.open_set import (
    EMPTY,
    fit_unknown_threshold,
    insert_unknown,
    max_similarity_by_id,
    mean_vector_by_id,
    single_truth_ap,
    top_ids,
)

UNKNOWN = 9


def test_single_truth_ap_hand_values() -> None:
    ranked = np.array([[3, 1, 2], [1, 3, 2], [1, 2, 3], [1, 2, 4], [1, EMPTY, EMPTY]])
    ap = single_truth_ap(np.array([3, 3, 3, 3, 3]), ranked)
    np.testing.assert_allclose(ap, [1, 1 / 2, 1 / 3, 0, 0])


def test_single_truth_ap_rejects_duplicates_and_bad_truth() -> None:
    with pytest.raises(ValueError, match="2 回以上"):
        single_truth_ap(np.array([1]), np.array([[1, 2, 1]]))
    with pytest.raises(ValueError, match="負"):
        single_truth_ap(np.array([EMPTY]), np.array([[1, EMPTY]]))
    with pytest.raises(ValueError, match="形"):
        single_truth_ap(np.array([1, 2]), np.array([[1, 2]]))


def test_max_similarity_matches_loop() -> None:
    rng = np.random.default_rng(0)
    queries, gallery = rng.normal(size=(5, 4)), rng.normal(size=(12, 4))
    ids = rng.choice([0, 2, 3, 5], 12)
    scores = max_similarity_by_id(queries, gallery, ids, 6)
    for q in range(5):
        for i in range(6):
            own = [float(queries[q] @ g) for g, j in zip(gallery, ids, strict=True) if j == i]
            assert scores[q, i] == pytest.approx(max(own, default=-np.inf))


@pytest.mark.parametrize("bad", [6, -1])
def test_gallery_rejects_unknown_label(bad: int) -> None:
    gallery = np.eye(3)
    ids = np.array([0, 1, bad])
    with pytest.raises(ValueError, match="個体ではない"):
        max_similarity_by_id(gallery, gallery, ids, 6)
    with pytest.raises(ValueError, match="個体ではない"):
        mean_vector_by_id(gallery, ids, 6)


def test_mean_vector() -> None:
    vectors, present = mean_vector_by_id(
        np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]]), np.array([4, 4, 1]), 5
    )
    assert present.tolist() == [1, 4]
    np.testing.assert_allclose(vectors, [[0, 1], [2**-0.5, 2**-0.5]], atol=1e-6)


def test_top_ids_ties_and_missing() -> None:
    ids, scores = top_ids(np.array([[0.5, 0.9, 0.5, -np.inf]]), 4)
    assert ids.tolist() == [[1, 0, 2, EMPTY]]
    assert scores[0, 0] == 0.9
    with pytest.raises(ValueError, match="NaN"):
        top_ids(np.array([[np.nan, 1.0]]), 1)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0.95, [UNKNOWN, 1, 2]),  # 全候補が閾値未満
        (0.9, [1, UNKNOWN, 2]),  # 同点の候補は未知より前
        (0.5, [1, 2, UNKNOWN]),
        (0.1, [1, 2, 3]),  # 全候補が閾値以上なら未知は入らない
    ],
)
def test_insert_unknown_position(threshold: float, expected: list[int]) -> None:
    ids, scores = np.array([[1, 2, 3]]), np.array([[0.9, 0.5, 0.2]])
    assert insert_unknown(ids, scores, threshold, UNKNOWN).tolist() == [expected]


def test_insert_unknown_with_short_candidates_and_bad_input() -> None:
    ids, scores = np.array([[1, EMPTY, EMPTY]]), np.array([[0.9, -np.inf, -np.inf]])
    assert insert_unknown(ids, scores, 0.5, UNKNOWN).tolist() == [[1, UNKNOWN, EMPTY]]
    with pytest.raises(ValueError, match="降順"):
        insert_unknown(np.array([[1, 2]]), np.array([[0.1, 0.2]]), 0.5, UNKNOWN)
    with pytest.raises(ValueError, match="有限"):
        insert_unknown(ids, scores, float("nan"), UNKNOWN)


def _map_at(truth: np.ndarray, ids: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    return float(single_truth_ap(truth, insert_unknown(ids, scores, threshold, UNKNOWN)).mean())


def test_threshold_separates_known_from_unknown() -> None:
    truth = np.array([1, 2, UNKNOWN, UNKNOWN])
    ids = np.array([[1, 5], [2, 5], [3, 5], [4, 5]])
    scores = np.array([[0.9, 0.1], [0.8, 0.1], [0.4, 0.1], [0.3, 0.1]])
    threshold, value = fit_unknown_threshold(truth, ids, scores, UNKNOWN)
    assert 0.4 < threshold <= 0.8
    assert value == 1.0


def test_threshold_uses_lower_candidates() -> None:
    """最良の閾値が 1 位の点数の範囲より下にある例。未知は 3 位に置くのが最も良い。"""
    truth = np.array([2, 2, 2, UNKNOWN])
    ids = np.array([[1, 2, 3]] * 4)
    scores = np.array([[0.9, 0.6, 0.1], [0.8, 0.5, 0.1], [0.7, 0.5, 0.1], [0.8, 0.4, 0.1]])
    threshold, value = fit_unknown_threshold(truth, ids, scores, UNKNOWN)
    assert threshold == 0.5 < scores[:, 0].min()
    assert value == pytest.approx((3 / 2 + 1 / 2) / 4)


def test_threshold_can_exceed_or_undercut_every_score() -> None:
    ids, scores = np.array([[1, 2], [3, 4]]), np.array([[0.9, 0.3], [0.8, 0.2]], dtype=np.float32)
    threshold, value = fit_unknown_threshold(np.full(2, UNKNOWN), ids, scores, UNKNOWN)
    assert value == 1.0 and threshold > scores.max()
    assert insert_unknown(ids, scores, threshold, UNKNOWN)[:, 0].tolist() == [UNKNOWN] * 2
    threshold, value = fit_unknown_threshold(np.array([2, 4]), ids, scores, UNKNOWN)
    assert value == 0.5 and threshold == float(scores.min())
    np.testing.assert_array_equal(insert_unknown(ids, scores, threshold, UNKNOWN), ids)


@pytest.mark.parametrize("seed", range(20))
def test_threshold_matches_exhaustive_search(seed: int) -> None:
    """同点と欠けた候補を含む float32 の乱数で、あらゆる区間を総当たりした最大値と一致する。"""
    rng = np.random.default_rng(seed)
    n, k = 12, 5
    ids = np.stack([rng.permutation(UNKNOWN)[:k] for _ in range(n)])
    scores = -np.sort(-rng.integers(-6, 7, (n, k)) / np.float32(7), axis=1).astype(np.float32)
    ids[0, 3:], scores[0, 3:] = EMPTY, -np.inf
    truth = np.where(rng.random(n) < 0.4, UNKNOWN, ids[np.arange(n), rng.integers(0, 3, n)])
    threshold, value = fit_unknown_threshold(truth, ids, scores, UNKNOWN)
    edges = np.unique(scores[np.isfinite(scores)]).astype(np.float64)
    tried = np.r_[edges[0] - 1, edges, (edges[1:] + edges[:-1]) / 2, edges[-1] + 1]
    values = [_map_at(truth, ids, scores, float(t)) for t in tried]
    assert value == pytest.approx(max(values), abs=1e-12)
    assert _map_at(truth, ids, scores, threshold) == pytest.approx(value, abs=1e-12)
    lower = [_map_at(truth, ids, scores, float(t)) for t in edges[edges < threshold]]
    assert max(lower, default=0.0) < value - 1e-12  # 同点なら最も低い閾値


def test_threshold_rejects_bad_scores() -> None:
    truth, ids = np.array([1]), np.array([[1, 2]])
    for scores in ([[0.1, 0.2]], [[np.nan, 0.1]], [[-np.inf, -np.inf]]):
        with pytest.raises(ValueError):
            fit_unknown_threshold(truth, ids, np.array(scores), UNKNOWN)
    with pytest.raises(ValueError, match="クエリがありません"):
        fit_unknown_threshold(truth[:0], ids[:0], np.empty((0, 2)), UNKNOWN)
