"""`kumite.multilabel_folds` の契約。"""

import numpy as np
import pytest

from kumite.crossfit import Split
from kumite.multilabel_folds import (
    build_unit_folds,
    iterative_multilabel_stratified_folds,
    validate_unit_folds,
)


def _labels(n: int = 100, n_labels: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((n, n_labels)) < 0.2).astype(np.int64)


def _ids(n: int) -> np.ndarray:
    return np.array([f"u{i}" for i in range(n)])


def test_folds_are_balanced_and_cover_every_row() -> None:
    labels = _labels(100)

    folds = iterative_multilabel_stratified_folds(labels, n_splits=5, seed=42)

    assert folds.shape == (100,)
    assert sorted(np.unique(folds).tolist()) == [0, 1, 2, 3, 4]
    counts = np.bincount(folds, minlength=5)
    assert counts.max() - counts.min() <= 1
    for label in range(labels.shape[1]):
        per_fold = np.array([int(labels[folds == f, label].sum()) for f in range(5)])
        assert per_fold.max() - per_fold.min() <= 1


def test_folds_are_deterministic_for_a_fixed_seed() -> None:
    labels = _labels(80)

    first = iterative_multilabel_stratified_folds(labels, seed=42)
    again = iterative_multilabel_stratified_folds(labels, seed=42)
    other = iterative_multilabel_stratified_folds(labels, seed=1)

    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_all_negative_rows_are_spread_across_folds() -> None:
    """陽性が 1 件も無い行だけの入力でも、容量に従って均等に配る。"""
    labels = np.zeros((25, 3), dtype=np.int64)

    folds = iterative_multilabel_stratified_folds(labels, n_splits=5, seed=0)

    assert np.bincount(folds, minlength=5).tolist() == [5, 5, 5, 5, 5]


def test_rejects_fewer_rows_than_splits() -> None:
    with pytest.raises(ValueError, match="行数"):
        iterative_multilabel_stratified_folds(_labels(3), n_splits=5)


def test_build_returns_a_stable_hash_and_validated_splits() -> None:
    labels = _labels(60)
    ids = _ids(60)

    fold_ids, splits, split_hash = build_unit_folds(labels, ids, n_splits=5, seed=42)

    assert len(split_hash) == 64
    assert build_unit_folds(labels, ids, n_splits=5, seed=42)[2] == split_hash
    validate_unit_folds(ids, fold_ids, splits, n_splits=5)
    assert sum(len(va) for _, va in splits) == 60


def test_build_rejects_duplicate_unit_ids() -> None:
    ids = _ids(60)
    ids[1] = ids[0]

    with pytest.raises(ValueError, match="重複"):
        build_unit_folds(_labels(60), ids, unit_name="症例")


def test_build_rejects_a_length_mismatch() -> None:
    with pytest.raises(ValueError, match="一致しません"):
        build_unit_folds(_labels(60), _ids(59))


def test_validate_rejects_a_unit_spanning_train_and_val() -> None:
    labels = _labels(60)
    ids = _ids(60)
    fold_ids, splits, _ = build_unit_folds(labels, ids, n_splits=5, seed=42)
    leaked = ids.copy()
    tr0, va0 = splits[0]
    leaked[va0[0]] = leaked[tr0[0]]

    with pytest.raises(ValueError, match="跨っています"):
        validate_unit_folds(leaked, fold_ids, splits, n_splits=5, unit_name="患者")


def test_validate_rejects_broken_splits() -> None:
    labels = _labels(60)
    ids = _ids(60)
    fold_ids, splits, _ = build_unit_folds(labels, ids, n_splits=5, seed=42)
    tr0, va0 = splits[0]

    with pytest.raises(ValueError, match="splits 数"):
        validate_unit_folds(ids, fold_ids, splits[:4], n_splits=5)

    with pytest.raises(ValueError, match="長さ"):
        validate_unit_folds(ids, fold_ids[:-1], splits, n_splits=5)

    empty: list[Split] = list(splits)
    empty[0] = (tr0, np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="空です"):
        validate_unit_folds(ids, fold_ids, empty, n_splits=5)

    float_idx: list[Split] = list(splits)
    float_idx[0] = (tr0.astype(np.float64), va0)
    with pytest.raises(ValueError, match="整数型"):
        validate_unit_folds(ids, fold_ids, float_idx, n_splits=5)

    overlapping: list[Split] = list(splits)
    overlapping[0] = (np.concatenate([tr0, va0[:1]]), va0)
    with pytest.raises(ValueError, match="重複"):
        validate_unit_folds(ids, fold_ids, overlapping, n_splits=5)

    wrong_train: list[Split] = list(splits)
    wrong_train[0] = (tr0[:-1], va0)
    with pytest.raises(ValueError, match="補集合"):
        validate_unit_folds(ids, fold_ids, wrong_train, n_splits=5)


def test_rejects_labels_that_are_not_strictly_binary() -> None:
    """異常対照: 0/1 以外のラベルを拒否する。

    値 2 だけの列は「残余陽性はあるが labels == 1 の行が無い」状態を作り、
    検査が無いと割り当てが進まず無限ループになる（実測で再現した）。
    """
    for bad in (
        np.full((5, 1), 2, dtype=np.int64),
        np.full((5, 1), -1, dtype=np.int64),
        np.full((5, 1), 0.5),
        np.full((5, 1), np.nan),
        np.full((5, 1), np.inf),
    ):
        with pytest.raises(ValueError, match=r"0/1|NaN / Inf"):
            iterative_multilabel_stratified_folds(bad, n_splits=5)


def test_rejects_a_one_dimensional_label_array() -> None:
    with pytest.raises(ValueError, match="2 次元"):
        iterative_multilabel_stratified_folds(np.zeros(10, dtype=np.int64))


def test_rejects_fewer_than_two_splits() -> None:
    with pytest.raises(ValueError, match="n_splits"):
        iterative_multilabel_stratified_folds(_labels(20), n_splits=1)


def test_build_also_rejects_non_binary_labels() -> None:
    """#066 / #065 の入口から呼んでも検査が効くこと。"""
    with pytest.raises(ValueError, match="0/1"):
        build_unit_folds(np.full((10, 2), 3, dtype=np.int64), _ids(10))
