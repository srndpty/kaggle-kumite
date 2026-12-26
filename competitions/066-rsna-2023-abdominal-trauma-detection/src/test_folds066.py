"""#066 患者単位分割の正常対照と異常対照。

異常対照は「本番入口（`build_patient_folds` / `validate_patient_folds` /
`validate_series_disjoint`）がリークを実際に落とす」ことを確かめるために置く。
"""

import numpy as np
import pandas as pd
import pytest
from folds import (
    N_SPLITS,
    build_patient_folds,
    validate_image_level_labels,
    validate_patient_folds,
    validate_series_disjoint,
)
from targets import ALL_GROUPS, group_columns


def _synthetic_labels(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """群ごとにちょうど 1 水準が 1 になる、実データと同じ形のラベルを作る。"""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"patient_id": np.arange(n, dtype=np.int64)})
    for group in ALL_GROUPS:
        columns = group_columns(group)
        # 実データに近い偏り（healthy が大多数）
        probs = [0.9, 0.07, 0.03][: len(columns)]
        probs = [p / sum(probs) for p in probs]
        picked = rng.choice(len(columns), size=n, p=probs)
        for i, column in enumerate(columns):
            frame[column] = (picked == i).astype(np.int64)
    healthy = np.stack(
        [frame[f"{group}_healthy"].to_numpy(dtype=np.int64) for group in ALL_GROUPS], axis=1
    )
    frame["any_injury"] = (1 - healthy).max(axis=1)
    return frame


def _synthetic_series(labels: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """半数の患者に系列を 2 本持たせる。"""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int]] = []
    series_id = 1000
    for patient_id in labels["patient_id"]:
        for _ in range(int(rng.integers(1, 3))):
            rows.append({"patient_id": int(patient_id), "series_id": series_id})
            series_id += 1
    return pd.DataFrame(rows)


def test_folds_cover_every_patient_and_keep_series_together() -> None:
    labels = _synthetic_labels()
    series = _synthetic_series(labels)

    fold_ids, splits, split_hash = build_patient_folds(labels)

    assert len(split_hash) == 64
    assert len(splits) == N_SPLITS
    assert sorted(np.unique(fold_ids).tolist()) == list(range(N_SPLITS))
    validate_patient_folds(labels, fold_ids, splits)
    validate_series_disjoint(labels, series, fold_ids)
    # OOF 被覆が完全であること
    assert sum(len(va) for _, va in splits) == len(labels)


def test_folds_are_deterministic_for_a_fixed_seed() -> None:
    labels = _synthetic_labels()

    first = build_patient_folds(labels, seed=42)
    second = build_patient_folds(labels, seed=42)
    other = build_patient_folds(labels, seed=7)

    assert first[2] == second[2]
    assert np.array_equal(first[0], second[0])
    assert other[2] != first[2]


def test_stratification_balances_rare_positives_across_folds() -> None:
    """重みの大きい希少ラベルが 1 つの fold に偏らないこと。"""
    labels = _synthetic_labels(n=500)

    fold_ids, _, _ = build_patient_folds(labels)

    for group in ALL_GROUPS:
        for column in group_columns(group):
            if column.endswith("_healthy"):
                continue
            per_fold = np.array(
                [int(labels.loc[fold_ids == fold, column].sum()) for fold in range(N_SPLITS)]
            )
            if per_fold.sum() >= N_SPLITS:
                # 理想は均等。iterative stratification なら差は 1 件に収まる。
                assert per_fold.max() - per_fold.min() <= 1, (column, per_fold)


def test_rejects_the_same_patient_in_train_and_val() -> None:
    """異常対照 1: 同一患者が train/val に跨る分割を拒否する。"""
    labels = _synthetic_labels()
    fold_ids, splits, _ = build_patient_folds(labels)
    leaked = labels.copy()
    tr0, va0 = splits[0]
    leaked.loc[va0[0], "patient_id"] = leaked.loc[tr0[0], "patient_id"]

    with pytest.raises(ValueError, match="跨っています"):
        validate_patient_folds(leaked, fold_ids, splits)


def test_rejects_a_series_that_spans_two_folds() -> None:
    """異常対照 2: 同じ series_id が別 fold の 2 患者に付くと落ちる。

    系列単位で分けてしまった場合に相当する。なお系列が fold を跨ぐには、必ず
    その系列が 2 人以上の患者に属している必要があるので、帰属の検査が先に落とす。
    """
    labels = _synthetic_labels()
    series = _synthetic_series(labels)
    fold_ids, _, _ = build_patient_folds(labels)

    patients_by_fold = {
        fold: labels.loc[fold_ids == fold, "patient_id"].to_numpy() for fold in range(N_SPLITS)
    }
    # 元の行は残したまま、別 fold の患者に同じ series_id を足す（患者の被覆は壊さない）。
    shared = pd.DataFrame(
        [
            {
                "patient_id": int(patients_by_fold[1][0]),
                "series_id": int(series["series_id"].to_numpy()[0]),
            }
        ]
    )
    spanning = pd.concat([series, shared], ignore_index=True)

    validate_series_disjoint(labels, series, fold_ids)
    with pytest.raises(ValueError, match="複数の患者に属しています"):
        validate_series_disjoint(labels, spanning, fold_ids)


def test_rejects_series_of_a_patient_without_a_fold() -> None:
    """異常対照 3: ラベルに無い患者の系列が混ざると落ちる（被覆漏れ）。"""
    labels = _synthetic_labels()
    series = _synthetic_series(labels)
    fold_ids, _, _ = build_patient_folds(labels)
    extra = pd.DataFrame([{"patient_id": 10_000, "series_id": 99_999}])

    with pytest.raises(ValueError, match="fold の無い患者"):
        validate_series_disjoint(labels, pd.concat([series, extra], ignore_index=True), fold_ids)


def test_rejects_duplicated_and_out_of_range_indices() -> None:
    """異常対照 4: インデックスの重複と範囲外を拒否する。"""
    labels = _synthetic_labels()
    fold_ids, splits, _ = build_patient_folds(labels)
    tr0, va0 = splits[0]

    dup = list(splits)
    dup[0] = (np.array([int(tr0[0]), int(tr0[0])], dtype=np.int64), va0)
    with pytest.raises(ValueError, match="重複"):
        validate_patient_folds(labels, fold_ids, dup)

    negative = tr0.copy()
    negative[0] = -1
    out_of_range = list(splits)
    out_of_range[0] = (negative, va0)
    with pytest.raises(ValueError, match="範囲外"):
        validate_patient_folds(labels, fold_ids, out_of_range)


def test_rejects_duplicated_patient_ids() -> None:
    """異常対照 5: 同じ患者が 2 行ある入力を拒否する（1 行 1 患者が前提）。"""
    labels = _synthetic_labels(n=50)
    duplicated = pd.concat([labels, labels.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="重複"):
        build_patient_folds(duplicated)


def test_rejects_labels_that_are_not_one_hot_before_integer_cast() -> None:
    """異常対照 6: 0.5 のようなラベルを、整数変換で切り捨てる前に拒否する。"""
    labels = _synthetic_labels(n=50)
    labels[["liver_healthy", "liver_low"]] = labels[["liver_healthy", "liver_low"]].astype(float)
    labels.loc[0, "liver_healthy"] = 0.5
    labels.loc[0, "liver_low"] = 0.5

    with pytest.raises(ValueError, match="厳密な 0/1"):
        build_patient_folds(labels)


def test_rejects_a_group_without_exactly_one_positive() -> None:
    """異常対照 7: 群の中で 1 が 0 個 / 2 個の行を拒否する。"""
    labels = _synthetic_labels(n=50)
    labels.loc[0, list(group_columns("kidney"))] = 0
    with pytest.raises(ValueError, match="ちょうど 1 つが 1 ではありません"):
        build_patient_folds(labels)

    labels = _synthetic_labels(n=50)
    labels.loc[0, "kidney_healthy"] = 1
    labels.loc[0, "kidney_low"] = 1
    with pytest.raises(ValueError, match="ちょうど 1 つが 1 ではありません"):
        build_patient_folds(labels)


def test_rejects_an_any_injury_column_that_disagrees_with_the_derivation() -> None:
    """異常対照 8: 配布の any_injury が導出値と食い違えば拒否する（集計だけで済ませない）。"""
    labels = _synthetic_labels(n=50)
    flipped = 1 - int(labels["any_injury"].to_numpy()[0])
    labels.loc[0, "any_injury"] = flipped

    with pytest.raises(ValueError, match="any_injury が導出値と一致しません"):
        build_patient_folds(labels)


def test_rejects_a_missing_patient_id() -> None:
    labels = _synthetic_labels(n=50)
    labels["patient_id"] = labels["patient_id"].astype("Int64")
    labels.loc[0, "patient_id"] = pd.NA

    with pytest.raises(ValueError, match="patient_id に欠損"):
        build_patient_folds(labels)


def test_rejects_a_series_shared_by_two_patients_in_the_same_fold() -> None:
    """異常対照 9: 同じ series_id が 2 人の患者に属していれば、同一 fold でも拒否する。"""
    labels = _synthetic_labels()
    series = _synthetic_series(labels)
    fold_ids, _, _ = build_patient_folds(labels)

    same_fold = labels.loc[fold_ids == 0, "patient_id"].to_numpy()[:2]
    shared = pd.DataFrame(
        [
            {"patient_id": int(same_fold[0]), "series_id": 5_000},
            {"patient_id": int(same_fold[1]), "series_id": 5_000},
        ]
    )
    with pytest.raises(ValueError, match="複数の患者に属しています"):
        validate_series_disjoint(labels, pd.concat([series, shared], ignore_index=True), fold_ids)


def test_rejects_patients_without_any_series() -> None:
    """異常対照 10: ラベルにいる患者の系列が 1 本も無ければ拒否する（被覆漏れ）。"""
    labels = _synthetic_labels()
    series = _synthetic_series(labels)
    fold_ids, _, _ = build_patient_folds(labels)
    dropped = series.loc[series["patient_id"] != labels.loc[0, "patient_id"]]

    with pytest.raises(ValueError, match="系列メタに現れない患者"):
        validate_series_disjoint(labels, dropped, fold_ids)


def test_rejects_missing_or_duplicated_series_rows() -> None:
    """異常対照 11: series_id の欠損（groupby が落とす）と重複行を拒否する。"""
    labels = _synthetic_labels()
    series = _synthetic_series(labels)
    fold_ids, _, _ = build_patient_folds(labels)

    with_na = series.copy()
    with_na["series_id"] = with_na["series_id"].astype("Int64")
    with_na.loc[0, "series_id"] = pd.NA
    with pytest.raises(ValueError, match="series_id に欠損"):
        validate_series_disjoint(labels, with_na, fold_ids)

    duplicated = pd.concat([series, series.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="重複行"):
        validate_series_disjoint(labels, duplicated, fold_ids)


def test_image_level_labels_must_match_the_series_meta() -> None:
    labels = _synthetic_labels()
    series = _synthetic_series(labels)
    good = pd.DataFrame(
        [
            {
                "patient_id": int(series["patient_id"].to_numpy()[0]),
                "series_id": int(series["series_id"].to_numpy()[0]),
                "instance_number": 10,
                "injury_name": "Bowel",
            }
        ]
    )
    validate_image_level_labels(good, series)

    unknown = good.copy()
    unknown.loc[0, "series_id"] = 999_999
    with pytest.raises(ValueError, match="系列メタに無い"):
        validate_image_level_labels(unknown, series)

    bad_instance = good.copy()
    bad_instance.loc[0, "instance_number"] = 0
    with pytest.raises(ValueError, match="instance_number"):
        validate_image_level_labels(bad_instance, series)
