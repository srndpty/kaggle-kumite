"""#066 患者（`patient_id`）単位の決定論的 5-fold 多ラベル層化分割と検証。

分割の本体は `kumite.multilabel_folds`（#065 と共有）。ここは #066 固有の事情だけを足す。

- 1 患者 = `train_2024.csv` の 1 行。**患者の 49.7% は系列を 2 本持つ**ので、
  患者で分ければ系列も自動的に分かれる。系列単位で分けてはならない。
- 層化に使うラベルは 13 列すべて（`healthy` 列も含む）。`any_injury` は metric が導出するので、
  層化には各群の損傷側だけでなく、公式提出列をそのまま使う。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from targets import ALL_GROUPS, group_columns, target_columns

from kumite.crossfit import Split
from kumite.multilabel_folds import build_unit_folds, validate_unit_folds

SPLIT_VERSION = "mlskf_patient_v1"
N_SPLITS = 5
SPLIT_SEED = 42
UNIT_COLUMN = "patient_id"


def _unit_ids(labels: pd.DataFrame) -> np.ndarray:
    ids = labels[UNIT_COLUMN]
    if ids.isna().any():
        raise ValueError(f"{UNIT_COLUMN} に欠損があります: {int(ids.isna().sum())} 件")
    return ids.astype(str).to_numpy()


def validate_label_frame(labels: pd.DataFrame) -> None:
    """ラベル表が 1 行 1 患者で、群ごとに厳密な one-hot であることを検査する。

    整数へ変換してから検査すると、0.5 のような値が切り捨てで隠れる。変換前に見る。
    配布の `any_injury` 列も、公式 metric の導出（各群の 1 - healthy の最大値）と
    一致しなければ拒否する（集計して報告するだけにしない）。
    """
    missing = [
        column for column in (UNIT_COLUMN, *target_columns()) if column not in labels.columns
    ]
    if missing:
        raise ValueError(f"ラベル列が足りません: {missing}")
    for group in ALL_GROUPS:
        columns = list(group_columns(group))
        values = labels[columns].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"ラベルに NaN / Inf が含まれます: {group}")
        if not np.isin(values, (0.0, 1.0)).all():
            bad = np.unique(values[~np.isin(values, (0.0, 1.0))])
            raise ValueError(f"ラベルは厳密な 0/1 が必要です（{group}）: {bad[:5].tolist()}")
        totals = values.sum(axis=1)
        if not np.array_equal(totals, np.ones(len(values))):
            raise ValueError(f"群の中でちょうど 1 つが 1 ではありません: {group}")
    if "any_injury" in labels.columns:
        healthy = labels[[f"{group}_healthy" for group in ALL_GROUPS]].to_numpy(dtype=np.float64)
        derived = (1.0 - healthy).max(axis=1)
        given = labels["any_injury"].to_numpy(dtype=np.float64)
        if not np.array_equal(derived, given):
            raise ValueError(
                f"any_injury が導出値と一致しません: {int((derived != given).sum())} 件"
            )


def _stratification_labels(labels: pd.DataFrame) -> np.ndarray:
    """層化に使う 0/1 行列。公式の提出列（13 列）をそのまま使う。"""
    validate_label_frame(labels)
    return labels[list(target_columns())].to_numpy(dtype=np.int64)


def build_patient_folds(
    labels: pd.DataFrame,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
) -> tuple[np.ndarray, list[Split], str]:
    """患者単位 5-fold 分割を構築・検証し `(fold_ids, splits, split_hash)` を返す。"""
    return build_unit_folds(
        _stratification_labels(labels),
        _unit_ids(labels),
        n_splits=n_splits,
        seed=seed,
        unit_name=UNIT_COLUMN,
    )


def validate_patient_folds(
    labels: pd.DataFrame,
    fold_ids: np.ndarray,
    splits: list[Split],
    *,
    n_splits: int = N_SPLITS,
) -> None:
    """患者単位分割の排他性・網羅性・患者の跨ぎ禁止を検査する。"""
    validate_unit_folds(
        _unit_ids(labels), fold_ids, splits, n_splits=n_splits, unit_name=UNIT_COLUMN
    )


def validate_series_disjoint(
    labels: pd.DataFrame,
    series: pd.DataFrame,
    fold_ids: np.ndarray,
) -> None:
    """系列が fold を跨がないことを、系列メタの側から独立に検査する。

    `validate_patient_folds` は患者 ID だけを見る。系列は患者に属するという前提が
    実データで成り立っているかを、`train_series_meta.csv` で別経路から確かめる。

    fold が分かれていることだけでは足りないので、次も併せて拒否する。
    - `patient_id` / `series_id` の欠損（`groupby` は既定で欠損キーを落とすため、
      欠損のまま進むと検査対象から消える）
    - 同じ `series_id` が 2 人以上の患者に属すること（同一 fold 内でも不正）
    - 系列メタとラベルの患者集合が一致しないこと（どちらに寄っていても拒否する）
    - 系列行の重複
    """
    for column in (UNIT_COLUMN, "series_id"):
        if column not in series.columns:
            raise ValueError(f"系列メタに {column} がありません")
        if series[column].isna().any():
            raise ValueError(
                f"系列メタの {column} に欠損があります: {int(series[column].isna().sum())} 件"
            )
    if series.duplicated(subset=[UNIT_COLUMN, "series_id"]).any():
        raise ValueError(
            f"系列メタに重複行があります: {int(series.duplicated(subset=[UNIT_COLUMN, 'series_id']).sum())} 件"
        )
    owners = series.groupby("series_id", dropna=False)[UNIT_COLUMN].nunique()
    if (owners > 1).any():
        raise ValueError(f"同一 series_id が複数の患者に属しています: {int((owners > 1).sum())} 件")

    label_patients = set(labels[UNIT_COLUMN])
    series_patients = set(series[UNIT_COLUMN])
    if series_patients - label_patients:
        raise ValueError(
            f"fold の無い患者の系列があります: {len(series_patients - label_patients)} 件"
        )
    if label_patients - series_patients:
        raise ValueError(
            f"系列メタに現れない患者があります: {len(label_patients - series_patients)} 件"
        )

    fold_of_patient = dict(zip(labels[UNIT_COLUMN].to_numpy(), fold_ids, strict=True))
    folds_per_series = series.assign(
        fold=series[UNIT_COLUMN].map(fold_of_patient)  # pyright: ignore[reportUnknownMemberType]
    )
    if folds_per_series["fold"].isna().any():
        raise ValueError("fold を割り当てられない系列があります")
    spread = folds_per_series.groupby("series_id", dropna=False)["fold"].nunique()
    if (spread > 1).any():
        raise ValueError(
            f"同一 series_id が複数の fold に跨っています: {int((spread > 1).sum())} 件"
        )


def validate_image_level_labels(
    image_labels: pd.DataFrame,
    series: pd.DataFrame,
) -> None:
    """画像レベルラベルの (patient_id, series_id, instance_number) が系列メタと対応することを検査する。"""
    required = (UNIT_COLUMN, "series_id", "instance_number", "injury_name")
    missing = [column for column in required if column not in image_labels.columns]
    if missing:
        raise ValueError(f"画像レベルラベルの列が足りません: {missing}")
    if image_labels[list(required)].isna().any().any():
        raise ValueError("画像レベルラベルに欠損があります")
    if (image_labels["instance_number"] < 1).any():
        raise ValueError("instance_number は 1 以上である必要があります")
    known = set(zip(series[UNIT_COLUMN], series["series_id"], strict=True))
    pairs = set(zip(image_labels[UNIT_COLUMN], image_labels["series_id"], strict=True))
    if pairs - known:
        raise ValueError(
            f"系列メタに無い (patient_id, series_id) があります: {len(pairs - known)} 件"
        )
