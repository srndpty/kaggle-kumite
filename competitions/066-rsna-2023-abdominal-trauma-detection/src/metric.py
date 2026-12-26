"""公式 `RSNA Trauma Metric` のローカル実装。

公式 metric Notebook（https://www.kaggle.com/code/metric/rsna-trauma-metric/notebook、
Kaggle Competition Metrics 所有、Apache 2.0。`kaggle kernels pull metric/rsna-trauma-metric` で取得）
の計算順をそのまま写したもの。

1. 群ごとに、行の確率の和を 1 に正規化してから `sklearn.metrics.log_loss(..., sample_weight=...)`
2. `any_injury` は、正解側も予測側も各群の `1 - p(healthy)` の最大値から導く
3. 最終スコアは 6 つ（5 群 + any_injury）の log loss の単純平均。小さいほど良い

重みは正解ラベルから決まる（`targets.INJURY_WEIGHTS` / `ANY_INJURY_WEIGHTS`）。
群ごとの loss も返すので、どの群が効いているかを報告書で分けて示せる。
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import sklearn.metrics
from targets import (
    ALL_GROUPS,
    ANY_INJURY_WEIGHTS,
    INJURY_WEIGHTS,
    group_columns,
    healthy_columns,
    levels,
)


@dataclass(frozen=True)
class TraumaScore:
    """最終スコアと、その内訳。"""

    score: float
    group_losses: dict[str, float]
    any_injury_loss: float

    def as_dict(self) -> dict[str, float]:
        return {"score": self.score, "any_injury": self.any_injury_loss, **self.group_losses}


def normalize_to_one(values: np.ndarray) -> np.ndarray:
    """行ごとに和を 1 にする。

    和が 0 の行は公式と同じく拒否する。正規化で隠れる前に有限性と非負も単独で見るので、
    `check_predictions` を通さずにこの関数を直接呼んでも fail-closed になる。
    正規化後も、和が 1 で値域が [0, 1] に収まることを確かめる。
    """
    if values.ndim != 2:
        raise ValueError(f"2 次元が必要です: ndim={values.ndim}")
    if not np.isfinite(values).all():
        raise ValueError("予測は有限である必要があります")
    if (values < 0).any():
        raise ValueError("予測は 0 以上である必要があります")
    totals = values.sum(axis=1, keepdims=True)
    if totals.min() <= 0:
        raise ValueError("各行には非ゼロの予測が 1 つ以上必要です")
    normalized = values / totals
    if not np.allclose(normalized.sum(axis=1), 1.0):
        raise ValueError("正規化後の行和が 1 になりません")
    if (normalized < 0).any() or (normalized > 1).any():
        raise ValueError("正規化後の確率が [0, 1] に収まりません")
    return normalized


def group_weights(solution: pd.DataFrame, group: str) -> np.ndarray:
    """正解ラベルから、その群の行ごとの sample weight を作る。"""
    columns = group_columns(group)
    labels = solution[list(columns)].to_numpy(dtype=np.float64)
    if not np.array_equal(labels, labels.astype(bool).astype(np.float64)):
        raise ValueError(f"正解ラベルは 0/1 が必要です: {group}")
    if not np.array_equal(labels.sum(axis=1), np.ones(len(labels))):
        raise ValueError(f"正解ラベルは各行でちょうど 1 つが 1 である必要があります: {group}")
    table = np.array([INJURY_WEIGHTS[group][level] for level in levels(group)], dtype=np.float64)
    return labels @ table


def any_injury_labels(frame: pd.DataFrame) -> np.ndarray:
    """各群の `1 - p(healthy)` の最大値。正解にも予測にも同じ式を使う（公式と同じ）。"""
    return (1.0 - frame[list(healthy_columns())].to_numpy(dtype=np.float64)).max(axis=1)


def check_predictions(submission: pd.DataFrame) -> None:
    """採点の前に、公式と同じ検査を通す。列の過不足・重複も拒否する。"""
    expected = [column for group in ALL_GROUPS for column in group_columns(group)]
    present = [column for column in submission.columns if column != "patient_id"]
    duplicated = sorted({column for column in present if present.count(column) > 1})
    if duplicated:
        raise ValueError(f"予測列が重複しています: {duplicated}")
    missing = [column for column in expected if column not in submission.columns]
    if missing:
        raise ValueError(f"予測列が足りません: {missing}")
    extra = [column for column in present if column not in expected]
    if extra:
        raise ValueError(f"余分な予測列があります: {extra}")
    array = submission[expected].to_numpy(dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("予測は有限である必要があります")
    if (array < 0).any():
        raise ValueError("予測は 0 以上である必要があります")


def check_patient_ids(solution: pd.DataFrame, submission: pd.DataFrame) -> None:
    """両方に `patient_id` があり、欠損も重複もなく、同じ順で並ぶことを必須にする。

    片方に列が無ければ採点しない（黙って行順の一致を仮定しない）。
    """
    for name, frame in (("solution", solution), ("submission", submission)):
        if "patient_id" not in frame.columns:
            raise ValueError(f"{name} に patient_id がありません")
        ids = frame["patient_id"]
        if ids.isna().any():
            raise ValueError(f"{name} の patient_id に欠損があります: {int(ids.isna().sum())} 件")
        if not ids.is_unique:
            raise ValueError(
                f"{name} の patient_id が一意ではありません: {int(ids.duplicated().sum())} 件"
            )
    left = solution["patient_id"].reset_index(drop=True)
    right = submission["patient_id"].reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("patient_id の並びが一致しません")


def trauma_score(solution: pd.DataFrame, submission: pd.DataFrame) -> TraumaScore:
    """公式と同じ順で採点する。

    **これは pooled（全患者をまとめた）スコアである。** 6 項目はそれぞれ異なる sample weight の
    分母を持つので、fold ごとに採点して平均した値は pooled スコアと一般に一致しない。
    モデル選定には必ず全患者の pooled OOF を使い、fold 別のスコアは補助的な証拠に留める。
    """
    if len(solution) != len(submission):
        raise ValueError(f"行数が一致しません（{len(solution)}, {len(submission)}）")
    check_patient_ids(solution, submission)
    check_predictions(submission)

    normalized_solution = solution.copy()
    normalized_submission = submission.copy()
    group_losses: dict[str, float] = {}
    for group in ALL_GROUPS:
        columns = list(group_columns(group))
        weights = group_weights(solution, group)
        truth = normalize_to_one(solution[columns].to_numpy(dtype=np.float64))
        predicted = normalize_to_one(submission[columns].to_numpy(dtype=np.float64))
        normalized_solution[columns] = truth
        normalized_submission[columns] = predicted
        # 先頭 2 引数は位置で渡す。sklearn の版で第 2 引数名が y_pred / y_proba と変わるため。
        group_losses[group] = float(
            sklearn.metrics.log_loss(truth, predicted, sample_weight=weights)
        )

    truth_any = any_injury_labels(normalized_solution)
    predicted_any = any_injury_labels(normalized_submission)
    # solution は 0/1 を検査済みなので truth_any も厳密に 0.0 か 1.0 になる。
    any_weights = np.where(truth_any > 0.5, ANY_INJURY_WEIGHTS[1], ANY_INJURY_WEIGHTS[0])
    any_loss = float(
        sklearn.metrics.log_loss(truth_any, predicted_any, sample_weight=any_weights, labels=[0, 1])
    )
    score = float(np.mean([*group_losses.values(), any_loss]))
    return TraumaScore(score=score, group_losses=group_losses, any_injury_loss=any_loss)
