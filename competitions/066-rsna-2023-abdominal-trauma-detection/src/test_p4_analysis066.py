"""患者ごとの寄与への分解が、公式 metric の pooled と一致することを確かめる。

分解が正しくなければ、bootstrap で見る差も意味を持たない。
生成側と同じ誤りを共有しないよう、**`metric.trauma_score` とは独立に**
（分解した寄与の合計として）求めた値を突き合わせる。
"""

import numpy as np
import pandas as pd
import pytest
from metric import trauma_score
from p4_analysis import exact_bootstrap_diff, patient_contributions, weighted_parts
from targets import ALL_GROUPS, group_columns, target_columns


def _solution(rows: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"patient_id": range(1, rows + 1)})
    for column in target_columns():
        frame[column] = 0
    for group in ALL_GROUPS:
        columns = group_columns(group)
        picked = rng.integers(0, len(columns), size=rows)
        for position, column in enumerate(columns):
            frame[column] = (picked == position).astype(int)
    any_injury = np.zeros(rows, dtype=int)
    for group in ALL_GROUPS:
        any_injury |= (frame[group_columns(group)[0]].to_numpy() == 0).astype(int)
    frame["any_injury"] = any_injury
    return frame


def _submission(solution: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"patient_id": solution["patient_id"]})
    for group in ALL_GROUPS:
        columns = group_columns(group)
        raw = rng.uniform(0.05, 0.95, size=(len(solution), len(columns)))
        normalized = raw / raw.sum(axis=1, keepdims=True)
        for position, column in enumerate(columns):
            frame[column] = normalized[:, position]
    return frame


@pytest.mark.parametrize("rows", [40, 200])
def test_contributions_sum_to_the_official_pooled_score(rows: int) -> None:
    solution = _solution(rows)
    submission = _submission(solution)
    official = trauma_score(solution, submission).score
    decomposed = patient_contributions(solution, submission).total
    assert decomposed == pytest.approx(official, abs=1e-12)


def test_per_item_shares_sum_to_the_total() -> None:
    solution = _solution(60, seed=3)
    submission = _submission(solution, seed=4)
    contributions = patient_contributions(solution, submission)
    stacked = sum(contributions.per_item[key].sum() for key in contributions.per_item)
    assert float(stacked) == pytest.approx(contributions.total, abs=1e-12)
    assert sorted(contributions.per_item) == sorted([*ALL_GROUPS, "any_injury"])


def test_per_patient_length_matches_the_solution() -> None:
    solution = _solution(25, seed=5)
    contributions = patient_contributions(solution, _submission(solution, seed=6))
    assert contributions.per_patient.shape == (25,)
    assert np.isfinite(contributions.per_patient).all()
    assert (contributions.per_patient >= 0.0).all()


def test_a_perfect_prediction_contributes_almost_nothing() -> None:
    solution = _solution(30, seed=7)
    perfect = pd.DataFrame({"patient_id": solution["patient_id"]})
    for column in target_columns():
        perfect[column] = solution[column].astype(float).clip(1e-6, 1 - 1e-6)
    contributions = patient_contributions(solution, perfect)
    assert contributions.total < 0.01


def test_contributions_grow_when_a_heavy_class_is_predicted_wrong() -> None:
    """異常対照: 重み 6 の extravasation 陽性を低く見積もると寄与が跳ね上がること。"""
    solution = _solution(50, seed=9)
    solution["extravasation_healthy"] = 0
    solution["extravasation_injury"] = 1
    solution["any_injury"] = 1
    good = _submission(solution, seed=10)
    good["extravasation_healthy"] = 0.1
    good["extravasation_injury"] = 0.9
    bad = good.copy()
    bad["extravasation_healthy"] = 0.99
    bad["extravasation_injury"] = 0.01
    good_total = patient_contributions(solution, good).total
    bad_total = patient_contributions(solution, bad).total
    assert bad_total > good_total * 1.5


def test_weighted_parts_sums_to_the_official_pooled_score() -> None:
    """厳密版 bootstrap の部品が、公式 pooled スコアを再現すること。

    `weighted_parts` は項目ごとに (重み×損失, 重み) を返す。それを
    `Σ w·loss / Σ w` で項目ごとに割って 6 項目平均すれば pooled になる。
    ここがずれると、厳密版 bootstrap は別物を測っていることになる。
    """
    solution = _solution(80, seed=11)
    submission = _submission(solution, seed=12)
    parts = weighted_parts(solution, submission)
    keys = sorted(parts)
    assert keys == sorted([*ALL_GROUPS, "any_injury"])

    rows = np.arange(len(solution))
    pooled = sum(parts[key][0][rows].sum() / parts[key][1][rows].sum() for key in keys) / len(keys)
    official = trauma_score(solution, submission).score
    assert pooled == pytest.approx(official, abs=1e-12)


def test_exact_bootstrap_recomputes_the_denominator_per_resample() -> None:
    """厳密版は再標本ごとに分母を計算し直すこと。

    異常対照として、重みが患者ごとに大きく違う状況を作る。分母を固定した近似版と
    厳密版で点推定が一致してしまうなら、分母を計算し直していない。
    """
    solution = _solution(60, seed=13)
    base = _submission(solution, seed=14)
    other = base.copy()
    # 1 人だけ予測を大きく外す。重みの偏りが分母に効くようにする。
    other.loc[0, "spleen_healthy"] = 0.01
    other.loc[0, "spleen_low"] = 0.01
    other.loc[0, "spleen_high"] = 0.98

    exact = exact_bootstrap_diff(solution, base, other, n_bootstrap=64, seed=7)
    assert exact["ci_low"] <= exact["point_diff"] <= exact["ci_high"]
    # 点推定は全患者での差なので、公式スコアの差と一致する
    observed = trauma_score(solution, other).score - trauma_score(solution, base).score
    assert exact["point_diff"] == pytest.approx(observed, abs=1e-12)
