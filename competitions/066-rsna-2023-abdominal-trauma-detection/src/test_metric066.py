"""公式 `RSNA Trauma Metric` のローカル実装を、手計算した期待値で検証する。

公式実装をコピーして突き合わせるのではなく、公式 Evaluation の文面と擬似コードから
手で計算した値を期待値にする（生成側と同じ誤りを共有しないため）。
"""

import math

import numpy as np
import pandas as pd
import pytest
from metric import TraumaScore, any_injury_labels, group_weights, normalize_to_one, trauma_score
from targets import ALL_GROUPS, group_columns, submission_columns


def _healthy_frame(n: int) -> pd.DataFrame:
    """全員が全群 healthy の正解ラベル。"""
    frame = pd.DataFrame({"patient_id": range(n)})
    for group in ALL_GROUPS:
        for i, column in enumerate(group_columns(group)):
            frame[column] = 1 if i == 0 else 0
    return frame


def _uniform_submission(n: int) -> pd.DataFrame:
    frame = pd.DataFrame({"patient_id": range(n)})
    for group in ALL_GROUPS:
        columns = group_columns(group)
        for column in columns:
            frame[column] = 1.0 / len(columns)
    return frame


def test_uniform_predictions_give_ln_k_per_group() -> None:
    """一様予測の群ごとの loss は ln(水準数)。重みにも陽性率にも依らない。"""
    solution = _healthy_frame(4)
    # 1 人だけ全群を injury にして、重みが 1 でない行を混ぜる。
    for group in ALL_GROUPS:
        columns = group_columns(group)
        solution.loc[0, columns[0]] = 0
        solution.loc[0, columns[-1]] = 1

    scored = trauma_score(solution, _uniform_submission(4))

    assert scored.group_losses["bowel"] == pytest.approx(math.log(2))
    assert scored.group_losses["extravasation"] == pytest.approx(math.log(2))
    for group in ("kidney", "liver", "spleen"):
        assert scored.group_losses[group] == pytest.approx(math.log(3))


def test_any_injury_is_the_max_of_one_minus_healthy() -> None:
    frame = pd.DataFrame(
        {
            "bowel_healthy": [1.0, 0.9],
            "extravasation_healthy": [1.0, 0.2],
            "kidney_healthy": [1.0, 0.7],
            "liver_healthy": [1.0, 0.95],
            "spleen_healthy": [1.0, 0.99],
        }
    )

    assert np.allclose(any_injury_labels(frame), [0.0, 0.8])


def test_any_injury_loss_uses_weight_six_for_the_positive_class() -> None:
    """健全 1 人・損傷 1 人に一様予測を出したときの any_injury loss を手計算と比べる。

    一様予測では各群の 1 - p(healthy) は bowel/extravasation が 0.5、3 値群が 2/3 なので、
    その最大値は 2/3。正解は健全 0・損傷 1。重みは健全 1・損傷 6。
    加重平均の log loss = (6 * -ln(2/3) + 1 * -ln(1/3)) / (6 + 1)。
    """
    solution = _healthy_frame(2)
    solution.loc[1, "spleen_healthy"] = 0
    solution.loc[1, "spleen_high"] = 1

    scored = trauma_score(solution, _uniform_submission(2))

    expected = (6 * -math.log(2 / 3) + 1 * -math.log(1 / 3)) / 7
    assert scored.any_injury_loss == pytest.approx(expected)


def test_score_is_the_plain_average_of_six_losses() -> None:
    solution = _healthy_frame(3)
    solution.loc[2, "liver_healthy"] = 0
    solution.loc[2, "liver_low"] = 1

    scored = trauma_score(solution, _uniform_submission(3))

    expected = float(np.mean([*scored.group_losses.values(), scored.any_injury_loss]))
    assert scored.score == pytest.approx(expected)
    assert len(scored.group_losses) == 5


def test_group_weights_come_from_the_solution_labels() -> None:
    solution = _healthy_frame(3)
    solution.loc[1, "kidney_healthy"] = 0
    solution.loc[1, "kidney_low"] = 1
    solution.loc[2, "kidney_healthy"] = 0
    solution.loc[2, "kidney_high"] = 1

    assert group_weights(solution, "kidney").tolist() == [1.0, 2.0, 4.0]
    solution.loc[0, "extravasation_healthy"] = 0
    solution.loc[0, "extravasation_injury"] = 1
    assert group_weights(solution, "extravasation").tolist() == [6.0, 1.0, 1.0]
    solution.loc[0, "bowel_healthy"] = 0
    solution.loc[0, "bowel_injury"] = 1
    assert group_weights(solution, "bowel").tolist() == [2.0, 1.0, 1.0]


def test_normalize_scales_each_row_to_one() -> None:
    values = np.array([[0.75, 0.75], [0.1, 0.1], [0.2, 0.6]])

    assert np.allclose(normalize_to_one(values), [[0.5, 0.5], [0.5, 0.5], [0.25, 0.75]])


def test_normalize_rejects_an_all_zero_row() -> None:
    with pytest.raises(ValueError, match="非ゼロ"):
        normalize_to_one(np.array([[0.5, 0.5], [0.0, 0.0]]))


def test_scoring_rejects_non_finite_or_negative_predictions() -> None:
    solution = _healthy_frame(2)
    submission = _uniform_submission(2)
    submission.loc[0, "liver_low"] = np.nan
    with pytest.raises(ValueError, match="有限"):
        trauma_score(solution, submission)

    submission = _uniform_submission(2)
    submission.loc[0, "liver_low"] = -0.1
    with pytest.raises(ValueError, match="0 以上"):
        trauma_score(solution, submission)


def test_scoring_rejects_misaligned_patient_ids() -> None:
    solution = _healthy_frame(3)
    submission = _uniform_submission(3)
    submission["patient_id"] = [2, 1, 0]

    with pytest.raises(ValueError, match="patient_id"):
        trauma_score(solution, submission)


def test_scoring_rejects_soft_solution_labels() -> None:
    """正解ラベルは 0/1 でなければならない（重みが決まらないため）。"""
    solution = _healthy_frame(2)
    solution[["liver_healthy", "liver_low"]] = solution[["liver_healthy", "liver_low"]].astype(
        float
    )
    solution.loc[0, "liver_healthy"] = 0.5
    solution.loc[0, "liver_low"] = 0.5

    with pytest.raises(ValueError, match="0/1"):
        trauma_score(solution, _uniform_submission(2))


def test_submission_columns_match_the_official_sample() -> None:
    """公式 sample_submission の列順（Evaluation ページ記載）と一致すること。"""
    assert submission_columns() == (
        "patient_id",
        "bowel_healthy",
        "bowel_injury",
        "extravasation_healthy",
        "extravasation_injury",
        "kidney_healthy",
        "kidney_low",
        "kidney_high",
        "liver_healthy",
        "liver_low",
        "liver_high",
        "spleen_healthy",
        "spleen_low",
        "spleen_high",
    )


def test_perfect_predictions_score_zero() -> None:
    solution = _healthy_frame(2)
    solution.loc[1, "bowel_healthy"] = 0
    solution.loc[1, "bowel_injury"] = 1
    submission = solution.drop(columns=["patient_id"]).astype(float)
    submission.insert(0, "patient_id", solution["patient_id"])

    scored = trauma_score(solution, submission)

    assert isinstance(scored, TraumaScore)
    assert scored.score == pytest.approx(0.0, abs=1e-12)


def test_scoring_requires_patient_id_in_both_frames() -> None:
    """片方に patient_id が無ければ、行順の一致を仮定せずに拒否する。"""
    solution = _healthy_frame(3)
    submission = _uniform_submission(3)

    with pytest.raises(ValueError, match="submission に patient_id がありません"):
        trauma_score(solution, submission.drop(columns=["patient_id"]))
    with pytest.raises(ValueError, match="solution に patient_id がありません"):
        trauma_score(solution.drop(columns=["patient_id"]), submission)


def test_scoring_rejects_duplicated_patient_ids() -> None:
    """両方に同じ重複 ID があっても拒否する（並びが一致していても採点しない）。"""
    solution = _healthy_frame(3)
    submission = _uniform_submission(3)
    solution["patient_id"] = [0, 0, 1]
    submission["patient_id"] = [0, 0, 1]

    with pytest.raises(ValueError, match="一意ではありません"):
        trauma_score(solution, submission)


def test_scoring_rejects_missing_patient_ids() -> None:
    solution = _healthy_frame(3)
    submission = _uniform_submission(3)
    submission["patient_id"] = submission["patient_id"].astype("Int64")
    submission.loc[0, "patient_id"] = pd.NA

    with pytest.raises(ValueError, match="patient_id に欠損"):
        trauma_score(solution, submission)


def test_scoring_rejects_missing_and_extra_prediction_columns() -> None:
    solution = _healthy_frame(2)

    with pytest.raises(ValueError, match="予測列が足りません"):
        trauma_score(solution, _uniform_submission(2).drop(columns=["liver_low"]))

    extra = _uniform_submission(2)
    extra["liver_extra"] = 0.1
    with pytest.raises(ValueError, match="余分な予測列"):
        trauma_score(solution, extra)


def test_normalize_rejects_non_finite_and_negative_values_on_its_own() -> None:
    """`check_predictions` を通さずに直接呼んでも fail-closed であること。"""
    with pytest.raises(ValueError, match="有限"):
        normalize_to_one(np.array([[0.5, np.nan]]))
    with pytest.raises(ValueError, match="0 以上"):
        normalize_to_one(np.array([[0.5, -0.1]]))
    with pytest.raises(ValueError, match="2 次元"):
        normalize_to_one(np.array([0.5, 0.5]))


def test_fold_mean_differs_from_the_pooled_score() -> None:
    """6 項目の分母が異なるため、fold 平均は pooled と一致しない。

    選定には pooled を使うという取り決めの根拠を、実測として残す。
    """
    rng = np.random.default_rng(0)
    n = 60
    solution = _healthy_frame(n)
    # 重みを fold 間で偏らせる。陽性を前半に寄せるので、fold ごとに重みの合計が変わる。
    for i in range(0, 14):
        solution.loc[i, "spleen_healthy"] = 0
        solution.loc[i, "spleen_high"] = 1
    submission = pd.DataFrame({"patient_id": solution["patient_id"]})
    for group in ALL_GROUPS:
        columns = group_columns(group)
        values = rng.random((n, len(columns))) + 0.1
        for j, column in enumerate(columns):
            submission[column] = values[:, j]

    pooled = trauma_score(solution, submission).score
    bounds = [(0, 20), (20, 40), (40, 60)]
    fold_scores = [
        trauma_score(
            solution.iloc[start:stop].reset_index(drop=True),
            submission.iloc[start:stop].reset_index(drop=True),
        ).score
        for start, stop in bounds
    ]

    assert pooled != pytest.approx(float(np.mean(fold_scores)), abs=1e-6)


def test_any_injury_rate_inversion_round_trips() -> None:
    """P0 の逆算（スコア → any_injury loss → 陽性率）が往復で一致すること。"""
    import p0_submission as p0

    for rate in (0.0, 0.1, 0.28916428344455036, 0.5, 0.9, 1.0):
        loss = p0.any_injury_loss_at_rate(rate)
        assert p0.any_injury_rate(loss) == pytest.approx(rate, abs=1e-9)


def test_any_injury_loss_matches_the_scorer_for_a_uniform_submission() -> None:
    """逆算に使う式が、実際の採点器と同じ値を出すこと。

    `p0_submission` の閉じた式を、`trauma_score` による採点と突き合わせる。
    """
    import p0_submission as p0

    n = 1000
    n_positive = 289
    solution = _healthy_frame(n)
    for i in range(n_positive):
        solution.loc[i, "spleen_healthy"] = 0
        solution.loc[i, "spleen_high"] = 1

    scored = trauma_score(solution, _uniform_submission(n))
    rate = n_positive / n

    assert scored.any_injury_loss == pytest.approx(p0.any_injury_loss_at_rate(rate))
    assert p0.any_injury_loss(scored.score) == pytest.approx(scored.any_injury_loss)
    assert p0.any_injury_rate(scored.any_injury_loss) == pytest.approx(rate, abs=1e-9)


def test_recorded_scores_fall_inside_the_theoretical_range() -> None:
    """実測した Public / Private が、一様予測の理論範囲に収まること。"""
    import p0_submission as p0

    lowest = p0.any_injury_loss_at_rate(1.0)
    highest = p0.any_injury_loss_at_rate(0.0)
    group_total = sum(p0.UNIFORM_GROUP_LOSSES.values())

    for score in (p0.PUBLIC_SCORE, p0.PRIVATE_SCORE):
        assert (group_total + lowest) / 6 <= score <= (group_total + highest) / 6
