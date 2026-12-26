"""2.5D CNN 実験の入口が、不変条件を実際に検査していることを確かめる。

生成側と同じ誤りを共有しないよう、異常対照は `experiment.py` の検査関数を
**本番入口が呼ぶ形のまま**呼び、違反した入力で落ちることを確かめる。
"""

from dataclasses import replace
from unittest import mock

import experiment as experiment_module
import numpy as np
import pandas as pd
import pytest
import torch
from dataset import SeriesRef
from experiment import (
    RECIPES,
    RecipeConfig,
    aggregate_to_patients,
    check_finite,
    check_group_sums_array,
    check_no_crop_in_recipe,
    check_no_label_fitted_postprocess,
    check_normalization_is_reconstructible,
    check_upsample_excludes_validation,
    fold_positions,
    metric_class_weights,
    normalize_groups,
    predictions_frame,
    upsampled_train_positions,
)
from inputs import P4_SELECTION_CANDIDATES, P6_ABLATION_CANDIDATES
from models import group_cross_entropy, group_focal_loss
from targets import ALL_GROUPS, INJURY_WEIGHTS, group_columns, levels, target_columns


def _probs(rows: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.1, 0.9, size=(rows, len(target_columns())))
    return normalize_groups(raw)


def test_metric_class_weights_match_official_table() -> None:
    weights = metric_class_weights().numpy()
    expected = [float(INJURY_WEIGHTS[g][level]) for g in ALL_GROUPS for level in levels(g)]
    assert weights.tolist() == expected
    # P5 で独立に確認した値（README の S3 スライド 3）。
    columns = list(target_columns())
    assert weights[columns.index("extravasation_injury")] == 6.0
    assert weights[columns.index("bowel_injury")] == 2.0
    assert weights[columns.index("liver_high")] == 4.0
    assert weights[columns.index("liver_low")] == 2.0
    assert weights[columns.index("liver_healthy")] == 1.0


def test_normalize_groups_makes_each_group_sum_to_one() -> None:
    out = _probs(7)
    columns = list(target_columns())
    for group in ALL_GROUPS:
        names = group_columns(group)
        start = columns.index(names[0])
        block = out[:, start : start + len(names)]
        assert np.allclose(block.sum(axis=1), 1.0, atol=1e-12)


def test_normalize_groups_rejects_zero_row_sum() -> None:
    raw = np.ones((3, len(target_columns())))
    raw[1, :2] = 0.0  # bowel の 2 列をゼロにする
    with pytest.raises(ValueError, match="行和が正ではありません"):
        normalize_groups(raw)


def test_aggregate_max_takes_the_worse_series() -> None:
    refs = [SeriesRef("1", "a", 0), SeriesRef("1", "b", 0), SeriesRef("2", "c", 1)]
    probs = np.zeros((3, len(target_columns())))
    probs[0, 1] = 0.2  # 患者 1 の系列 a
    probs[1, 1] = 0.8  # 患者 1 の系列 b
    probs[2, 1] = 0.5
    out = aggregate_to_patients(probs, refs, ["1", "2"], pool="max")
    assert out[0, 1] == pytest.approx(0.8)
    mean = aggregate_to_patients(probs, refs, ["1", "2"], pool="mean")
    assert mean[0, 1] == pytest.approx(0.5)


def test_aggregate_rejects_patient_without_series() -> None:
    refs = [SeriesRef("1", "a", 0)]
    probs = np.zeros((1, len(target_columns())))
    with pytest.raises(ValueError, match="系列が 1 本も無い患者"):
        aggregate_to_patients(probs, refs, ["1", "2"], pool="max")


def test_aggregate_rejects_series_of_unknown_patient() -> None:
    refs = [SeriesRef("9", "a", 0)]
    probs = np.zeros((1, len(target_columns())))
    with pytest.raises(ValueError, match="系列の患者が患者表にありません"):
        aggregate_to_patients(probs, refs, ["1"], pool="max")


def test_check_finite_rejects_nan_and_out_of_range() -> None:
    good = _probs(4)
    assert check_finite(good)["max"] <= 1.0
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN / Inf"):
        check_finite(bad)
    over = good.copy()
    over[0, 0] = 1.5
    with pytest.raises(ValueError, match=r"\[0,1\] の外"):
        check_finite(over)


def test_check_group_sums_rejects_zero_group() -> None:
    raw = np.ones((3, len(target_columns())))
    assert check_group_sums_array(raw)["min_group_sum"] > 0.0
    raw[0, :2] = 0.0
    with pytest.raises(ValueError, match="行和が正ではありません"):
        check_group_sums_array(raw)


def test_check_normalization_catches_tampering_after_normalization() -> None:
    raw = np.full((3, len(target_columns())), 0.5)
    normalized = normalize_groups(raw)
    assert check_normalization_is_reconstructible(raw, normalized)["rows"] == 3
    tampered = normalized.copy()
    tampered[0, 0] = 0.9
    tampered[0, 1] = 0.1
    with pytest.raises(ValueError, match="群内正規化だけではありません"):
        check_normalization_is_reconstructible(raw, tampered)


def test_check_no_crop_rejects_crop_settings() -> None:
    plain = RECIPES["E01"]
    assert check_no_crop_in_recipe(plain)["crop_sources"] == 0
    cropped = RecipeConfig(
        recipe="X",
        hypothesis="h",
        changed_one_thing="c",
        extra={"crop_source": "predicted_organ_masks"},
    )
    with pytest.raises(ValueError, match="クロップ関連の設定"):
        check_no_crop_in_recipe(cropped)
    masked = RecipeConfig(
        recipe="X", hypothesis="h", changed_one_thing="c", extra={"organ_mask_dilation": 3}
    )
    with pytest.raises(ValueError, match="クロップ関連の設定"):
        check_no_crop_in_recipe(masked)


def test_check_no_crop_detects_mask_imports(tmp_path, monkeypatch) -> None:
    """異常対照: 学習経路が nibabel を import したら落ちること。

    実際の `experiment.py` を書き換えずに確かめるため、同じ検査関数へ
    「nibabel を import するファイル」を読ませる。
    """
    import experiment

    offender = tmp_path / "fake_experiment.py"
    offender.write_text("import nibabel\n", encoding="utf-8")
    monkeypatch.setattr(experiment, "__file__", str(offender))
    with pytest.raises(ValueError, match="マスク読み込みを import"):
        check_no_crop_in_recipe(RECIPES["E01"])


def testtop_level_imports_ignores_words_in_comments(tmp_path) -> None:
    """コメントに出てくるだけの語を import と誤認しないこと（実際に踏んだ誤り）。"""
    from experiment import top_level_imports

    path = tmp_path / "commented.py"
    path.write_text("# nibabel と segmentations の話\nimport json\n", encoding="utf-8")
    assert top_level_imports(path) == {"json"}


def test_check_no_label_fitted_postprocess_rejects_calibration_settings() -> None:
    assert check_no_label_fitted_postprocess(RECIPES["E01"])["label_fitted_steps"] == 0
    calibrated = RecipeConfig(
        recipe="X", hypothesis="h", changed_one_thing="c", extra={"calibration_prior": 0.3}
    )
    with pytest.raises(ValueError, match="較正の設定"):
        check_no_label_fitted_postprocess(calibrated)


def test_predictions_frame_has_patient_id_and_13_targets() -> None:
    frame = predictions_frame(["10", "20"], _probs(2))
    assert list(frame.columns) == ["patient_id", *target_columns()]
    assert frame["patient_id"].tolist() == [10, 20]
    assert not frame.isna().to_numpy().any()


def test_focal_gamma_zero_equals_cross_entropy() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, len(target_columns()))
    targets = torch.zeros(4, len(target_columns()))
    for start, _ in zip([0, 2, 4, 7, 10], range(5), strict=True):  # 各群の先頭を正解にする（健常）
        targets[:, start] = 1.0
    weights = metric_class_weights()
    ce = group_cross_entropy(logits, targets, class_weights=weights)
    focal = group_focal_loss(logits, targets, gamma=0.0, class_weights=weights)
    assert torch.allclose(ce, focal, atol=1e-6)


def test_focal_gamma_reduces_easy_example_loss() -> None:
    """focal は「よく当たっている例」の寄与を下げる（これが A5 の狙い）。"""
    confident = torch.zeros(1, len(target_columns()))
    for start in (0, 2, 4, 7, 10):
        confident[0, start] = 8.0
    targets = torch.zeros(1, len(target_columns()))
    for start in (0, 2, 4, 7, 10):
        targets[0, start] = 1.0
    ce = float(group_cross_entropy(confident, targets))
    focal = float(group_focal_loss(confident, targets, gamma=2.0))
    assert focal < ce


def test_focal_rejects_negative_gamma() -> None:
    logits = torch.zeros(1, len(target_columns()))
    targets = torch.zeros(1, len(target_columns()))
    targets[0, 0] = 1.0
    with pytest.raises(ValueError, match="gamma は 0 以上"):
        group_focal_loss(logits, targets, gamma=-1.0)


def test_p4_and_p6_candidates_are_disjoint() -> None:
    """自力の仮説（P4）と上位解法の再現（P6）が混ざらないこと。"""
    assert not set(P4_SELECTION_CANDIDATES) & set(P6_ABLATION_CANDIDATES)


def test_every_recipe_declares_its_stage_and_is_a_declared_candidate() -> None:
    for run_id, cfg in RECIPES.items():
        assert cfg.recipe == run_id
        assert cfg.stage in {"p4", "p6"}
        pool = P4_SELECTION_CANDIDATES if cfg.stage == "p4" else P6_ABLATION_CANDIDATES
        assert run_id in pool, f"{run_id} が {cfg.stage} の選定候補に入っていません"


def test_p4_recipes_change_exactly_one_thing_from_e01() -> None:
    """P4 の各 run が E01 から 1 因子しか変えていないこと。"""
    base = RECIPES["E01"].to_dict()
    ignored = {"recipe", "hypothesis", "changed_one_thing", "stage"}
    for run_id in ("E02", "E03", "E04"):
        current = RECIPES[run_id].to_dict()
        differing = sorted(
            key
            for key in set(base) | set(current)
            if key not in ignored and base.get(key) != current.get(key)
        )
        assert len(differing) == 1, f"{run_id} が変えた因子: {differing}"


def test_solution_frame_round_trip_scores_zero_for_perfect_prediction() -> None:
    """採点の向きの確認（小さいほど良い）。"""
    from metric import trauma_score

    solution = pd.DataFrame({"patient_id": [1, 2]})
    for column in target_columns():
        solution[column] = 0
    for column in ("bowel_healthy", "extravasation_healthy"):
        solution[column] = 1
    for group in ("kidney", "liver", "spleen"):
        solution[f"{group}_healthy"] = 1
    solution["any_injury"] = 0

    perfect = predictions_frame(
        ["1", "2"],
        np.asarray(
            [
                [1.0 if solution[c].to_numpy()[i] == 1 else 0.0 for c in target_columns()]
                for i in range(2)
            ]
        ),
    )
    clipped = perfect.copy()
    for column in target_columns():
        clipped[column] = clipped[column].clip(1e-6, 1 - 1e-6)
    scored = trauma_score(solution, clipped)
    assert scored.score < 0.01


def _upsample_refs() -> tuple[list[SeriesRef], pd.DataFrame]:
    """fold 0/1 に陽性・陰性を散らした最小の系列集合を作る。"""
    refs = [
        SeriesRef(patient_id="1", series_id="10", fold=0),
        SeriesRef(patient_id="2", series_id="20", fold=0),
        SeriesRef(patient_id="3", series_id="30", fold=1),
        SeriesRef(patient_id="4", series_id="40", fold=1),
    ]
    labels = pd.DataFrame(
        {"patient_id": [1, 2, 3, 4], "any_injury": [1, 0, 1, 0]},
    )
    return refs, labels


def test_upsample_duplicates_only_positive_patients() -> None:
    refs, labels = _upsample_refs()
    out = upsampled_train_positions([0, 1], refs, labels, factor=3)
    # 位置 0 は患者 1（陽性）なので 3 回、位置 1 は患者 2（陰性）なので 1 回。
    assert out == [0, 0, 0, 1]


def test_upsample_factor_one_is_identity() -> None:
    refs, labels = _upsample_refs()
    assert upsampled_train_positions([0, 1, 2], refs, labels, factor=1) == [0, 1, 2]


def test_upsample_rejects_factor_below_one() -> None:
    refs, labels = _upsample_refs()
    with pytest.raises(ValueError, match="1 以上"):
        upsampled_train_positions([0], refs, labels, factor=0)


def test_fold_positions_splits_without_overlap() -> None:
    refs, _ = _upsample_refs()
    train, valid = fold_positions(refs, 0)
    assert train == [2, 3]
    assert valid == [0, 1]


def test_fold_positions_rejects_empty_side() -> None:
    refs, _ = _upsample_refs()
    with pytest.raises(ValueError, match="空です"):
        fold_positions(refs, 7)


def test_upsample_check_passes_and_counts_duplicates() -> None:
    refs, labels = _upsample_refs()
    cfg = replace(RECIPES["E07"], positive_upsample=4)
    out = check_upsample_excludes_validation(cfg, refs, labels)
    # 各 fold の学習側に陽性患者が 1 人いるので、fold あたり 3 件増える。
    assert out == {"folds": 2, "duplicated_positions": 6}


def test_upsample_check_detects_validation_leak() -> None:
    """異常対照: 学習位置の判定を反転させると、検査が検証系列の混入を捕まえる。"""
    refs, labels = _upsample_refs()
    cfg = replace(RECIPES["E07"], positive_upsample=4)

    def leaking(
        train: list[int], r: list[SeriesRef], lab: pd.DataFrame, *, factor: int
    ) -> list[int]:
        del train
        return upsampled_train_positions(list(range(len(r))), r, lab, factor=factor)

    with (
        mock.patch(f"{experiment_module.__name__}.upsampled_train_positions", leaking),
        pytest.raises(ValueError, match="検証系列が学習側に入りました"),
    ):
        check_upsample_excludes_validation(cfg, refs, labels)


def test_e07_and_e08_change_one_factor_from_e06() -> None:
    """E07・E08 は E06 を基準にした 1 因子変更であること。"""
    base = RECIPES["E06"]
    for recipe, field_name in (("E07", "positive_upsample"), ("E08", "pool_mode")):
        cfg = RECIPES[recipe]
        differing = {
            name
            for name in base.__dataclass_fields__
            if name not in {"recipe", "hypothesis", "changed_one_thing"}
            and getattr(cfg, name) != getattr(base, name)
        }
        assert differing == {field_name}, f"{recipe} が変えた項目: {differing}"
