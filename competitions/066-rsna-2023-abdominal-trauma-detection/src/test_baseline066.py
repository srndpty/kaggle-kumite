"""定数ベースラインの検査が、実際に異常を捕まえることを確かめる。

正常対照だけでは「検査が書いてある」ことしか示せないので、各検査について
それが落ちる入力を用意する。
"""

import numpy as np
import pandas as pd
import pytest
from baseline import (
    IMAGE_PIPELINE_SETTINGS,
    build_oof,
    check_any_injury_derivation,
    check_constants_ignore_validation_labels,
    check_group_sums,
    check_no_crop_source,
    check_no_derived_series_input,
    check_no_image_pipeline,
    check_no_second_execution_path,
    check_postprocess_is_identity,
    check_predictions_are_not_logits,
    group_constant,
)
from targets import ALL_GROUPS, INJURY_WEIGHTS, group_columns, levels, target_columns

from kumite.quality_gates import ExecutionContract

N_ROWS = 60
N_FOLDS = 5


def _labels(n: int = N_ROWS) -> pd.DataFrame:
    """健常者だけの表に、群ごとに少しだけ損傷を入れる。"""
    frame = pd.DataFrame({"patient_id": [1000 + i for i in range(n)]})
    for group in ALL_GROUPS:
        columns = group_columns(group)
        for position, column in enumerate(columns):
            frame[column] = 1 if position == 0 else 0
    # bowel: 先頭 6 人、spleen: 10 人を high にする（群ごとに陽性率を変える）。
    for i in range(6):
        frame.loc[i, "bowel_healthy"] = 0
        frame.loc[i, "bowel_injury"] = 1
    for i in range(10, 20):
        frame.loc[i, "spleen_healthy"] = 0
        frame.loc[i, "spleen_high"] = 1
    healthy = frame[[f"{group}_healthy" for group in ALL_GROUPS]].to_numpy()
    frame["any_injury"] = (1 - healthy).max(axis=1)
    return frame


def _fold_ids(n: int = N_ROWS) -> np.ndarray:
    return np.array([i % N_FOLDS for i in range(n)], dtype=np.int64)


def _series(labels: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": labels["patient_id"].to_numpy(),
            "series_id": np.arange(len(labels), dtype=np.int64),
            "aortic_hu": 200.0,
            "incomplete_organ": 0,
        }
    )


def _contract(**training: object) -> ExecutionContract:
    base: dict[str, object] = {
        "recipe": {"recipe": "T00", "prior": "weighted"},
        "split_version": "mlskf_patient_v1",
        "uses_images": False,
        "prior_source": "outer_training_patients_only",
        "export_retrain_policy": "constant_per_fold_no_retrain",
    }
    base.update(training)
    return ExecutionContract(data_hash="a" * 64, training=base)


def test_weighted_constant_matches_the_closed_form() -> None:
    """加重出現割合が q_k = w_k p_k / Σ_j w_j p_j と一致すること。"""
    labels = _labels()
    for group in ALL_GROUPS:
        columns = group_columns(group)
        rates = np.array([float(labels[c].mean()) for c in columns])
        weights = np.array([INJURY_WEIGHTS[group][lv] for lv in levels(group)], dtype=float)
        expected = weights * rates / (weights * rates).sum()
        got = group_constant(labels, group, prior="weighted")
        assert np.allclose(got, expected)
        assert got.sum() == pytest.approx(1.0)


def test_weighted_constant_beats_raw_on_the_metric() -> None:
    """加重出現割合が、素の出現割合より 6 群平均で良いこと。"""
    from metric import trauma_score

    labels = _labels()
    fold_ids = _fold_ids()
    weighted = trauma_score(labels, build_oof(labels, fold_ids, prior="weighted")).score
    raw = trauma_score(labels, build_oof(labels, fold_ids, prior="raw")).score
    uniform = trauma_score(labels, build_oof(labels, fold_ids, prior="uniform")).score
    assert weighted < raw < uniform


def test_oof_uses_only_training_patients_of_each_fold() -> None:
    """検証患者へ置かれた定数が、その fold の学習患者から作られていること。"""
    labels = _labels()
    fold_ids = _fold_ids()
    oof = build_oof(labels, fold_ids, prior="weighted")

    for fold in range(N_FOLDS):
        train = labels.loc[fold_ids != fold]
        for group in ALL_GROUPS:
            expected = group_constant(train, group, prior="weighted")
            got = oof.loc[fold_ids == fold, list(group_columns(group))].to_numpy()
            assert np.allclose(got, expected[None, :])


def test_calibration_check_passes_for_the_real_path() -> None:
    labels = _labels()
    assert check_constants_ignore_validation_labels(labels, _fold_ids(), prior="weighted") == {
        "folds_checked": N_FOLDS
    }


def test_calibration_check_catches_a_leaking_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    """異常対照: 定数を全行から作るようにすると、検査が落ちること。"""
    import baseline

    labels = _labels()
    fold_ids = _fold_ids()

    def leaking(frame: pd.DataFrame, fold_ids_: np.ndarray, *, prior: str) -> dict[str, object]:
        # fold を無視して全行から数える（外側検証ラベルが混入した状態）。
        return {
            str(fold): {
                group: {
                    column: float(value)
                    for column, value in zip(
                        group_columns(group),
                        baseline.group_constant(frame, group, prior=prior),
                        strict=True,
                    )
                }
                for group in ALL_GROUPS
            }
            for fold in range(N_FOLDS)
        }

    monkeypatch.setattr(baseline, "fold_constants", leaking)
    monkeypatch.setattr(baseline, "N_SPLITS", N_FOLDS)
    with pytest.raises(ValueError, match="外側検証ラベルが混入"):
        baseline.check_constants_ignore_validation_labels(labels, fold_ids, prior="weighted")


def test_group_sums_reject_a_zero_row() -> None:
    labels = _labels()
    oof = build_oof(labels, _fold_ids(), prior="weighted")
    assert check_group_sums(oof)["min_group_sum"] > 0

    broken = oof.copy()
    broken.loc[0, list(group_columns("bowel"))] = 0.0
    with pytest.raises(ValueError, match="行和が 0 以下"):
        check_group_sums(broken)


def test_predictions_are_not_logits_rejects_out_of_range() -> None:
    labels = _labels()
    oof = build_oof(labels, _fold_ids(), prior="weighted")
    assert check_predictions_are_not_logits(oof)["max"] <= 1.0

    logits = oof.copy()
    logits.loc[0, "bowel_injury"] = -3.2  # sigmoid 前の値が紛れ込んだ状態
    with pytest.raises(ValueError, match="確率の範囲外"):
        check_predictions_are_not_logits(logits)

    nan_frame = oof.copy()
    nan_frame.loc[1, "liver_low"] = np.nan
    with pytest.raises(ValueError, match="NaN / Inf"):
        check_predictions_are_not_logits(nan_frame)


def test_any_injury_derivation_bounds() -> None:
    labels = _labels()
    oof = build_oof(labels, _fold_ids(), prior="weighted")
    got = check_any_injury_derivation(labels, oof)
    assert 0.0 <= got["min"] <= got["max"] <= 1.0

    short = oof.iloc[:-1]
    with pytest.raises(ValueError, match="行数が正解と一致しません"):
        check_any_injury_derivation(labels, short)


def test_postprocess_identity_catches_a_changed_value() -> None:
    labels = _labels()
    fold_ids = _fold_ids()
    oof = build_oof(labels, fold_ids, prior="weighted")
    assert check_postprocess_is_identity(labels, fold_ids, oof, prior="weighted")["rows"] == N_ROWS

    tweaked = oof.copy()
    tweaked.loc[0, "spleen_high"] = float(tweaked["spleen_high"].to_numpy()[0]) + 1e-9
    with pytest.raises(ValueError, match="恒等ではありません"):
        check_postprocess_is_identity(labels, fold_ids, tweaked, prior="weighted")


def test_image_pipeline_absence_rejects_declared_settings() -> None:
    assert check_no_image_pipeline(_contract())["found"] == 0

    for key in sorted(IMAGE_PIPELINE_SETTINGS):
        with pytest.raises(ValueError, match="画像経路の設定"):
            check_no_image_pipeline(_contract(**{key: "something"}))

    with pytest.raises(ValueError, match="uses_images=False"):
        check_no_image_pipeline(_contract(uses_images=True))

    with pytest.raises(ValueError, match="レシピに画像経路の設定"):
        check_no_image_pipeline(_contract(recipe={"recipe": "X", "backbone": "resnet18"}))


def test_crop_source_absence_rejects_crop_settings() -> None:
    assert check_no_crop_source(_contract())["crop_sources"] == 0
    with pytest.raises(ValueError, match="クロップ関連の設定"):
        check_no_crop_source(_contract(crop_mode="organ"))
    with pytest.raises(ValueError, match="クロップ関連の設定"):
        check_no_crop_source(_contract(mask_source="totalsegmentator"))


def test_second_execution_path_absence_rejects_a_retrain_policy() -> None:
    assert check_no_second_execution_path(_contract())["export_paths"] == 0
    with pytest.raises(ValueError, match="export 方針"):
        check_no_second_execution_path(_contract(export_retrain_policy="full_retrain_on_all_data"))


def test_derived_series_input_requires_matching_patient_sets() -> None:
    labels = _labels()
    series = _series(labels)
    assert check_no_derived_series_input(labels, series)["patients"] == N_ROWS

    missing = series.iloc[1:]
    with pytest.raises(ValueError, match="患者表と系列表が一致しません"):
        check_no_derived_series_input(labels, missing)

    extra = pd.concat(
        [series, pd.DataFrame({"patient_id": [999999], "series_id": [1], "aortic_hu": [1.0]})],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="患者表と系列表が一致しません"):
        check_no_derived_series_input(labels, extra)


def test_oof_columns_cover_every_target() -> None:
    labels = _labels()
    oof = build_oof(labels, _fold_ids(), prior="weighted")
    assert set(target_columns()) <= set(oof.columns)
    assert not oof[list(target_columns())].isna().to_numpy().any()
