"""#027 の指標・分割・列検査の正常対照と異常対照。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest
from data import (
    FEATURES,
    SUBMISSION_COLUMNS,
    TARGET,
    TIME_COLUMN,
    Dataset,
    check_columns,
    parse_sample_ids,
    read_submission,
    write_submission,
)
from features import FeatureSpec, duplicated_columns, fit_preprocessor
from metric import pearson
from models import recency_weights, training_target
from split import (
    DIAGNOSTIC_SPLIT,
    GAP_DAYS,
    HORIZON_DAYS,
    N_WINDOWS,
    build_splits,
    verify_time_order_with_embargo,
)

from kumite.crossfit import Split

if TYPE_CHECKING:
    from analyze import FoldBlocks


def _hourly(days: int) -> pd.Series:
    return pd.Series(pd.date_range("2023-03-01", periods=days * 24, freq="h"))


# --- 指標 ---


def test_pearson_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    pred = 0.3 * y + rng.normal(size=500)

    assert pearson(y, pred) == pytest.approx(np.corrcoef(y, pred)[0, 1], abs=1e-12)


def test_pearson_is_invariant_to_positive_affine_maps() -> None:
    rng = np.random.default_rng(1)
    y, pred = rng.normal(size=200), rng.normal(size=200)

    assert pearson(y, 5.0 * pred - 3.0) == pytest.approx(pearson(y, pred), abs=1e-12)
    assert pearson(y, -pred) == pytest.approx(-pearson(y, pred), abs=1e-12)


@pytest.mark.parametrize(
    "pred",
    [np.zeros(4), np.array([1.0, np.nan, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])],
    ids=["constant", "nan", "shape"],
)
def test_pearson_rejects_undefined_inputs(pred: np.ndarray) -> None:
    with pytest.raises(ValueError):
        pearson(np.array([0.1, 0.4, -0.2, 0.3]), pred)


# --- 分割 ---


def _folds(evidence: dict[str, object]) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], evidence["folds"])


def test_build_splits_places_three_windows_after_embargo() -> None:
    time = _hourly(200)

    splits = build_splits(time)
    evidence = verify_time_order_with_embargo(time, splits)

    assert len(splits) == N_WINDOWS
    for (tr, va), fold in zip(splits, _folds(evidence), strict=True):
        assert (time.iloc[va[-1]] - time.iloc[va[0]]).days == HORIZON_DAYS - 1
        assert fold["gap_minutes"] >= GAP_DAYS * 1440
        assert time.iloc[tr].max() < time.iloc[va].min()
    assert splits[-1][1][-1] == len(time) - 1  # 最後の窓は train の末尾で終わる


def _shift(split: Split, train_extra: int) -> Split:
    tr, va = split
    return np.arange(tr[-1] + 1 + train_extra), va


def test_verify_rejects_training_rows_inside_embargo() -> None:
    time = _hourly(200)
    splits = build_splits(time)
    broken = [_shift(splits[0], 12), *splits[1:]]  # 学習の末尾を検証窓へ 12 時間近づける

    with pytest.raises(ValueError, match="学習行が正規の分割と一致しません"):
        verify_time_order_with_embargo(time, broken)


def test_verify_rejects_non_contiguous_validation() -> None:
    time = _hourly(200)
    splits = build_splits(time)
    tr, va = splits[1]
    broken = [splits[0], (tr, np.delete(va, len(va) // 2)), splits[2]]

    with pytest.raises(ValueError, match="検証行が正規の分割と一致しません"):
        verify_time_order_with_embargo(time, broken)


def test_verify_rejects_overlapping_validation_windows() -> None:
    time = _hourly(200)
    splits = build_splits(time)

    with pytest.raises(ValueError, match="正規の分割と一致しません"):
        verify_time_order_with_embargo(time, [splits[1], splits[0], splits[2]])


def test_verify_rejects_shared_rows() -> None:
    time = _hourly(200)
    splits = build_splits(time)
    tr, va = splits[0]
    broken = [(np.append(tr, va[0]), va), *splits[1:]]

    with pytest.raises(ValueError):
        verify_time_order_with_embargo(time, broken)


# --- 列構成 ---


def test_check_columns_accepts_expected_layout() -> None:
    check_columns([*FEATURES, TARGET, TIME_COLUMN], train=True)
    check_columns([*FEATURES, TARGET], train=False)


def test_check_columns_rejects_reordered_features() -> None:
    swapped = [FEATURES[1], FEATURES[0], *FEATURES[2:]]

    with pytest.raises(ValueError, match="列構成"):
        check_columns([*swapped, TARGET], train=False)


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e150])
def test_pearson_is_stable_for_extreme_finite_scales(scale: float) -> None:
    y = np.array([1.0, 2.0, 3.0, 5.0])
    pred = np.array([1.0, 2.0, 3.0, 4.0])

    assert pearson(y, pred * scale) == pytest.approx(np.corrcoef(y, pred)[0, 1], abs=1e-12)


# --- 分割: 正規分割と一致しないものを拒否する ---


def _with_fold(splits: list[Split], k: int, tr: np.ndarray, va: np.ndarray) -> list[Split]:
    return [(tr, va) if i == k else s for i, s in enumerate(splits)]


def _broken_splits() -> dict[str, list[Split]]:
    time = _hourly(200)
    s = build_splits(time)
    tr0, va0 = s[0]
    return {
        "one_fold": s[:1],
        "no_folds": [],
        "duplicated_train_row": _with_fold(s, 1, np.sort(np.append(s[1][0], s[1][0][5])), s[1][1]),
        "missing_train_row": _with_fold(s, 1, np.delete(s[1][0], 100), s[1][1]),
        "short_validation": _with_fold(s, 2, s[2][0], s[2][1][:2]),
        "negative_index": _with_fold(s, 0, np.concatenate([[-1], tr0]), va0),
        "old_row_at_end": _with_fold(s, 0, np.append(tr0, 0), va0),
        "float_index": _with_fold(s, 0, tr0.astype(np.float64), va0),
        "empty_train": _with_fold(s, 0, np.array([], dtype=np.int64), va0),
    }


@pytest.mark.parametrize("name", list(_broken_splits()))
def test_verify_rejects_non_canonical_splits(name: str) -> None:
    with pytest.raises(ValueError):
        verify_time_order_with_embargo(_hourly(200), _broken_splits()[name])


def test_verify_reports_coverage_and_canonical_match() -> None:
    time = _hourly(200)

    evidence = verify_time_order_with_embargo(time, build_splits(time))

    assert evidence["matches_canonical"] is True
    assert evidence["validated_rows"] == sum(len(va) for _, va in build_splits(time))


def test_diagnostic_split_keeps_windows_and_widens_embargo() -> None:
    time = _hourly(200)
    main, diag = build_splits(time), build_splits(time, DIAGNOSTIC_SPLIT)

    evidence = verify_time_order_with_embargo(time, diag, DIAGNOSTIC_SPLIT)
    for (tr, va), (tr3, va3), fold in zip(main, diag, _folds(evidence), strict=True):
        np.testing.assert_array_equal(va, va3)
        assert len(tr) - len(tr3) == 2 * 24
        assert fold["gap_minutes"] >= 3 * 1440
    with pytest.raises(ValueError):
        verify_time_order_with_embargo(time, main, DIAGNOSTIC_SPLIT)


# --- 提出 ID の契約 ---


def _sample_bytes(ids: list[int]) -> bytes:
    return ("ID,prediction\n" + "".join(f"{i},0.0\n" for i in ids)).encode()


def test_parse_sample_ids_rejects_reordered_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("data.N_TEST", 4)
    np.testing.assert_array_equal(parse_sample_ids(_sample_bytes([1, 2, 3, 4])), [1, 2, 3, 4])
    with pytest.raises(ValueError):
        parse_sample_ids(_sample_bytes([1, 3, 2, 4]))
    with pytest.raises(ValueError):
        parse_sample_ids(_sample_bytes([1, 2, 3]))


def test_submission_roundtrip_and_rejections(tmp_path: Path) -> None:
    ids = np.arange(1, 6, dtype=np.int64)
    pred = np.array([0.1, -0.2, 0.3, 1e-17, 2.5])
    path = tmp_path / "submission.csv"

    write_submission(path, ids, pred)
    np.testing.assert_array_equal(read_submission(path, ids), pred)  # 値も完全に戻る

    with pytest.raises(ValueError):
        write_submission(path, ids, np.zeros(5))  # 定数
    with pytest.raises(ValueError):
        write_submission(path, ids, np.array([0.1, np.nan, 0.3, 0.4, 0.5]))
    path.write_text("ID,prediction\n1,0.1\n3,0.2\n2,0.3\n4,0.4\n5,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="並び"):
        read_submission(path, ids)
    path.write_text("ID,pred\n1,0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="列"):
        read_submission(path, ids)
    assert SUBMISSION_COLUMNS == ("ID", "prediction")


# --- 前処理・学習ラベル・重み ---


def _matrix(n: int = 400) -> np.ndarray:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, len(FEATURES))).astype(np.float32)
    x[:, 104 + 4] = x[:, 10]  # X104 は X10 の複製（列番号は市場 5 列のぶんずれる）
    return x


def test_duplicated_columns_keeps_first_occurrence() -> None:
    dup = duplicated_columns(_matrix())

    assert FEATURES[108] == "X104"
    np.testing.assert_array_equal(dup, [108])


def test_drift_columns_are_judged_on_training_rows_only() -> None:
    x = _matrix()
    x[200:, 20] += 5.0  # 後半だけずれる列
    spec = FeatureSpec(drift_threshold=0.5, add_market_features=False)

    pre = fit_preprocessor(x, spec)
    assert FEATURES[20] in pre.drifted
    assert pre.transform(x).shape[1] == len(FEATURES) - 2  # 重複 1 列とドリフト 1 列
    # 学習行の前半だけを渡すと、ずれは見えない（検証側の行は判定に入らない）
    assert FEATURES[20] not in fit_preprocessor(x[:200], spec).drifted


def test_market_features_are_appended_and_finite() -> None:
    x = np.abs(_matrix())
    pre = fit_preprocessor(x, FeatureSpec(drift_threshold=None, add_market_features=True))

    out = pre.transform(x)
    assert out.shape[1] == len(pre.names) == len(FEATURES) - 1 + 5
    assert np.isfinite(out).all()


def test_training_target_clips_with_training_quantiles_only() -> None:
    y = np.concatenate([np.linspace(-1, 1, 198), [-50.0, 50.0]])

    clipped, bounds = training_target(y, 0.005)
    assert bounds is not None
    assert clipped.min() == pytest.approx(bounds[0]) and clipped.max() == pytest.approx(bounds[1])
    assert bounds[0] > -50.0 and bounds[1] < 50.0
    same, none = training_target(y, None)
    np.testing.assert_array_equal(same, y)
    assert none is None


def test_recency_weights_halve_per_half_life() -> None:
    time = pd.Series(pd.date_range("2023-01-01", periods=121, freq="D"))

    w = recency_weights(time, 60.0)
    assert w is not None
    assert w.mean() == pytest.approx(1.0)
    assert w[-1] / w[-61] == pytest.approx(2.0)
    assert recency_weights(time, None) is None


# --- 分析（日単位ブロック bootstrap） ---


def test_bootstrap_point_matches_mean_fold_pearson_difference() -> None:
    from analyze import fold_blocks, mean_fold_bootstrap_diff

    time = _hourly(200)
    splits = build_splits(time)
    rng = np.random.default_rng(5)
    y = rng.normal(size=len(time))
    base = 0.1 * y + rng.normal(size=len(time))
    other = 0.3 * y + rng.normal(size=len(time))

    result = mean_fold_bootstrap_diff(fold_blocks(y, base, other, time, splits), n_bootstrap=200)
    expected = np.mean([pearson(y[va], other[va]) - pearson(y[va], base[va]) for _, va in splits])

    assert result["point"] == pytest.approx(expected, abs=1e-10)
    assert result["low"] < result["point"] < result["high"]
    assert result["share_positive"] > 0.95
    assert result["n_valid"] == 200


def _two_day_blocks(y: np.ndarray, base: np.ndarray, other: np.ndarray) -> list[FoldBlocks]:
    """1 fold・2 日（各 12 行）の検証窓。"""
    from analyze import fold_blocks

    time = _hourly(2)
    return fold_blocks(y, base, other, time, [(np.array([], dtype=np.int64), np.arange(48))])


def test_bootstrap_rejects_undefined_point_estimate() -> None:
    """異常対照: 予測が定数なら検証窓全体の Pearson が定義できず、停止する。"""
    from analyze import mean_fold_bootstrap_diff

    y = np.arange(48.0)
    with pytest.raises(ValueError, match="検証窓全体の Pearson"):
        mean_fold_bootstrap_diff(_two_day_blocks(y, np.ones(48), y.copy()), n_bootstrap=50)


def test_bootstrap_rejects_too_many_degenerate_resamples() -> None:
    """異常対照: 日ごとに値が定数だと、同じ日だけを引いた標本（約半分）で相関が未定義になる。"""
    from analyze import mean_fold_bootstrap_diff

    day = np.repeat([0.0, 1.0], 24)
    blocks = _two_day_blocks(day, day.copy(), -day)
    with pytest.raises(ValueError, match="bootstrap 標本"):
        mean_fold_bootstrap_diff(blocks, n_bootstrap=200)


def test_bootstrap_excludes_degenerate_resamples_when_allowed() -> None:
    """有効な標本だけで区間・正の割合を出し、その数を記録する（未定義を「改善なし」に数えない）。"""
    from analyze import mean_fold_bootstrap_diff

    day = np.repeat([0.0, 1.0], 24)
    result = mean_fold_bootstrap_diff(
        _two_day_blocks(day, day.copy(), -day),
        n_bootstrap=200,
        min_valid_share=0.2,
    )
    assert 0 < result["n_valid"] < 200
    assert result["point"] == pytest.approx(-2.0)
    assert np.isfinite([result["low"], result["high"]]).all()
    assert result["share_positive"] == 0.0


# --- 不変条件 train_state_validation_independence の正常対照と異常対照 ---


def _tiny_dataset() -> tuple[Dataset, list[Split]]:
    time = _hourly(200)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(len(time), len(FEATURES))).astype(np.float32)
    y = rng.normal(size=len(time))
    ds = Dataset(
        x=x,
        y=y,
        time=time,
        x_test=x[:10].copy(),
        test_ids=np.arange(1, 11, dtype=np.int64),
        file_hashes={},
        data_hash="0" * 64,
    )
    return ds, build_splits(time)


def test_train_state_check_accepts_training_only_fit() -> None:
    from experiment import check_train_state_validation_independent
    from models import RecipeConfig

    ds, splits = _tiny_dataset()
    recipe = RecipeConfig(
        "T", "t", "t", FeatureSpec(0.5, True), clip_quantile=0.01, half_life_days=30.0
    )

    result = check_train_state_validation_independent(ds, splits, recipe)
    assert result["checked_folds"] == N_WINDOWS


def test_train_state_check_rejects_fit_that_reads_other_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import experiment
    from models import RecipeConfig, prepare_training

    ds, splits = _tiny_dataset()
    recipe = RecipeConfig("T", "t", "t", FeatureSpec(0.5, False))
    leaked: dict[str, np.ndarray] = {}

    def leaky_prepare(x_train, y_train, time_train, rec):  # type: ignore[no-untyped-def]
        # 学習行だけでなく、呼び出し元の全行の label でクリップ境界を決める（検証データの漏れ）
        out = prepare_training(x_train, y_train, time_train, rec)
        bound = float(np.max(np.abs(leaked["y"])))
        state = out[4]
        return (*out[:4], type(state)(state.preprocessor, (-bound, bound), None, state.target_sha))

    original = experiment.fold_train_state

    def capture(dataset, x, y, tr, rec):  # type: ignore[no-untyped-def]
        leaked["y"] = y
        return original(dataset, x, y, tr, rec)

    monkeypatch.setattr(experiment, "prepare_training", leaky_prepare)
    monkeypatch.setattr(experiment, "fold_train_state", capture)
    with pytest.raises(ValueError, match="学習行以外を変えると"):
        experiment.check_train_state_validation_independent(ds, splits, recipe)


# --- P6 の部品 ---


def test_correlation_medoids_keep_one_column_per_cluster() -> None:
    from features import abs_correlation, correlation_medoids

    rng = np.random.default_rng(11)
    a, b = rng.normal(size=500), rng.normal(size=500)
    x = np.stack([a, a + 0.1 * rng.normal(size=500), b, a + 0.05 * rng.normal(size=500)], axis=1)

    medoids = correlation_medoids(abs_correlation(x), 0.6)
    assert len(medoids) == 2 and 2 in medoids
    with pytest.raises(ValueError):
        correlation_medoids(abs_correlation(x), 1.5)


def test_standardize_uses_training_rows_only() -> None:
    x = _matrix()
    spec = FeatureSpec(drift_threshold=None, add_market_features=False, standardize=True)
    pre = fit_preprocessor(x[:200], spec)

    out = pre.transform(x[:200])
    assert np.allclose(out.mean(0), 0.0, atol=1e-4)
    shifted = x.copy()
    shifted[200:] += 100.0  # 学習に渡していない行を変えても状態は同じ
    assert fit_preprocessor(shifted[:200], spec).state() == pre.state()
    assert np.abs(pre.transform(shifted[200:])).max() <= 5.0


def test_ridge_recovers_linear_signal() -> None:
    from models import fit_ridge

    rng = np.random.default_rng(2)
    x = rng.normal(size=(2000, 3)).astype(np.float32)
    y = 2.0 * x[:, 0] - x[:, 2] + 0.5

    coef, intercept = fit_ridge(x, y, 1e-9)
    np.testing.assert_allclose(coef, [2.0, 0.0, -1.0], atol=1e-5)
    assert intercept == pytest.approx(0.5, abs=1e-5)


def test_pearson_loss_matches_metric() -> None:
    import torch
    from models import pearson_loss

    rng = np.random.default_rng(4)
    y, p = rng.normal(size=100), rng.normal(size=100)
    loss = float(pearson_loss(torch.tensor(p), torch.tensor(y)))
    assert loss == pytest.approx(1.0 - pearson(y, p), abs=1e-9)


def _pearson_loss_and_grad(p: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    import torch
    from models import pearson_loss

    pt = torch.tensor(p, dtype=torch.float32, requires_grad=True)
    loss = pearson_loss(pt, torch.tensor(y, dtype=torch.float32))
    loss.backward()
    assert pt.grad is not None
    return float(loss.detach()), pt.grad.numpy()


@pytest.mark.parametrize(
    ("case", "p", "y"),
    [
        ("constant_pred", np.ones(8), np.arange(8.0)),
        ("constant_target", np.arange(8.0), np.full(8, 3.0)),
        ("batch_size_one", np.array([0.7]), np.array([-1.2])),
        ("near_constant_pred", 1.0 + 1e-7 * np.arange(8.0), np.arange(8.0)),
        ("regular", np.sin(np.arange(8.0)), np.arange(8.0)),
    ],
)
def test_pearson_loss_gradient_is_finite(case: str, p: np.ndarray, y: np.ndarray) -> None:
    loss, grad = _pearson_loss_and_grad(p, y)
    assert np.isfinite(loss), case
    assert np.isfinite(grad).all(), case


def test_pearson_loss_with_eps_outside_sqrt_has_nan_gradient() -> None:
    """異常対照: 平方根の外に eps を足す旧式は、定数予測で逆伝播が NaN になる。"""
    import torch

    pred = torch.ones(8, requires_grad=True)
    pc = pred - pred.mean()
    tc = torch.arange(8.0) - torch.arange(8.0).mean()
    loss = 1.0 - (pc * tc).sum() / ((pc.square().sum() * tc.square().sum()).sqrt() + 1e-12)
    loss.backward()
    assert pred.grad is not None
    assert torch.isnan(pred.grad).all()


def test_recipe_rejects_inconsistent_model_settings() -> None:
    from models import RecipeConfig

    std = FeatureSpec(None, False, standardize=True)
    with pytest.raises(ValueError):
        RecipeConfig("X", "x", "x", FeatureSpec(None, False), model_kind="mlp")  # 標準化なし
    with pytest.raises(ValueError):
        RecipeConfig("X", "x", "x", std, model_kind="ridge")  # alpha なし
    with pytest.raises(ValueError):
        RecipeConfig("X", "x", "x", std, model_kind="mlp", n_subsets=2)
    with pytest.raises(ValueError):
        RecipeConfig("X", "x", "x", FeatureSpec(None, False), loss_corr_weight=0.4)


def test_p4_recipe_records_are_unchanged_by_p6_fields() -> None:
    from experiment import load_plan

    e01 = load_plan().recipes["E01"].to_dict()
    assert set(e01) == {
        "name",
        "description",
        "changed_one_thing",
        "features",
        "clip_quantile",
        "half_life_days",
        "lgb_overrides",
    }
    assert e01["features"] == {"drift_threshold": 0.5, "add_market_features": False}
    assert "mlp_params" not in load_plan().common.to_dict()


def test_p6_plan_changes_one_thing_from_e01() -> None:
    from experiment import load_plan

    plan = load_plan(plan_file="selection-p6.toml")
    assert plan.recipes["E01"].to_dict() == load_plan().recipes["E01"].to_dict()
    assert plan.candidates[0] == "E01"


def test_lgb_validator_returns_sha_mapping_and_checks_tree_count(tmp_path: Path) -> None:
    import lightgbm as lgb
    from models import validate_lgb_model

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 3)), rng.normal(size=200)
    booster = lgb.train({"verbose": -1, "num_leaves": 4}, lgb.Dataset(x, y), num_boost_round=3)
    path = tmp_path / "model.txt"
    booster.save_model(str(path))

    result = validate_lgb_model(path, {"num_trees": 3})
    assert list(result) == ["model.txt"] and len(result["model.txt"]) == 64
    with pytest.raises(ValueError, match="木の数"):
        validate_lgb_model(path, {"num_trees": 4})


# --- Late Submission の提出記録の照合 ---


def _observed(path: Path, **overrides: object) -> dict[str, object]:
    sub: dict[str, object] = {
        "ref": 1,
        "date_utc": "2100-01-01T00:00:00",
        "status": "COMPLETE",
        "file_name": path.name,
        "total_bytes": path.stat().st_size,
    }
    return {**sub, **overrides}


def test_late_file_check_accepts_matching_submission(tmp_path: Path) -> None:
    from late_receipts import check_file_against_submission

    path = tmp_path / "sub.csv"
    path.write_text("ID,prediction\n1,0.5\n", encoding="utf-8")
    local = check_file_against_submission(path, _observed(path))
    assert local["file_bytes"] == path.stat().st_size
    assert len(local["file_sha256"]) == 64


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"file_name": "other.csv"}, "ファイル名"),
        ({"total_bytes": 1}, "バイト"),
        ({"date_utc": "2000-01-01T00:00:00"}, "より後に更新"),
    ],
)
def test_late_file_check_rejects_mismatch(
    tmp_path: Path, override: dict[str, object], match: str
) -> None:
    from late_receipts import check_file_against_submission

    path = tmp_path / "sub.csv"
    path.write_text("ID,prediction\n1,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        check_file_against_submission(path, _observed(path, **override))


def test_late_observation_requires_one_complete_submission(tmp_path: Path) -> None:
    from late_receipts import observed_submission

    path = tmp_path / "sub.csv"
    path.write_text("x", encoding="utf-8")
    ok = _observed(path)
    assert observed_submission({"submissions": [ok]}, 1) is ok
    with pytest.raises(ValueError, match="1 件だけ"):
        observed_submission({"submissions": [ok, ok]}, 1)
    with pytest.raises(ValueError, match="1 件だけ"):
        observed_submission({"submissions": [ok]}, 2)
    with pytest.raises(ValueError, match="状態"):
        observed_submission({"submissions": [_observed(path, status="ERROR")]}, 1)


def test_late_csv_regeneration_detects_changed_prediction(tmp_path: Path) -> None:
    from late_receipts import csv_bytes_from_prediction

    ids = np.arange(5, dtype=np.int64)
    pred = np.array([0.1, -0.2, 0.3, 0.0, 0.5])
    path = tmp_path / "submission.csv"
    write_submission(path, ids, pred)
    assert csv_bytes_from_prediction(ids, pred) == path.read_bytes()
    changed = pred.copy()
    changed[2] = np.nextafter(changed[2], 1.0)
    assert csv_bytes_from_prediction(ids, changed) != path.read_bytes()


def _selection_fixture() -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    runs: dict[str, dict[str, Any]] = {}
    first: dict[str, Any] = {
        "winner": "E01-p6",
        "plan": {"candidates": []},
        "scores": {},
        "evidence": {},
    }
    rerun: dict[str, Any] = {
        "winner": "E01-p6r2",
        "plan": {"candidates": []},
        "scores": {},
        "evidence": {},
    }
    for k, recipe in enumerate(("E01", "P01")):
        for attempt, receipt, hour in (("p6", first, 1), ("p6r2", rerun, 3)):
            run_id = f"{recipe}-{attempt}"
            runs[run_id] = {
                "created_at": f"2026-12-20T0{hour}:00:00+00:00",
                "fold_scores": [0.1 + k, 0.2],
                "artifacts": {
                    "oof.npy": f"oof{k}",
                    "test_pred.npy": f"tp{k}",
                    "fold_states.json": f"fs{k}",
                    "cv_evidence.json": f"ev-{run_id}",
                },
                "recipe": {"name": recipe},
            }
            receipt["plan"]["candidates"].append(run_id)
            receipt["scores"][run_id] = 0.15 + k
            receipt["evidence"][run_id] = f"ev-{run_id}"
    return first, rerun, runs


_DIAGNOSTIC_AT = [datetime(2026, 12, 20, 2, 0, tzinfo=UTC)]


def test_selection_identity_accepts_identical_rerun() -> None:
    from late_receipts import check_selection_identity

    first, rerun, runs = _selection_fixture()
    result = check_selection_identity(first, rerun, runs, _DIAGNOSTIC_AT)
    assert result["first_winner"] == "E01-p6"
    assert [c["recipe"] for c in result["identical_candidates"]] == ["E01", "P01"]


def _break_first_winner(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    f["winner"] = "P01-p6"


def _break_rerun_winner(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    r["winner"] = "P01-p6r2"


def _break_fold_score(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    runs["P01-p6r2"]["fold_scores"] = [1.1, 0.2000001]


def _break_artifact(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    runs["P01-p6r2"]["artifacts"]["test_pred.npy"] = "other"


def _break_recipe(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    runs["E01-p6r2"]["recipe"] = {"name": "E01", "drift_threshold": 0.4}


def _break_order(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    r["plan"]["candidates"].reverse()


def _break_evidence(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    f["evidence"]["E01-p6"] = "stale"


def _break_timing(f: dict[str, Any], r: dict[str, Any], runs: dict[str, Any]) -> None:
    runs["P01-p6"]["created_at"] = "2026-12-20T05:00:00+00:00"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_break_first_winner, "初回の選定の勝者"),
        (_break_rerun_winner, "再実行の選定の勝者"),
        (_break_fold_score, "fold スコア"),
        (_break_artifact, "test_pred.npy"),
        (_break_recipe, "レシピ設定"),
        (_break_order, "候補"),
        (_break_evidence, "証跡ハッシュ"),
        (_break_timing, "分析用の提出より後"),
    ],
)
def test_selection_identity_rejects_mismatch(mutate: Any, match: str) -> None:
    from late_receipts import check_selection_identity

    first, rerun, runs = _selection_fixture()
    mutate(first, rerun, runs)
    with pytest.raises(ValueError, match=match):
        check_selection_identity(first, rerun, runs, _DIAGNOSTIC_AT)
