"""#028 の読み込み・指標・分割・リーク検査・提出の正常対照と異常対照。

原本データは CI に無いので、本番と同じ入口（parse_series / parse_key / forecast_origin など）に
合成データを通す。異常対照は、本番の経路の一部だけを壊した変種で検査が失敗することを確かめる。
"""

from __future__ import annotations

import csv
import io
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import models
import numpy as np
import pandas as pd
import pytest
import split as split_module
import torch
from data import (
    HORIZON_DAYS,
    TEST_FIRST_DAY,
    TEST_LAST_DAY,
    TRAIN_FIRST_DAY,
    TRAIN_LAST_DAY,
    Series,
    SubmissionKey,
    parse_key,
    parse_sample_ids,
    parse_series,
    read_submission,
    write_submission,
)
from features import (
    base_level,
    nanmedian_last,
    take_days,
    weekday_ratio,
    year_ago_features,
)
from metric import pooled_smape, smape, smape_terms
from mlp import masked_loss, page_matrix
from models import (
    MODEL_SUFFIX,
    CommonConfig,
    RecipeConfig,
    StatFitted,
    make_factory,
    observe_inputs,
)
from split import (
    Factory,
    History,
    Origin,
    build_inner,
    build_origins,
    check_future_independence,
    forecast_origin,
    forecast_test_origin,
    make_origin,
    observe_forecast,
    verify_inner,
    verify_origins,
)

from kumite.contracts import parse_gate_policy_bytes

COMP_DIR = Path(__file__).resolve().parents[1]
PAGES = np.array(
    [
        "AKB48_ja.wikipedia.org_all-access_all-agents",
        "Main_Page_en.wikipedia.org_desktop_all-agents",
        "File:A_b.jpg_commons.wikimedia.org_mobile-web_spider",
    ],
    dtype=object,
)


def synthetic_series(seed: int = 0) -> Series:
    rng = np.random.default_rng(seed)
    days = pd.date_range(TRAIN_FIRST_DAY, TRAIN_LAST_DAY, freq="D")
    values = rng.integers(0, 500, size=(len(PAGES), len(days))).astype(np.float64)
    values[0, :30] = np.nan  # 先頭の欠損
    values[1, 400] = np.nan  # 途中の欠損
    return Series(pages=PAGES, days=days, values=values)


def series_csv(s: Series) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Page", *(d.strftime("%Y-%m-%d") for d in s.days)])
    for page, row in zip(s.pages, s.values, strict=True):
        w.writerow([page, *("" if np.isnan(x) else str(int(x)) for x in row)])
    return buf.getvalue().encode("utf-8")


def key_and_sample(pages: np.ndarray, seed: int = 0) -> tuple[bytes, bytes]:
    days = pd.date_range(TEST_FIRST_DAY, TEST_LAST_DAY, freq="D")
    rng = np.random.default_rng(seed)
    rows = [
        (f"{p}_{d.strftime('%Y-%m-%d')}", f"id{i:04d}{k:02d}")
        for i, p in enumerate(pages)
        for k, d in enumerate(days)
    ]
    shuffled = [rows[j] for j in rng.permutation(len(rows))]
    key = io.StringIO()
    w = csv.writer(key, lineterminator="\n")
    w.writerow(["Page", "Id"])
    w.writerows(shuffled)
    sample = io.StringIO()
    w = csv.writer(sample, lineterminator="\n")
    w.writerow(["Id", "Visits"])
    w.writerows((id_, "0") for _, id_ in reversed(shuffled))
    return key.getvalue().encode("utf-8"), sample.getvalue().encode("utf-8")


def synthetic_key(pages: np.ndarray) -> SubmissionKey:
    key_raw, sample_raw = key_and_sample(pages)
    ids, days = parse_key(key_raw, pages)
    sample_ids, order = parse_sample_ids(sample_raw, ids)
    return SubmissionKey(ids=ids, days=days, sample_ids=sample_ids, order=order)


# --- 読み込み ---


def test_parse_series_roundtrip() -> None:
    s = synthetic_series()
    again = parse_series(series_csv(s), TRAIN_FIRST_DAY, TRAIN_LAST_DAY)
    assert np.array_equal(again.pages, s.pages)
    assert np.array_equal(again.values, s.values, equal_nan=True)


def test_parse_series_rejects_missing_day_and_negative() -> None:
    s = synthetic_series()
    raw = series_csv(s)
    with pytest.raises(ValueError, match="列構成"):
        parse_series(raw, TRAIN_FIRST_DAY, TRAIN_LAST_DAY + pd.Timedelta(days=1))
    bad = Series(pages=s.pages, days=s.days, values=s.values.copy())
    bad.values[2, 5] = -1
    with pytest.raises(ValueError, match="負"):
        parse_series(series_csv(bad), TRAIN_FIRST_DAY, TRAIN_LAST_DAY)


# --- 指標（metric_zero_convention） ---


def test_smape_zero_convention_and_symmetry() -> None:
    assert smape(np.array([0.0]), np.array([0.0])) == 0.0
    assert smape(np.array([5.0]), np.array([0.0])) == 200.0
    assert smape(np.array([0.0]), np.array([5.0])) == 200.0
    a, f = np.array([10.0, 3.0]), np.array([20.0, 1.0])
    assert smape(a, f) == pytest.approx(smape(f, a))
    assert smape(a, f) == pytest.approx((200 * 10 / 30 + 200 * 2 / 4) / 2)


def test_all_zero_prediction_matches_p0_reasoning() -> None:
    """全 0 予測の SMAPE は 200 × (正の実値の割合)。P0 の 197.0216 の解釈と同じ式。"""
    a = np.array([0.0, 0.0, 1.0, 7.0, 3.0])
    assert smape(a, np.zeros_like(a)) == pytest.approx(200 * 3 / 5)


def test_pooled_smape_skips_nan_actuals_only() -> None:
    a = np.array([[1.0, np.nan], [0.0, 4.0]])
    f = np.array([[1.0, 99.0], [0.0, 2.0]])
    assert pooled_smape(a, f) == pytest.approx((0 + 0 + 200 * 2 / 6) / 3)
    f_bad = f.copy()
    f_bad[1, 1] = np.nan
    with pytest.raises(ValueError):
        pooled_smape(a, f_bad)


def test_smape_stays_bounded_for_huge_finite_values() -> None:
    """|A| + |F| が桁あふれする有限の入力でも、有限で 0〜200 に収まる。"""
    assert smape(np.array([1e308]), np.array([5e307])) == pytest.approx(200 / 3)
    big = np.finfo(np.float64).max
    a = np.array([big, big, 0.0, 5e-324, 100.0])
    f = np.array([big, 0.0, big, big, 110.0])
    terms = smape_terms(a, f)
    assert np.isfinite(terms).all()
    assert terms == pytest.approx([0.0, 200.0, 200.0, 200.0, 200 * 10 / 210])


# --- 分割（split_time_order_with_gap） ---


def test_origins_are_canonical_and_pass_verification() -> None:
    origins = build_origins()
    summary = verify_origins(origins, TRAIN_LAST_DAY)
    assert [o["name"] for o in summary["origins"]] == [  # type: ignore[index]
        "season2016",
        "recent0",
        "recent1",
        "recent2",
        "recent3",
    ]
    assert origins[-1].valid_last == TRAIN_LAST_DAY
    assert forecast_test_origin().valid_first == TEST_FIRST_DAY


@pytest.mark.parametrize(
    "mutate",
    [
        lambda o: [*o[:-1], make_origin("recent3", o[-1].input_last + pd.Timedelta(days=1))],
        lambda o: [
            *o[:-1],
            Origin(
                "recent3",
                o[-1].input_last,
                o[-1].input_last + pd.Timedelta(days=1),
                o[-1].valid_last,
            ),
        ],
        lambda o: o[1:],
    ],
)
def test_verify_origins_rejects_shifted_or_missing(mutate: object) -> None:
    with pytest.raises(ValueError):
        verify_origins(mutate(build_origins()), TRAIN_LAST_DAY)  # type: ignore[operator]


# --- 内側の分割（inner_target_separation） ---


def test_inner_plan_separates_targets_for_every_outer_origin() -> None:
    for o in (*build_origins(), forecast_test_origin()):
        plan = build_inner(o.input_last)
        verify_inner(plan, o.input_last)
        assert plan.stop.valid_last == o.input_last
        fit_days = {d for x in plan.fit for d in x.valid_days()}
        assert not fit_days & set(plan.stop.valid_days())
        assert max(fit_days) == plan.stop.input_last


def test_verify_inner_rejects_overlap_future_and_short_history() -> None:
    last = build_origins()[-1].input_last
    plan = build_inner(last)
    week = pd.Timedelta(days=7)
    overlap = (make_origin("fit0", plan.stop.input_last - week), *plan.fit[1:])
    with pytest.raises(ValueError, match="分離していません"):
        verify_inner(replace(plan, fit=overlap), last)
    future = (make_origin("refit0", last - week), *plan.refit[1:])
    with pytest.raises(ValueError, match="外側の入力の末尾を越えます"):
        verify_inner(replace(plan, refit=future), last)
    with pytest.raises(ValueError, match="正規の規則"):
        verify_inner(replace(plan, fit=plan.fit[1:]), last)
    early = TRAIN_FIRST_DAY + pd.Timedelta(days=260)
    with pytest.raises(ValueError, match="履歴が"):
        verify_inner(build_inner(early), early)


# --- 未来の値からの独立性（feature_future_independence） ---

COMMON = CommonConfig(
    seed=42,
    fit_rule="test",
    sample_rate=0.5,
    lgb_params={
        "learning_rate": 0.3,
        "num_boost_round": 6,
        "early_stopping_rounds": 3,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "num_threads": 2,
        "deterministic": True,
        "force_row_wise": True,
    },
    mlp_params={
        "hidden": 16,
        "dropout": 0.1,
        "epochs": 2,
        "batch_size": 32,
        "lr": 0.003,
        "weight_decay": 0.0,
        "n_seeds": 2,
    },
)


def recipe(kind: str, year_ago: bool = True) -> RecipeConfig:
    return RecipeConfig("T", "test", "test", kind, year_ago=year_ago)


@pytest.mark.parametrize("kind", ["median", "multi_median", "weekday", "lgb", "mlp"])
def test_forecast_is_future_independent_including_training(kind: str) -> None:
    """統計量は状態と予測、学習するモデルは学習行列・学習済みの木や重み・予測まで一致する。"""
    s = synthetic_series()
    factory = make_factory(recipe(kind), COMMON)
    for o in build_origins():
        result = check_future_independence(s, o, lambda x, y: observe_forecast(x, y, factory))
        observed = result["observed"]
        assert isinstance(observed, dict)
        assert "prediction" in observed
        assert any(k.startswith("model") for k in observed) == (kind in MODEL_SUFFIX)


def test_future_independence_detects_leaky_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """異常対照: 入口が入力期間で切らずに全期間を渡すと、検査が失敗する。"""
    s = synthetic_series()
    monkeypatch.setattr(
        split_module, "history_view", lambda x, _o: History(x.values, x.days, x.pages)
    )
    factory = make_factory(recipe("median"), COMMON)
    with pytest.raises(ValueError, match="状態か予測が変わります"):
        check_future_independence(
            s, build_origins()[-1], lambda x, y: observe_forecast(x, y, factory)
        )


def leaky_factory(series: Series) -> Factory:
    """異常対照: 予測の前に、検証期間を含む全期間の平均を作っておく予測器。"""
    stat = np.nanmean(series.values, axis=1)
    return lambda _history: StatFitted(stat, np.ones((len(stat), 7)))


def test_future_independence_detects_state_built_from_full_period() -> None:
    s = synthetic_series()
    o = build_origins()[-1]
    with pytest.raises(ValueError, match="状態か予測が変わります"):
        check_future_independence(s, o, lambda x, y: observe_forecast(x, y, leaky_factory(x)))
    # 作成済みの予測器を使い回す観測では見逃す。観測は Series から作り直す必要がある
    reused = leaky_factory(s)
    check_future_independence(s, o, lambda x, y: observe_forecast(x, y, reused))


def test_gbdt_input_check_detects_inner_target_beyond_outer_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """異常対照: 学習行列を作る関数だけが全期間の統計を混ぜても、行列のハッシュで見つかる。"""
    s = synthetic_series()
    o = build_origins()[-1]
    r = recipe("lgb")

    def observe(x: Series, y: Origin) -> dict[str, str]:
        return observe_inputs(split_module.history_view(x, y), y.valid_days(), r, COMMON)

    check_future_independence(s, o, observe)
    original = models.origin_block

    def leaky_observe(x: Series, y: Origin) -> dict[str, str]:
        shift = np.float32(np.nanmean(x.values))

        def leaky_block(*args: Any) -> models.Block:
            b = original(*args)
            return models.Block(b.x + shift, b.y)

        monkeypatch.setattr(models, "origin_block", leaky_block)
        return observe(x, y)

    with pytest.raises(ValueError, match="fit_x"):
        check_future_independence(s, o, leaky_observe)


def test_forecast_origin_rejects_bad_predictions() -> None:
    s = synthetic_series()
    o = build_origins()[-1]
    ones = np.ones((len(s.pages), 7))
    for level, message in ((np.nan, "NaN/Inf"), (-5.0, "範囲"), (1e12, "範囲")):
        bad = StatFitted(np.full(len(s.pages), level), ones)
        with pytest.raises(ValueError, match=message):
            forecast_origin(s, o, lambda _h, bad=bad: bad)
    short = StatFitted(np.ones(len(s.pages) - 1), ones[1:])
    with pytest.raises(ValueError, match="形状"):
        forecast_origin(s, o, lambda _h: short)


# --- 特徴量 ---


def test_nanmedian_last_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 9, size=(200, 14)).astype(np.float64)
    x[rng.random(x.shape) < 0.4] = np.nan
    x[0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        want = np.nanmedian(x, axis=-1)
    assert np.array_equal(nanmedian_last(x), want, equal_nan=True)


def test_base_level_ignores_nan_and_fills_all_nan_with_zero() -> None:
    v = np.full((2, 60), np.nan)
    v[0, -3:] = [1.0, 3.0, 5.0]
    assert np.array_equal(base_level(v), [3.0, 0.0])


def test_weekday_ratio_uses_calendar_and_falls_back_to_one() -> None:
    days = pd.date_range(TRAIN_FIRST_DAY, periods=100, freq="D")
    wd = np.asarray(days.day_of_week)
    v = np.full((4, 100), 10.0)
    v[0, wd == 6] = 15.0  # 日曜だけ 1.5 倍
    v[1] = 0.0  # 中央値が 0
    v[2, wd == 2] = np.nan  # 水曜がすべて欠損
    v[3, wd == 5] = 1000.0  # 土曜が 100 倍 → 上限の 2
    r = weekday_ratio(v, days[-1])
    assert r[0] == pytest.approx([1, 1, 1, 1, 1, 1, 1.5])
    assert np.array_equal(r[1], np.ones(7))
    assert np.array_equal(r[2], np.ones(7))
    assert r[3, 5] == 2.0


def test_year_ago_features_align_weekday_and_mark_short_history_nan() -> None:
    steps = np.arange(3, 65)
    long = np.tile(np.arange(500, dtype=np.float64), (1, 1))
    _, level = year_ago_features(long, steps)
    base = np.log1p(base_level(long))[0]
    # 予測日 (列 499 + step) の 364 日前を中心とする 7 日の中央値 = その列番号
    assert level[0] == pytest.approx(np.log1p(499 + steps - 364) - base, rel=1e-12)
    short = long[:, :290]  # 364 日前がない: 末尾の値を負の添字で読まず NaN
    shift, level = year_ago_features(short, steps)
    assert np.isnan(level).all() and np.isnan(shift).all()
    with pytest.raises(ValueError, match="後の日"):
        take_days(long, np.array([500]))


def test_e04_e05_share_training_rows() -> None:
    s = synthetic_series()
    h = split_module.history_view(s, build_origins()[0])
    a = models.prepare_inputs(h, recipe("lgb", year_ago=False), COMMON)
    b = models.prepare_inputs(h, recipe("lgb", year_ago=True), COMMON)
    for name in ("fit", "stop", "refit"):
        x, y = getattr(a, name), getattr(b, name)
        assert np.array_equal(x.y, y.y)
        assert np.array_equal(x.x, y.x[:, : x.x.shape[1]], equal_nan=True)
    assert a.info["cells"] == b.info["cells"]


def test_gbdt_and_mlp_learn_from_the_same_cells() -> None:
    """P00 と P01 の差がモデルだけになるよう、学習に使うセルと目的変数を揃えてある。"""
    h = split_module.history_view(synthetic_series(), build_origins()[-1])
    a = models.prepare_inputs(h, recipe("lgb"), COMMON)
    b = models.prepare_inputs(h, recipe("mlp"), COMMON)
    for name in ("fit", "stop", "refit"):
        y = getattr(b, name).y
        assert y.shape[1] == HORIZON_DAYS
        assert np.array_equal(getattr(a, name).y, y[~np.isnan(y)])
    assert a.info["cells"] == b.info["cells"]


def test_page_matrix_orders_weekdays_from_first_forecast_day() -> None:
    """曜日別の水準は、起点の曜日によらず「予測の 1 日目の曜日」から並ぶ。"""
    for last in pd.date_range("2016-09-10", periods=7, freq="D"):
        o = make_origin("x", last)
        days = pd.date_range(TRAIN_FIRST_DAY, last, freq="D")
        v = np.full((1, len(days)), 10.0)
        v[0, days.day_of_week == o.valid_first.day_of_week] = 20.0
        x = page_matrix(v, last, o.valid_days(), np.zeros((1, 3), dtype=np.int64))
        first = 1 + 8 + 5  # 水準・週別 8・窓別 5 の次が曜日別 7
        want = [np.log1p(20.0) - np.log1p(10.0), *[0.0] * 6]
        assert x[0, first : first + 7] == pytest.approx(want, abs=1e-6)
        assert np.isfinite(x).all()


def test_masked_loss_ignores_nan_and_saturates() -> None:
    nan = float("nan")
    y = torch.tensor([[0.0, nan, 0.0]])
    pred = torch.tensor([[0.5, 100.0, 3.0]])
    assert float(masked_loss(pred, y, "l1")) == pytest.approx(1.75)
    assert float(masked_loss(pred, y, "clipped_l1")) == pytest.approx(0.75)
    with pytest.raises(ValueError, match="未知の損失"):
        masked_loss(pred, y, "mse")


# --- 提出（submission_key_mapping） ---


def test_submission_roundtrip_in_sample_order(tmp_path: Path) -> None:
    key = synthetic_key(PAGES)
    pred = np.arange(len(PAGES) * HORIZON_DAYS, dtype=np.float64).reshape(len(PAGES), HORIZON_DAYS)
    path = tmp_path / "sub.csv"
    write_submission(path, key, pred)
    assert np.array_equal(read_submission(path, key), pred)
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    assert [r[0] for r in rows] == list(key.sample_ids)
    # sample の 1 行目の Id が指す記事・日付の予測が書かれている
    i, k = np.unravel_index(key.order[0], key.ids.shape)
    assert float(rows[0][1]) == pred[i, k]


def test_parse_key_rejects_duplicate_and_unknown_page() -> None:
    key_raw, _ = key_and_sample(PAGES)
    lines = key_raw.decode("utf-8").splitlines()
    dup = "\n".join([*lines[:-1], lines[1]]) + "\n"
    with pytest.raises(ValueError, match="重複"):
        parse_key(dup.encode("utf-8"), PAGES)
    with pytest.raises(ValueError, match="行数"):
        parse_key(key_raw, PAGES[:2])
    renamed = key_raw.replace(b"AKB48_ja", b"AKB49_ja")
    with pytest.raises(ValueError, match="無い記事"):
        parse_key(renamed, PAGES)


def test_read_submission_rejects_reordered_ids(tmp_path: Path) -> None:
    key = synthetic_key(PAGES)
    pred = np.ones((len(PAGES), HORIZON_DAYS))
    path = tmp_path / "sub.csv"
    write_submission(path, key, pred)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="並び"):
        read_submission(path, key)


# --- 契約 ---


def test_quality_gate_policy_declares_invariants() -> None:
    policy = parse_gate_policy_bytes((COMP_DIR / "quality-gates.toml").read_bytes())
    assert policy.task_family == "time_series"
    assert policy.has_postprocessing
    assert set(policy.required_invariants) == {
        "split_time_order_with_gap",
        "inner_target_separation",
        "feature_future_independence",
        "metric_zero_convention",
        "submission_key_mapping",
    }
