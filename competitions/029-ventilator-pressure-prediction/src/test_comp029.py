"""#029 の読み込み・指標・分割・特徴量・格子・リーク検査の正常対照と異常対照。

原本データは CI に無いので、本番と同じ入口（to_breaths / build_splits / prepare_fold など）に
合成した breath を通す。異常対照は、本番の経路の一部だけを壊した変種で検査が失敗することを確かめる。
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pipeline
import polars as pl
import pytest
from data import STEPS, Breaths, parse_sample_ids, read_submission, to_breaths, write_submission
from features import FEATURE_NAMES, build_features, feature_names
from metric import masked_mae, pooled_mae, scored_target
from pipeline import (
    INPUT_FIELDS,
    check_feature_breath_locality,
    check_feature_label_independent,
    check_train_state_validation_independent,
    inner_holdout,
    locality_sample,
    perturb_field,
    prepare_fold,
)
from postprocess import (
    PressureGrid,
    check_raw_predictions,
    clip_counts,
    p_controller_match,
    postprocess_predictions,
)
from split import N_FOLDS, build_splits, verify_breath_group_split

from kumite.contracts import parse_gate_policy_bytes

COMP_DIR = Path(__file__).resolve().parents[1]
GRID_STEP = 0.0703021454512
GRID_ORIGIN = -1.895744294564641


def synthetic_frame(n_breaths: int = 90, seed: int = 0) -> tuple[pl.DataFrame, np.ndarray]:
    """train.csv と同じ列構成の合成データ。pressure は本番と同じ等間隔格子に乗せる。"""
    rng = np.random.default_rng(seed)
    rc = [(r, c) for r in (5, 20, 50) for c in (10, 20, 50)]
    rows: list[dict[str, float | int]] = []
    pressure: list[float] = []
    for i in range(n_breaths):
        r, c = rc[i % len(rc)]
        n_insp = int(rng.integers(25, 33))
        t = np.cumsum(np.r_[0.0, rng.uniform(0.031, 0.035, STEPS - 1)])
        u_in = rng.uniform(0, 30, STEPS)
        for s in range(STEPS):
            rows.append(
                {
                    "id": i * STEPS + s + 1,
                    "breath_id": 2 * i + 1,
                    "R": r,
                    "C": c,
                    "time_step": float(t[s]),
                    "u_in": float(u_in[s]),
                    "u_out": int(s >= n_insp),
                }
            )
            pressure.append(GRID_ORIGIN + int(rng.integers(0, 950)) * GRID_STEP)
    return pl.DataFrame(rows), np.array(pressure).reshape(n_breaths, STEPS)


@pytest.fixture(scope="module")
def breaths() -> tuple[Breaths, np.ndarray]:
    frame, pressure = synthetic_frame()
    return to_breaths(frame), pressure


# ---- 読み込み ----


def test_to_breaths_reshapes_rows(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    assert b.u_in.shape == (90, STEPS)
    assert (b.breath_id == 2 * np.arange(90) + 1).all()


def test_to_breaths_rejects_split_breath() -> None:
    frame, _ = synthetic_frame(n_breaths=3)
    # 2 つ目の breath の 1 行を 3 つ目の breath_id に付け替える
    broken = frame.with_columns(
        pl.when(pl.col("id") == STEPS + 5).then(5).otherwise(pl.col("breath_id")).alias("breath_id")
    )
    with pytest.raises(ValueError, match="連続していません"):
        to_breaths(broken)


def test_to_breaths_rejects_unsorted_time() -> None:
    frame, _ = synthetic_frame(n_breaths=2)
    broken = frame.with_columns(
        pl.when(pl.col("id") == 3).then(0.0).otherwise(pl.col("time_step")).alias("time_step")
    )
    with pytest.raises(ValueError, match="単調増加"):
        to_breaths(broken)


def test_sample_ids_must_follow_test_order(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    ids = b.ids.reshape(-1)
    good = "id,pressure\n" + "".join(f"{i},0\n" for i in ids)
    assert np.array_equal(parse_sample_ids(good.encode(), b), ids)
    swapped = ids.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    bad = "id,pressure\n" + "".join(f"{i},0\n" for i in swapped)
    with pytest.raises(ValueError, match="一致しません"):
        parse_sample_ids(bad.encode(), b)


def test_submission_round_trip(tmp_path: Path, breaths: tuple[Breaths, np.ndarray]) -> None:
    b, pressure = breaths
    path = tmp_path / "sub.csv"
    write_submission(path, b, b.ids.reshape(-1), pressure)
    assert np.allclose(read_submission(path, b, b.ids.reshape(-1)), pressure, rtol=0, atol=0)
    bad = pressure.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        write_submission(path, b, b.ids.reshape(-1), bad)


def _write_rows(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text(header + "\n" + "".join(r + "\n" for r in rows), encoding="utf-8")
    return path


def _good_rows(b: Breaths) -> list[str]:
    return [f"{i},1.5" for i in b.ids.reshape(-1)]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: [r + ",EXTRA" for r in rows], "列数"),
        (lambda rows: [r.split(",")[0] for r in rows[:1]] + rows[1:], "列数"),
        (lambda rows: [rows[1], *rows[1:]], "一意"),
        (lambda rows: [rows[1], rows[0], *rows[2:]], "並び"),
        (lambda rows: rows[:-1], "行数"),
        (lambda rows: [rows[0].split(",")[0] + ",nan", *rows[1:]], "NaN"),
        (lambda rows: [rows[0].split(",")[0] + ",inf", *rows[1:]], "NaN"),
    ],
    ids=["extra_column", "missing_column", "duplicate_id", "reordered", "row_count", "nan", "inf"],
)
def test_read_submission_rejects_bad_csv(
    tmp_path: Path,
    breaths: tuple[Breaths, np.ndarray],
    mutate: Callable[[list[str]], list[str]],
    message: str,
) -> None:
    b, _ = breaths
    ids = b.ids.reshape(-1)
    good = _write_rows(tmp_path / "good.csv", "id,pressure", _good_rows(b))
    assert read_submission(good, b, ids).shape == (len(b.breath_id), STEPS)
    bad = _write_rows(tmp_path / "bad.csv", "id,pressure", mutate(_good_rows(b)))
    with pytest.raises(ValueError, match=message):
        read_submission(bad, b, ids)


def test_read_submission_rejects_bad_header(
    tmp_path: Path, breaths: tuple[Breaths, np.ndarray]
) -> None:
    b, _ = breaths
    bad = _write_rows(tmp_path / "bad.csv", "id,pressure,extra", _good_rows(b))
    with pytest.raises(ValueError, match="ヘッダー"):
        read_submission(bad, b, b.ids.reshape(-1))


def test_sample_ids_reject_extra_column(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    raw = "id,pressure\n" + "".join(f"{i},0,EXTRA\n" for i in b.ids.reshape(-1))
    with pytest.raises(ValueError, match="列数"):
        parse_sample_ids(raw.encode(), b)


# ---- 指標 ----


def test_masked_mae_ignores_expiratory_steps() -> None:
    y = np.zeros((2, 4))
    u_out = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
    pred = np.array([[1.0, 3.0, 100.0, 100.0], [2.0, -50.0, 9.0, 9.0]])
    assert masked_mae(y, pred, u_out) == pytest.approx(2.0)
    # 全行の MAE とは違う値になる（マスク漏れの異常対照）
    assert float(np.abs(y - pred).mean()) != pytest.approx(2.0)


def test_masked_mae_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="形状"):
        masked_mae(np.zeros((2, 4)), np.zeros((2, 3)), np.zeros((2, 4), dtype=np.int64))


# ---- 分割 ----


def test_split_is_breath_disjoint_and_stratified(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    summary = verify_breath_group_split(b, build_splits(b))
    assert len(summary["folds"]) == N_FOLDS  # type: ignore[arg-type]


def test_split_rejects_overlap(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    splits = build_splits(b)
    tr, va = splits[0]
    splits[0] = (np.union1d(tr, va[:1]), va)  # 検証 breath を学習にも入れる
    with pytest.raises(ValueError, match="正規の分割"):
        verify_breath_group_split(b, splits)


def test_split_rejects_reordered_folds(breaths: tuple[Breaths, np.ndarray]) -> None:
    """fold の順序を入れ替えた分割は、正規の分割と一致しない（fold 番号で run を比べるため）。"""
    b, _ = breaths
    splits = build_splits(b)
    with pytest.raises(ValueError, match="正規の分割"):
        verify_breath_group_split(b, [splits[1], splits[0], *splits[2:]])


# ---- 特徴量 ----


def test_features_shape_and_cumulative_volume(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    x = build_features(b)
    assert x.shape == (90, STEPS, len(FEATURE_NAMES))
    vol = x[..., FEATURE_NAMES.index("u_in_volume")]
    dt = np.diff(b.time_step, axis=1, prepend=0.0)
    assert np.allclose(vol, np.cumsum(b.u_in * dt, axis=1), atol=1e-3)


def test_feature_checks_pass(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, pressure = breaths
    check_feature_label_independent(b, pressure, build_splits(b), test=b)
    check_feature_breath_locality(b, sample=20)


FIELD_GETTERS: dict[str, Callable[[Breaths], np.ndarray]] = {
    "u_in": lambda bb: bb.u_in,
    "time_step": lambda bb: bb.time_step,
    "r": lambda bb: bb.r,
    "c": lambda bb: bb.c,
    "u_out": lambda bb: bb.u_out,
}


@pytest.mark.parametrize("field", INPUT_FIELDS)
def test_breath_locality_catches_cross_breath_feature(
    monkeypatch: pytest.MonkeyPatch, breaths: tuple[Breaths, np.ndarray], field: str
) -> None:
    """異常対照: 全 breath にわたる入力 field の平均を混ぜる特徴量は、局所性の検査で落ちる。"""
    b, _ = breaths
    original = pipeline.build_features

    def leaky(bb: Breaths, rc_onehot: bool = False) -> np.ndarray:
        x = original(bb, rc_onehot)
        x[..., 0] += float(FIELD_GETTERS[field](bb).mean())
        return x

    monkeypatch.setattr(pipeline, "build_features", leaky)
    with pytest.raises(ValueError, match="他の breath"):
        check_feature_breath_locality(b, sample=20)


def _previous_breath(bb: Breaths, x: np.ndarray) -> None:
    """直前の breath の R を混ぜる（先頭だけ保持する旧検査では通っていた）。"""
    x[1:, :, 0] += bb.r[:-1, None]


def _next_breath(bb: Breaths, x: np.ndarray) -> None:
    """直後の breath の u_in の平均を混ぜる。"""
    x[:-1, :, 0] += bb.u_in[1:].mean(1)[:, None]


def _cumulative_over_breaths(bb: Breaths, x: np.ndarray) -> None:
    """breath 方向の累積統計（それまでの breath の u_in 平均の累積和）を混ぜる。"""
    x[..., 0] += np.cumsum(bb.u_in.mean(1))[:, None]


def _breath_order(bb: Breaths, x: np.ndarray) -> None:
    """並び順で変わる値（配列内の breath の位置）を混ぜる。"""
    x[..., 0] += np.arange(len(bb.breath_id))[:, None]


NEIGHBOR_LEAKS: dict[str, Callable[[Breaths, np.ndarray], None]] = {
    "previous_breath": _previous_breath,
    "next_breath": _next_breath,
    "cumulative_over_breaths": _cumulative_over_breaths,
    "breath_order": _breath_order,
}


@pytest.mark.parametrize("leak", sorted(NEIGHBOR_LEAKS))
@pytest.mark.parametrize("rc_onehot", [False, True])
def test_breath_locality_catches_neighbor_and_order_dependence(
    monkeypatch: pytest.MonkeyPatch,
    breaths: tuple[Breaths, np.ndarray],
    leak: str,
    rc_onehot: bool,
) -> None:
    """異常対照: 前後の breath・breath 方向の累積・並び順に依存する特徴量は、局所性の検査で落ちる。"""
    b, _ = breaths
    original = pipeline.build_features

    def leaky(bb: Breaths, rc_onehot: bool = False) -> np.ndarray:
        x = original(bb, rc_onehot)
        NEIGHBOR_LEAKS[leak](bb, x)
        return x

    monkeypatch.setattr(pipeline, "build_features", leaky)
    with pytest.raises(ValueError, match="他の breath"):
        check_feature_breath_locality(b, sample=20, rc_onehot=rc_onehot)


def test_locality_sample_spans_head_middle_and_tail() -> None:
    keep = locality_sample(90, 20)
    assert keep[0] == 0 and keep[-1] == 89
    assert (np.diff(keep) > 1).all()
    assert np.array_equal(locality_sample(5, 200), np.arange(5))


@pytest.mark.parametrize("field", INPUT_FIELDS)
def test_perturb_field_keeps_valid_breath_structure(
    breaths: tuple[Breaths, np.ndarray], field: str
) -> None:
    """摂動後の breath も to_breaths の構造検査を満たし、対象の項目だけが全 breath で変わる。"""
    b, _ = breaths
    rows = np.arange(10, len(b.breath_id))
    bad = perturb_field(b, rows, field)
    get = FIELD_GETTERS[field]
    changed = get(bad)[rows] != get(b)[rows]
    assert changed.reshape(len(rows), -1).any(1).all()
    assert np.array_equal(get(bad)[:10], get(b)[:10])
    assert np.isin(bad.r, (5, 20, 50)).all() and np.isin(bad.c, (10, 20, 50)).all()
    assert (np.diff(bad.u_out, axis=1) >= 0).all()
    assert ((bad.u_out == 0).sum(1) >= 25).all() and ((bad.u_out == 0).sum(1) <= 32).all()
    assert (np.diff(bad.time_step, axis=1) > 0).all()
    for other in set(INPUT_FIELDS) - {field}:
        assert np.array_equal(FIELD_GETTERS[other](bad), FIELD_GETTERS[other](b))


# ---- 格子と生予測 ----


def test_grid_fit_and_snap(breaths: tuple[Breaths, np.ndarray]) -> None:
    _, pressure = breaths
    grid = PressureGrid.fit(pressure)
    assert grid.step == pytest.approx(GRID_STEP, rel=1e-9)
    snapped = grid.snap(pressure + 0.3 * GRID_STEP)
    assert np.allclose(snapped, pressure, atol=1e-9)
    # 範囲外は学習値の端に寄せる
    assert grid.snap(np.array([-100.0]))[0] == pytest.approx(pressure.min())


def test_grid_rejects_offgrid_values() -> None:
    values = GRID_ORIGIN + np.arange(20) * GRID_STEP
    values[5] += 0.3 * GRID_STEP
    with pytest.raises(ValueError, match="格子に乗りません"):
        PressureGrid.fit(values)


def test_raw_prediction_check() -> None:
    u_out = np.zeros((3, STEPS), dtype=np.int64)
    u_out[:, 30:] = 1
    good = np.full((3, STEPS), 10.0)
    check_raw_predictions(good, u_out)
    # 採点されない呼気区間の外れ値は許すが、NaN/Inf は許さない
    exp_outlier = good.copy()
    exp_outlier[0, 50] = 500.0
    check_raw_predictions(exp_outlier, u_out)
    bad = good.copy()
    bad[1, 60] = np.inf
    with pytest.raises(ValueError, match="NaN/Inf"):
        check_raw_predictions(bad, u_out)
    bad = good.copy()
    bad[0, 0] = 500.0  # 丸めると端に寄って隠れる値
    with pytest.raises(ValueError, match="範囲"):
        check_raw_predictions(bad, u_out)


def test_clip_and_round_are_separable(breaths: tuple[Breaths, np.ndarray]) -> None:
    _, pressure = breaths
    grid = PressureGrid.fit(pressure)
    pred = np.array([grid.low - 5.0, grid.low + 0.4 * grid.step, grid.high + 5.0])
    assert grid.clip(pred)[0] == grid.low and grid.clip(pred)[1] == pred[1]
    assert grid.round_only(pred)[0] < grid.low  # 丸めだけでは範囲外のまま
    assert np.allclose(grid.snap(pred), grid.clip(grid.round_only(pred)))
    u_out = np.zeros((1, 3), dtype=np.int64)
    assert clip_counts(pred[None, :], u_out, grid) == {"below": 1, "above": 1, "scored": 3}


# ---- 学習側の状態の独立性 ----


def test_inner_holdout_is_inside_train(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    tr, va = build_splits(b)[0]
    fit, stop = inner_holdout(tr)
    assert np.isin(fit, tr).all() and np.isin(stop, tr).all()
    assert len(np.intersect1d(fit, stop)) == 0 and len(np.intersect1d(stop, va)) == 0


def test_train_state_independence_passes(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, pressure = breaths
    summary = check_train_state_validation_independent(b, pressure, build_splits(b))
    assert summary["checked_folds"] == N_FOLDS


def test_train_state_catches_grid_fit_on_all_breaths(
    monkeypatch: pytest.MonkeyPatch, breaths: tuple[Breaths, np.ndarray]
) -> None:
    """異常対照: 格子を全 breath の pressure から作る経路は、状態の独立性検査で落ちる。"""
    b, pressure = breaths

    def leaky_prepare(
        bb: Breaths, p: np.ndarray, tr: np.ndarray, rc_onehot: bool = False
    ) -> pipeline.FoldInputs:
        inputs = prepare_fold(bb, p, tr, rc_onehot)
        return replace(inputs, grid=PressureGrid.fit(p))

    monkeypatch.setattr(pipeline, "prepare_fold", leaky_prepare)
    with pytest.raises(ValueError, match="学習側の状態"):
        check_train_state_validation_independent(b, pressure, build_splits(b))


@pytest.mark.parametrize("field", INPUT_FIELDS)
def test_train_state_catches_dependence_on_outside_inputs(
    monkeypatch: pytest.MonkeyPatch, breaths: tuple[Breaths, np.ndarray], field: str
) -> None:
    """異常対照: 学習入力が学習 breath 以外の入力 field（全 breath の平均）に依存する経路は落ちる。"""
    b, pressure = breaths

    def leaky_prepare(
        bb: Breaths, p: np.ndarray, tr: np.ndarray, rc_onehot: bool = False
    ) -> pipeline.FoldInputs:
        inputs = prepare_fold(bb, p, tr, rc_onehot)
        return replace(inputs, x_fit=inputs.x_fit + np.float32(FIELD_GETTERS[field](bb).mean()))

    monkeypatch.setattr(pipeline, "prepare_fold", leaky_prepare)
    with pytest.raises(ValueError, match=f"学習 breath 以外（{field}"):
        check_train_state_validation_independent(b, pressure, build_splits(b))


def test_train_state_catches_early_stopping_on_validation(
    monkeypatch: pytest.MonkeyPatch, breaths: tuple[Breaths, np.ndarray]
) -> None:
    """異常対照: early stopping 用の holdout に外側検証 breath を混ぜる経路は落ちる。"""
    b, pressure = breaths
    splits = build_splits(b)

    def leaky_holdout(tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        outside = np.setdiff1d(np.arange(len(b.breath_id)), tr)
        return tr, outside[:5]

    monkeypatch.setattr(pipeline, "inner_holdout", leaky_holdout)
    with pytest.raises(ValueError, match="学習側の状態"):
        check_train_state_validation_independent(b, pressure, splits)


# ---- Quality Gate 契約 ----


def test_quality_gate_policy_is_confirmed() -> None:
    policy = parse_gate_policy_bytes((COMP_DIR / "quality-gates.toml").read_bytes())
    assert policy.task_family == "time_series"
    assert policy.has_postprocessing
    assert "train_state_validation_independence" in policy.required_invariants


def test_synthetic_csv_parses_like_production() -> None:
    """合成データを CSV に書き出し、本番と同じ polars の読み込みで同じ配列になること。"""
    frame, _ = synthetic_frame(n_breaths=4)
    buf = io.BytesIO()
    frame.write_csv(buf)
    again = to_breaths(pl.read_csv(io.BytesIO(buf.getvalue())))
    assert np.allclose(again.u_in, to_breaths(frame).u_in)


def test_pooled_mae_matches_official_and_differs_from_breath_mean() -> None:
    """全採点行を等しく重み付ける。breath 平均（レビューの例: 0.750）とは違う値（0.719）になる。"""
    u_out = np.ones((2, 32), dtype=np.int64)
    u_out[0, :25] = 0
    u_out[1, :32] = 0
    y = np.zeros((2, 32))
    pred = np.where(np.arange(2)[:, None] == 0, 1.0, 0.5) * np.ones((2, 32))
    pooled = pooled_mae(scored_target(y, u_out), pred)
    assert pooled == pytest.approx((25 * 1.0 + 32 * 0.5) / 57)
    assert pooled == pytest.approx(masked_mae(y, pred, u_out))
    assert round(pooled, 3) == 0.719


# ---- P6 ----


def test_rc_onehot_features(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, pressure = breaths
    x = build_features(b, rc_onehot=True)
    names = feature_names(rc_onehot=True)
    assert x.shape[-1] == len(names) == len(FEATURE_NAMES) + 4
    onehot = x[..., :6]
    assert (onehot[..., :3].sum(-1) == 1).all() and (onehot[..., 3:].sum(-1) == 1).all()
    assert (x[:, 0, names.index("R_20")] == (b.r == 20)).all()
    # one-hot でも数値の場合と同じ不変条件の検査が通る
    check_feature_label_independent(b, pressure, build_splits(b), test=b, rc_onehot=True)
    check_feature_breath_locality(b, sample=20, rc_onehot=True)
    check_train_state_validation_independent(b, pressure, build_splits(b), rc_onehot=True)


def test_rc_onehot_rejects_unknown_category(breaths: tuple[Breaths, np.ndarray]) -> None:
    b, _ = breaths
    with pytest.raises(ValueError, match="想定のカテゴリ"):
        build_features(replace(b, r=np.where(b.r == 5, 7, b.r)), rc_onehot=True)


def _p_control_breaths(
    b: Breaths, kt: float, kp: float, rng: np.random.Generator
) -> tuple[Breaths, np.ndarray]:
    """吸気区間の 2 時刻目以降で `pressure = kt - u_in / kp` が格子に乗るように u_in を作る。"""
    pressure = GRID_ORIGIN + rng.integers(100, 600, b.u_in.shape) * GRID_STEP
    u_in = (kt - pressure) * kp
    return replace(b, u_in=u_in), pressure


def test_p_controller_match_recovers_p_control(breaths: tuple[Breaths, np.ndarray]) -> None:
    """正常対照: P 制御で作った breath は照合され、置き換えた値は真の pressure と一致する。"""
    b, pressure = breaths
    grid = PressureGrid.fit(pressure)
    rng = np.random.default_rng(0)
    pb, p_true = _p_control_breaths(b, kt=20.0, kp=2.0, rng=rng)
    values, mask = p_controller_match(pb.u_in, pb.u_out, grid)
    insp = pb.u_out == 0
    assert mask.any(1).all()
    assert not mask[:, 0].any()  # 最初の時刻は照合しない
    assert not (mask & ~insp).any()  # 呼気区間は置き換えない
    assert np.abs(values[mask] - p_true[mask]).max() < 1e-9
    assert mask.sum() == (insp[:, 1:]).sum()


def test_p_controller_match_ignores_other_inputs(breaths: tuple[Breaths, np.ndarray]) -> None:
    """異常対照: P 制御に従わない u_in（一様乱数）の breath は 1 つも照合されない。"""
    b, pressure = breaths
    _, mask = p_controller_match(b.u_in, b.u_out, PressureGrid.fit(pressure))
    assert not mask.any()


def test_p_controller_match_uses_inputs_only(breaths: tuple[Breaths, np.ndarray]) -> None:
    """照合は u_in・u_out と格子だけで決まる（pressure を壊しても格子が同じなら結果は同じ）。"""
    b, pressure = breaths
    grid = PressureGrid.fit(pressure)
    pb, _ = _p_control_breaths(b, kt=25.0, kp=0.5, rng=np.random.default_rng(1))
    raw = np.zeros(pb.u_in.shape)
    out_a, info = postprocess_predictions(raw, pb.u_in, pb.u_out, grid, "pmatch_snap")
    out_b, _ = postprocess_predictions(raw, pb.u_in, pb.u_out, grid, "pmatch_snap")
    assert np.array_equal(out_a, out_b)
    assert info["pmatch"]["breaths"] == len(pb.breath_id)  # type: ignore[index]
    snap_only, _ = postprocess_predictions(raw, pb.u_in, pb.u_out, grid, "snap")
    assert np.array_equal(snap_only[:, 0], out_a[:, 0])


def test_lag_diff_and_mixup_mask() -> None:
    import torch
    from models import lag_diff, mixup_batch

    y = torch.arange(12, dtype=torch.float32).reshape(2, 6) ** 2
    d2 = lag_diff(y, 2)
    assert torch.equal(d2[:, :2], torch.zeros(2, 2))
    assert torch.equal(d2[:, 2:], y[:, 2:] - y[:, :-2])
    x = torch.randn(8, 6, 3)
    m = torch.ones(8, 6)
    m[0, 3:] = 0
    gen = torch.Generator().manual_seed(0)
    x_mix, y_mix, m_mix = mixup_batch(x, torch.randn(8, 6), m, 1.0, gen)
    assert x_mix.shape == x.shape and y_mix.shape == (8, 6)
    # 全標本を混ぜると、標本 0 と組になった標本のマスクも 0 の時刻を受け継ぐ
    assert int((m_mix == 0).sum()) >= int((m == 0).sum())
    # prob=0 なら何も変えない
    x0, _, m0 = mixup_batch(x, torch.zeros(8, 6), m, 0.0, gen)
    assert torch.equal(x0, x) and torch.equal(m0, m)


def test_match_breakdown_counts_overlapping_candidates(breaths: tuple[Breaths, np.ndarray]) -> None:
    """一致の重なりの集計（verify_p7）: 粗い格子では複数の候補が別の値で一致し、それを数える。
    本番に近い格子と一様乱数の u_in では 1 つも一致しない。"""
    from verify_p7 import match_breakdown

    b, pressure = breaths
    coarse = PressureGrid(origin=0.0, step=0.5, n_points=200)
    ones = np.ones_like(b.u_in)  # kt - 1 / kp が kp = 1・2・0.2・0.1 などで 0.5 刻みに乗る
    _, mask, counts = match_breakdown(ones, b.u_out, coarse)
    n = len(b.breath_id)
    assert counts == {
        "matched_breaths": n,
        "multi_candidate_breaths": n,
        "distinct_reconstruction_breaths": n,
    }
    assert mask.any(1).all()
    _, _, counts = match_breakdown(b.u_in, b.u_out, PressureGrid.fit(pressure))
    assert counts == {
        "matched_breaths": 0,
        "multi_candidate_breaths": 0,
        "distinct_reconstruction_breaths": 0,
    }
