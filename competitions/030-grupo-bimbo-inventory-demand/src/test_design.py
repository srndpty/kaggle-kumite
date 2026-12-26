"""固定した週と手計算による正常・異常対照。"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from design import ROOT, TARGET, WEEK, make_splits
from eda import check_sample
from features import features, training_block
from protocol import PLAN, assess_oof, rmsle, source_spec

from kumite.contracts import parse_gate_policy_bytes
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256
from kumite.quality_gates import selection_plan_hash


def test_roles_and_oof(tmp_path: Path) -> None:
    weeks = np.array([9, 3, 8, 6, 5, 7, 4])
    assert [(a.tolist(), b.tolist()) for a, b in make_splits(weeks)] == [
        ([1, 4, 6], [3, 5]),
        ([1, 3, 4, 5, 6], [0, 2]),
    ]
    with pytest.raises(ValueError):
        make_splits(weeks[1:])
    expected = np.array([[0, 1, 0, 2, 1, 2, 1], [2, 1, 2, 1, 1, 1, 1]], dtype=np.int8)
    record = ExperimentRecord(
        competition_id="030",
        run_id="E00",
        metric="RMSLE",
        greater_is_better=False,
        data_version="v1",
        data_hash="fixed",
        split_version="weekly-v1",
        split_hash=array_sha256(expected),
        seed=42,
        hypothesis="対照",
        changed_one_thing="なし",
        model="fixture",
        fold_scores=[0, 0],
        oof_score=0,
        code_version="fixture",
    )
    assess = assess_oof(np.ones(7), weeks, "fixed")
    pred = np.array([1, np.nan, 1, 1, np.nan, 1, np.nan])
    np.save(tmp_path / "oof.npy", pred)
    assert assess(tmp_path.joinpath, record) == ([0.0, 0.0], 0.0)
    for index, bad in [(3, np.nan), (1, 0.0), (0, -1.0), (5, np.inf)]:
        altered = pred.copy()
        altered[index] = bad
        np.save(tmp_path / "oof.npy", altered)
        with pytest.raises(ValueError):
            assess(tmp_path.joinpath, record)


def test_rmsle() -> None:
    assert rmsle(np.array([0, 3]), np.array([1, 1])) == pytest.approx(np.log(2))
    for bad in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            rmsle(np.array([0]), np.array([bad]))


def test_history() -> None:
    data = pl.DataFrame(
        {
            WEEK: [3, 4, 4, 5, 6, 6, 7],
            "Cliente_ID": [1, 1, 1, 2, 1, 3, 3],
            "Producto_ID": [9] * 7,
            "Agencia_ID": [1] * 7,
            "Canal_ID": [2] * 7,
            "Ruta_SAK": range(7),
            TARGET: [1, 0, 4, 3, 12, 8, 9],
            "Venta_hoy": [999] * 7,
        }
    )
    query = data.tail(3)
    out, trace = features(data.head(4), query, 5, pair=True, product=True)
    assert (trace.history_max_week, trace.history_rows) == (5, 4)
    assert out["horizon"].to_list() == [1, 1, 2]
    assert out["last_demand"].to_list() == [2, None, None]
    assert out["product_mean_log"].to_list() == pytest.approx([np.log(40) / 4] * 3)
    assert TARGET not in out and "Venta_hoy" not in out.columns
    for origin in [3, 4, 5]:
        changed = data.with_columns(
            pl.when(pl.col(WEEK) > origin).then(999).otherwise(pl.col(TARGET)).alias(TARGET)
        )
        if origin == 5:
            assert features(changed.head(4), changed.tail(3), 5, pair=True, product=True)[0].equals(
                out
            )
        else:
            x, y, _ = training_block(data, 5, origin, pair=True, product=True)
            assert y.to_list() == ([0, 4, 3] if origin == 3 else [3])
            assert x.equals(training_block(changed, 5, origin, pair=True, product=True)[0])
    with pytest.raises(ValueError):
        features(data, query, 4, pair=True, product=True)
    with pytest.raises(ValueError):
        training_block(data, 5, 5, pair=True, product=False)


def test_sample() -> None:
    test = pl.DataFrame({"id": [0, 1], WEEK: [11, 10]})
    sample = pl.DataFrame({"id": [0, 1], TARGET: [7, 7]})
    check_sample(sample, test)
    with pytest.raises(ValueError):
        check_sample(sample.reverse(), test)
    with pytest.raises(ValueError):
        check_sample(
            sample.with_columns(pl.lit(0).alias("id")), test.with_columns(pl.lit(0).alias("id"))
        )


def test_contract() -> None:
    policy = parse_gate_policy_bytes((ROOT / "quality-gates.toml").read_bytes())
    assert policy.version == 3 and policy.has_postprocessing
    assert (
        selection_plan_hash(PLAN)
        == "5efdc3b5ae2831a7f5ccf4752da066b50a6ac3a8009977006b31d229a161dc31"
    )
    assert "quality-gates.toml" in source_spec().snapshot()


def test_week_swap_and_segments() -> None:
    from design import KEYS, identity, segments, split_hash, verify_identity

    a = pl.DataFrame({WEEK: [3, 4, 5, 6, 7, 8, 9], **dict.fromkeys(KEYS, [1] * 7)}).with_columns(
        pl.Series("Cliente_ID", [1, 1, 1, 2, 2, 1, 3]),
        pl.Series("Producto_ID", [1, 1, 1, 1, 1, 1, 2]),
    )
    b = a.with_columns(pl.Series(WEEK, [3, 4, 5, 7, 6, 8, 9]))
    assert split_hash(a[WEEK].to_numpy()) == split_hash(b[WEEK].to_numpy())
    verify_identity(a, identity(a))
    for altered in (b, a.with_columns(pl.lit(8).alias("Ruta_SAK"))):
        with pytest.raises(ValueError, match="行キー"):
            verify_identity(altered, identity(a))
    assert segments(a, 5).tolist() == [1, 1]
    assert segments(a, 7).tolist() == [0, 2]


def test_prediction_identity() -> None:
    from design import KEYS
    from experiment import check_rows

    df = pl.DataFrame({WEEK: [6, 7], "_row": [15, 20], **{key: [1, 1] for key in KEYS}})
    x, _ = features(df, df, 5, pair=False, product=False)
    assert check_rows(df, x, 5, np.array([15, 20])).tolist() == [15, 20]
    with pytest.raises(ValueError):
        check_rows(df, x.reverse(), 5, np.array([15, 20]))
    with pytest.raises(ValueError):
        check_rows(df, x, 5, np.array([20, 15]))
