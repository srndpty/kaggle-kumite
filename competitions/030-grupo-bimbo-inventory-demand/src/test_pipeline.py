"""合成データで学習・推論境界と提出の異常対照を検査する。"""

import numpy as np
import polars as pl
import pytest
from design import KEYS, ROOT, TARGET, WEEK
from experiment import PLAN, ROW, effective, predict
from finalize import check_frame

from kumite.contracts import CheckRecorder, parse_gate_policy_bytes, required_cv_check_specs


def fixture_rows() -> pl.DataFrame:
    index = np.arange(2100)
    return pl.DataFrame(
        {
            WEEK: 3 + index // 300,
            ROW: index,
            TARGET: index % 11,
            **{name: index % 3 for name in KEYS},
        }
    )


def test_future_perturbation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("experiment.peak_mb", lambda: 0.0)
    rows = fixture_rows()
    config = effective(PLAN, "E03", 42)
    config["rounds"] = 3
    rec = CheckRecorder()
    before = predict(rows, pl.DataFrame(), config, rec)
    policy = parse_gate_policy_bytes((ROOT / "quality-gates.toml").read_bytes())
    assert set(required_cv_check_specs(policy)) == set(rec.verdicts)
    changed = rows.with_columns(
        pl.when(pl.col(WEEK) >= 6).then(200).otherwise(pl.col(TARGET)).alias(TARGET)
    )
    after = predict(changed, pl.DataFrame(), config, CheckRecorder())
    assert np.isnan(before[:900]).all()
    np.testing.assert_array_equal(before[900:1500], after[900:1500])
    assert not np.array_equal(before[1500:], after[1500:])
    last = rows.with_columns(
        pl.when(pl.col(WEEK).is_in([8, 9])).then(200).otherwise(pl.col(TARGET)).alias(TARGET)
    )
    np.testing.assert_array_equal(before, predict(last, pl.DataFrame(), config, CheckRecorder()))


def test_invalid_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("experiment.peak_mb", lambda: 0.0)

    class Invalid:
        def predict(self, x: np.ndarray, num_threads: int) -> np.ndarray:
            return np.full(len(x), -np.inf)

    monkeypatch.setattr("experiment.lgb.train", lambda *args, **kwargs: Invalid())
    with pytest.raises(ValueError, match="Inf"):
        predict(fixture_rows(), pl.DataFrame(), effective(PLAN, "E00", 42), CheckRecorder())


def test_submission() -> None:
    test = pl.DataFrame({"id": [1, 0]})
    frame = test.with_columns(pl.Series(TARGET, [0.0, 2.0]))
    assert check_frame(frame, test).tolist() == [0.0, 2.0]
    for bad in [
        frame.reverse(),
        frame.with_columns(pl.lit(-1).alias(TARGET)),
        frame.with_columns(pl.lit(float("nan")).alias(TARGET)),
    ]:
        with pytest.raises(ValueError):
            check_frame(bad, test)


def test_local_mean() -> None:
    from reproduce import NAME, local_mean

    past = pl.DataFrame(
        {WEEK: [3, 4, 4], "Agencia_ID": [1, 1, 2], "Producto_ID": [9, 9, 9], TARGET: [0, 3, 8]}
    )
    query = pl.DataFrame({"Agencia_ID": [2, 1, 3], "Producto_ID": [9, 9, 9]})
    values = local_mean(query, past, 4)[NAME].to_list()
    assert values[:2] == pytest.approx([np.log(9), np.log(2)])
    assert values[2] is None
    with pytest.raises(ValueError):
        local_mean(query, past, 3)


def test_leaked_history(monkeypatch: pytest.MonkeyPatch) -> None:
    import features

    aggregate = features.features
    rows = fixture_rows()

    def contaminate(
        hist: pl.DataFrame,
        query: pl.DataFrame,
        origin: int,
        *,
        pair: bool,
        product: bool,
        extra: features.ExtraFeature | None = None,
    ) -> tuple[pl.DataFrame, features.HistoryTrace]:
        return aggregate(
            pl.concat([hist, query.head(1)]), query, origin, pair=pair, product=product, extra=extra
        )

    monkeypatch.setattr(features, "features", contaminate)
    with pytest.raises(ValueError, match="履歴に予測期間が混入"):
        predict(rows, pl.DataFrame(), effective(PLAN, "E03", 42), CheckRecorder())


@pytest.mark.parametrize(("origin", "count"), [(5, 2), (7, 4), (9, 6)])
def test_expected_blocks(origin: int, count: int) -> None:
    from experiment import check_trace
    from features import training_block

    rows = fixture_rows()
    blocks = [
        training_block(rows, origin, cut, pair=True, product=True)[2] for cut in range(3, origin)
    ]
    assert len(blocks) == count
    check_trace(blocks, (origin,), inner=True, uses_history=True)
    for invalid in (blocks[:-1], [*blocks, blocks[0]], [*blocks[:-1], blocks[0]]):
        with pytest.raises(ValueError, match=r"ブロック数|起点"):
            check_trace(invalid, (origin,), inner=True, uses_history=True)


def test_outer_history_boundary() -> None:
    from experiment import check_trace
    from features import features

    rows = fixture_rows()
    query = rows.filter(pl.col(WEEK) >= 8)
    past = rows.filter(pl.col(WEEK) <= 7)
    _, trace = features(past, query, 7, pair=True, product=True)
    assert (
        trace.history_max_week,
        trace.history_rows,
        trace.query_min_week,
        trace.query_max_week,
    ) == (7, 1500, 8, 9)
    check_trace([trace], (7,), inner=False, uses_history=True)
    with pytest.raises(ValueError, match="履歴に予測期間が混入"):
        features(pl.concat([past, query.head(1)]), query, 7, pair=True, product=True)
