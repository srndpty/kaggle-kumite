"""公式データを使用せず、実際の LightGBM と保存入口を検査する。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from audit_inputs import E09, fingerprint, identity, inner, matrices, schedule_delta
from audit_stopping import (
    check_same,
    compare,
    fit,
    past_only,
    perturb,
    reproduce,
    run,
    within_limit,
)
from features import BASE_COLUMNS, Calendar
from pipeline import Data, fold_inputs, rmspe

from kumite.runs import RunStore

SMALL = replace(E09, params=dict(E09.params, num_threads=1, num_boost_round=60, early_stopping=5))


@pytest.fixture(scope="module")
def sample() -> Data:
    days = pd.date_range("2014-01-01", periods=336)
    rows = pd.DataFrame({"Date": days.repeat(3), "Store": np.tile([1, 2, 3], len(days))})
    rows["Sales"] = np.where(rows.Store == 1, 10, 100)
    rows["Open"] = 1
    rows["StateHoliday"] = "0"
    test = rows.iloc[:2].assign(Date=days[-1] + pd.Timedelta(days=1), Open=0)
    x = pd.DataFrame(0, index=rows.index, columns=BASE_COLUMNS)
    x["Store"] = rows.Store
    x["Promo"] = (rows.Store == 1).astype(int)
    return Data(rows, test, x, x.iloc[:2], Calendar.build(rows, test))


def test_windows(sample):
    for k, s in enumerate(sample.splits("time")):
        tr, va = s
        assert len(tr) == (192 + k * 48) * 3 and len(va) == 96
        for j, (a, b) in enumerate(inner(sample, s)):
            assert len(a) == (96 + (k + j) * 48) * 3 and len(b) == 96
            assert b[-1] < tr[-1] and (sample.train.Store.iloc[b] <= 2).all()
    with pytest.raises(ValueError, match="内側窓"):
        inner(sample, (np.arange(10), sample.splits("time")[0][1]))


def test_boundary(sample):
    s = sample.splits("time")[0]
    end = sample.train.Date.iloc[s[1][-1]]
    events = sample.calendar.timeline.copy()
    events.loc[events.Date > end, ["Closed", "Holiday"]] = True
    future = replace(sample, calendar=Calendar(events))
    a, b = matrices(future, s, SMALL)
    x, v, _ = fold_inputs(SMALL, sample, sample.y, *s)
    assert a.equals(x) and b.equals(v)
    assert b.DaysUntilClosed.iloc[-1] == 7
    assert schedule_delta(future, s, a) == 0
    first = sample.train.Date.iloc[s[1][0]]
    events.loc[(events.Date == first) & (events.Store == 3), "Closed"] = True
    assert schedule_delta(future, s, matrices(future, s, SMALL)[0]) == 6
    events.loc[events.Date == end, "Holiday"] = True
    assert matrices(future, s, SMALL)[1].DaysUntilHoliday.iloc[-1] == 0


def test_control(sample):
    s = sample.splits("time")[0]
    pert = perturb(sample, s[1])
    p, i = fit(sample, s, SMALL)
    q, j = fit(pert, s, SMALL)
    assert i["best_iteration"] != j["best_iteration"] and not np.array_equal(p, q)
    u, t = past_only(sample, s, SMALL)
    v, r = past_only(pert, s, SMALL)
    check_same(t, r)
    assert np.array_equal(u, v)
    assert t["rounds"] == round(sum(z["best_iteration"] for z in t["inner"]) / 2)
    for key in ("inner", "rounds", "model", "pred", "x_train", "x_valid"):
        with pytest.raises(ValueError, match="独立性"):
            check_same(t, {**r, key: None})


def test_pooled():
    y = np.ones(4)
    a = np.zeros(4)
    b = np.array([0, 1, 1, 1])
    assert compare(y, a, b)["delta"] == -0.5
    assert rmspe(y, b) != 0.5 * (rmspe(y[:2], b[:2]) + rmspe(y[2:], b[2:]))
    with pytest.raises(ValueError, match="E09"):
        reproduce(y, a, b, 1, 1)
    with pytest.raises(ValueError, match="E09"):
        reproduce(y, a, a, 1, 2)


def test_publish(sample, tmp_path: Path):
    store = RunStore(tmp_path / "audit")
    ref = np.full(len(sample.train), np.nan)
    folds = []
    details = {}
    for s in sample.splits("time"):
        pred, info = fit(sample, s, SMALL)
        ref[s[1]] = pred
        folds.append(info)
        for w in [*inner(sample, s), s]:
            a, b = matrices(sample, w, SMALL)
            i = identity(sample, w)
            details[i["start"]] = dict(i, x_train=fingerprint(a), x_valid=fingerprint(b))
    plan = dict(
        data="a" * 64,
        split="b" * 64,
        folds=folds,
        windows=details,
        scores=[rmspe(sample.y[np.isfinite(ref)], ref[np.isfinite(ref)])],
    )
    run(sample, store, "test", plan, ref, SMALL)
    assert [r.run_id for r in store.records()] == ["P4E-A-test", "P4E-B-test", "P4E-C-test"]
    assert np.array_equal(store.load_array("P4E-C-test", "oof.npy"), ref, equal_nan=True)
    info = json.loads((store.runs_dir / "P4E-B-test" / "fold_info.json").read_bytes())
    assert all(row["model"] == row["perturbed"]["model"] for row in info)
    with pytest.raises(FileExistsError):
        run(sample, store, "test", plan, ref, SMALL)
    with pytest.raises(ValueError, match="評価行"):
        run(sample, store, "bad", plan, np.zeros_like(ref), SMALL)
    wrong = ref.copy()
    wrong[np.isfinite(wrong)] += 1
    with pytest.raises(ValueError, match="E09"):
        run(sample, store, "mismatch", plan, wrong, SMALL)
    assert len(store.records()) == 3


def test_fixed_failure(sample, monkeypatch):
    class Short:
        def current_iteration(self):
            return 2

    monkeypatch.setattr("audit_stopping.fit_lightgbm_fixed", lambda *args: Short())
    with pytest.raises(ValueError, match="固定反復数"):
        fit(sample, sample.splits("time")[0], SMALL, 3)


def test_limits():
    assert within_limit(dict(absolute=1e-10, pred_max=1e-6))
    assert not within_limit(dict(absolute=1.01e-10, pred_max=0))
    assert not within_limit(dict(absolute=0, pred_max=1.01e-6))


def test_preserve_diagnostic(sample, tmp_path: Path, monkeypatch):
    import audit_stopping

    ref = np.full(len(sample.train), np.nan)
    windows = {}
    folds = []
    for s in sample.splits("time"):
        ref[s[1]], info = fit(sample, s, SMALL)
        folds.append(info)
        for w in [*inner(sample, s), s]:
            item = identity(sample, w)
            windows[item["start"]] = item
    plan = dict(
        data="a" * 64,
        split="b" * 64,
        folds=folds,
        windows=windows,
        scores=[rmspe(sample.y[np.isfinite(ref)], ref[np.isfinite(ref)])],
    )
    monkeypatch.setattr(audit_stopping, "within_limit", lambda stats: False)
    store = RunStore(tmp_path / "audit")
    run(sample, store, "diag", plan, ref, SMALL)
    result = json.loads((store.runs_dir / "P4E-C-diag" / "comparison.json").read_bytes())
    assert not result["path_match"]
    assert "B_minus_C" in result and len(store.records()) == 3
