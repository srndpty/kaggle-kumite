"""公式データなしで分割・前処理・提出の境界を検証する。"""

import json
from dataclasses import replace
from pathlib import Path

import design
import numpy as np
import pandas as pd
import pytest
from design import AUDIT, CFG, PLAN, checked_splits, log_loss, make_folds, source_spec, split_hash
from features import fit_scaling, transform
from groups import components, pairs
from inputs import ROOT, TARGET, Images, parse, validate_submission

from kumite.quality_gates import load_gate_policy
from kumite.runs import RunStore


def toy() -> Images:
    rng = np.random.default_rng(55)
    return Images(
        np.array([f"id-{k}" for k in range(40)]),
        rng.normal(size=(40, 2, 75, 75)).astype(np.float32),
        np.array([np.nan, 30, 35, 40] * 10),
        np.tile([0, 1, 0, 1], 10),
    )


def test_schema_and_na() -> None:
    row: dict[str, object] = dict(
        id="001", band_1=[-2] * 5625, band_2=[1] * 5625, inc_angle="na", is_iceberg=1
    )
    parsed = parse([row], training=True)
    assert parsed.ids[0] == "001" and np.isnan(parsed.angles[0])
    assert parsed.bands.shape == (1, 2, 75, 75)
    for key, value in [
        ("id", " "),
        ("inc_angle", np.inf),
        ("inc_angle", np.nan),
        ("inc_angle", -1),
        ("inc_angle", None),
        ("is_iceberg", 2),
        ("is_iceberg", True),
        ("band_1", [0] * 5624),
        ("band_1", [1.0] * 5624 + [True]),
        ("band_2", [np.nan] * 5625),
        ("extra", 0),
    ]:
        with pytest.raises(ValueError):
            parse([{**row, key: value}], training=True)
    with pytest.raises(ValueError, match="重複"):
        parse([row, row], training=True)
    with pytest.raises(ValueError, match="列"):
        parse([row], training=False)


def test_pairs_and_group_isolation() -> None:
    rows = toy()
    rows.bands[1] = rows.bands[0]
    rows.bands[2] = np.rot90(rows.bands[0, :, ::-1, :], axes=(-2, -1)) * 2 + 3
    rows.bands[3, 0] = rows.bands[0, 0]
    exact, near = pairs(rows.bands)
    assert exact == {(0, 1)} and near == {(0, 2), (1, 2)}
    groups = components(40, {(0, 1), (1, 2)})
    assert groups[0] == groups[2] != groups[3]
    edges = exact | near
    folds = make_folds(rows, edges)
    splits = checked_splits(rows, edges, folds)
    for tr, va in splits:
        assert not set(groups[tr]) & set(groups[va])
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in splits])), np.arange(40))
    assert folds[0] == folds[1] == folds[2]
    folds[1] = (folds[1] + 1) % 5
    with pytest.raises(ValueError, match="横断"):
        checked_splits(rows, edges, folds)


def test_audit_rejects_wrong_identity_and_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = toy()
    test = replace(rows, labels=None)
    folds = make_folds(rows, set())
    obj = {
        "files": {"a": "b"},
        "train": {"identity": rows.identity()},
        "test": {"identity": test.identity()},
        "train_exact": [],
        "train_near": [],
        "split_sha256": split_hash(rows, set(), folds),
    }
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(obj), encoding="utf-8")
    monkeypatch.setattr(design, "AUDIT", path)
    monkeypatch.setattr(design, "file_hashes", lambda: {"a": "b"})
    design.assess_oof(rows, test, folds)
    for change in (
        replace(rows, ids=rows.ids[::-1]),
        replace(rows, bands=rows.bands[:, ::-1]),
        replace(rows, angles=np.roll(rows.angles, 1)),
        replace(rows, labels=np.zeros(40)),
    ):
        with pytest.raises(ValueError, match="原順"):
            design.assess_oof(change, test, folds)
    with pytest.raises(ValueError, match="分割"):
        design.assess_oof(rows, test, (folds + 1) % 5)
    monkeypatch.setattr(design, "file_hashes", lambda: {"a": "c"})
    with pytest.raises(ValueError, match="原本"):
        design.assess_oof(rows, test, folds)


def test_scaling_and_factorial_inputs() -> None:
    rows = toy()
    train = np.arange(4)
    va = np.arange(4, 8)
    rows.angles[train] = [10, 20, np.nan, 60]
    sc = fit_scaling(rows, train)
    assert sc.median_angle == 20 and sc.mean_angle == 30
    prepared = {key: transform(rows, va, sc, key) for key in CFG["recipes"]}
    for key, (x, a) in prepared.items():
        assert x.shape == (4, 3, 75, 75) and a.shape == (4, 1)
        if key == "E04":
            assert not x.any()
        else:
            np.testing.assert_array_equal(x[:, :2], prepared["E00"][0][:, :2])
        if key in ("E01", "E03"):
            delta = rows.bands[:, 0].astype(float) - rows.bands[:, 1]
            ref = (delta[va] - delta[train].mean()) / delta[train].std()
            np.testing.assert_allclose(x[:, 2], ref, atol=1e-6)
        else:
            assert not x[:, 2].any()
        if key in ("E00", "E01"):
            assert not a.any()
        else:
            assert a[0, 0] == pytest.approx(-10 / np.std([10, 20, 60]))
    rows.angles[va] = 89
    rows.bands[va] += 100
    changed = fit_scaling(rows, train)
    np.testing.assert_array_equal(changed.mean, sc.mean)
    np.testing.assert_array_equal(changed.std, sc.std)
    assert changed.median_angle == sc.median_angle and changed.std_angle == sc.std_angle
    rows.angles[va] = np.inf
    with pytest.raises(ValueError):
        transform(rows, va, sc, "E00")
    with pytest.raises(ValueError):
        fit_scaling(rows, np.array([-1, 0]))


def test_log_loss_and_submission() -> None:
    y = np.array([0, 1])
    p = np.array([0.2, 0.6])
    assert log_loss(y, p) == pytest.approx(-np.log(0.8 * 0.6) / 2)
    # float64 の上限から 1 を引き戻すと、下限の 1e-15 とは丸め幅が異なる。
    upper = 1.0 - 1e-15
    expected = -0.5 * (np.log(1.0 - upper) + np.log(1e-15))
    assert log_loss(y, np.array([1.0, 0.0])) == pytest.approx(expected, abs=1e-12)
    frame = pd.DataFrame({"id": ["001", "abc"], TARGET: p})
    ids = np.array(["001", "abc"])
    validate_submission(frame, ids)
    for bad in (frame.iloc[::-1], frame.iloc[:1], frame[["is_iceberg", "id"]]):
        with pytest.raises(ValueError):
            validate_submission(bad, ids)
    for invalid in (-0.01, 1.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            log_loss(y, np.array([0, invalid]))
        with pytest.raises(ValueError):
            validate_submission(frame.assign(is_iceberg=invalid), ids)


def test_gate_and_plan() -> None:
    policy = load_gate_policy(RunStore(ROOT))
    assert policy is not None and policy.version == 3
    assert PLAN.candidates == ("E00", "E01", "E02", "E03") and PLAN.tolerance == 0.001
    assert PLAN.score_basis == "pooled"
    assert source_spec().snapshot()
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert sum(f["valid"] for f in audit["folds"]) == audit["train"]["rows"] == 1604
    assert sum(f["positive"] for f in audit["folds"]) == 753
    assert sum(f["missing"] for f in audit["folds"]) == 133
    assert audit["test"]["rows"] == 8424


@pytest.mark.parametrize("bad", [[-1], [40], [1, 1], [], [1.5], [True], [[1]], 1])
def test_positions(bad: object) -> None:
    rows = toy()
    scaling = fit_scaling(rows, np.arange(20))
    with pytest.raises(ValueError, match="行位置"):
        fit_scaling(rows, np.array(bad))
    with pytest.raises(ValueError, match="行位置"):
        transform(rows, np.array(bad), scaling, "E00")
