"""公式データ不要の正常・異常対照。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from audit import audit, summarize
from design import (
    LABELS,
    PATIENT,
    UID,
    checked_predictions,
    macro_auc,
    make_folds,
    patient_groups,
    positive_weights,
    validate_split,
)
from PIL import Image
from probe import SOURCE, build


def table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            UID: [f"img{i}" for i in range(24)],
            **{name: np.arange(24) % 2 for name in LABELS},
            PATIENT: [f"p{i // 2}" for i in range(24)],
        }
    )


def test_folds() -> None:
    df = table()
    folds = make_folds(df, df[UID].tolist())
    np.testing.assert_array_equal(folds, make_folds(df, df[UID].tolist()))
    assert set(folds) == {0, 1, 2}
    assert (folds[::2] == folds[1::2]).all()
    broken = df.copy()
    broken.loc[0, LABELS[2]] = 2
    with pytest.raises(ValueError, match="二値"):
        make_folds(broken, broken[UID].tolist())
    y = df[list(LABELS)].to_numpy(copy=True)
    patients = df[PATIENT].to_numpy()
    bad = folds.copy()
    bad[0] = (folds[0] + 1) % 3
    with pytest.raises(ValueError, match="患者"):
        validate_split(patients, y, bad)
    y[folds == 1, 0] = 0
    with pytest.raises(ValueError, match="正負"):
        validate_split(patients, y, folds)
    hashes = df[UID].tolist()
    hashes[int(np.flatnonzero(folds != folds[0])[0])] = hashes[0]
    with pytest.raises(ValueError, match="同一画像"):
        summarize(df, folds, hashes)


def test_duplicate_components() -> None:
    df = table()
    hashes = df[UID].tolist()
    hashes[2] = hashes[0]
    hashes[4] = hashes[3]
    keys = patient_groups(df[PATIENT].tolist(), hashes)
    assert len(set(keys[:6])) == 1 and len(set(keys)) == 10
    folds = make_folds(df, hashes)
    assert len(set(folds[:6])) == 1
    stats = summarize(df, folds, hashes)
    assert stats["cross_patient_images"] == 2
    assert stats["discordant_images"] == 1


def test_weights() -> None:
    y = np.tile(np.array([0, 1, 1, 0, 0, 0])[:, None], (1, 11))
    folds = np.array([0, 0, 1, 1, 2, 2])
    np.testing.assert_allclose(positive_weights(y, folds, 0), np.sqrt(3))
    y[:2] = 1
    np.testing.assert_allclose(positive_weights(y, folds, 0), np.sqrt(3))
    y[4] = 1
    np.testing.assert_allclose(positive_weights(y, folds, 0), 1)


def test_auc() -> None:
    y = np.tile(np.array([0, 0, 1, 1])[:, None], (1, 11))
    pred = np.tile(np.array([0.0, 0.5, 0.5, 1.0])[:, None], (1, 11))
    pred[:, 0] = 1 - y[:, 0]
    assert macro_auc(y, pred) == pytest.approx(10 * 0.875 / 11)
    for bad in [np.nan, np.inf, -0.1, 1.1]:
        pred[1, 0] = bad
        with pytest.raises(ValueError):
            macro_auc(y, pred)


def test_predictions() -> None:
    sample = table().drop(columns=PATIENT)
    ids = sample[UID].to_numpy()
    checked_predictions(sample, ids)
    for bad in [sample.iloc[::-1], sample[[UID, *reversed(LABELS)]], pd.concat([sample, sample])]:
        with pytest.raises(ValueError):
            checked_predictions(bad, ids)


def test_audit_and_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from probe import SLUG
    from protocol import plan_dict, plan_from_audit, verify_inputs

    root = tmp_path / SLUG
    train = table()
    sample = train.iloc[:2].drop(columns=PATIENT).assign(StudyInstanceUID=["q0", "q1"])
    for offset, (folder, df) in enumerate([("train", train), ("test", sample)]):
        (root / folder).mkdir(parents=True)
        for i, uid in enumerate(df[UID]):
            Image.new("L", (20 + i, 10), color=i + offset * 100).save(root / folder / f"{uid}.jpg")
    train.to_csv(root / "train.csv", index=False)
    sample.to_csv(root / "sample_submission.csv", index=False)
    result = audit(root)
    assert result["patient_count"] == 12
    assert result["positive"] == [12] * 11
    build("fixture", tmp_path / "probe")
    monkeypatch.chdir(tmp_path)
    exec(SOURCE.replace("/kaggle/input", tmp_path.as_posix()), {})
    values = checked_predictions(pd.read_csv("submission.csv"), sample[UID].to_numpy())
    assert (values == 0.5).all()
    path = tmp_path / "audit-r2.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    plan = plan_from_audit(path)
    saved = tmp_path / "selection-plan.json"
    saved.write_text(json.dumps(plan_dict(plan)), encoding="utf-8")
    root.rename(tmp_path / "data")
    assert verify_inputs(tmp_path) == plan
    saved.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="選定計画"):
        verify_inputs(tmp_path)
    saved.write_text(json.dumps(plan_dict(plan)), encoding="utf-8")
    image = Path("data/test/q0.jpg")
    original = image.read_bytes()
    image.write_bytes(Path("data/train/img0.jpg").read_bytes())
    with pytest.raises(ValueError, match="同一画像"):
        verify_inputs(tmp_path)
    image.write_bytes(original)
    train.iloc[::-1].to_csv("data/train.csv", index=False)
    with pytest.raises(ValueError, match="監査"):
        verify_inputs(tmp_path)


def test_contract(tmp_path: Path) -> None:
    from design import ROOT
    from protocol import plan_from_audit

    from kumite.contracts import parse_gate_policy_bytes
    from kumite.quality_gates import selection_plan_hash

    policy = parse_gate_policy_bytes((ROOT / "quality-gates.toml").read_bytes())
    assert policy.version == 3 and policy.has_dual_execution_path
    path = tmp_path / "audit-r2.json"
    with pytest.raises(FileNotFoundError):
        plan_from_audit(path)
    df = table()
    audit_data = summarize(df, make_folds(df, df[UID].tolist()), df[UID].tolist())
    path.write_text(json.dumps(audit_data), encoding="utf-8")
    plan = plan_from_audit(path)
    assert plan.candidates == ("E00", "E02", "E01", "E03")
    assert plan.tolerance == 0.001 and len(selection_plan_hash(plan)) == 64
    audit_data["labels"].reverse()
    path.write_text(json.dumps(audit_data), encoding="utf-8")
    with pytest.raises(ValueError):
        plan_from_audit(path)


def test_truncated_jpeg(tmp_path: Path) -> None:
    from audit import inspect_images

    path = tmp_path / "broken-id.jpg"
    Image.new("RGB", (512, 512)).save(path)
    inspect_images(tmp_path, ["broken-id"])
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with Image.open(path) as im:
        assert im.size == (512, 512)
    with pytest.raises(ValueError, match="broken-id"):
        inspect_images(tmp_path, ["broken-id"])
