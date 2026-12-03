import bosch
import numpy as np
import pandas as pd
import pytest
from bosch import Evaluation, inner_threshold, validate_submission, write_json
from bosch_data import align_ids, date_features
from bosch_eval import best_threshold, mcc, time_splits

from kumite.crossfit import split_roles
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256
from kumite.quality_gates import SelectionPlan, verify_export
from kumite.runs import RunStore


def test_alignment() -> None:
    np.testing.assert_array_equal(align_ids(np.array([7, 3]), np.array([3, 7])), [1, 0])
    for wrong in ([7, 7], [7, 5], [7]):
        with pytest.raises(ValueError, match="Id"):
            align_ids(np.array([7, 3]), np.array(wrong))


def test_date_features_use_only_part_observations() -> None:
    frame = pd.DataFrame({"L0_S0_D1": [1.0, np.nan], "L0_S2_D3": [4.0, np.nan]})
    features = date_features(frame)
    np.testing.assert_allclose(features["duration"], [3, np.nan])
    np.testing.assert_allclose(features["max_station_gap"], [3, np.nan])
    np.testing.assert_equal(features["visited_count"], [2, 0])


def test_time_split_purges_overlap_and_groups_ties() -> None:
    start = np.repeat(np.arange(50, dtype=float), 2)
    end = start.copy()
    end[1] = 49
    start[-1] = end[-1] = np.nan
    y = np.tile([0, 1], 50)
    splits = time_splits(start, end, y, np.arange(len(y)))
    for train, valid in splits:
        assert end[train].max() < start[valid].min()
        assert 1 not in train
        assert len(np.intersect1d(start[valid], np.delete(start, valid))) == 0
        assert 99 not in valid
    with pytest.raises(ValueError, match="両クラス"):
        time_splits(start, end, np.zeros_like(y), np.arange(len(y)))


def test_threshold_matches_exhaustive_mcc() -> None:
    prob = np.array([0.8, 0.8, 0.5, 0.3, 0.2, 0.2])
    y = np.array([1, 0, 1, 0, 1, 0])
    candidates = np.r_[np.nextafter(prob.max(), np.inf), np.unique(prob)]
    expected = max((mcc(y, prob >= value), value) for value in candidates)[1]
    assert best_threshold(y, prob) == expected
    flat = np.zeros(len(y))
    assert best_threshold(y, flat) > 0
    assert mcc(y, flat) == 0


def test_outer_labels_cannot_change_inner_threshold() -> None:
    y = np.tile([0, 1], 50)
    start = np.arange(len(y), dtype=float)
    inner_train, outer_valid = time_splits(start, start, y, np.arange(len(y)))[0]
    inner = time_splits(start, start, y, inner_train)

    def predict(train: np.ndarray, valid: np.ndarray) -> np.ndarray:
        assert not np.intersect1d(outer_valid, np.r_[train, valid]).size
        return (valid % 2) * 0.8 + 0.1

    changed = y.copy()
    changed[outer_valid] ^= 1
    original, raw = inner_threshold(y, inner, predict)
    revised, revised_raw = inner_threshold(changed, inner, predict)
    assert original == revised == 0.9
    np.testing.assert_array_equal(raw, revised_raw)


def test_saved_oof_reassessment(tmp_path) -> None:
    y = np.tile([0, 1], 50)
    start = np.arange(len(y), dtype=float)
    splits = time_splits(start, start, y, np.arange(len(y)))
    inner = [time_splits(start, start, y, train) for train, _ in splits]
    roles = split_roles(len(y), splits)
    inner_roles = np.stack([split_roles(len(y), part) for part in inner])
    oof = np.where((roles == 2).any(axis=0), y, np.nan)
    path = tmp_path / "oof.npy"
    np.save(path, oof)
    np.save(tmp_path / "probabilities.npy", oof)
    np.save(tmp_path / "ids.npy", start)
    np.save(tmp_path / "split.npy", roles)
    np.save(tmp_path / "inner_splits.npy", inner_roles)
    calibration = np.where((inner_roles == 2).any(axis=1), y, np.nan)
    np.save(tmp_path / "inner_probabilities.npy", calibration)
    write_json(tmp_path / "diagnostics.json", {"thresholds": [1.0] * 3})
    assess = Evaluation(
        start, y, splits, inner, start, start, "data", array_sha256(roles)
    ).assessor()
    record = ExperimentRecord(
        competition_id="bosch",
        run_id="E00",
        metric="MCC",
        greater_is_better=True,
        data_version="v1",
        data_hash="data",
        split_version="time-purged-v1",
        split_hash=array_sha256(roles),
        seed=13,
        hypothesis="test",
        changed_one_thing="test",
        model="test",
        fold_scores=[1.0] * 3,
        oof_score=1.0,
        code_version="test",
    )
    assert assess(tmp_path.joinpath, record) == ([1.0] * 3, 1.0)
    oof[-1] = 0
    np.save(path, oof)
    with pytest.raises(ValueError, match="閾値"):
        assess(tmp_path.joinpath, record)
    oof[-1] = 1
    oof[0] = 0
    np.save(path, oof)
    with pytest.raises(ValueError, match="NaN"):
        assess(tmp_path.joinpath, record)


def test_submission_matches_sample_order(tmp_path) -> None:
    path = tmp_path / "submission.csv"
    path.write_text("Id,Response\n100,0\n7,1\n", encoding="utf-8")
    validate_submission(path, np.array([100, 7]))
    with pytest.raises(ValueError, match="順序"):
        validate_submission(path, np.array([7, 100]))


def test_gated_cv_to_export(tmp_path, monkeypatch) -> None:
    data, output = tmp_path / "data", tmp_path / "outputs"
    data.mkdir()
    monkeypatch.setattr(bosch, "DATA", data)
    monkeypatch.setattr(bosch, "OUT", output)
    monkeypatch.setattr(bosch, "CACHE", output / "features")
    monkeypatch.setattr(bosch, "STORE", RunStore(tmp_path))
    monkeypatch.setattr(bosch, "ROUNDS", 3)
    monkeypatch.setattr(bosch, "PARAMS", {**bosch.PARAMS, "num_threads": 2, "min_data_in_leaf": 5})
    monkeypatch.setattr(bosch, "PLAN", SelectionPlan(("E00",)))
    for split, ids in (("train", np.arange(240)), ("test", np.arange(240, 280))):
        numeric = pd.DataFrame({"Id": ids, "L0_S0_F0": ids % 2})
        if split == "train":
            numeric["Response"] = ids % 2
        numeric.to_csv(data / f"{split}_numeric.csv", index=False)
        pd.DataFrame({"Id": ids[::-1], "L0_S0_D1": ids[::-1], "L0_S1_D2": ids[::-1] + 0.25}).to_csv(
            data / f"{split}_date.csv", index=False
        )
        pd.DataFrame({"Id": ids, "L0_S0_F5": np.where(ids % 2, "T1", "")}).to_csv(
            data / f"{split}_categorical.csv", index=False
        )
    expected = np.arange(279, 239, -1)
    pd.DataFrame({"Id": expected, "Response": 0}).to_csv(
        data / "sample_submission.csv", index=False
    )
    bosch.prepare(data, bosch.CACHE)
    evaluation = bosch.evaluation()
    bosch.run_cv("E00", evaluation)
    selection = bosch.select_runs(bosch.STORE, bosch.PLAN, evaluation.assessor())
    bosch.write_selection(output / "selection.json", selection)
    bosch.export(evaluation)
    exports = RunStore(output / "exports")
    assert verify_export(exports, "F00").oof_score == 1
    validate_submission(exports.artifact_path("F00", "submission.csv"), expected)
