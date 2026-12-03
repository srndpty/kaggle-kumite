import json

import bosch
import bosch_data
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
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
    write_json(tmp_path / "diagnostics.json", {"thresholds": [0.9, 1.0, 1.0]})
    with pytest.raises(ValueError, match="閾値"):
        assess(tmp_path.joinpath, record)
    write_json(tmp_path / "diagnostics.json", {"thresholds": [1.0] * 3})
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


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    data, output = tmp_path / "data", tmp_path / "outputs"
    data.mkdir()
    monkeypatch.setattr(bosch, "DATA", data)
    monkeypatch.setattr(bosch, "OUT", output)
    monkeypatch.setattr(bosch, "CACHE", output / "features")
    (tmp_path / "quality-gates.toml").write_text("version = 1\n", encoding="utf8")
    monkeypatch.setattr(bosch, "STORE", RunStore(tmp_path))
    monkeypatch.setattr(bosch, "ROUNDS", 3)
    monkeypatch.setattr(bosch, "PARAMS", {**bosch.PARAMS, "num_threads": 2, "min_data_in_leaf": 5})
    monkeypatch.setattr(bosch, "PLAN", SelectionPlan(("E00",)))
    for split, ids in (("train", np.arange(240)), ("test", np.arange(240, 280))):
        if split == "test":
            ids = np.random.default_rng(13).permutation(ids)
        numeric = pd.DataFrame(
            {
                "Id": ids,
                "L0_S0_F0": ids % 2,
                "L3_S32_F1": np.where(ids % 2, 0, np.nan),
                "L3_S32_F2": np.where(ids % 3, np.nan, 1),
            }
        )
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
    return data, output, expected


def test_gated_cv_to_export(dataset, monkeypatch) -> None:
    data, output, expected = dataset
    bosch.prepare(data, bosch.CACHE)
    evaluation = bosch.evaluation()
    bosch.run_cv("E00", evaluation)
    selection = bosch.select_runs(bosch.STORE, bosch.PLAN, evaluation.assessor())
    bosch.write_selection(output / "selection-v2.json", selection)
    with monkeypatch.context() as patch:
        patch.setattr(bosch, "ROUNDS", 4)
        with pytest.raises(ValueError, match="契約"):
            bosch.export(evaluation)
    bosch.export(evaluation)
    exports = RunStore(output / "exports")
    assert verify_export(exports, bosch.EXPORT_ID).oof_score == 1

    def artifact(name: str):
        return exports.artifact_path(bosch.EXPORT_ID, name)

    booster = lgb.Booster(model_file=str(artifact("model.txt")))
    threshold = json.loads(artifact("threshold.json").read_text())["threshold"]
    original = pd.read_csv(data / "test_numeric.csv").set_index("Id").loc[expected]
    probabilities = np.asarray(booster.predict(original, num_threads=2))
    actual = pd.read_csv(artifact("submission.csv"))
    np.testing.assert_array_equal(actual.Id, expected)
    np.testing.assert_array_equal(actual.Response, probabilities >= threshold)
    np.testing.assert_array_equal(actual.Response, expected % 2)

    ids, values, names = bosch.matrix("test", bosch.variant("E04"))
    assert names[-1] == "station_numeric_count"
    np.testing.assert_array_equal(values[:, -1], ids % 2 + (ids % 3 == 0))


def test_cache_identity_and_tampering(dataset, monkeypatch) -> None:
    data, _, _ = dataset
    bosch.prepare(data, bosch.CACHE)
    original = bosch_data.verify_cache(bosch.CACHE)
    with monkeypatch.context() as patch:
        patch.setattr(bosch_data, "CHUNK_ROWS", 10)
        with pytest.raises(ValueError, match="前処理"):
            bosch_data.verify_cache(bosch.CACHE)
    manifest = bosch.CACHE / "manifest.json"
    doc = json.loads(manifest.read_text())
    with monkeypatch.context() as patch:
        prep = bosch_data.preprocessing()
        patch.setattr(bosch_data, "preprocessing", lambda: {**prep, "bosch_data.py": "changed"})
        with pytest.raises(ValueError, match="前処理"):
            bosch_data.verify_cache(bosch.CACHE)
    shard = bosch.CACHE / "test_numeric" / "0000.parquet"
    frame = pl.read_parquet(shard, memory_map=False)
    frame.reverse().write_parquet(shard)
    with pytest.raises(ValueError, match="ハッシュ"):
        bosch_data.verify_cache(bosch.CACHE)
    doc["parquet"] = bosch_data.cache_manifest(bosch.CACHE)
    write_json(manifest, doc)
    assert bosch_data.verify_cache(bosch.CACHE) != original


def test_cv_rejects_cache_replaced_during_training(dataset, monkeypatch) -> None:
    data, _, _ = dataset
    bosch.prepare(data, bosch.CACHE)
    evaluation = bosch.evaluation()
    train = bosch.model

    def changed(*args):
        shard = bosch.CACHE / "test_numeric" / "0000.parquet"
        frame = pl.read_parquet(shard, memory_map=False)
        frame.with_columns((pl.col("L0_S0_F0") + 1).alias("L0_S0_F0")).write_parquet(shard)
        path = bosch.CACHE / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["parquet"] = bosch_data.cache_manifest(bosch.CACHE)
        write_json(path, manifest)
        monkeypatch.setattr(bosch, "model", train)
        return train(*args)

    monkeypatch.setattr(bosch, "model", changed)
    with pytest.raises(ValueError, match="特徴キャッシュが変化"):
        bosch.run_cv("E00", evaluation)
    assert not bosch.STORE.records()


def test_prepare_rejects_csv_changed_during_conversion(dataset, monkeypatch) -> None:
    data, _, _ = dataset
    convert = bosch_data.convert_table

    def changed(path, table, target):
        convert(path, table, target)
        if path.name == "train_numeric.csv":
            with path.open("ab") as stream:
                stream.write(b"\n")

    monkeypatch.setattr(bosch_data, "convert_table", changed)
    with pytest.raises(ValueError, match="元 CSV"):
        bosch.prepare(data, bosch.CACHE)
    assert not bosch.CACHE.exists()


def test_threshold_random_and_boundaries() -> None:
    rng = np.random.default_rng(13)
    for _ in range(40):
        y = np.r_[0, 1, rng.integers(0, 2, 10)]
        prob = rng.integers(0, 6, len(y)) / 5
        options = np.r_[np.nextafter(prob.max(), np.inf), np.unique(prob)]
        assert best_threshold(y, prob) == max((mcc(y, prob >= t), t) for t in options)[1]
    y = np.array([0, 0, 1, 1])
    assert best_threshold(y, np.ones(4)) == np.nextafter(1.0, np.inf)
    assert best_threshold(y, np.r_[1.0, 0.8, 0.3, 0.0]) == np.nextafter(1.0, np.inf)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf, -0.1, 1.1])
def test_threshold_rejects_invalid_probability(invalid) -> None:
    with pytest.raises(ValueError):
        best_threshold(np.array([0, 1]), np.array([0.3, invalid]))
