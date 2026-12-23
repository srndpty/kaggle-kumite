"""合成データで、キャッシュ生成 → 予約 → 学習 → 公開 → 選定 → export を本番の入口に通す。"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import audit_p2
import eda
import experiment
import numpy as np
import pytest
from data import Dataset, load_dataset, read_submission
from experiment import SOURCE_FILES, load_plan, make_assess, make_evaluation, run_cv
from metric import top_classes
from synthetic import N_CLASSES, write_competition

from kumite.runs import RunStore

PLAN = """
metric = "map@3"
higher_is_better = true
score_basis = "pooled"
tolerance = 0.001
candidates = ["E00", "E02", "E04", "E06", "E05"]
audit = "analysis/audit.json"

[split]
version = "drawing-hash-3rep-s42-v1"
valid_per_class = 4
inner_per_class = 1

[common]
seed = 42
samples_seen = 2560
batch_size = 32
checkpoints = 2
lr = 0.002
weight_decay = 0.01
warmup_share = 0.2
image_size = 32
max_points = 16

[recipes.E00]
description = "base"
changed_one_thing = "なし"
model_kind = "image"
per_class = 60

[recipes.E02]
description = "order"
changed_one_thing = "入力"
model_kind = "image"
per_class = 60
image_mode = "order"

[recipes.E04]
description = "sequence"
changed_one_thing = "モデル"
model_kind = "sequence"
per_class = 60

[recipes.E06]
description = "raster"
changed_one_thing = "入口"
model_kind = "raster"
per_class = 60

[recipes.E05]
description = "blend"
changed_one_thing = "平均"
model_kind = "blend"
parents = ["E00", "E04", "E06"]
"""


@pytest.fixture(scope="module")
def comp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("comp") / "039-quickdraw-doodle-recognition"
    root.mkdir()
    write_competition(root, per_class=800, test_per_class=10)
    for name in SOURCE_FILES:
        if name != "source_files.json":
            (root / name).parent.mkdir(exist_ok=True)
            shutil.copy2(experiment.CODE_DIR / name, root / name)
    (root / "selection.toml").write_text(PLAN, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def data(comp: Path) -> Dataset:
    return load_dataset(comp, build=True)


@pytest.fixture(scope="module")
def runs(comp: Path, data: Dataset) -> RunStore:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiment, "COMPETITION_DIR", comp)
        with pytest.raises(FileNotFoundError, match="監査記録"):
            run_cv("E00", data=data)
        audit_p2.run_audit(data)
        for name in ("E00", "E02", "E04", "E06", "E05"):
            run_cv(name, data=data)
    return RunStore(comp)


def test_cache_matches_source(data: Dataset) -> None:
    assert data.classes == tuple(f"class {i}" for i in range(N_CLASSES))
    assert np.bincount(data.label).tolist() == [800] * N_CLASSES
    assert data.recognized.mean() == pytest.approx(0.9)
    assert data.countries == ("FR", "JP", "US")
    assert (data.country == -1).sum() == 64
    assert data.timestamp[0] == 1483232523  # 2017-01-01 01:02:03 UTC
    summary = eda.summarize(data)
    assert summary["train_rows"] == 3200
    json.dumps(summary, allow_nan=False)


def test_cache_refuses_changed_source(comp: Path, data: Dataset) -> None:
    path = comp / "data" / "train_simplified" / "class 0.csv"
    original = path.read_bytes()
    try:
        path.write_bytes(original.replace(b"True", b"False", 1))
        with pytest.raises(ValueError, match="ハッシュ"):
            load_dataset(comp)
    finally:
        path.write_bytes(original)


def test_pipeline_learns_and_exports(
    comp: Path, data: Dataset, runs: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    # 4 クラスから 3 候補を選ぶので、でたらめでも平均 (1 + 1/2 + 1/3) / 4 = 0.46 になる
    assert runs.record("E00").oof_score > 0.75
    blend = runs.load_array("E05", "oof_prob.npy")
    parts = [runs.load_array(r, "oof_prob.npy") for r in ("E00", "E04", "E06")]
    np.testing.assert_allclose(blend, np.mean(parts, axis=0), atol=1e-6)
    assert not (comp / "outputs" / "work" / "E00").exists()
    audit = json.loads((comp / "analysis" / "audit.json").read_text(encoding="utf-8"))
    states = json.loads(runs.artifact_path("E00", "states.json").read_text(encoding="utf-8"))
    for state in states["repeats"]:
        audited = audit["recipes"]["E00"]["train_state_validation_independence"]
        assert state["inputs"] == audited[f"repeat{state['repeat']}"]
        assert set(state["raw_prediction"]) == {"valid", "test"}
    # 合成データはクラス均等なので、クラス件数で重み付けしても変わらない
    record = runs.record("E00")
    assert record.params["map3_train_frequency"] == pytest.approx(record.oof_score)

    with pytest.raises(FileExistsError):
        run_cv("E00", data=data)  # 同じ run_id は使い回せない

    receipt = comp / "outputs" / "selection.json"
    selection = experiment.run_selection(receipt)
    out = experiment.run_export("F00", receipt)
    top = read_submission(out / "submission.csv", data.test_key_id, data.classes)
    assert (top == top_classes(runs.load_array(selection.winner, "test_prob.npy"))).all()

    experiment.write_cv_submission("E00", comp / "outputs" / "e00.csv")


def test_export_refuses_swapped_ranking(
    comp: Path, runs: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """確率の差は許容差に収まるが、3 位と 4 位が入れ替わる再推論を拒否する。"""
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    receipt = comp / "outputs" / "selection-swap.json"
    winner = experiment.run_selection(receipt).winner
    saved = runs.load_array(winner, "test_prob.npy")
    order = np.argsort(-saved, axis=1, kind="stable")
    third = np.take_along_axis(saved, order[:, 2:3], 1)[:, 0]
    fourth = np.take_along_axis(saved, order[:, 3:4], 1)[:, 0]
    row = int(np.argmin(np.where(third > fourth, third - fourth, np.inf)))
    again = saved.copy()
    again[row, order[row, 2]], again[row, order[row, 3]] = fourth[row], third[row]
    assert 0 < np.abs(again - saved).max() < 1e-3
    monkeypatch.setattr(experiment, "predict_test", lambda *_: again)
    with pytest.raises(ValueError, match="export_top3_order"):
        experiment.run_export("F01", receipt)


def _never(*_: Any, **__: Any) -> Any:
    raise AssertionError("学習が始まってしまいました")


def test_training_refuses_inputs_other_than_audited(
    comp: Path, data: Dataset, runs: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不変条件の検査の後で学習入力が変わったら、fit の前に止まる。"""
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    original = experiment.prepare_fold

    def reordered(*args: Any) -> Any:
        base = original(*args)  # 所属・件数・ラベルは正しく、並び順だけが違う
        return replace(base, train_rows=base.train_rows[::-1], train_label=base.train_label[::-1])

    monkeypatch.setattr(experiment, "prepare_fold", reordered)
    monkeypatch.setattr(experiment, "fit", _never)
    with pytest.raises(ValueError, match="監査した指紋"):
        run_cv("E00", attempt="reordered", data=data)
    assert "E00-reordered" not in {r.run_id for r in runs.records()}


@pytest.mark.parametrize("target", ["code", "plan", "fingerprint", "split_hash", "data_hash"])
def test_training_refuses_stale_audit(
    comp: Path, data: Dataset, runs: RunStore, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    monkeypatch.setattr(experiment, "fit", _never)
    name = {"code": "src/render.py", "plan": "selection.toml"}.get(target, "analysis/audit.json")
    path = comp / name
    original = path.read_bytes()
    try:
        if target == "code":
            path.write_bytes(original + b"# changed\n")
        elif target == "plan":
            path.write_bytes(original.replace(b"lr = 0.002", b"lr = 0.003"))
        else:
            doc = json.loads(original)
            if target == "fingerprint":
                state = doc["recipes"]["E00"]["train_state_validation_independence"]
                state["repeat2"]["train_rows"] = "0" * 64
            else:
                doc[target] = "0" * 64
            path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match="監査した"):
            run_cv("E00", attempt=f"stale_{target}", data=data)
    finally:
        path.write_bytes(original)


def test_blend_export_reloads_every_parent(
    comp: Path, runs: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """blend が勝った場合の export（親 2 つの全モデルを読み直して一致を確かめる経路）。"""
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    bundle = load_plan(comp)
    ev = make_evaluation(load_dataset(comp), bundle)
    components = [bundle.recipes[p] for p in bundle.recipes["E05"].parents]
    work = comp / "outputs" / "reload"
    work.mkdir()
    for r in components:
        for k in range(3):
            name = experiment.model_name(r.name, k)
            shutil.copy2(runs.artifact_path(r.name, name), work / name)
    again = experiment.predict_test(work, ev, components, bundle.common)
    saved = runs.load_array("E05", "test_prob.npy")
    np.testing.assert_allclose(again, saved, atol=1e-3)
    assert (top_classes(again) == top_classes(saved)).all()


@pytest.mark.parametrize("damage", ["rows", "nan", "scale", "missing"])
def test_assess_rejects_damaged_oof(
    comp: Path, data: Dataset, runs: RunStore, tmp_path: Path, damage: str
) -> None:
    assess = make_assess(make_evaluation(data, load_plan(comp)))
    record = runs.record("E00")
    for name in ("oof_rows.npy", "oof_prob.npy"):
        shutil.copy2(runs.artifact_path("E00", name), tmp_path / name)
    folds, pooled = assess(lambda n: tmp_path / n, record)
    assert pooled == record.oof_score and folds == record.fold_scores
    rows, prob = np.load(tmp_path / "oof_rows.npy"), np.load(tmp_path / "oof_prob.npy")
    if damage == "rows":
        rows[[0, 1]] = rows[[1, 0]]
    elif damage == "nan":
        prob[0, 0] = np.nan
    elif damage == "scale":
        prob *= 0.5
    else:
        prob = prob[:-1]
    np.save(tmp_path / "oof_rows.npy", rows)
    np.save(tmp_path / "oof_prob.npy", prob)
    with pytest.raises(ValueError):
        assess(lambda n: tmp_path / n, record)
