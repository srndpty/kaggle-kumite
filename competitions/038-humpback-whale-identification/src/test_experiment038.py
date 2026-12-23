"""合成データで、キャッシュ生成 → 監査 → 学習 → 公開 → 選定 → export を本番の入口に通す。"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import audit
import eda
import experiment
import numpy as np
import pytest
import torch
from data import Dataset, load_dataset, read_submission
from experiment import SOURCE_FILES, load_plan, make_assess, make_evaluation, run_cv
from models import fit, load_pretrained
from pipeline import prepare_fold
from safetensors.torch import load_file, save_file
from synthetic import BACKBONE, write_competition, write_weights

from kumite.provenance import file_sha256
from kumite.runs import RunStore

RECIPES = ("E00", "E01", "E02", "E04")


def _small_plan(sha: str, plan_file: str) -> str:
    """本番の計画から、モデル・エポック数・候補だけを小さくしたもの。"""
    text = (experiment.CODE_DIR / plan_file).read_text(encoding="utf-8")
    for key, value in {
        "epochs": "6", "batch_size": "8", "new_per_batch": "4", "embedding": "16", "lr": "0.002",
        "backbone": f'"{BACKBONE}"', "weights_sha256": f'"{sha}"', "scale": "10.0",
    }.items():  # fmt: skip
        text, n = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
        assert n == 1, key
    if plan_file == "selection.toml":
        text = text.replace('"E04", "E03", "E02"]', '"E04", "E02"]')
        text = re.sub(r"\[recipes\.E03\].*?(?=\[recipes\.E04\])", "", text, flags=re.S)
    return text


@pytest.fixture(scope="module")
def comp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("comp") / "038-humpback-whale-identification"
    write_competition(root)
    for name in SOURCE_FILES:
        if name != "source_files.json":
            (root / name).parent.mkdir(exist_ok=True)
            shutil.copy2(experiment.CODE_DIR / name, root / name)
    sha = write_weights(root)
    for plan in ("selection.toml", "diagnostics.toml"):
        (root / plan).write_text(_small_plan(sha, plan), encoding="utf-8")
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
        for plan in ("selection.toml", "diagnostics.toml"):
            audit.run_audit(data, plan)
        audit.run_audit(data)  # 2 回目は、記録と一致することだけを確かめる
        for name in RECIPES:
            run_cv(name, data=data)
        run_cv("R00", plan_file="diagnostics.toml", data=data)
    return RunStore(comp)


def test_dataset_matches_source(data: Dataset) -> None:
    assert data.n_ids == 9
    assert (data.label == data.n_ids).sum() == 40
    assert data.train.shape == (87, 256, 512, 3)
    assert eda.summarize(data)["ids_by_image_count"] == {
        "1": 2,
        "2": 1,
        "3-4": 1,
        "5-9": 5,
        "10+": 0,
    }


def test_cache_refuses_changed_source(comp: Path, data: Dataset) -> None:
    path = comp / "data" / "train.csv"
    original = path.read_bytes()
    try:
        path.write_bytes(original.replace(b"new_whale", b"w_0000000", 1))
        with pytest.raises(ValueError, match="ハッシュ"):
            load_dataset(comp)
    finally:
        path.write_bytes(original)


def test_runs_select_and_export(
    comp: Path, data: Dataset, runs: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    ev = make_evaluation(data, load_plan(comp))
    dummy = float((data.label[ev.query_rows] == data.n_ids).mean())
    doc = json.loads((comp / "analysis" / "p2-audit-r2.json").read_text(encoding="utf-8"))
    assert doc["all_new_whale_map5"]["pooled"] == round(dummy, 5)
    assert max(runs.record(r).oof_score or 0 for r in RECIPES) > dummy + 0.1
    states = json.loads(runs.artifact_path("E01", "states.json").read_text(encoding="utf-8"))
    for state in states["folds"]:
        assert state["inputs"] == doc["training_inputs"]["E01"][f"fold{state['fold']}"]
    assert not (comp / "outputs" / "work" / "E00").exists()
    # E04 は E01 のモデルを使い、学習し直さない
    assert set(runs.record("E04").inputs) == {f"E01/model_{k}.npz" for k in range(5)}

    with pytest.raises(FileExistsError):
        run_cv("E00", data=data)

    receipt = comp / "outputs" / "selection.json"
    selection = experiment.run_selection(receipt)
    out = experiment.run_export("F00", receipt)
    ranked = read_submission(out / "submission.csv", data.test_names, data.ids)
    margin = runs.load_array(selection.winner, "test_margin.npy")
    np.testing.assert_array_equal(ranked, experiment.final_ranking(margin, data.n_ids))


def test_cv_submission_is_verified_recorded_and_never_overwritten(
    comp: Path, data: Dataset, runs: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    path = experiment.write_cv_submission("E00")
    assert path == comp / "outputs" / "submissions" / "E00.csv"
    doc = json.loads((comp / "analysis" / "submission-E00.json").read_text(encoding="utf-8"))
    assert doc["submission_sha256"] == file_sha256(path)
    assert doc["test_margin_sha256"] == runs.record("E00").artifacts["test_margin.npy"]
    with pytest.raises(FileExistsError):
        experiment.write_cv_submission("E00")
    (comp / "outputs" / "submissions" / "E01.csv").write_text("使用中", encoding="utf-8")
    with pytest.raises(FileExistsError):
        experiment.write_cv_submission("E01")
    saved = runs.artifact_path("E02", "test_margin.npy")
    original = saved.read_bytes()
    try:
        np.save(saved, runs.load_array("E02", "test_margin.npy") * 0.5)
        with pytest.raises(ValueError):
            experiment.write_cv_submission("E02")
    finally:
        saved.write_bytes(original)
    assert not (comp / "outputs" / "submissions" / "E02.csv").exists()


def test_average_margin_rejects_values_that_cancel_out(comp: Path, data: Dataset) -> None:
    """正負の異常値は平均すると 0 になるので、fold ごとに拒否する。"""
    ev = make_evaluation(data, load_plan(comp))
    good = np.zeros((len(data.test_names), data.n_ids), dtype=np.float32)
    np.testing.assert_array_equal(experiment.average_margin([good, good], ev), good)
    high, low = good.copy(), good.copy()
    high[0, 0], low[0, 0] = 1000, -1000
    with pytest.raises(ValueError, match="範囲外"):
        experiment.average_margin([high, low], ev)


def test_export_of_mean_vector_recipe_uses_parent_models(
    comp: Path, data: Dataset, runs: RunStore
) -> None:
    bundle = load_plan(comp)
    work = comp / "outputs" / "reload"
    work.mkdir()
    for k in range(5):
        shutil.copy2(runs.artifact_path("E01", f"model_{k}.npz"), work / f"model_{k}.npz")
    ev = make_evaluation(data, bundle)
    margin, thresholds = experiment.predict_test(work, ev, bundle.recipes["E04"], bundle.common)
    np.testing.assert_allclose(margin, runs.load_array("E04", "test_margin.npy"), atol=1e-4)
    np.testing.assert_allclose(thresholds, runs.load_array("E04", "thresholds.npy"), atol=1e-4)


def test_export_refuses_different_prediction(
    comp: Path, runs: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    receipt = comp / "outputs" / "selection-swap.json"
    winner = experiment.run_selection(receipt).winner
    margin = runs.load_array(winner, "test_margin.npy")
    thresholds = runs.load_array(winner, "thresholds.npy")
    swapped = margin.copy()
    order = np.argsort(-margin, axis=1, kind="stable")
    a, b = order[0, 0], order[0, 1]
    swapped[0, a], swapped[0, b] = margin[0, b], margin[0, a]
    monkeypatch.setattr(experiment, "predict_test", lambda *_: (swapped, thresholds))
    with pytest.raises(ValueError, match="export"):
        experiment.run_export("F01", receipt)


def _never(*_: Any, **__: Any) -> Any:
    raise AssertionError("学習が始まってしまいました")


@pytest.mark.parametrize("target", ["code", "plan", "split_hash", "shared_files", "fingerprint"])
def test_training_refuses_stale_audit(
    comp: Path, data: Dataset, runs: RunStore, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    monkeypatch.setattr(experiment, "fit", _never)
    name = {"code": "src/split.py", "plan": "selection.toml"}.get(
        target, "analysis/p2-audit-r2.json"
    )
    path = comp / name
    original = path.read_bytes()
    try:
        if target == "code":
            path.write_bytes(original + b"# changed\n")
        elif target == "plan":
            path.write_bytes(original.replace(b"margin = 0.3", b"margin = 0.4"))
        else:
            doc = json.loads(original)
            if target == "fingerprint":
                doc["training_inputs"]["E00"]["fold2"]["rows"] = "0" * 64
            else:
                doc[target] = "0" * 64
            path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match="監査した"):
            run_cv("E00", attempt=f"stale_{target}", data=data)
    finally:
        path.write_bytes(original)


@pytest.mark.parametrize("damage", ["rows", "nan", "order", "threshold", "inner", "new_whale"])
def test_assess_rejects_damaged_oof(
    comp: Path, data: Dataset, runs: RunStore, tmp_path: Path, damage: str
) -> None:
    assess = make_assess(make_evaluation(data, load_plan(comp)))
    record = runs.record("E00")
    arrays: dict[str, np.ndarray] = {}
    for part in ("oof_rows", "oof_ids", "oof_scores", "inner_rows", "inner_ids", "inner_scores",
                 "thresholds"):  # fmt: skip
        arrays[part] = runs.load_array("E00", f"{part}.npy").copy()

    def score() -> tuple[list[float], float]:
        for name, values in arrays.items():
            np.save(tmp_path / f"{name}.npy", values)
        folds, pooled = assess(lambda n: tmp_path / n, record)
        return list(folds), pooled

    assert score() == (record.fold_scores, record.oof_score)
    if damage == "rows":
        arrays["oof_rows"][[0, 1]] = arrays["oof_rows"][[1, 0]]
    elif damage == "nan":
        arrays["oof_scores"][0, 4] = np.nan
    elif damage == "order":
        arrays["oof_scores"][0] = arrays["oof_scores"][0, ::-1]
    elif damage == "threshold":
        arrays["thresholds"][0] += 0.01
    elif damage == "inner":
        arrays["inner_scores"] -= 0.05
    else:
        arrays["oof_ids"][0, 0] = data.n_ids
    with pytest.raises(ValueError):
        score()


@pytest.mark.parametrize("name", ["E01", "E02"])
def test_trained_weights_ignore_queries(comp: Path, data: Dataset, name: str) -> None:
    """クエリの画像とラベルを壊して学習しても、重みが 1 ビットも変わらない。"""
    bundle = load_plan(comp)
    recipe, fold = bundle.recipes[name], make_evaluation(data, bundle).folds[0]
    asked = np.concatenate([fold.inner, fold.query])
    images, label = np.array(data.train), data.label.copy()
    images[asked] = 255 - images[asked]
    label[asked] = data.n_ids
    states: list[dict[str, torch.Tensor]] = []
    for pixels, lab in ((data.train, data.label), (images, label)):
        model, _ = fit(
            prepare_fold(lab, fold, recipe), pixels, comp, recipe, bundle.common, data.n_ids, 0,
            max_steps=3,
        )  # fmt: skip
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
    assert all(torch.equal(v, states[1][k]) for k, v in states[0].items())


@pytest.mark.parametrize("damage", ["missing", "extra", "nan"])
def test_pretrained_weights_are_checked(comp: Path, tmp_path: Path, damage: str) -> None:
    bundle = load_plan(comp)
    state = load_file(comp / "data" / "weights" / f"{BACKBONE}.safetensors")
    encoder = experiment.build_pretrained(comp, bundle.recipes["E00"], bundle.common)[0].encoder
    key = next(k for k in state if k.endswith("conv1.weight"))
    if damage == "missing":
        del state[key]
    elif damage == "extra":
        state["layer9.weight"] = torch.zeros(1)
    else:
        state[key][0] = float("nan")
    save_file(state, tmp_path / "w.safetensors")
    with pytest.raises(ValueError):
        load_pretrained(encoder, tmp_path / "w.safetensors")


def test_plan_rejects_parent_with_other_loss(comp: Path, tmp_path: Path) -> None:
    text = (comp / "selection.toml").read_text(encoding="utf-8")
    (tmp_path / "selection.toml").write_text(
        text.replace('parent = "E01"', 'parent = "E00"'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="親は"):
        load_plan(tmp_path)
    with pytest.raises(ValueError, match="arcface"):
        replace(load_plan(comp).recipes["E00"], use_new_whale=True)
