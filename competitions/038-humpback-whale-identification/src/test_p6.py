"""P6 の差し替え部分の単体テストと、合成データでの通し。"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import audit
import experiment
import numpy as np
import p6
import pytest
from data import Dataset
from experiment import make_evaluation, run_cv
from models import CommonConfig, FoldInputs, total_steps
from pipeline import id_scores

from kumite.runs import RunStore


def _images(n: int = 6) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (n, 4, 8, 3), dtype=np.uint8)


def test_mirrored_flips_left_and_right_only_after_n() -> None:
    images = _images()
    original = images.copy()
    got = p6.mirrored(images)[np.array([1, 7, 6, 5])]
    np.testing.assert_array_equal(got[0], original[1])
    np.testing.assert_array_equal(got[1], original[1][:, ::-1])
    np.testing.assert_array_equal(got[2], original[0][:, ::-1])
    np.testing.assert_array_equal(got[3], original[5])
    np.testing.assert_array_equal(images, original)


def test_double_ids_keeps_updates_and_separates_labels(comp: Path) -> None:
    common = experiment.load_plan(comp).common
    inputs = FoldInputs(np.array([3, 5, 9]), np.array([0, 2, 1]), np.empty(0, np.int64))
    out = p6.double_ids(inputs, 10, 4)
    assert out.rows.tolist() == [3, 5, 9, 13, 15, 19]
    assert out.label.tolist() == [0, 2, 1, 4, 6, 5]
    for n in (3, 11_757):
        half = replace(common, epochs=15)
        assert total_steps(2 * n, half) == total_steps(n, replace(common, epochs=30))


def test_joined_similarity_is_the_mean_of_both_directions() -> None:
    rng = np.random.default_rng(1)

    def unit(n: int) -> np.ndarray:
        x = rng.normal(size=(n, 5)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    q, qf, g, gf = unit(3), unit(3), unit(4), unit(4)
    label, root2 = np.arange(4), np.float32(np.sqrt(2))
    joined = id_scores(np.c_[q, qf] / root2, np.c_[g, gf] / root2, label, 4, "mean")
    np.testing.assert_allclose(joined, (q @ g.T + qf @ gf.T) / 2, atol=1e-6)


def test_recipe_rejects_training_options_with_parent() -> None:
    good = p6.P6Recipe("X", "", "", "arcface", aggregate="mean", parent="E01")
    for bad in ({"flip_ids": True}, {"margin": 0.5}, {"aggregate": "max"}, {"hflip": True}):
        with pytest.raises(ValueError):
            replace(good, **bad)


def test_fit_applies_only_the_declared_change(monkeypatch: pytest.MonkeyPatch, comp: Path) -> None:
    seen: list[tuple[FoldInputs, CommonConfig, int]] = []

    def spy(inputs: FoldInputs, _images: object, _root: object, _recipe: object,
            common: CommonConfig, n_ids: int, *_: object) -> tuple[None, dict[str, object]]:  # fmt: skip
        seen.append((inputs, common, n_ids))
        return None, {}

    monkeypatch.setattr(p6, "fit", spy)
    common = experiment.load_plan(comp).common
    inputs = FoldInputs(np.arange(4), np.arange(4), np.empty(0, np.int64))
    plain = p6.P6Recipe("X", "", "", "arcface", aggregate="mean")
    for recipe in (plain, replace(plain, flip_ids=True), replace(plain, margin=0.5)):
        p6.fit_p6(inputs, _images(), comp, recipe, common, 4, 0)
    assert seen[0] == (inputs, common, 4)
    assert (len(seen[1][0].rows), seen[1][2]) == (8, 8)
    assert seen[1][1] == replace(common, epochs=common.epochs // 2)
    assert seen[2] == (inputs, replace(common, margin=0.5), 4)


def test_entry_restores_even_after_error() -> None:
    before = (experiment.load_plan, experiment.fit, experiment.predict_fold,
              experiment.SOURCE_FILES, audit.load_plan)  # fmt: skip
    with pytest.raises(RuntimeError), p6.entry():
        assert experiment.fit is p6.fit_p6
        raise RuntimeError
    assert before == (experiment.load_plan, experiment.fit, experiment.predict_fold,
                      experiment.SOURCE_FILES, audit.load_plan)  # fmt: skip


def test_p6_end_to_end(comp: Path, data: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """P4 の親 → 監査 → P6 の学習 → 選定 → export。P00 は E04 と一致し、P4 のコードは変わらない。"""
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    shutil.copy2(experiment.CODE_DIR / "src" / "p6.py", comp / "src" / "p6.py")
    text = (experiment.CODE_DIR / p6.P6_PLAN).read_text(encoding="utf-8")
    head, _, _ = text.partition("[recipes.P04]")  # 合成データの計画には E03 が無い
    head = head.replace('"P05", "P04", ', "")
    (comp / p6.P6_PLAN).write_text(head, encoding="utf-8")
    audit.run_audit(data)
    for name in ("E01", "E04"):
        run_cv(name, data=data)
    store = RunStore(comp)
    names = ("P00", "P03", "P01", "P02")
    with p6.entry():
        with pytest.raises(FileNotFoundError, match="監査記録"):
            run_cv("P00", plan_file=p6.P6_PLAN, data=data)
        audit.run_audit(data, p6.P6_PLAN)
        for name in names:
            run_cv(name, plan_file=p6.P6_PLAN, data=data)
        receipt = comp / "outputs" / "selection-p6.json"
        winner = experiment.run_selection(receipt, plan_file=p6.P6_PLAN).winner
        experiment.run_export("F06", receipt, plan_file=p6.P6_PLAN)
        # 反転を使うレシピも、保存したモデルから同じ点数を作り直せる
        bundle = p6.load_p6_plan(comp)
        work = comp / "outputs" / "reload-p6"
        work.mkdir()
        for k in range(5):
            shutil.copy2(store.artifact_path("P01", f"model_{k}.npz"), work / f"model_{k}.npz")
        margin, _ = experiment.predict_test(
            work, make_evaluation(data, bundle), bundle.recipes["P02"], bundle.common
        )
    assert winner in names
    np.testing.assert_allclose(margin, store.load_array("P02", "test_margin.npy"), atol=1e-4)
    for name in ("oof_ids.npy", "oof_scores.npy", "test_margin.npy"):
        np.testing.assert_array_equal(store.load_array("P00", name), store.load_array("E04", name))
    assert not np.array_equal(
        store.load_array("P01", "oof_scores.npy"), store.load_array("P02", "oof_scores.npy")
    )
    states = json.loads(store.artifact_path("P01", "states.json").read_text(encoding="utf-8"))
    base = json.loads(store.artifact_path("E01", "states.json").read_text(encoding="utf-8"))
    assert [s["steps"] for s in states["folds"]] == [s["steps"] for s in base["folds"]]
