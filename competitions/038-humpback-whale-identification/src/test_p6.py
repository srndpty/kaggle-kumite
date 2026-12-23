"""P6 の差し替え部分の単体テストと、合成データでの通し。"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import audit
import experiment
import late
import numpy as np
import p6
import posthoc
import pytest
from data import Dataset
from experiment import make_evaluation, run_cv
from models import CommonConfig, Embedder, FoldInputs, total_steps
from pipeline import Embed, check_query_row_local, id_scores, prepare_fold
from split import Fold

from kumite.quality_gates import verify_selection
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


def test_joined_mean_is_not_the_mean_of_normalized_directions() -> None:
    """ギャラリーが 2 枚以上なら、つないだ平均ベクトルとの類似度は次の式になる。

    (q・m + qf・mf) / (√2 √(|m|² + |mf|²))。m と mf は、向きごとの正規化しない平均。
    """
    root2 = np.sqrt(2)
    x, y = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    # 元の向きは 2 枚が直交し、反転は 2 枚とも同じ → 反転の平均ベクトルのほうが長い
    g, gf = np.stack([x, y]), np.stack([x, x])
    q, qf = x[None], x[None]

    def both(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (np.c_[a, b] / root2).astype(np.float32)

    got = float(id_scores(both(q, qf), both(g, gf), np.zeros(2, np.int64), 1, "mean")[0, 0])
    m, mf = g.mean(axis=0), gf.mean(axis=0)
    joint = (q[0] @ m + qf[0] @ mf) / (root2 * np.sqrt(m @ m + mf @ mf))
    separate = (q[0] @ m / np.linalg.norm(m) + qf[0] @ mf / np.linalg.norm(mf)) / 2
    assert got == pytest.approx(joint, abs=1e-6) == pytest.approx(0.866025, abs=1e-6)
    assert separate == pytest.approx(0.853553, abs=1e-6)


def _fold() -> tuple[np.ndarray, Fold]:
    label = np.array([0, 0, 0, 1, 1, 1, 2, 2])  # 個体 0・1 と new_whale（2）
    return label, Fold(np.array([0, 3, 6]), np.array([1, 4]), np.array([2, 5, 7]), 2)


def _flip_setup(comp: Path) -> tuple[p6.P6Recipe, CommonConfig]:
    recipe = p6.P6Recipe("X", "", "", "arcface", aggregate="mean", flip_ids=True)
    return recipe, experiment.load_plan(comp).common


def test_effective_state_describes_the_doubled_inputs(comp: Path) -> None:
    label, fold = _fold()
    recipe, common = _flip_setup(comp)
    flipped = p6.effective_state(label, [fold], recipe, common)["fold0"]
    plain = p6.effective_state(label, [fold], replace(recipe, flip_ids=False), common)["fold0"]
    assert (plain["images"], plain["n_ids"], plain["epochs"]) == (2, 2, common.epochs)
    assert (flipped["images"], flipped["n_ids"], flipped["epochs"]) == (4, 4, common.epochs // 2)
    assert flipped["steps"] == plain["steps"] and flipped["rows"] != plain["rows"]


@pytest.mark.parametrize("query", [1, 2])  # 内側・外側のクエリ
@pytest.mark.parametrize("side", ["元", "反転"])
def test_effective_inputs_reject_a_query(comp: Path, query: int, side: str) -> None:
    label, fold = _fold()
    recipe, common = _flip_setup(comp)
    inputs, _, _ = p6.training_setup(prepare_fold(label, fold, recipe), 8, recipe, common, 2)
    p6.check_effective_inputs(label, fold, recipe, inputs)
    rows = inputs.rows.copy()
    rows[0 if side == "元" else 2] = query + (0 if side == "元" else 8)
    with pytest.raises(ValueError, match="内側か外側"):
        p6.check_effective_inputs(label, fold, recipe, replace(inputs, rows=rows))


def test_effective_inputs_reject_wrong_labels_and_missing_flips(comp: Path) -> None:
    label, fold = _fold()
    recipe, common = _flip_setup(comp)
    base = prepare_fold(label, fold, recipe)
    inputs, _, _ = p6.training_setup(base, 8, recipe, common, 2)
    same_id = replace(inputs, label=np.r_[base.label, base.label])  # 反転を同じ個体にしている
    with pytest.raises(ValueError, match="学習ラベル"):
        p6.check_effective_inputs(label, fold, recipe, same_id)
    part = replace(inputs, rows=inputs.rows[:3], label=inputs.label[:3])
    with pytest.raises(ValueError, match="一致しません"):
        p6.check_effective_inputs(label, fold, recipe, part)
    with pytest.raises(ValueError, match="反転を使わない"):
        p6.check_effective_inputs(label, fold, replace(recipe, flip_ids=False), inputs)


def test_effective_state_detects_dependence_on_query_labels(comp: Path) -> None:
    label, fold = _fold()
    recipe, common = _flip_setup(comp)
    seen: list[int] = []

    def leaky(*args: Any) -> tuple[FoldInputs, CommonConfig, int]:
        inputs, used, n_ids = p6.training_setup(*args)
        seen.append(1)  # 2 回目以降（ラベルを壊した後）だけ、更新回数が変わる
        return inputs, replace(used, epochs=used.epochs + 50 * (len(seen) > 1)), n_ids

    with pytest.raises(ValueError, match="依存しています"):
        p6.effective_state(label, [fold], recipe, common, leaky)


def test_locality_check_covers_the_flipped_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def clean(_model: object, images: np.ndarray, rows: np.ndarray) -> np.ndarray:
        x = np.asarray(images[rows], np.float32)[:, :, :4].reshape(len(rows), -1)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def leaky(model: Embedder, images: np.ndarray, rows: np.ndarray) -> np.ndarray:
        out = original(model, images, rows)
        return out - out.mean(axis=0) * 0.1  # 反転も使う経路だけが、同時に処理する行に依存する

    model, images, rows = cast(Embedder, None), _images(8), np.arange(8)
    original = p6.embed_both
    monkeypatch.setattr(p6, "embed", clean)
    monkeypatch.setattr(p6, "check_query_row_local", partial(_local, clean))
    found = p6.check_query_row_local_p6(model, images, rows)
    assert found["both_directions"]
    monkeypatch.setattr(p6, "embed_both", leaky)
    with pytest.raises(ValueError, match="依存しています"):
        p6.check_query_row_local_p6(model, images, rows)


def _local(
    plain: Embed,
    model: Embedder,
    images: np.ndarray,
    rows: np.ndarray,
    embedder: Embed | None = None,
) -> dict[str, object]:
    return check_query_row_local(model, images, rows, embedder or plain)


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
        return None, {"steps": 1}

    monkeypatch.setattr(p6, "fit", spy)
    common = experiment.load_plan(comp).common

    def audited(_root: Path, recipe: p6.P6Recipe, _fold: int) -> dict[str, object]:
        return p6.setup_state(*p6.training_setup(inputs, 6, recipe, common, 4))

    monkeypatch.setattr(p6, "audited_setup", audited)
    inputs = FoldInputs(np.arange(4), np.arange(4), np.empty(0, np.int64))
    plain = p6.P6Recipe("X", "", "", "arcface", aggregate="mean")
    for recipe in (plain, replace(plain, flip_ids=True), replace(plain, margin=0.5)):
        p6.fit_p6(inputs, _images(), comp, recipe, common, 4, common.seed)
    assert seen[0] == (inputs, common, 4)
    assert (len(seen[1][0].rows), seen[1][2]) == (8, 8)
    assert seen[1][1] == replace(common, epochs=common.epochs // 2)
    assert seen[2] == (inputs, replace(common, margin=0.5), 4)


def test_entry_restores_even_after_error() -> None:
    before = (experiment.load_plan, experiment.fit, experiment.predict_fold,
              experiment.SOURCE_FILES, audit.load_plan,
              experiment.check_train_state_validation_independent,
              audit.check_train_state_validation_independent,
              experiment.check_query_row_local)  # fmt: skip
    with pytest.raises(RuntimeError), p6.entry():
        assert experiment.fit is p6.fit_p6
        raise RuntimeError
    assert before == (experiment.load_plan, experiment.fit, experiment.predict_fold,
                      experiment.SOURCE_FILES, audit.load_plan,
                      experiment.check_train_state_validation_independent,
                      audit.check_train_state_validation_independent,
                      experiment.check_query_row_local)  # fmt: skip


def _reject_unaudited_training_inputs(
    comp: Path, data: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """監査は正しいまま、学習の経路だけで変換が変わると、学習を始める前に止まること。"""
    original = p6.training_setup  # 監査側は定義時の関数を使うので、差し替えは学習側だけに効く

    def reordered(*args: Any) -> tuple[FoldInputs, CommonConfig, int]:
        inputs, common, n_ids = original(*args)
        return replace(inputs, rows=inputs.rows[::-1], label=inputs.label[::-1]), common, n_ids

    def same_id(*args: Any) -> tuple[FoldInputs, CommonConfig, int]:
        inputs, common, n_ids = original(*args)
        return replace(inputs, label=inputs.label % (n_ids // 2)), common, n_ids

    def longer(*args: Any) -> tuple[FoldInputs, CommonConfig, int]:
        inputs, common, n_ids = original(*args)
        return inputs, replace(common, epochs=2 * common.epochs), n_ids

    def never(*_: object, **__: object) -> None:
        raise AssertionError("照合より先に学習が始まりました")

    for change in (reordered, same_id, longer):
        with monkeypatch.context() as patch:
            patch.setattr(p6, "training_setup", change)
            patch.setattr(p6, "fit", never)
            with pytest.raises(ValueError, match="監査した指紋と一致しません"):
                run_cv("P01", plan_file=p6.P6_PLAN, data=data)
    assert "P01" not in {r.run_id for r in RunStore(comp).records()}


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
        _reject_unaudited_training_inputs(comp, data, monkeypatch)
        for name in names:
            run_cv(name, plan_file=p6.P6_PLAN, data=data)
        receipt = comp / "outputs" / "selection-p6.json"
        selected = experiment.run_selection(receipt, plan_file=p6.P6_PLAN)
        winner = selected.winner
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

    # 監査した「反転後の入力」が、学習で実際に使った入力の記録と一致する
    doc = json.loads((comp / bundle.audit_file).read_text(encoding="utf-8"))["training_inputs"]
    used = {f"fold{s['fold']}": s["effective_inputs"] for s in states["folds"]}
    assert doc["P01"]["effective"] == used == doc["P02"]["effective"]
    assert doc["P02"]["trained_by"] == "P01" and doc["P00"]["effective"] != used

    ev = make_evaluation(data, bundle)
    report = cast(dict[str, Any], posthoc.compute(store, ev, bundle))
    assert report["training"]["P01"]["fold0"] == used["fold0"]
    assert set(report["query_row_locality_both_directions"]) == {
        f"{n}/fold{k}" for n in ("P02", "P03") for k in range(5)
    }

    # export の来歴: 正しい選定なら通り、選定・親モデル・点数の出所のどれを取り違えても止まる
    selection = verify_selection(
        store, bundle.to_selection_plan(), receipt, experiment.make_assess(ev)
    )
    assert "submission.csv" in late.check_export(comp, "F06", selection, bundle, ev)
    with pytest.raises(ValueError, match="verify_selection"):
        late.check_export(comp, "F06", replace(selection, scores={}), bundle, ev)
