"""#028 の実験入口の端から端までのテスト（合成データ、一時ディレクトリ）。

本番と同じ `run_cv` → `run_selection` → `run_export` を小さい計画で通す。原本データと本番の実験ログは
使わない。
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import experiment
import models
import numpy as np
import pytest
import torch
from data import SubmissionKey, read_submission
from experiment import Dataset
from mlp import MlpEnsemble, Net, n_page_inputs
from test_comp028 import synthetic_key, synthetic_series

from kumite.runs import RunStore

Observed = dict[str, dict[str, str]]
COMP_DIR = Path(__file__).resolve().parents[1]

PLAN = """
split_version = "origin-recent4x64-season2016-v1"
metric = "smape"
higher_is_better = false
score_basis = "pooled"
tolerance = {tolerance}
candidates = [{candidates}]

[common]
seed = 42
sample_rate = 0.5
fit_rule = "smoke"

[common.lgb_params]
learning_rate = 0.3
num_boost_round = 5
early_stopping_rounds = 2
num_leaves = 7
min_data_in_leaf = 5
num_threads = 2
deterministic = true
force_row_wise = true

[common.mlp_params]
hidden = 16
dropout = 0.1
epochs = 2
batch_size = 32
lr = 0.003
weight_decay = 0.0
n_seeds = 2

[recipes.E00]
description = "median"
changed_one_thing = "なし"
model_kind = "median"

[recipes.E03]
description = "round"
changed_one_thing = "丸め"
model_kind = "post"
postprocess = "round"
parent = "E00"

[recipes.E04]
description = "lgb"
changed_one_thing = "モデル"
model_kind = "lgb"

[recipes.E06]
description = "mlp"
changed_one_thing = "モデル"
model_kind = "mlp"
loss = "clipped_l1"

[recipes.E07]
description = "blend"
changed_one_thing = "平均"
model_kind = "post"
postprocess = "round"
parent = "E04"
blend_with = "E06"
"""


def plan_text(first: str, tolerance: float = 200.0) -> str:
    """first が先頭の候補の計画。許容差が大きいと、先頭の候補が必ず勝つ。"""
    names = [first, *(n for n in ("E00", "E03", "E04", "E06", "E07") if n != first)]
    return PLAN.format(tolerance=tolerance, candidates=", ".join(f'"{n}"' for n in names))


@pytest.fixture
def smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Dataset]:
    comp = tmp_path / "028-smoke"
    (comp / "src").mkdir(parents=True)
    for name in experiment.SOURCE_FILES:
        shutil.copy(COMP_DIR / name, comp / name)
    # 先頭の候補を勝たせ、モデルを持つ export と、2 モデルの平均の export の経路を通す
    (comp / "lgb.toml").write_text(plan_text("E04"), encoding="utf-8")
    (comp / "blend.toml").write_text(plan_text("E07"), encoding="utf-8")
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    series = synthetic_series()
    key: SubmissionKey = synthetic_key(series.pages)
    return comp, Dataset(series, key, "ab" * 32)


def run_all(data: Dataset, plan_file: str = "lgb.toml") -> None:
    for name in ("E00", "E03", "E04", "E06", "E07"):
        experiment.run_cv(name, plan_file=plan_file, dataset=data)


def test_cv_selection_export_end_to_end(smoke: tuple[Path, Dataset]) -> None:
    comp, data = smoke
    run_all(data)
    store = RunStore(comp)
    n = len(data.series.pages)
    oof = store.load_array("E03", "oof.npy")
    assert np.isnan(oof[:n]).all() and np.isfinite(oof[n:]).all()
    assert np.array_equal(oof[n:], np.rint(store.load_array("E00", "oof_raw.npy")[n:]))
    assert store.record("E03").inputs == store.input_hashes("E00", *experiment.RAW_ARTIFACTS)

    receipt = comp / "outputs" / "selection.json"
    sel = experiment.run_selection(receipt, plan_file="lgb.toml", dataset=data)
    assert sel.winner == "E04"
    out = experiment.run_export("F00", receipt, plan_file="lgb.toml", dataset=data)
    saved = read_submission(out / "submission.csv", data.key)
    assert np.array_equal(saved, store.load_array("E04", "test_pred.npy").astype(np.float64))
    evidence = json.loads((out / "export_evidence.json").read_text(encoding="utf-8"))
    passed = {c["name"] for c in evidence["assurance"]["checks"] if c["status"] == "passed"}
    assert {"export_reload", "export_selected_prediction", "inner_target_separation"} <= passed


def test_blend_export_combines_two_models(smoke: tuple[Path, Dataset]) -> None:
    comp, data = smoke
    run_all(data, "blend.toml")
    store = RunStore(comp)
    raws = [store.load_array(r, "test_raw.npy").astype(np.float64) for r in ("E04", "E06")]
    logs = [np.log1p(np.maximum(r, 0.0)) for r in raws]
    want = np.rint(np.expm1((logs[0] + logs[1]) / 2).astype(np.float32))
    assert np.array_equal(store.load_array("E07", "test_pred.npy"), want)
    receipt = comp / "outputs" / "selection.json"
    assert experiment.run_selection(receipt, plan_file="blend.toml", dataset=data).winner == "E07"
    out = experiment.run_export("F00", receipt, plan_file="blend.toml", dataset=data)
    assert {"lgb_test.txt", "mlp_test.pt"} <= {p.name for p in out.iterdir()}
    assert np.array_equal(read_submission(out / "submission.csv", data.key), want)


def edit_observed(monkeypatch: pytest.MonkeyPatch, edit: Callable[[Observed], object]) -> None:
    """不変条件の検査が返す観測だけを書き換える。"""
    original = experiment.record_invariants

    def edited(*args: object) -> Observed:
        observed = original(*args)  # type: ignore[arg-type]
        edit(observed)
        return observed

    monkeypatch.setattr(experiment, "record_invariants", edited)


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        ("E04", lambda o: o["recent3"].update(fit_x="0" * 64), "fit_x が検査したものと違います"),
        ("E04", lambda o: o["recent3"].update(predict_x="0" * 64), "predict_x が検査したものと"),
        ("E06", lambda o: o["recent3"].update(predict_x="0" * 64), "predict_x が検査したものと"),
        ("E00", lambda o: o["recent3"].update(prediction="0" * 64), "prediction が検査したものと"),
        ("E04", lambda o: o["recent3"].pop("predict_x"), "必須の組と違います"),
        ("E04", lambda o: o["recent3"].clear(), "必須の組と違います"),
        ("E04", lambda o: o.pop("season2016"), "観測がありません"),
    ],
)
def test_unchecked_inputs_are_rejected(
    smoke: tuple[Path, Dataset],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    edit: Callable[[Observed], object],
    message: str,
) -> None:
    """異常対照: 観測と実行時のハッシュが違う・観測の一部や全部が欠けると、学習が止まる。"""
    _, data = smoke
    edit_observed(monkeypatch, edit)
    with pytest.raises(ValueError, match=message):
        experiment.run_cv(name, plan_file="lgb.toml", dataset=data)


@pytest.mark.parametrize("name", ["E04", "E06"])
def test_predicting_on_other_matrix_than_checked_is_rejected(
    smoke: tuple[Path, Dataset], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """異常対照: 検査の後、予測のときだけ別の行列を渡す変種を、実際に渡した行列のハッシュで見つける。"""
    _, data = smoke
    original = models.predict_matrix

    def switch(_observed: Observed) -> None:
        monkeypatch.setattr(models, "predict_matrix", lambda *a: original(*a) + np.float32(1))

    edit_observed(monkeypatch, switch)
    with pytest.raises(ValueError, match="predict_x が検査したものと違います"):
        experiment.run_cv(name, plan_file="lgb.toml", dataset=data)


def test_missing_runtime_fingerprint_is_rejected(
    smoke: tuple[Path, Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    """異常対照: 予測器が、予測に使った行列のハッシュを返さなければ止まる。"""
    _, data = smoke
    original = models.GbdtFitted.fingerprint

    def without(self: models.GbdtFitted) -> dict[str, str]:
        return {k: v for k, v in original(self).items() if k != "predict_x"}

    monkeypatch.setattr(models.GbdtFitted, "fingerprint", without)
    with pytest.raises(ValueError, match="実行時のハッシュ predict_x がありません"):
        experiment.run_cv("E04", plan_file="lgb.toml", dataset=data)


def test_blend_checks_inputs_of_every_parent(
    smoke: tuple[Path, Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    """異常対照: 平均のレシピは、2 番目の親の入力の不一致でも止まる。"""
    _, data = smoke
    for name in ("E04", "E06"):
        experiment.run_cv(name, plan_file="blend.toml", dataset=data)
    edit_observed(monkeypatch, lambda o: o["recent0"].update(E06_predict_x="0" * 64))
    with pytest.raises(ValueError, match="predict_x が検査したものと違います"):
        experiment.run_cv("E07", plan_file="blend.toml", dataset=data)


# --- モデルのファイルの検査 ---


def saved_mlp(n_inputs: int | None = None) -> MlpEnsemble:
    torch.manual_seed(0)
    arch: dict[str, Any] = {
        "n_inputs": n_inputs or n_page_inputs(),
        "n_outputs": 62,
        "hidden": 8,
        "dropout": 0.1,
    }
    return MlpEnsemble(arch, [dict(Net(**arch).state_dict()) for _ in range(2)])


MLP_SETTINGS = {"kind": "mlp", "year_ago": True, "n_seeds": 2, "hidden": 8, "dropout": 0.1}


def test_mlp_validator_accepts_complete_model(tmp_path: Path) -> None:
    saved_mlp().save(tmp_path / "m.pt")
    assert set(models.validate_model_file(tmp_path / "m.pt", MLP_SETTINGS)) == {"m.pt"}


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda e: e.states[1].pop("head.bias"), "名前か形"),
        (lambda e: e.states[1].update(extra=torch.zeros(1)), "名前か形"),
        (lambda e: e.states[0].update({"head.weight": torch.zeros(62, 7)}), "名前か形"),
        (lambda e: e.states[0].update({"head.bias": torch.full((62,), torch.nan)}), "NaN/Inf"),
        (lambda e: e.states[0].update({"head.bias": torch.full((62,), 3e38)}), "予測の形か値"),
        (lambda e: e.states.pop(), "seed の数"),
        (lambda e: e.arch.update(hidden=16), "計画"),
        (lambda e: e.arch.pop("dropout"), "計画"),
    ],
)
def test_mlp_validator_rejects_broken_model(
    tmp_path: Path, edit: Callable[[MlpEnsemble], object], message: str
) -> None:
    ensemble = saved_mlp()
    for state in ensemble.states:
        state["head.weight"] = state["head.weight"].clone()
    if message == "予測の形か値":  # 有限な重みでも、足し合わせるとあふれる
        ensemble.states[0]["third.0.bias"] = torch.full((8,), 5.0)
        ensemble.states[0]["head.weight"] = torch.full((62, 8), 3e38)
    edit(ensemble)
    ensemble.save(tmp_path / "m.pt")
    with pytest.raises(ValueError, match=message):
        models.validate_model_file(tmp_path / "m.pt", MLP_SETTINGS)


def test_mlp_validator_rejects_other_input_width(tmp_path: Path) -> None:
    """重みと構造が互いに合っていても、入力の列数が page_matrix と違えば拒否する。"""
    saved_mlp(n_page_inputs() + 1).save(tmp_path / "m.pt")
    with pytest.raises(ValueError, match="計画"):
        models.validate_model_file(tmp_path / "m.pt", MLP_SETTINGS)


def test_export_rejects_tampered_model(smoke: tuple[Path, Dataset]) -> None:
    """異常対照: 公開後にモデルを差し替えると、export がハッシュ照合で止まる。"""
    comp, data = smoke
    run_all(data)
    receipt = comp / "outputs" / "selection.json"
    experiment.run_selection(receipt, plan_file="lgb.toml", dataset=data)
    target = RunStore(comp).runs_dir / "E04" / experiment.model_file_name("lgb", "test")
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="ハッシュがログと一致しません"):
        experiment.run_export("F00", receipt, plan_file="lgb.toml", dataset=data)


def test_plan_rejects_unknown_recipe_key(smoke: tuple[Path, Dataset]) -> None:
    comp, _ = smoke
    text = plan_text("E04", 0.0).replace('postprocess = "round"', 'post_process = "round"')
    (comp / "typo.toml").write_text(text, encoding="utf-8")
    with pytest.raises(TypeError, match="post_process"):
        experiment.load_plan(comp, "typo.toml")
