"""#029 の実験入口の端から端までのテスト（合成データ、一時ディレクトリ）。

本番と同じ `run_cv` → `run_selection` → `run_export` を、小さい設定の計画で通す。原本データと本番の
実験ログ（experiments.jsonl）は使わない。異常対照として、学習後に成果物を差し替えると export が
ハッシュ照合で止まることも確かめる。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import experiment
import numpy as np
import polars as pl
import pytest
from data import Dataset, combined_hash, to_breaths
from test_comp029 import synthetic_frame

from kumite.runs import RunStore

COMP_DIR = Path(__file__).resolve().parents[1]

SMOKE_PLAN = """
split_version = "breath-rc-strat5-s42-v1"
metric = "masked_mae"
higher_is_better = false
score_basis = "pooled"
tolerance = 0.0
candidates = ["E00", "E03", "E05"]

[common]
seed = 42
fit_rule = "smoke"

[common.lgb_params]
learning_rate = 0.3
num_boost_round = 5
early_stopping_rounds = 2
num_leaves = 7
min_data_in_leaf = 20
num_threads = 2
deterministic = true
force_row_wise = true

[common.rnn_params]
hidden = 8
layers = 1
dropout = 0.0
epochs = 2
batch_size = 32
lr = 0.01
weight_decay = 0.0
warmup_share = 0.3
grad_clip = 5.0

[recipes.E00]
description = "smoke lgb"
changed_one_thing = "なし"
model_kind = "lgb"

[recipes.E03]
description = "smoke rnn"
changed_one_thing = "モデル"
model_kind = "rnn"
train_rows = "insp"

[recipes.E05]
description = "smoke snap"
changed_one_thing = "後処理"
model_kind = "snap"
postprocess = "snap"
parent_rule = "best_pooled:E00,E03"

[recipes.P01]
description = "smoke rnn の P6 の変更（one-hot・Mixup・差分の多タスク損失）"
changed_one_thing = "P6 の着眼点"
model_kind = "rnn"
train_rows = "insp"
rc_onehot = true
mixup_prob = 0.5
aux_diff = 2

[recipes.P04]
description = "smoke P 制御の照合"
changed_one_thing = "後処理"
model_kind = "snap"
postprocess = "pmatch_snap"
parent_rule = "best_pooled:P01"
"""

SMOKE_P6_PLAN = SMOKE_PLAN.replace(
    'candidates = ["E00", "E03", "E05"]', 'candidates = ["P01", "P04"]'
)


def synthetic_dataset() -> Dataset:
    frame, pressure = synthetic_frame(n_breaths=90, seed=1)
    test_frame, _ = synthetic_frame(n_breaths=27, seed=2)
    # test の id と breath_id は train と重ならないようにずらす
    test_frame = test_frame.with_columns(
        (pl.col("id") + 1_000_000).alias("id"), (pl.col("breath_id") + 1).alias("breath_id")
    )
    test = to_breaths(test_frame)
    hashes = {"train.csv": "a" * 64, "test.csv": "b" * 64, "sample_submission.csv": "c" * 64}
    return Dataset(
        train=to_breaths(frame),
        pressure=pressure,
        test=test,
        sample_ids=test.ids.reshape(-1),
        file_hashes=hashes,
        data_hash=combined_hash(hashes),
    )


@pytest.fixture
def smoke_comp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Dataset]:
    comp = tmp_path / "029-smoke"
    (comp / "src").mkdir(parents=True)
    shutil.copy(COMP_DIR / "quality-gates.toml", comp / "quality-gates.toml")
    for path in (COMP_DIR / "src").glob("*.py"):
        shutil.copy(path, comp / "src" / path.name)
    (comp / "smoke.toml").write_text(SMOKE_PLAN, encoding="utf-8")
    (comp / "smoke_p6.toml").write_text(SMOKE_P6_PLAN, encoding="utf-8")
    data = synthetic_dataset()
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    monkeypatch.setattr(experiment, "load_dataset", lambda: data)
    return comp, data


def test_cv_select_export_end_to_end(smoke_comp: tuple[Path, Dataset]) -> None:
    comp, data = smoke_comp
    for name in ("E00", "E03", "E05"):
        experiment.run_cv(name, plan_file="smoke.toml", dataset=data)
    store = RunStore(comp)
    snap = store.record("E05")
    parent = snap.params["parent"]
    assert parent in ("E00", "E03")
    # E05 は親の生予測をそのまま使い、丸めた値だけが違う
    assert np.array_equal(
        store.load_array("E05", "oof_raw.npy"), store.load_array(str(parent), "oof_raw.npy")
    )
    states = json.loads(store.artifact_path("E05", "fold_states.json").read_text(encoding="utf-8"))
    assert states["postprocess"]["order"].startswith("fold 平均")

    receipt = comp / "outputs" / "selection.json"
    sel = experiment.run_selection(receipt, plan_file="smoke.toml")
    out = experiment.run_export("F00", receipt, plan_file="smoke.toml")
    meta = json.loads((out / "export_meta.json").read_text(encoding="utf-8"))
    assert meta["winner"] == sel.winner
    assert meta["raw_parity_max_abs"] <= 1e-6
    evidence = json.loads((out / "export_evidence.json").read_text(encoding="utf-8"))
    (check,) = [
        c for c in evidence["assurance"]["checks"] if c["name"] == "export_selected_prediction"
    ]
    assert check["status"] == "passed" and check["details"]["max_abs_diff"] == 0.0
    assert (
        check["subject_hashes"]["selected_test_pred"]
        == RunStore(comp).record(sel.winner).artifacts["test_pred.npy"]
    )


def test_export_rejects_final_prediction_unlike_selected_run(
    smoke_comp: tuple[Path, Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    """異常対照: 丸めの境界をまたいで 1 要素だけ格子 1 つ分ずれた最終予測は、生予測の一致や
    再読込との一致（どちらも同じ export 経路）では見逃すが、選定 run の test_pred.npy との照合で止まる。"""
    comp, data = smoke_comp
    for name in ("E00", "E03", "E05"):
        experiment.run_cv(name, plan_file="smoke.toml", dataset=data)
    receipt = comp / "outputs" / "selection.json"
    experiment.run_selection(receipt, plan_file="smoke.toml")
    original = experiment.finalize_test

    def shifted(
        raw: np.ndarray, ds: Dataset, postprocess: str
    ) -> tuple[np.ndarray, dict[str, object]]:
        out, info = original(raw, ds, postprocess)
        out = out.copy()
        out[0, 0] += 0.0703021454512
        return out, info

    monkeypatch.setattr(experiment, "finalize_test", shifted)
    with pytest.raises(ValueError, match=r"test_pred\.npy と一致しません"):
        experiment.run_export("F00", receipt, plan_file="smoke.toml")


def test_export_rejects_tampered_fold_model(smoke_comp: tuple[Path, Dataset]) -> None:
    """異常対照: 公開後に fold モデルを差し替えると、export がハッシュ照合で止まる。"""
    comp, data = smoke_comp
    for name in ("E00", "E03", "E05"):
        experiment.run_cv(name, plan_file="smoke.toml", dataset=data)
    receipt = comp / "outputs" / "selection.json"
    sel = experiment.run_selection(receipt, plan_file="smoke.toml")
    store = RunStore(comp)
    model_run = str(store.record(sel.winner).params.get("parent") or sel.winner)
    kind = experiment.recipe_of(model_run, experiment.load_plan(comp, "smoke.toml")).model_kind
    target = store.runs_dir / model_run / experiment.model_file_name(kind, 0)
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="ハッシュがログと一致しません"):
        experiment.run_export("F00", receipt, plan_file="smoke.toml")


def test_p6_recipes_end_to_end(smoke_comp: tuple[Path, Dataset]) -> None:
    """P6 の変更（one-hot の 23 列・Mixup・多タスク損失・P 制御の照合）も同じ入口で export まで通る。"""
    comp, data = smoke_comp
    for name in ("P01", "P04"):
        experiment.run_cv(name, plan_file="smoke_p6.toml", dataset=data)
    store = RunStore(comp)
    states = json.loads(store.artifact_path("P04", "fold_states.json").read_text(encoding="utf-8"))
    assert states["postprocess"]["postprocess"] == "pmatch_snap"
    assert all("pmatch" in f for f in states["postprocess"]["folds"])
    receipt = comp / "outputs" / "selection-p6.json"
    sel = experiment.run_selection(receipt, plan_file="smoke_p6.toml")
    out = experiment.run_export("F01", receipt, plan_file="smoke_p6.toml")
    meta = json.loads((out / "export_meta.json").read_text(encoding="utf-8"))
    assert meta["winner"] == sel.winner
    assert meta["model_run"] == "P01"
    # 異常対照: one-hot（23 列）のモデルを数値の R・C（19 列）の検証器にかけると落ちる
    model_path = store.artifact_path("P01", experiment.model_file_name("rnn", 0))
    experiment.model_validator("rnn", rc_onehot=True)(model_path)
    rnn = experiment.load_fold_model("rnn", model_path)
    assert isinstance(rnn, experiment.RnnFold)
    assert rnn.arch["n_outputs"] == 3  # pressure と差分 1〜2（aux_diff = 2）
    assert store.record("P01").params["recipe"]["mixup_prob"] == 0.5
    with pytest.raises(ValueError, match="特徴量の数 23 が 19"):
        experiment.model_validator("rnn", rc_onehot=False)(model_path)


def test_plan_rejects_unknown_recipe_key(smoke_comp: tuple[Path, Dataset]) -> None:
    """異常対照: 計画のレシピに未知のキー（綴りの誤りなど）があれば、黙って無視せずに止まる。"""
    comp, _ = smoke_comp
    (comp / "typo.toml").write_text(
        SMOKE_PLAN.replace("rc_onehot = true", "rc_one_hot = true"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="未知のキー"):
        experiment.load_plan(comp, "typo.toml")
