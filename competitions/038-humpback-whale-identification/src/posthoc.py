"""P6 の公開済み run を、強めた監査で調べ直す（読み取り専用。学習も run の変更もしない）。

学習時の監査は、反転を加える前の入力だけを記録し、行ごとの独立は元の向きの推論だけで確かめていた。
保存済みの証跡と保存モデルから、次の 2 点を後から確かめる。

- 学習に渡した入力: 各 run が記録した「反転を加える前の入力の指紋」と更新回数が、正本の分割から
  作り直したものと一致する。反転を加えた後の入力は、そこから同じ関数で組み立てて検査する
- 推論: 反転も使う P02・P03 の保存モデルで、両方の向きの推論が他のクエリに依存しない

    uv run python .../src/posthoc.py --write p6-inputs
    ... --audit p6-inputs
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

import experiment
import p6
from analyze import write_or_audit
from data import load_dataset
from experiment import CHECK_ROWS, Evaluation, make_evaluation, model_name
from models import load_model
from pipeline import fingerprint, prepare_fold

from kumite.runs import RunStore


def check_recorded_inputs(
    store: RunStore, ev: Evaluation, bundle: p6.P6Bundle, name: str
) -> dict[str, object]:
    """name（学習した run）の記録が、正本から作り直した学習入力と一致すること。"""
    recipe = {**bundle.earlier, **bundle.recipes}[name]
    label = ev.data.label
    states = json.loads(store.artifact_path(name, "states.json").read_text(encoding="utf-8"))
    effective = p6.effective_state(label, ev.folds, recipe, bundle.common)
    for k, (fold, state) in enumerate(zip(ev.folds, states["folds"], strict=True)):
        if state["inputs"] != fingerprint(prepare_fold(label, fold, recipe)):
            raise ValueError(f"{name} fold {k}: 記録した学習入力が正本と一致しません")
        if state["steps"] != effective[f"fold{k}"]["steps"]:
            raise ValueError(f"{name} fold {k}: 更新回数が、反転後の入力から計算した値と違います")
    return {"flip_ids": p6.flips(recipe), **effective}


def compute(store: RunStore, ev: Evaluation, bundle: p6.P6Bundle) -> dict[str, object]:
    parents = {n: bundle.trained(r).name for n, r in bundle.recipes.items()}
    locality: dict[str, object] = {}
    for name, recipe in bundle.recipes.items():
        if not recipe.aggregate.endswith(p6.FLIP):
            continue
        for k, fold in enumerate(ev.folds):
            path = store.artifact_path(parents[name], model_name(k))
            model = load_model(path, bundle.common.backbone, bundle.common.embedding, False)
            found = p6.check_query_row_local_p6(model, ev.data.train, fold.query[:CHECK_ROWS])
            # GPU の誤差は実行ごとに変わりうるので、値ではなく「上限 1e-4 に収まったこと」を残す
            locality[f"{name}/fold{k}"] = {"rows": found["rows"], "passed": True}
    return {
        "trained_by": parents,
        "training": {
            name: check_recorded_inputs(store, ev, bundle, name)
            for name in sorted(set(parents.values()))
        },
        "query_row_locality_both_directions": locality,
        "limit": "反転後の入力は、学習時に記録した指紋ではなく、記録済みの反転前の入力と更新回数からの再構成",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#038 P6 の事後監査")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="ANALYSIS_ID")
    action.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    root = experiment.COMPETITION_DIR
    bundle = p6.load_p6_plan(root)
    ev, store = make_evaluation(load_dataset(root), bundle), RunStore(root)
    trained = {bundle.trained(r).name for r in bundle.recipes.values()}
    models = [model_name(k) for k in range(len(ev.folds))]
    write_or_audit(
        args.write or args.audit,
        ev,
        store,
        sorted(trained | set(bundle.recipes)),
        {"check_rows": CHECK_ROWS},
        lambda: compute(store, ev, bundle),
        audit=bool(args.audit),
        extra_artifacts={name: ("states.json", *models) for name in trained},
        extra_code=("p6.py", "posthoc.py"),
        config_files=(p6.P6_PLAN, bundle.audit_file),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
