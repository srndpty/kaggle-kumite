"""公開済み run の追加監査（P3〜P8 レビュー対応）。再学習も run の書き換えもしない。

公開時の検査は、未来独立性検査で観測した予測用の行列と、実際に予測へ使った行列を照合していなかった。
保存済みの成果物だけから、起点ごとに次を確かめる。

1. 学習行列: 証跡に封印された観測ハッシュと、学習時に記録したハッシュ（states.json）が一致する
2. 予測: 保存したモデル（統計量は履歴から再計算）で予測し直し、予測に渡した行列のハッシュが封印された
   観測と一致し、生予測が保存済みの oof_raw.npy / test_raw.npy と完全に一致する
3. MLP・LightGBM のモデルのファイルが、今の `validate_model_file` を通る

    uv run python competitions/028-web-traffic-time-series-forecasting/src/audit_inputs.py \
        --runs P01 P02 --write p8-inputs-mlp    # 保存した集計の照合は --audit
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

import numpy as np
from data import COMPETITION_DIR
from experiment import (
    SOURCE_FILES,
    Dataset,
    PlanBundle,
    load_dataset,
    load_plan,
    model_validator,
)
from models import (
    MODEL_SUFFIX,
    RecipeConfig,
    check_used_inputs,
    load_fitted,
    make_factory,
    model_file_name,
    validate_model_file,
)
from split import build_origins, forecast_origin, forecast_test_origin

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

PLAN_OF = {
    **dict.fromkeys(("E00", "E01", "E02", "E04", "E05"), "selection.toml"),
    **dict.fromkeys(("P00", "P01", "P02"), "selection-p6.toml"),
}
PREFIX = "competitions/028-web-traffic-time-series-forecasting"
CODE_FILES = tuple(
    f"{PREFIX}/{n}" for n in (*SOURCE_FILES, *sorted(set(PLAN_OF.values())), "src/audit_inputs.py")
)


def sealed_observations(store: RunStore, run_id: str) -> dict[str, dict[str, str]]:
    """公開時の証跡に封印された、未来独立性検査の起点ごとの観測ハッシュ。"""
    path = store.artifact_path(run_id, "cv_evidence.json")
    checks = json.loads(path.read_text(encoding="utf-8"))["assurance"]["checks"]
    (found,) = [c for c in checks if c["name"] == "feature_future_independence"]
    if found["status"] != "passed":
        raise ValueError(f"{run_id}: 未来独立性検査が合格していません")
    return {o["origin"]: o["observed"] for o in found["details"]["origins"]}


def audit_run(
    store: RunStore, run_id: str, recipe: RecipeConfig, bundle: PlanBundle, data: Dataset
) -> dict[str, object]:
    sealed = sealed_observations(store, run_id)
    states = json.loads(store.artifact_path(run_id, "states.json").read_text(encoding="utf-8"))
    oof, test = (store.load_array(run_id, n) for n in ("oof_raw.npy", "test_raw.npy"))
    n = len(data.series.pages)
    out: dict[str, object] = {}
    for k, origin in enumerate((*build_origins(), forecast_test_origin())):
        saved = test if origin.name == "test" else oof[(k + 1) * n : (k + 2) * n]
        if recipe.model_kind in MODEL_SUFFIX:
            path = store.artifact_path(run_id, model_file_name(recipe.model_kind, origin.name))
            validate_model_file(path, model_validator(recipe, bundle.common).settings)
            pred, fitted = forecast_origin(
                data.series, origin, lambda h, path=path: load_fitted(path, h, recipe)
            )
        else:
            pred, fitted = forecast_origin(data.series, origin, make_factory(recipe, bundle.common))
        if not np.array_equal(pred.astype(np.float32), saved):
            raise ValueError(f"{run_id} {origin.name}: 再予測が保存済みの生予測と一致しません")
        replayed = {**fitted.fingerprint(), "prediction": array_sha256(pred)}
        recorded = states["origins"][origin.name]["fingerprint"]
        changed = [
            name for name in recorded.keys() & replayed.keys() if recorded[name] != replayed[name]
        ]
        if changed:
            raise ValueError(f"{run_id} {origin.name}: 記録と再予測の状態が違います: {changed}")
        # 学習行列は学習時の記録、予測の行列と生予測は再予測で実際に使ったもの
        used = {**recorded, **replayed}
        if origin.name != "test":
            check_used_inputs(recipe.model_kind, origin.name, sealed, used)
        out[origin.name] = {
            key: used[key] for key in ("predict_x", "prediction") if key in used
        } | {"raw_prediction_identical": True}
        print(f"[{run_id}] {origin.name}: OK", flush=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, choices=sorted(PLAN_OF))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", metavar="ANALYSIS_ID")
    group.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    store = RunStore(COMPETITION_DIR)

    def compute() -> dict[str, object]:
        data = load_dataset()
        out: dict[str, object] = {}
        for run in args.runs:
            bundle = load_plan(COMPETITION_DIR, PLAN_OF[run])
            out[run] = audit_run(store, run, bundle.recipes[run], bundle, data)
        return out

    analysis_id = args.write or args.audit
    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "028",
        "input_runs": {r: dict(store.record(r).artifacts) for r in args.runs},
        "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES},
        "parameters": {"runs": list(args.runs)},
        "external_outputs": {},
    }
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if args.write:
        if path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {path}")
        write_analysis_bundle(path, AnalysisManifest(**contract, results=compute()))
        print(f"written: {path}")
        return 0
    report = audit_analysis_bundle(
        path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=lambda _m: compute(),
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"audited: {path} level={report.level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
