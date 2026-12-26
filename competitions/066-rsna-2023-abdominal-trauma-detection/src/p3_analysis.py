"""P3 の定数ベースラインの対照を、run ではなく分析として記録する。

`E00`（加重出現割合）に対する比較対照は「定数の作り方」を変えただけで、モデル選定の
候補ではない。Quality Gate v3 では公開 run が全て事前固定の選定候補である必要があるため、
対照を run にすると候補一覧が診断値で膨らむ。そこで対照は `AnalysisManifest` に残す。

対照はいずれも **各 fold の学習患者だけ**から定数を作る（`src/baseline.py` と同じ経路）。
P1 に載せた 0.88151 / 0.81152 / 0.62699 は train 全体で測った学習内診断値なので、
CV の基準値はここで測り直す。

**Late Submission 由来の情報は使わない**（隠しテストの陽性率は診断専用）。

実行（リポジトリの根で）:
- 作成: `uv run python competitions/066-.../src/p3_analysis.py write`
- 検証: `uv run python competitions/066-.../src/p3_analysis.py verify`
"""

import argparse
import json
from typing import Any

import numpy as np
from baseline import METRIC, build_oof, fold_constants
from data import COMPETITION_DIR, COMPETITION_SLUG, load_labels
from folds import N_SPLITS, SPLIT_VERSION
from inputs import REPO_ROOT
from metric import trauma_score
from split_report import load_fold_ids, verify_split

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ANALYSIS_ID = "p3_constant_baselines_v1"
BASE_RUN = "E00"
TRACKED_RUN_ARTIFACTS = ("oof.csv", "fold_constants.json")
ANALYSIS_CODE_FILES = (
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/baseline.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/p3_analysis.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/metric.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/folds.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/targets.py",
)

PRIORS = ("uniform", "raw", "weighted")


def measure(prior: str) -> dict[str, Any]:
    """1 つの定数の作り方について、fold 別と pooled を測る。"""
    labels = load_labels()
    fold_ids = load_fold_ids()
    oof = build_oof(labels, fold_ids, prior=prior)
    scored = trauma_score(labels, oof)
    fold_scores = [
        trauma_score(labels.loc[fold_ids == fold], oof.loc[fold_ids == fold]).score
        for fold in range(N_SPLITS)
    ]
    return {
        "prior": prior,
        "pooled": scored.score,
        "group_losses": scored.group_losses,
        "any_injury_loss": scored.any_injury_loss,
        "fold_scores": fold_scores,
        "fold_mean": float(np.mean(fold_scores)),
        "fold_constants": fold_constants(labels, fold_ids, prior=prior),
    }


def compute_analysis(store: RunStore) -> dict[str, object]:
    """対照を測り、公開 run と突き合わせる。"""
    results = {prior: measure(prior) for prior in PRIORS}
    published = store.record(BASE_RUN)
    if abs(results["weighted"]["pooled"] - published.oof_score) > 1e-12:
        raise ValueError(
            f"公開 run {BASE_RUN} の pooled {published.oof_score} と"
            f"分析の weighted {results['weighted']['pooled']} が一致しません"
        )
    weighted = results["weighted"]["pooled"]
    return {
        "metric": METRIC,
        "greater_is_better": False,
        "published_run": {"run_id": BASE_RUN, "pooled": published.oof_score},
        "results": results,
        "improvement_over_uniform": results["uniform"]["pooled"] - weighted,
        "improvement_over_raw": results["raw"]["pooled"] - weighted,
        "note": (
            "いずれも各 fold の学習患者だけから定数を作る。"
            "Late Submission 由来の情報（隠しテストの陽性率）は使っていない。"
            "fold スコアの単純平均は pooled と一致しない（sample weight の分母が違うため）。"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--analysis-id", default=ANALYSIS_ID)
    args = parser.parse_args()

    split_record = verify_split()
    store = RunStore(COMPETITION_DIR)

    input_runs = {
        BASE_RUN: {
            artifact: file_sha256(store.artifact_path(BASE_RUN, artifact))
            for artifact in TRACKED_RUN_ARTIFACTS
        }
    }
    code_hashes = {rel: file_sha256(REPO_ROOT / rel) for rel in ANALYSIS_CODE_FILES}
    params: dict[str, object] = {
        "priors": list(PRIORS),
        "split_version": SPLIT_VERSION,
        "split_hash": str(split_record["split_hash"]),
        "data_hash": str(split_record["data_hash"]),
        "assignment_hash": str(split_record["assignment_hash"]),
        "n_splits": N_SPLITS,
    }
    contract: AnalysisInputContract = {
        "analysis_id": args.analysis_id,
        "competition_id": COMPETITION_SLUG,
        "input_runs": input_runs,
        "code_files": code_hashes,
        "parameters": params,
        "external_outputs": {},
    }
    out_path = COMPETITION_DIR / "analysis" / f"{args.analysis_id}.json"

    if args.action == "write":
        if out_path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {out_path}")
        results = compute_analysis(store)
        json.dumps(results, allow_nan=False)
        write_analysis_bundle(
            out_path,
            AnalysisManifest(
                analysis_id=args.analysis_id,
                competition_id=COMPETITION_SLUG,
                input_runs=input_runs,
                code_files=code_hashes,
                parameters=params,
                results=results,
            ),
        )
        print(f"written: {out_path}")
        for prior in PRIORS:
            row = cast_results(results)[prior]
            print(f"  {prior:>9}: pooled={row['pooled']:.6f} fold_mean={row['fold_mean']:.6f}")
    else:
        report = audit_analysis_bundle(
            out_path,
            cv_store=store,
            repo_root=REPO_ROOT,
            expected_inputs=contract,
            recompute=lambda _: compute_analysis(store),
            require_level="analysis_reproduced",
        )
        print(json.dumps({"level": report.level, "unverified": report.unverified_aspects}))


def cast_results(results: dict[str, object]) -> dict[str, dict[str, Any]]:
    """表示用に `results` を取り出す（型注釈のためだけの薄い関数）。"""
    inner = results["results"]
    assert isinstance(inner, dict)
    return {str(key): value for key, value in inner.items()}


if __name__ == "__main__":
    main()
