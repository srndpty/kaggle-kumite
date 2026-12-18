"""#064 読み取り専用エラー分析・paired bootstrap（`AnalysisManifest` + `analysis_reproduced`）。

- 勝者 ID は検証済み `final_selection.json` から導出する（CLI での任意 `--winner` 指定は不可）。
- 既存分析バンドルの上書きは拒否する（更新・再監査は別 `--analysis-id` で記録する）。
- 単一クラス（陽性 0 件等）のスライスは `NaN` ではなく `null` + `"reason": "single_class"` とし、
  全 JSON 書出で `allow_nan=False` を強制する。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from experiment import make_assess_oof
from final_selection import FINAL_SELECTION_FILE, verify_final_selection
from folds import N_SPLITS, SPLIT_SEED, make_patient_folds
from inputs import COMPETITION_DIR, COMPETITION_SLUG, DATA_DIR, load_verified_tables
from metric import compute_metrics, paired_group_bootstrap_pf1_diff

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.quality_gates import CV_EVIDENCE
from kumite.runs import RunStore

ALL_RUNS: tuple[str, ...] = ("E00", "E01", "E02", "E03", "E04", "P6A", "P6B")
BASE_RUN = "E00"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42

ANALYSIS_CODE_FILES: tuple[str, ...] = (
    "competitions/064-rsna-breast-cancer-detection/src/analyze.py",
    "competitions/064-rsna-breast-cancer-detection/src/experiment.py",
    "competitions/064-rsna-breast-cancer-detection/src/final_selection.py",
    "competitions/064-rsna-breast-cancer-detection/src/folds.py",
    "competitions/064-rsna-breast-cancer-detection/src/inputs.py",
    "competitions/064-rsna-breast-cancer-detection/src/metric.py",
)

TRACKED_RUN_ARTIFACTS: tuple[str, ...] = (
    "oof_image.npy",
    "raw_oof_breast.npy",
    "oof_breast.npy",
    "metrics.json",
    CV_EVIDENCE,
)


def _slice_metrics(
    df: pd.DataFrame, col: str, y: np.ndarray, pred_raw: np.ndarray, pred_final: np.ndarray
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for val, grp in df.groupby(col, dropna=False):
        idx = grp.index.to_numpy()
        out[str(val)] = {
            "n_breasts": len(idx),
            "n_positives": int(y[idx].sum()),
            "raw": compute_metrics(y[idx], pred_raw[idx]).to_dict(),
            "final": compute_metrics(y[idx], pred_final[idx]).to_dict(),
        }
    return out


def compute_error_analysis(
    cv_store: RunStore,
    *,
    breast_meta: pd.DataFrame,
    winner_id: str,
    data_hash: str,
    split_hash: str,
    final_selection_dict: dict[str, object],
    e01_has_inner_oof_table: bool,
) -> dict[str, object]:
    """全候補の OOF 再計算・paired bootstrap・勝者スライス誤差分析を実行する。"""
    y = breast_meta["cancer"].to_numpy(dtype=np.int64)
    groups = breast_meta["patient_id"].to_numpy()
    base_final = np.asarray(cv_store.load_array(BASE_RUN, "oof_breast.npy"), dtype=np.float64)

    summary: dict[str, object] = {}
    comparisons: dict[str, object] = {}
    for rid in ALL_RUNS:
        raw_b = np.asarray(cv_store.load_array(rid, "raw_oof_breast.npy"), dtype=np.float64)
        fin_b = np.asarray(cv_store.load_array(rid, "oof_breast.npy"), dtype=np.float64)
        m_doc = json.loads(cv_store.artifact_path(rid, "metrics.json").read_text(encoding="utf-8"))
        summary[rid] = {
            "raw_pooled": compute_metrics(y, raw_b).to_dict(),
            "final_pooled": compute_metrics(y, fin_b).to_dict(),
            "fold_scores": [float(v) for v in m_doc["fold_scores"]],
        }
        if rid != BASE_RUN:
            comparisons[f"{rid}_vs_{BASE_RUN}"] = paired_group_bootstrap_pf1_diff(
                groups,
                y,
                base_final,
                fin_b,
                n_resamples=BOOTSTRAP_RESAMPLES,
                seed=BOOTSTRAP_SEED,
            )

    w_raw = np.asarray(cv_store.load_array(winner_id, "raw_oof_breast.npy"), dtype=np.float64)
    w_fin = np.asarray(cv_store.load_array(winner_id, "oof_breast.npy"), dtype=np.float64)

    return {
        "data_hash": data_hash,
        "split_hash": split_hash,
        "base": BASE_RUN,
        "winner": winner_id,
        "final_selection": final_selection_dict,
        "assurance_scope": {
            "main_cv_metrics_and_bootstraps": "analysis_reproduced_from_saved_oof",
            "image_to_breast_aggregation": "reconstructed_and_verified_exact",
            "e01_inner_oof_threshold_recomputation": (
                "verified_from_saved_inner_oof_csv"
                if e01_has_inner_oof_table
                else "not_recomputable_legacy_inner_oof_csv_absent_threshold_application_only"
            ),
            "late_submission_external_eval": "pending_on_kaggle_not_included",
        },
        "runs": summary,
        "paired_group_bootstrap": comparisons,
        "winner_slices": {
            "site_id": _slice_metrics(breast_meta, "site_id", y, w_raw, w_fin),
            "machine_id": _slice_metrics(breast_meta, "machine_id", y, w_raw, w_fin),
            "implant": _slice_metrics(breast_meta, "implant", y, w_raw, w_fin),
            "n_views": _slice_metrics(breast_meta, "n_views", y, w_raw, w_fin),
        },
    }


def _collect_input_runs(cv_store: RunStore) -> dict[str, dict[str, str]]:
    input_runs: dict[str, dict[str, str]] = {}
    for rid in ALL_RUNS:
        hashes: dict[str, str] = {}
        for art in TRACKED_RUN_ARTIFACTS:
            hashes[art] = file_sha256(cv_store.artifact_path(rid, art))
        input_runs[rid] = hashes
    return input_runs


def main() -> None:
    parser = argparse.ArgumentParser(description="#064 エラー分析マニフェスト生成・検証 CLI")
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--analysis-id", default="error_analysis_v2")
    parser.add_argument(
        "--final-selection", type=Path, default=COMPETITION_DIR / FINAL_SELECTION_FILE
    )
    args = parser.parse_args()

    tables = load_verified_tables(DATA_DIR)
    train_df = tables.train
    _, fold_ids, split_hash = make_patient_folds(train_df, n_splits=N_SPLITS, seed=SPLIT_SEED)
    assess = make_assess_oof(tables, fold_ids)
    cv_store = RunStore(COMPETITION_DIR)

    decision = verify_final_selection(
        cv_store=cv_store,
        assess=assess,
        receipt_path=args.final_selection,
        root=COMPETITION_DIR,
    )
    winner_id = decision.final_winner

    breast_meta = (
        train_df.groupby("prediction_id", sort=True)
        .agg(
            patient_id=("patient_id", "first"),
            cancer=("cancer", "first"),
            site_id=("site_id", "first"),
            machine_id=("machine_id", "first"),
            implant=("implant", "first"),
            n_views=("image_id", "count"),
        )
        .reset_index()
    )

    e01_rec = cv_store.record("E01")
    e01_has_inner = all(
        f"threshold/fold_{f}_inner_oof.csv" in e01_rec.artifacts for f in range(N_SPLITS)
    )

    input_runs = _collect_input_runs(cv_store)
    code_hashes = {rel: file_sha256(REPO_ROOT / rel) for rel in ANALYSIS_CODE_FILES}
    final_sel_sha = file_sha256(args.final_selection)
    params: dict[str, object] = {
        "final_selection_sha256": final_sel_sha,
        "winner_id": winner_id,
        "adopted_phase": decision.adopted_phase,
        "p6_selection_mode": decision.p6_selection_mode,
        "base": BASE_RUN,
        "runs": list(ALL_RUNS),
        "data_hash": tables.data_hash,
        "split_hash": split_hash,
        "n_resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "e01_has_inner_oof_table": e01_has_inner,
    }
    input_contract: AnalysisInputContract = {
        "analysis_id": args.analysis_id,
        "competition_id": COMPETITION_SLUG,
        "input_runs": input_runs,
        "code_files": code_hashes,
        "parameters": params,
        "external_outputs": {},
    }
    out_path = COMPETITION_DIR / "analysis" / f"{args.analysis_id}.json"

    def _compute() -> dict[str, object]:
        return compute_error_analysis(
            cv_store,
            breast_meta=breast_meta,
            winner_id=winner_id,
            data_hash=tables.data_hash,
            split_hash=split_hash,
            final_selection_dict=decision.to_receipt_dict(),
            e01_has_inner_oof_table=e01_has_inner,
        )

    if args.action == "write":
        if out_path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {out_path}")
        results = _compute()
        # 非標準 NaN/Inf が混入していないことを書出前に検証
        json.dumps(results, allow_nan=False)
        manifest = AnalysisManifest(
            analysis_id=args.analysis_id,
            competition_id=COMPETITION_SLUG,
            input_runs=input_runs,
            code_files=code_hashes,
            parameters=params,
            results=results,
            external_outputs={},
        )
        write_analysis_bundle(out_path, manifest)
        print(f"written: {out_path}")
    else:
        report = audit_analysis_bundle(
            out_path,
            cv_store=cv_store,
            repo_root=REPO_ROOT,
            expected_inputs=input_contract,
            recompute=lambda _: _compute(),
            require_level="analysis_reproduced",
        )
        print(
            json.dumps(
                {
                    "analysis_id": args.analysis_id,
                    "level": report.level,
                    "unverified_aspects": report.unverified_aspects,
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
