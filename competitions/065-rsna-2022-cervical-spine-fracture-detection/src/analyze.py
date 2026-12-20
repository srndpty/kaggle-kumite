"""#065 読み取り専用の比較・エラー分析（`AnalysisManifest`、`analysis_reproduced` で再検証）。

- 入力は公開済み CV run の `oof.npy`・`raw_oof_logits.npy`・`fold_metrics.json`・`cv_evidence.json` と
  最終採用記録（`outputs/final_selection.json`）。勝者は最終採用記録から導出する。
- 全 run を E00 と、P6 候補を P4 勝者と、症例単位 paired bootstrap で比較する。
- 勝者のスライス分析: 骨折椎体数・bbox 注釈の有無・ファイル番号順と Z 順の関係（正順/反転/非単調）。
- 既存の分析バンドルは上書きしない（更新・再監査は別 `--analysis-id`）。
  v2 は条件群別に AUC を定義できたターゲットと、全群共通ターゲットの macro AUC を追加した。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from cache import RegisteredShardCache
from experiment import resolve_recipe
from export import load_cache
from final_selection import FINAL_SELECTION_REL, default_assess, final_decision
from folds import build_study_folds
from inputs import (
    COMPETITION_DIR,
    COMPETITION_SLUG,
    P4_SELECTION_CANDIDATES,
    P6_SELECTION_CANDIDATES,
    TARGET_COLUMNS,
    load_verified_tables,
)
from metric import evaluate_predictions, paired_study_bootstrap_diff, sigmoid_stable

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

ALL_RUNS: tuple[str, ...] = (*P4_SELECTION_CANDIDATES, *P6_SELECTION_CANDIDATES)
BASE_RUN = "E00"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
TRACKED_RUN_ARTIFACTS: tuple[str, ...] = (
    "oof.npy",
    "raw_oof_logits.npy",
    "fold_metrics.json",
    CV_EVIDENCE,
)
_REL = "competitions/065-rsna-2022-cervical-spine-fracture-detection"
ANALYSIS_CODE_FILES: tuple[str, ...] = tuple(
    f"{_REL}/src/{name}"
    for name in (
        "analyze.py",
        "experiment.py",
        "final_selection.py",
        "folds.py",
        "inputs.py",
        "metric.py",
        "cache.py",
    )
)


def _boot(y: np.ndarray, base: np.ndarray, other: np.ndarray) -> dict[str, float]:
    diff = paired_study_bootstrap_diff(
        y, base, other, n_bootstrap=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    return {
        "point": diff.point,
        "ci95_low": diff.low,
        "ci95_high": diff.high,
        "share_negative": diff.share_negative,
    }


def _slice_report(y: np.ndarray, prob: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    """条件群別の指標。群ごとに AUC を定義できたターゲットが異なるため、全群で共通に定義できた
    ターゲットだけの macro AUC（``common_target_macro_auc``）を併記する。"""
    groups: dict[str, dict[str, Any]] = {}
    for value in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == value)
        summary = evaluate_predictions(y[idx], prob[idx]).to_dict()
        per_target = cast(dict[str, float | None], summary["per_target_auc"])
        defined = [c for c in TARGET_COLUMNS if per_target[c] is not None]
        groups[str(value)] = {
            "n_studies": len(idx),
            "patient_overall_positive": int(y[idx, 0].sum()),
            "positive_rate_per_target": {
                c: float(y[idx, j].mean()) for j, c in enumerate(TARGET_COLUMNS)
            },
            "auc_defined_targets": defined,
            "n_auc_defined_targets": len(defined),
            "per_target_auc": per_target,
            **{k: summary[k] for k in ("weighted_logloss", "macro_auc", "overall_brier")},
        }
    # AUC を 1 つも定義できない群（全例陰性・1 症例など）は共通集合の計算から外し、値は null にする
    comparable = [g for g in groups.values() if g["n_auc_defined_targets"] > 0]
    common = [c for c in TARGET_COLUMNS if all(c in g["auc_defined_targets"] for g in comparable)]
    for g in groups.values():
        aucs = [cast(float, g["per_target_auc"][c]) for c in common] if g in comparable else []
        g["common_target_macro_auc"] = float(np.mean(aucs)) if aucs else None
    return {
        "common_auc_targets": common,
        "comparison_note": (
            "群間で陽性率・ターゲット構成が異なるため、LogLoss の差は群の構成差を含む。"
            "macro_auc は群ごとに定義できたターゲットの平均で、群間比較には common_target_macro_auc を使う"
        ),
        "groups": groups,
    }


def slice_order_labels(cache: RegisteredShardCache, study_ids: list[str]) -> np.ndarray:
    """派生キャッシュの `meta.json` からファイル番号順と Z 順の関係を症例順に返す。"""
    from dataset import build_tar_offset_index

    shard_paths, index = build_tar_offset_index(cache.files_dir, cache.num_shards)
    labels: list[str] = []
    for sid in study_ids:
        shard, offset, size = index[f"{sid}/meta.json"]
        with shard_paths[shard].open("rb") as fh:
            fh.seek(offset)
            meta = cast(dict[str, Any], json.loads(fh.read(size)))
        labels.append(str(meta["file_order_relation"]))
    return np.asarray(labels)


def compute_analysis(
    store: RunStore,
    *,
    y: np.ndarray,
    n_fractured: np.ndarray,
    has_bbox: np.ndarray,
    order_relation: np.ndarray,
    final: Mapping[str, object],
) -> dict[str, object]:
    """全 run の OOF 再計算・paired bootstrap・勝者スライス分析。"""
    oofs = {rid: np.asarray(store.load_array(rid, "oof.npy"), np.float64) for rid in ALL_RUNS}
    runs: dict[str, object] = {}
    for rid in ALL_RUNS:
        metrics = json.loads(
            store.artifact_path(rid, "fold_metrics.json").read_text(encoding="utf-8")
        )
        raw = np.asarray(store.load_array(rid, "raw_oof_logits.npy"), np.float64)
        runs[rid] = {
            "pooled": evaluate_predictions(y, oofs[rid]).to_dict(),
            "pooled_sigmoid_raw": evaluate_predictions(y, sigmoid_stable(raw)).to_dict(),
            "fold_weighted_logloss": [float(v) for v in metrics["fold_weighted_logloss"]],
        }
    p4_winner = str(final["p4_winner"])
    comparisons: dict[str, object] = {
        f"{rid}_vs_{BASE_RUN}": _boot(y, oofs[BASE_RUN], oofs[rid])
        for rid in ALL_RUNS
        if rid != BASE_RUN
    }
    for rid in P6_SELECTION_CANDIDATES:
        comparisons[f"{rid}_vs_{p4_winner}"] = _boot(y, oofs[p4_winner], oofs[rid])
    winner = str(final["final_winner"])
    w = oofs[winner]
    return {
        "base": BASE_RUN,
        "winner": winner,
        "final_selection": dict(final),
        "assurance_scope": {
            "cv_metrics_and_bootstraps": "analysis_reproduced_from_saved_oof",
            "late_submission_external_eval": "recorded_separately_not_used_for_selection",
        },
        "runs": runs,
        "paired_study_bootstrap": comparisons,
        "winner_slices": {
            "n_fractured_vertebrae": _slice_report(y, w, np.minimum(n_fractured, 3)),
            "has_bbox_annotation": _slice_report(y, w, has_bbox.astype(np.int64)),
            "file_order_relation": _slice_report(y, w, order_relation),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--analysis-id", default="p7_analysis_v2")
    args = parser.parse_args()

    store = RunStore(COMPETITION_DIR)
    assess = default_assess(store)
    decision = final_decision(store, assess)
    final = decision.to_dict()
    tables = load_verified_tables()
    _, _, split_hash = build_study_folds(tables.train)
    train = tables.train
    study_ids = train["StudyInstanceUID"].astype(str).tolist()
    y = train[list(TARGET_COLUMNS)].to_numpy(dtype=np.float64)
    n_fractured = train[list(TARGET_COLUMNS[1:])].sum(axis=1).to_numpy(dtype=np.int64)
    bbox_ids = set(tables.bounding_boxes["StudyInstanceUID"].astype(str))
    has_bbox = np.asarray([sid in bbox_ids for sid in study_ids])
    cache = load_cache(resolve_recipe(BASE_RUN))
    order_relation = slice_order_labels(cache, study_ids)

    input_runs = {
        rid: {art: file_sha256(store.artifact_path(rid, art)) for art in TRACKED_RUN_ARTIFACTS}
        for rid in ALL_RUNS
    }
    code_hashes = {rel: file_sha256(REPO_ROOT / rel) for rel in ANALYSIS_CODE_FILES}
    params: dict[str, object] = {
        "final_selection_sha256": file_sha256(COMPETITION_DIR / FINAL_SELECTION_REL),
        "winner_id": decision.final_winner,
        "runs": list(ALL_RUNS),
        "base": BASE_RUN,
        "data_hash": tables.data_hash,
        "split_hash": split_hash,
        "cache_manifest_sha256": str(cache.receipt["manifest_sha256"]),
        "n_resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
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

    def compute() -> dict[str, object]:
        return compute_analysis(
            store,
            y=y,
            n_fractured=n_fractured,
            has_bbox=has_bbox,
            order_relation=order_relation,
            final=final,
        )

    if args.action == "write":
        if out_path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {out_path}")
        results = compute()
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
    else:
        report = audit_analysis_bundle(
            out_path,
            cv_store=store,
            repo_root=REPO_ROOT,
            expected_inputs=contract,
            recompute=lambda _: compute(),
            require_level="analysis_reproduced",
        )
        print(json.dumps({"level": report.level, "unverified": report.unverified_aspects}))


if __name__ == "__main__":
    main()
