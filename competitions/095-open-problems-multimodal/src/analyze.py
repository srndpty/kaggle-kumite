"""#095 の読み取り専用定量分析（AnalysisManifest 生成・再検証）。"""

from __future__ import annotations

import argparse
import json

import numpy as np
from artifacts import CITE_OOF, MULTI_BASIS, MULTI_OOF_Z
from cache import CACHE_DIR, load_cache
from experiment import (
    COMPETITION_ID,
    PLANS,
    REPO,
    ROOT,
    make_assessor,
    receipt_file,
    selection_plan,
)
from folds import combined_split_hash, make_donor_splits, make_multi_eval_mask
from inputs import DATA, W_CITE, W_MULTI, audit_input, sparse_shape
from metric import (
    aggregate_modality_scores,
    row_pearson_dense,
    row_pearson_low_rank,
    row_pearson_low_rank_masked,
)

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_selection
from kumite.runs import RunStore

ANALYSIS_CODE_FILES = (
    "competitions/095-open-problems-multimodal/src/analyze.py",
    "competitions/095-open-problems-multimodal/src/metric.py",
    "competitions/095-open-problems-multimodal/src/folds.py",
)


def _group_means(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in sorted(set(str(v) for v in labels)):
        mask = labels.astype(str) == key
        out[key] = float(np.mean(values[mask]))
    return out


def compute_error_analysis(
    cv_store: RunStore,
    winner_id: str,
    *,
    cite_y: np.ndarray,
    cite_donors: np.ndarray,
    cite_days: np.ndarray,
    cite_cell_types: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_y,
    multi_donors: np.ndarray,
    multi_days: np.ndarray,
    multi_cell_types: np.ndarray,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_eval_mask: np.ndarray,
) -> dict[str, object]:
    """選定勝者の保存 OOF からモダリティ別・ドナー別・日付別・細胞型別の Pearson 相関を集計する。"""
    cite_oof = np.load(cv_store.artifact_path(winner_id, CITE_OOF))
    multi_oof_z = np.load(cv_store.artifact_path(winner_id, MULTI_OOF_Z))
    with np.load(cv_store.artifact_path(winner_id, MULTI_BASIS)) as b:
        components = b["components"]
        means = b["means"]

    cite_corrs = row_pearson_dense(cite_y, cite_oof)
    n_multi_rows, _ = sparse_shape(multi_y)
    multi_corrs = np.empty(n_multi_rows, dtype=np.float64)
    multi_full_corrs = np.empty(n_multi_rows, dtype=np.float64)
    for fold, (_, val_idx) in enumerate(multi_splits):
        multi_corrs[val_idx] = row_pearson_low_rank_masked(
            multi_y[val_idx],
            multi_oof_z[val_idx],
            components[fold],
            means[fold],
            multi_eval_mask[val_idx],
        )
        multi_full_corrs[val_idx] = row_pearson_low_rank(
            multi_y[val_idx], multi_oof_z[val_idx], components[fold], means[fold]
        )
    scores = aggregate_modality_scores(
        cite_corrs,
        cite_splits,
        multi_corrs,
        multi_splits,
        multi_full_corrs=multi_full_corrs,
        w_cite=W_CITE,
        w_multi=W_MULTI,
    )
    return {
        "winner_id": winner_id,
        "combined_oof": scores.combined_oof,
        "cite_oof": scores.cite_oof,
        "multi_oof_masked3512": scores.multi_oof,
        "multi_oof_full": scores.multi_full_oof,
        "cite_by_donor": _group_means(cite_corrs, cite_donors),
        "cite_by_day": _group_means(cite_corrs, cite_days),
        "cite_by_cell_type": _group_means(cite_corrs, cite_cell_types),
        "multi_by_donor": _group_means(multi_corrs, multi_donors),
        "multi_by_day": _group_means(multi_corrs, multi_days),
        "multi_by_cell_type": _group_means(multi_corrs, multi_cell_types),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="#095 分析マニフェスト生成・検証 CLI")
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--analysis-id", default="error_analysis_v1")
    parser.add_argument("--phase", default="p4", choices=sorted(PLANS))
    args = parser.parse_args()

    manifest = audit_input(DATA)
    cached = load_cache(manifest, cache_dir=CACHE_DIR, read_only=True)
    cite_splits = make_donor_splits(cached.cite_donors)
    multi_splits = make_donor_splits(cached.multi_donors)
    cite_y = cached.load_cite_train_y()
    multi_y = cached.load_multi_train_y()
    n_multi_tr, n_multi_t = sparse_shape(multi_y)
    multi_eval_mask = make_multi_eval_mask(n_multi_tr, n_multi_t)
    split_hash = combined_split_hash(
        cached.cite_donors, cite_splits, cached.multi_donors, multi_splits, multi_eval_mask
    )
    assess = make_assessor(
        cite_y=cite_y,
        cite_splits=cite_splits,
        multi_y=multi_y,
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    cv_store = RunStore(ROOT)
    selected = verify_selection(
        cv_store, selection_plan(args.phase), receipt_file(args.phase), assess
    )
    winner_id = selected.winner

    run_hashes = cv_store.input_hashes(winner_id, CITE_OOF, MULTI_OOF_Z, MULTI_BASIS)
    input_runs = {
        winner_id: {k.split("/", 1)[1]: v for k, v in run_hashes.items()},
    }
    code_hashes = {rel: file_sha256(REPO / rel) for rel in ANALYSIS_CODE_FILES}
    params: dict[str, object] = {
        "phase": args.phase,
        "winner_id": winner_id,
        "data_hash": manifest.data_hash,
        "split_hash": split_hash,
    }
    input_contract: AnalysisInputContract = {
        "analysis_id": args.analysis_id,
        "competition_id": COMPETITION_ID,
        "input_runs": input_runs,
        "code_files": code_hashes,
        "parameters": params,
        "external_outputs": {},
    }
    out_path = ROOT / "analysis" / f"{args.analysis_id}.json"

    def _compute() -> dict[str, object]:
        return compute_error_analysis(
            cv_store,
            winner_id,
            cite_y=cite_y,
            cite_donors=cached.cite_donors,
            cite_days=cached.cite_days,
            cite_cell_types=cached.cite_cell_types,
            cite_splits=cite_splits,
            multi_y=multi_y,
            multi_donors=cached.multi_donors,
            multi_days=cached.multi_days,
            multi_cell_types=cached.multi_cell_types,
            multi_splits=multi_splits,
            multi_eval_mask=multi_eval_mask,
        )

    if args.action == "write":
        if out_path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {out_path}")
        results = _compute()
        analysis_manifest = AnalysisManifest(
            analysis_id=args.analysis_id,
            competition_id=COMPETITION_ID,
            input_runs=input_runs,
            code_files=code_hashes,
            parameters=params,
            results=results,
            external_outputs={},
        )
        write_analysis_bundle(out_path, analysis_manifest)
        print(f"written: {out_path}")
    else:
        report = audit_analysis_bundle(
            out_path,
            cv_store=cv_store,
            repo_root=REPO,
            external_root=ROOT / "outputs",
            expected_inputs=input_contract,
            recompute=lambda _: _compute(),
            require_level="analysis_reproduced",
        )
        print(json.dumps({"analysis_id": args.analysis_id, "level": report.level}, indent=2))


if __name__ == "__main__":
    main()
