"""#097 の読み取り専用エラー分析・ペア bootstrap・Length-OOD 証跡照合（AnalysisManifest v2）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from artifacts import OOF_EVAL
from cache import CACHE_DIR, LoadedCache, load_or_build_cache
from experiment import (
    COMPETITION_ID,
    RECIPES,
    make_assessor,
)
from final_selection import FINAL_SELECTION_FILE, verify_final_selection
from folds import (
    LENGTH_OOD_SPECS,
    compute_split_hash,
    make_cluster_splits,
    make_length_ood_split,
    restrict_splits_to_eval_rows,
)
from inputs import DATA, REPO, ROOT, audit_input
from metric import (
    clipped_mae,
    compute_eval_mask,
    evaluate_oof_predictions,
    group_paired_bootstrap_diff,
)

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

ANALYSIS_CODE_FILES = (
    "competitions/097-stanford-ribonanza-rna-folding/src/analyze.py",
    "competitions/097-stanford-ribonanza-rna-folding/src/final_selection.py",
    "competitions/097-stanford-ribonanza-rna-folding/src/metric.py",
    "competitions/097-stanford-ribonanza-rna-folding/src/folds.py",
)

ALL_RUNS = ("E00", "E01", "E02", "E03", "E04", "S01", "S02")
BOOTSTRAP_PAIRS = (
    ("E00", "E01"),
    ("E00", "E02"),
    ("E02", "E03"),
    ("E03", "E04"),
    ("E04", "S01"),
    ("S01", "S02"),
    ("E00", "S02"),
)

# 検証対象の Length-OOD 診断 JSON 一覧（outputs/diagnostics/ 相対）
EXPECTED_LENGTH_OOD_DIAGNOSTICS = (
    "diagnostics/length_ood_a_E00.json",
    "diagnostics/length_ood_b_E00.json",
    "diagnostics/length_ood_b_E02.json",
    "diagnostics/length_ood_b_E03.json",
    "diagnostics/length_ood_a_E04.json",
    "diagnostics/length_ood_b_E04.json",
    "diagnostics/length_ood_b_S01.json",
    "diagnostics/length_ood_a_S02.json",
    "diagnostics/length_ood_b_S02.json",
)


def _mae_by_base(
    *,
    tokens: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for ch, probe in ((0, "DMS_MaP"), (1, "2A3_MaP")):
        probe_out: dict[str, float] = {}
        for bid, base in ((1, "A"), (2, "C"), (3, "G"), (4, "U")):
            m = eval_mask[:, :, ch] & (tokens == bid)
            if np.any(m):
                probe_out[base] = clipped_mae(y_true[:, :, ch], y_pred[:, :, ch], m)
        out[probe] = probe_out
    return out


def _mae_by_snr_band(
    *,
    snr: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_mask: np.ndarray,
) -> dict[str, float]:
    bands = (
        ("snr_1_to_2", 1.0, 2.0),
        ("snr_2_to_5", 2.0, 5.0),
        ("snr_5_to_10", 5.0, 10.0),
        ("snr_10_plus", 10.0, float("inf")),
    )
    out: dict[str, float] = {}
    for label, lo, hi in bands:
        in_band = (snr >= lo) & (snr < hi)
        m = eval_mask & in_band[:, None, :]
        if np.any(m):
            out[label] = clipped_mae(y_true, y_pred, m)
    return out


def verify_length_ood_diagnostics(
    *,
    outputs_root: Path,
    cached: LoadedCache,
    expected_data_hash: str,
    rel_paths: tuple[str, ...] = EXPECTED_LENGTH_OOD_DIAGNOSTICS,
) -> tuple[dict[str, object], dict[str, str]]:
    """Length-OOD 診断 JSON 群の正本整合性（data/cache/split index ハッシュ・値域・クラスタ構造）を厳密照合する (P2-1)。

    注: 診断 JSON は検証予測配列を保存していないため、この検証は保存済み診断 JSON の整合性・ハッシュ照合
    （diagnostic_json_verified）であり、予測配列からの再採点（reproduced_from_saved_predictions）とは区別する。
    """
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    ood_cache: dict[str, tuple[str, str, int, int, int]] = {}
    for diag_name, (tr_max, va_len) in LENGTH_OOD_SPECS.items():
        ood = make_length_ood_split(
            cached.seq_len,
            cached.cluster_id,
            has_sn1,
            train_max_len=tr_max,
            val_len=va_len,
            name=diag_name,
        )
        va_mask = compute_eval_mask(
            cached.reactivity[ood.val_indices, :va_len], cached.sn_filter[ood.val_indices]
        )
        ood_cache[diag_name] = (
            array_sha256(ood.train_indices),
            array_sha256(ood.val_indices),
            int(va_mask.sum()),
            ood.n_val_clusters,
            int(ood.val_indices.size),
        )

    summaries: dict[str, object] = {}
    file_hashes: dict[str, str] = {}
    for rel in rel_paths:
        path = outputs_root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Length-OOD 診断 JSON が見つかりません: {path}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        diag_name = str(doc.get("diagnostic_name", ""))
        recipe_name = str(doc.get("recipe", ""))
        if diag_name not in ood_cache:
            raise ValueError(f"未知の diagnostic_name です: {diag_name!r} ({rel})")
        if recipe_name not in RECIPES:
            raise ValueError(f"未知の recipe です: {recipe_name!r} ({rel})")

        if doc.get("data_hash") != expected_data_hash:
            raise ValueError(f"Length-OOD data_hash 不一致: {rel}")
        if doc.get("cache_generation_id") != cached.generation_id:
            raise ValueError(f"Length-OOD cache_generation_id 不一致: {rel}")

        exp_tr_sha, exp_va_sha, exp_eval_pos, exp_n_clusters, exp_n_val = ood_cache[diag_name]
        if doc.get("train_indices_sha256") != exp_tr_sha:
            raise ValueError(f"Length-OOD train_indices_sha256 不一致: {rel}")
        if doc.get("val_indices_sha256") != exp_va_sha:
            raise ValueError(f"Length-OOD val_indices_sha256 不一致: {rel}")
        if int(doc.get("n_eval_positions", -1)) != exp_eval_pos:
            raise ValueError(f"Length-OOD n_eval_positions 不一致: {rel}")
        if int(doc.get("n_val_clusters", -1)) != exp_n_clusters:
            raise ValueError(f"Length-OOD n_val_clusters 不一致: {rel}")
        if int(doc.get("n_val_sn1", -1)) != exp_n_val:
            raise ValueError(f"Length-OOD n_val_sn1 不一致: {rel}")

        val_mae = float(doc["val_clipped_mae"])
        val_dms = float(doc["val_dms_mae"])
        val_2a3 = float(doc["val_2a3_mae"])
        for v_label, v_val in (
            ("val_clipped_mae", val_mae),
            ("val_dms_mae", val_dms),
            ("val_2a3_mae", val_2a3),
        ):
            if not (np.isfinite(v_val) and 0.0 <= v_val <= 1.0):
                raise ValueError(f"Length-OOD {v_label} 値域不正: {v_val} ({rel})")

        eff_cfg = doc.get("effective_config")
        if not isinstance(eff_cfg, dict) or eff_cfg.get("arch") != RECIPES[recipe_name].arch:
            raise ValueError(f"Length-OOD effective_config 不一致: {rel}")

        sha = file_sha256(path)
        file_hashes[rel] = sha
        summaries[f"{diag_name}_{recipe_name}"] = {
            "file": rel,
            "sha256": sha,
            "diagnostic_name": diag_name,
            "recipe": recipe_name,
            "arch": str(doc["arch"]),
            "train_max_len": int(doc["train_max_len"]),
            "val_len": int(doc["val_len"]),
            "n_val_sn1": exp_n_val,
            "n_val_clusters": exp_n_clusters,
            "n_eval_positions": exp_eval_pos,
            "val_clipped_mae": val_mae,
            "val_dms_mae": val_dms,
            "val_2a3_mae": val_2a3,
            "by_cluster": doc.get("by_cluster", {}),
        }

    return summaries, file_hashes


def compute_error_analysis(
    cv_store: RunStore,
    winner_id: str,
    *,
    final_selection_dict: dict[str, object],
    length_ood_summaries: dict[str, object],
    eval_tokens: np.ndarray,
    eval_y: np.ndarray,
    eval_snr: np.ndarray,
    eval_seq_len: np.ndarray,
    eval_cids: np.ndarray,
    eval_mask: np.ndarray,
    eval_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, object]:
    """全候補 OOF 再計算・ペア bootstrap・勝者細目分析・Length-OOD 証跡照合結果を集計する。"""
    oofs = {rid: np.load(cv_store.artifact_path(rid, OOF_EVAL)) for rid in ALL_RUNS}

    per_run: dict[str, object] = {}
    for rid in ALL_RUNS:
        per_run[rid] = evaluate_oof_predictions(
            y_true=eval_y,
            oof_pred=oofs[rid],
            eval_mask=eval_mask,
            eval_splits=eval_splits,
            seq_len=eval_seq_len,
        )

    bootstraps: dict[str, object] = {}
    for ra, rb in BOOTSTRAP_PAIRS:
        bootstraps[f"{ra}_to_{rb}"] = group_paired_bootstrap_diff(
            y_true=eval_y,
            pred_a=oofs[ra],
            pred_b=oofs[rb],
            eval_mask=eval_mask,
            cluster_ids=eval_cids,
            n_boot=400,
            seed=42,
        )

    return {
        "winner_id": winner_id,
        "final_selection": final_selection_dict,
        "assurance_scope": {
            "main_cv_metrics_and_bootstraps": "analysis_reproduced_from_saved_oof",
            "length_ood_diagnostics": "diagnostic_json_verified_not_rescored_from_saved_predictions",
        },
        "per_run": per_run,
        "paired_bootstraps": bootstraps,
        "length_ood_diagnostics": length_ood_summaries,
        "baseline_by_base": _mae_by_base(
            tokens=eval_tokens, y_true=eval_y, y_pred=oofs["E00"], eval_mask=eval_mask
        ),
        "winner_by_base": _mae_by_base(
            tokens=eval_tokens, y_true=eval_y, y_pred=oofs[winner_id], eval_mask=eval_mask
        ),
        "baseline_by_snr_band": _mae_by_snr_band(
            snr=eval_snr, y_true=eval_y, y_pred=oofs["E00"], eval_mask=eval_mask
        ),
        "winner_by_snr_band": _mae_by_snr_band(
            snr=eval_snr, y_true=eval_y, y_pred=oofs[winner_id], eval_mask=eval_mask
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="#097 エラー分析マニフェスト生成・検証 CLI")
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--analysis-id", default="error_analysis_v2")
    parser.add_argument("--final-selection", default=str(ROOT / FINAL_SELECTION_FILE))
    args = parser.parse_args()

    manifest = audit_input(DATA)
    cached = load_or_build_cache(manifest=manifest, cache_dir=CACHE_DIR, read_only=True)
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    splits = make_cluster_splits(cached.cluster_id, has_sn1)
    split_hash = compute_split_hash(len(cached.tokens), splits)
    assess = make_assessor(
        cached,
        splits,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    cv_store = RunStore(ROOT)
    decision = verify_final_selection(
        cv_store=cv_store,
        assess=assess,
        receipt_path=Path(args.final_selection),
        root=ROOT,
    )
    winner_id = decision.final_winner

    _ood_summaries, ood_file_hashes = verify_length_ood_diagnostics(
        outputs_root=ROOT / "outputs",
        cached=cached,
        expected_data_hash=manifest.data_hash,
    )

    eval_idx = cached.eval_seq_indices
    eval_tokens = cached.tokens[eval_idx]
    eval_y = cached.reactivity[eval_idx]
    eval_snr = cached.signal_to_noise[eval_idx]
    eval_seq_len = cached.seq_len[eval_idx]
    eval_cids = cached.cluster_id[eval_idx]
    eval_mask = compute_eval_mask(eval_y, cached.sn_filter[eval_idx])
    eval_splits = restrict_splits_to_eval_rows(splits, eval_idx)

    input_runs: dict[str, dict[str, str]] = {}
    for rid in ALL_RUNS:
        rh = cv_store.input_hashes(rid, OOF_EVAL)
        input_runs[rid] = {k.split("/", 1)[1]: v for k, v in rh.items()}

    code_hashes = {rel: file_sha256(REPO / rel) for rel in ANALYSIS_CODE_FILES}
    params: dict[str, object] = {
        "final_selection_sha256": file_sha256(Path(args.final_selection)),
        "winner_id": winner_id,
        "adopted_phase": decision.adopted_phase,
        "data_hash": manifest.data_hash,
        "split_hash": split_hash,
        "cache_generation_id": cached.generation_id,
        "n_boot": 400,
    }
    input_contract: AnalysisInputContract = {
        "analysis_id": args.analysis_id,
        "competition_id": COMPETITION_ID,
        "input_runs": input_runs,
        "code_files": code_hashes,
        "parameters": params,
        "external_outputs": ood_file_hashes,
    }
    out_path = ROOT / "analysis" / f"{args.analysis_id}.json"

    def _compute() -> dict[str, object]:
        cur_ood_summaries, _ = verify_length_ood_diagnostics(
            outputs_root=ROOT / "outputs",
            cached=cached,
            expected_data_hash=manifest.data_hash,
        )
        return compute_error_analysis(
            cv_store,
            winner_id,
            final_selection_dict=decision.to_receipt_dict(),
            length_ood_summaries=cur_ood_summaries,
            eval_tokens=eval_tokens,
            eval_y=eval_y,
            eval_snr=eval_snr,
            eval_seq_len=eval_seq_len,
            eval_cids=eval_cids,
            eval_mask=eval_mask,
            eval_splits=eval_splits,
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
            external_outputs=ood_file_hashes,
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
        print(
            json.dumps(
                {
                    "analysis_id": args.analysis_id,
                    "level": report.level,
                    "unverified_aspects": report.unverified_aspects,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
