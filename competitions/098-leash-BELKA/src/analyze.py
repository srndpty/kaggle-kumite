"""#098 leash-BELKA の P7 誤差分析・同点対応 bootstrap 比較・AnalysisManifest 生成/検証。

- `--write`: 保存済み OOF・選定記録・検証済みキャッシュから `analysis/p7-v2.json` を生成する。
- `--verify`: 保存済みマニフェストを書き換えずに読み取り専用で `analysis_reproduced` 再検証する。

旧 `analysis/p7.json` は変更前の historical evidence として非破壊で保持する。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from metric import PROTEIN_NAMES, detailed_metrics, mean_average_precision
from prepare import load_historical_cache_for_data_hash
from split import DIAGNOSTIC_SPLIT, MAIN_SPLIT, build_splits

from kumite.contracts import (
    AnalysisManifest,
    verify_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = COMPETITION_DIR / "analysis" / "p7-v2.json"
DEFAULT_RECEIPT = COMPETITION_DIR / "outputs" / "selection-p6.json"
DEFAULT_CACHE_NAME = "belka_snapshot_v1"

ALL_RUNS: tuple[str, ...] = (
    "E00",
    "E01",
    "E02",
    "E02-rand",
    "E03",
    "E04",
    "E05",
    "P6A",
    "P6C",
    "P6B",
)

KEY_PAIRS: tuple[tuple[str, str], ...] = (
    ("E01", "E00"),
    ("E02", "E01"),
    ("E03", "E02"),
    ("E04", "E03"),
    ("E05", "E02"),
    ("P6A", "E03"),
    ("P6C", "E00"),
    ("P6B", "E00"),
    ("P6B", "P6C"),
)


def weighted_ap_from_sorted(
    y_sorted: np.ndarray,
    s_sorted: np.ndarray,
    w_sorted: np.ndarray,
) -> float:
    """予測スコア降順 (s_sorted) に整列済みの (y_sorted, w_sorted) から同点対応の重み付き AP を計算する。

    `sklearn.metrics.average_precision_score(y, s, sample_weight=w)` と同一の定義に従い、
    同点スコアを 1 つの閾値グループとしてまとめ、グループ末尾の累積 precision と
    グループ内陽性重みの増分の積和を総陽性重みで割る。
    """
    if y_sorted.size == 0:
        return 0.0
    pos_w = w_sorted * y_sorted
    total_pos = float(np.sum(pos_w))
    if total_pos <= 0.0:
        return 0.0

    # 重みが 0 の行は sklearn の sample_weight と同様に閾値・累積和へ寄与させない
    nz = w_sorted > 0.0
    if not np.all(nz):
        y_nz = y_sorted[nz]
        s_nz = s_sorted[nz]
        w_nz = w_sorted[nz]
        pos_nz = y_nz * w_nz
    else:
        s_nz = s_sorted
        w_nz = w_sorted
        pos_nz = pos_w

    if s_nz.size == 0:
        return 0.0

    cum_pos = np.cumsum(pos_nz)
    cum_all = np.cumsum(w_nz)
    # 同点グループの末尾インデックス（値が変化する直前 + 配列末尾）
    group_ends = np.append(np.flatnonzero(np.diff(s_nz) != 0), s_nz.size - 1)
    tp_end = cum_pos[group_ends]
    all_end = cum_all[group_ends]
    delta_tp = np.diff(tp_end, prepend=0.0)
    precision = tp_end / all_end
    return float(np.sum(precision * delta_tp) / total_pos)


def _bootstrap_map_diff(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """分子単位 bootstrap で (mAP(A) - mAP(B)) の点推定と 95% 信頼区間を返す（同点対応）。"""
    n = y.shape[0]
    obs = mean_average_precision(y, pred_a) - mean_average_precision(y, pred_b)
    ord_a = [np.argsort(-pred_a[:, p], kind="mergesort") for p in range(3)]
    ord_b = [np.argsort(-pred_b[:, p], kind="mergesort") for p in range(3)]
    ya_sorted = [y[ord_a[p], p].astype(np.float64) for p in range(3)]
    sa_sorted = [pred_a[ord_a[p], p].astype(np.float64) for p in range(3)]
    yb_sorted = [y[ord_b[p], p].astype(np.float64) for p in range(3)]
    sb_sorted = [pred_b[ord_b[p], p].astype(np.float64) for p in range(3)]

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        w = np.bincount(idx, minlength=n).astype(np.float64)
        ap_a = (
            sum(weighted_ap_from_sorted(ya_sorted[p], sa_sorted[p], w[ord_a[p]]) for p in range(3))
            / 3.0
        )
        ap_b = (
            sum(weighted_ap_from_sorted(yb_sorted[p], sb_sorted[p], w[ord_b[p]]) for p in range(3))
            / 3.0
        )
        diffs[b] = ap_a - ap_b
    return {
        "diff": round(float(obs), 6),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 6),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 6),
        "prob_positive": round(float(np.mean(diffs > 0.0)), 4),
    }


def _resolve_verified_data_hash(store: RunStore, run_ids: tuple[str, ...]) -> str:
    """全対象 run の data_hash が単一・一致していることを検証して返す。"""
    hashes = {store.record(rid).data_hash for rid in run_ids}
    if len(hashes) != 1:
        raise ValueError(f"対象 run 間で data_hash が一致しません: {sorted(hashes)}")
    return next(iter(hashes))


def _resolve_selected_run(receipt_path: Path, run_ids: tuple[str, ...]) -> str:
    """選定記録（selection receipt）から選定済み勝者 run ID を取得する。"""
    if not receipt_path.is_file():
        raise FileNotFoundError(f"選定記録が存在しません: {receipt_path}")
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner = str(doc["winner"])
    if winner not in run_ids:
        raise ValueError(f"選定勝者 {winner!r} が分析対象 run_ids に含まれていません")
    return winner


def _compute_results(
    comp_dir: Path,
    run_ids: tuple[str, ...],
    *,
    selected_run: str,
    cache_name: str = DEFAULT_CACHE_NAME,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[dict[str, object], Path]:
    store = RunStore(comp_dir)
    expected_data_hash = _resolve_verified_data_hash(store, run_ids)
    ds, manifest_path = load_historical_cache_for_data_hash(
        comp_dir=comp_dir,
        cache_name=cache_name,
        expected_data_hash=expected_data_hash,
    )
    if ds.data_hash != expected_data_hash:
        raise ValueError("ロードしたキャッシュの data_hash が run 記録と一致しません")

    valid_mask = ds.train_val_fold >= 0
    y_val = ds.train_y[valid_mask]
    ns_val = ds.train_is_nonshare[valid_mask].astype(bool)
    sh_val = ~ns_val
    val_folds = ds.train_val_fold[valid_mask]
    smi_len_val = ds.train_smiles_len[valid_mask]

    oofs: dict[str, np.ndarray] = {}
    run_metrics: dict[str, dict[str, float]] = {}
    for rid in run_ids:
        arr = store.load_array(rid, "oof.npy")[valid_mask]
        oofs[rid] = arr
        det = detailed_metrics(y_val, arr, is_nonshare=ns_val)
        run_metrics[rid] = {k: round(float(v), 6) for k, v in det.items()}

    # 主要ペア比較の bootstrap（全体・share・non-share）と fold 別差（5 fold 一貫性確認用）
    pair_diffs: dict[str, dict[str, object]] = {}
    for a, b in KEY_PAIRS:
        if a not in oofs or b not in oofs:
            continue
        key = f"{a}_minus_{b}"
        fold_diffs: list[float] = []
        for f_k in range(5):
            fm = val_folds == f_k
            diff_k = mean_average_precision(y_val[fm], oofs[a][fm]) - mean_average_precision(
                y_val[fm], oofs[b][fm]
            )
            fold_diffs.append(round(float(diff_k), 6))
        pair_diffs[key] = {
            "overall": _bootstrap_map_diff(y_val, oofs[a], oofs[b], n_boot=n_boot, seed=seed),
            "share": _bootstrap_map_diff(
                y_val[sh_val], oofs[a][sh_val], oofs[b][sh_val], n_boot=n_boot, seed=seed + 1
            ),
            "nonshare": _bootstrap_map_diff(
                y_val[ns_val], oofs[a][ns_val], oofs[b][ns_val], n_boot=n_boot, seed=seed + 2
            ),
            "fold_diffs": fold_diffs,
            "n_positive_folds": sum(1 for d in fold_diffs if d > 0.0),
        }

    # 最高スコア run と選定済み run を明示分離する（P3-2）
    main_runs = [r for r in run_ids if not r.endswith("-rand")]
    highest_scoring_run = max(main_runs, key=lambda r: run_metrics[r]["map"])
    selected_oof = oofs[selected_run]

    # SMILES 長四分位別の mAP（selected_run に対して実施）
    q_edges = np.quantile(smi_len_val, [0.0, 0.25, 0.5, 0.75, 1.0])
    length_quartiles: dict[str, dict[str, float]] = {}
    for qi in range(4):
        lo = float(q_edges[qi])
        hi = float(q_edges[qi + 1])
        mask = (
            (smi_len_val >= lo) & (smi_len_val < hi)
            if qi < 3
            else (smi_len_val >= lo) & (smi_len_val <= hi)
        )
        det_q = detailed_metrics(y_val[mask], selected_oof[mask], is_nonshare=ns_val[mask])
        length_quartiles[f"Q{qi + 1}_{int(lo)}_{int(hi)}"] = {
            "n_mols": float(int(np.sum(mask))),
            "map": round(float(det_q["map"]), 6),
            "share_map": round(float(det_q["share_map"]), 6),
            "nonshare_map": round(float(det_q["nonshare_map"]), 6),
        }

    # 上位 0.5% 予測の陽性捕捉率（Recall@0.5%）を share / non-share 別に集計
    top_k_recall: dict[str, dict[str, float]] = {}
    for seg_name, seg_mask in (
        ("overall", np.ones(y_val.shape[0], dtype=bool)),
        ("share", sh_val),
        ("nonshare", ns_val),
    ):
        y_seg = y_val[seg_mask]
        p_seg = selected_oof[seg_mask]
        k = max(1, round(y_seg.shape[0] * 0.005))
        seg_rec: dict[str, float] = {}
        for p_idx, pname in enumerate(PROTEIN_NAMES):
            pos_total = int(np.sum(y_seg[:, p_idx]))
            top_idx = np.argpartition(-p_seg[:, p_idx], k - 1)[:k]
            hits = int(np.sum(y_seg[top_idx, p_idx]))
            seg_rec[pname] = round(hits / float(max(1, pos_total)), 6)
        top_k_recall[seg_name] = seg_rec

    # P2-2 用: 主分割（bb-group-v1）と診断ランダム分割（random-mol-v1）の fold 別学習分子数・陽性数
    fold_training_sizes: dict[str, list[dict[str, int]]] = {}
    for split_name in (MAIN_SPLIT, DIAGNOSTIC_SPLIT):
        sp = build_splits(
            ds.train_bb_idx,
            ds.train_val_fold,
            ds.train_is_nonshare,
            ds.bb1_fold,
            ds.bb23_fold,
            split_version=split_name,
            n_folds=5,
            seed=seed,
        )
        rows_info: list[dict[str, int]] = []
        for f_k, (tr_i, va_i) in enumerate(sp):
            y_tr_k = ds.train_y[tr_i]
            rows_info.append(
                {
                    "fold": f_k,
                    "n_train": int(tr_i.size),
                    "n_val": int(va_i.size),
                    "pos_BRD4": int(np.sum(y_tr_k[:, 0])),
                    "pos_HSA": int(np.sum(y_tr_k[:, 1])),
                    "pos_sEH": int(np.sum(y_tr_k[:, 2])),
                }
            )
        fold_training_sizes[split_name] = rows_info

    # ランダム分割診断（K011）
    random_split_diag: dict[str, float] = {}
    if "E02-rand" in run_metrics and "E02" in run_metrics:
        random_split_diag = {
            "e02_bb_group_map": run_metrics["E02"]["map"],
            "e02_random_split_map": run_metrics["E02-rand"]["map"],
            "optimism_gap_overall": round(
                run_metrics["E02-rand"]["map"] - run_metrics["E02"]["map"], 6
            ),
            "e02_bb_group_nonshare_map": run_metrics["E02"]["nonshare_map"],
            "e02_random_split_nonshare_subset_map": run_metrics["E02-rand"]["nonshare_map"],
            "optimism_gap_nonshare_subset": round(
                run_metrics["E02-rand"]["nonshare_map"] - run_metrics["E02"]["nonshare_map"], 6
            ),
        }

    results: dict[str, object] = {
        "data_hash": ds.data_hash,
        "cache_manifest_sha256": str(ds.cache_receipt["manifest_sha256"]),
        "highest_scoring_run": highest_scoring_run,
        "selected_run": selected_run,
        "bootstrap_scope": (
            "molecule_level_tie_aware_conditional_reference: "
            "観測済み BB 構成・学習済みモデルを固定した条件付きの参考区間であり、"
            "未知 BB 集合への一般化の不確実性は表さない。"
        ),
        "run_metrics": run_metrics,
        "pair_bootstrap_diffs": pair_diffs,
        "fold_training_sizes": fold_training_sizes,
        "length_quartile_analysis": length_quartiles,
        "top_0_5pct_recall": top_k_recall,
        "random_split_diagnostic": random_split_diag,
    }
    return results, manifest_path


def write_p7_manifest(
    *,
    comp_dir: Path = COMPETITION_DIR,
    out_path: Path = DEFAULT_OUT,
    receipt_path: Path = DEFAULT_RECEIPT,
    run_ids: tuple[str, ...] = ALL_RUNS,
    cache_name: str = DEFAULT_CACHE_NAME,
    n_boot: int = 200,
    seed: int = 42,
) -> AnalysisManifest:
    """P7 誤差分析を実行し、新しい AnalysisManifest JSON を書き出す（既存証跡を上書きしない用途）。"""
    store = RunStore(comp_dir)
    selected_run = _resolve_selected_run(receipt_path, run_ids)
    input_runs: dict[str, dict[str, str]] = {}
    for rid in run_ids:
        oof_path = store.artifact_path(rid, "oof.npy")
        input_runs[f"cv:{rid}"] = {"oof.npy": file_sha256(oof_path)}

    rel_comp = comp_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    code_files: dict[str, str] = {}
    for name in ("analyze.py", "metric.py", "prepare.py", "split.py"):
        rel = f"{rel_comp}/src/{name}"
        code_files[rel] = file_sha256(REPO_ROOT / rel)

    results, manifest_path = _compute_results(
        comp_dir,
        run_ids,
        selected_run=selected_run,
        cache_name=cache_name,
        n_boot=n_boot,
        seed=seed,
    )
    rel_manifest = manifest_path.resolve().relative_to(comp_dir.resolve()).as_posix()
    rel_receipt = receipt_path.resolve().relative_to(comp_dir.resolve()).as_posix()
    external_outputs = {
        rel_manifest: file_sha256(manifest_path),
        rel_receipt: file_sha256(receipt_path),
    }

    manifest = AnalysisManifest(
        analysis_id="p7-error-analysis-v2",
        competition_id="098",
        input_runs=input_runs,
        code_files=code_files,
        parameters={
            "runs": list(run_ids),
            "selected_run": selected_run,
            "cache_name": cache_name,
            "n_boot": n_boot,
            "seed": seed,
            "tie_aware_ap": True,
        },
        results=results,
        external_outputs=external_outputs,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_analysis_bundle(out_path, manifest)
    return manifest


def verify_p7_manifest(
    *,
    comp_dir: Path = COMPETITION_DIR,
    manifest_path: Path = DEFAULT_OUT,
) -> AnalysisManifest:
    """保存済み AnalysisManifest を一切書き換えずに analysis_reproduced レベルで再検証する。"""
    store = RunStore(comp_dir)

    def _recompute(m: AnalysisManifest) -> dict[str, object]:
        p: dict[str, Any] = dict(m.parameters)
        recomputed, _ = _compute_results(
            comp_dir,
            tuple(str(r) for r in p["runs"]),
            selected_run=str(p["selected_run"]),
            cache_name=str(p["cache_name"]),
            n_boot=int(p["n_boot"]),
            seed=int(p["seed"]),
        )
        return recomputed

    return verify_analysis_bundle(
        manifest_path,
        cv_store=store,
        repo_root=REPO_ROOT,
        external_root=comp_dir,
        recompute=_recompute,
        require_level="analysis_reproduced",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="#098 leash-BELKA P7 誤差分析（生成/検証分離）")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="新規 AnalysisManifest を生成する")
    mode.add_argument(
        "--verify", action="store_true", help="既存 AnalysisManifest を読み取り専用で再検証する"
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--receipt", default=str(DEFAULT_RECEIPT))
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.write:
        manifest = write_p7_manifest(
            out_path=out_path,
            receipt_path=Path(args.receipt),
            n_boot=args.n_boot,
        )
        print(
            f"Wrote {manifest.analysis_id} -> {out_path} "
            f"(selected={manifest.results['selected_run']}, highest={manifest.results['highest_scoring_run']})"
        )
    else:
        manifest = verify_p7_manifest(manifest_path=out_path)
        print(
            f"Verified {manifest.analysis_id} [analysis_reproduced]: "
            f"selected={manifest.results['selected_run']}, highest={manifest.results['highest_scoring_run']}"
        )


if __name__ == "__main__":
    main()
