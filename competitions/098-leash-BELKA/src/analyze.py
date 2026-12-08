"""#098 leash-BELKA の P7 誤差分析・bootstrap 比較・AnalysisManifest 生成。

保存済みの OOF 配列と検証済みデータセットから全主要定量集計を再構築し、
`analysis/p7.json`（Git 管理可）へ `AnalysisManifest` として保存・再検証する。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from metric import PROTEIN_NAMES, detailed_metrics, mean_average_precision
from prepare import CacheConfig, load_or_build_dataset

from kumite.contracts import (
    AnalysisManifest,
    verify_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = COMPETITION_DIR / "analysis" / "p7.json"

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


def _weighted_ap_from_sorted(y_sorted: np.ndarray, w_sorted: np.ndarray) -> float:
    """予測スコア降順に整列済みの (y_sorted, w_sorted) から重み付き AP を計算する。"""
    pos_w = w_sorted * y_sorted
    total_pos = float(np.sum(pos_w))
    if total_pos <= 0.0:
        return 0.0
    cum_pos = np.cumsum(pos_w)
    cum_all = np.cumsum(w_sorted)
    mask = pos_w > 0.0
    precision = cum_pos[mask] / cum_all[mask]
    return float(np.sum(precision * pos_w[mask]) / total_pos)


def _bootstrap_map_diff(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """分子単位 bootstrap で (mAP(A) - mAP(B)) の点推定と 95% 信頼区間を返す。"""
    n = y.shape[0]
    obs = mean_average_precision(y, pred_a) - mean_average_precision(y, pred_b)
    # 各モデルの降順ソート順を 1 回だけ事前計算し、bootstrap は bincount 重みで高速計算する
    ord_a = [np.argsort(-pred_a[:, p], kind="mergesort") for p in range(3)]
    ord_b = [np.argsort(-pred_b[:, p], kind="mergesort") for p in range(3)]
    ya_sorted = [y[ord_a[p], p].astype(np.float64) for p in range(3)]
    yb_sorted = [y[ord_b[p], p].astype(np.float64) for p in range(3)]

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        w = np.bincount(idx, minlength=n).astype(np.float64)
        ap_a = sum(_weighted_ap_from_sorted(ya_sorted[p], w[ord_a[p]]) for p in range(3)) / 3.0
        ap_b = sum(_weighted_ap_from_sorted(yb_sorted[p], w[ord_b[p]]) for p in range(3)) / 3.0
        diffs[b] = ap_a - ap_b
    return {
        "diff": round(float(obs), 6),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 6),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 6),
        "prob_positive": round(float(np.mean(diffs > 0.0)), 4),
    }


def _compute_results(
    comp_dir: Path,
    run_ids: tuple[str, ...],
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    ds = load_or_build_dataset(comp_dir=comp_dir, cfg=CacheConfig(), allow_build=False)
    store = RunStore(comp_dir)
    valid_mask = ds.train_val_fold >= 0
    y_val = ds.train_y[valid_mask]
    ns_val = ds.train_is_nonshare[valid_mask].astype(bool)
    sh_val = ~ns_val
    smi_len_val = ds.train_smiles_len[valid_mask]

    oofs: dict[str, np.ndarray] = {}
    run_metrics: dict[str, dict[str, float]] = {}
    for rid in run_ids:
        arr = store.load_array(rid, "oof.npy")[valid_mask]
        oofs[rid] = arr
        det = detailed_metrics(y_val, arr, is_nonshare=ns_val)
        run_metrics[rid] = {k: round(float(v), 6) for k, v in det.items()}

    # 主要ペア比較の bootstrap（全体・share・non-share）
    pair_diffs: dict[str, dict[str, dict[str, float]]] = {}
    for a, b in KEY_PAIRS:
        if a not in oofs or b not in oofs:
            continue
        key = f"{a}_minus_{b}"
        pair_diffs[key] = {
            "overall": _bootstrap_map_diff(y_val, oofs[a], oofs[b], n_boot=n_boot, seed=seed),
            "share": _bootstrap_map_diff(
                y_val[sh_val], oofs[a][sh_val], oofs[b][sh_val], n_boot=n_boot, seed=seed + 1
            ),
            "nonshare": _bootstrap_map_diff(
                y_val[ns_val], oofs[a][ns_val], oofs[b][ns_val], n_boot=n_boot, seed=seed + 2
            ),
        }

    # 最良モデル（全体 mAP 最大の主分割 run）に対する誤差分析
    main_runs = [r for r in run_ids if not r.endswith("-rand")]
    best_run = max(main_runs, key=lambda r: run_metrics[r]["map"])
    best_oof = oofs[best_run]

    # SMILES 長四分位別の mAP
    q_edges = np.quantile(smi_len_val, [0.0, 0.25, 0.5, 0.75, 1.0])
    length_quartiles: dict[str, dict[str, float]] = {}
    for qi in range(4):
        lo = float(q_edges[qi])
        hi = float(q_edges[qi + 1])
        if qi < 3:
            mask = (smi_len_val >= lo) & (smi_len_val < hi)
        else:
            mask = (smi_len_val >= lo) & (smi_len_val <= hi)
        det_q = detailed_metrics(y_val[mask], best_oof[mask], is_nonshare=ns_val[mask])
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
        p_seg = best_oof[seg_mask]
        k = max(1, round(y_seg.shape[0] * 0.005))
        seg_rec: dict[str, float] = {}
        for p_idx, pname in enumerate(PROTEIN_NAMES):
            pos_total = int(np.sum(y_seg[:, p_idx]))
            top_idx = np.argpartition(-p_seg[:, p_idx], k - 1)[:k]
            hits = int(np.sum(y_seg[top_idx, p_idx]))
            seg_rec[pname] = round(hits / float(max(1, pos_total)), 6)
        top_k_recall[seg_name] = seg_rec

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

    return {
        "data_hash": ds.data_hash,
        "best_run": best_run,
        "run_metrics": run_metrics,
        "pair_bootstrap_diffs": pair_diffs,
        "length_quartile_analysis": length_quartiles,
        "top_0_5pct_recall": top_k_recall,
        "random_split_diagnostic": random_split_diag,
    }


def build_and_verify_p7(
    *,
    comp_dir: Path = COMPETITION_DIR,
    out_path: Path = DEFAULT_OUT,
    run_ids: tuple[str, ...] = ALL_RUNS,
    n_boot: int = 200,
    seed: int = 42,
) -> AnalysisManifest:
    """P7 誤差分析を実行して AnalysisManifest を保存し、analysis_reproduced レベルで再検証する。"""
    store = RunStore(comp_dir)
    input_runs: dict[str, dict[str, str]] = {}
    for rid in run_ids:
        oof_path = store.artifact_path(rid, "oof.npy")
        input_runs[f"cv:{rid}"] = {"oof.npy": file_sha256(oof_path)}

    rel_comp = comp_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    code_files: dict[str, str] = {}
    for name in ("analyze.py", "metric.py", "prepare.py", "split.py"):
        rel = f"{rel_comp}/src/{name}"
        code_files[rel] = file_sha256(REPO_ROOT / rel)

    results = _compute_results(comp_dir, run_ids, n_boot=n_boot, seed=seed)
    manifest = AnalysisManifest(
        analysis_id="p7-error-analysis",
        competition_id="098",
        input_runs=input_runs,
        code_files=code_files,
        parameters={"runs": list(run_ids), "n_boot": n_boot, "seed": seed},
        results=results,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_analysis_bundle(out_path, manifest)

    def _recompute(m: AnalysisManifest) -> dict[str, object]:
        p: dict[str, Any] = dict(m.parameters)
        return _compute_results(
            comp_dir,
            tuple(str(r) for r in p["runs"]),
            n_boot=int(p["n_boot"]),
            seed=int(p["seed"]),
        )

    return verify_analysis_bundle(
        out_path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=_recompute,
        require_level="analysis_reproduced",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="#098 leash-BELKA P7 誤差分析")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()
    manifest = build_and_verify_p7(out_path=Path(args.out), n_boot=args.n_boot)
    print(f"Verified {manifest.analysis_id}: best_run={manifest.results['best_run']}")


if __name__ == "__main__":
    main()
