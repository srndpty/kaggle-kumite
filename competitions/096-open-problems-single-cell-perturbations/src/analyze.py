"""#096 P7 の定量エラー分析と AnalysisManifest (`analysis/p7.json`) の生成・再計算検証。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from metric import mrrmse, row_rmse
from prepare import load_dataset
from split import MAIN_SPLIT, build_celltype_anchor_splits

from kumite.contracts import AnalysisManifest, verify_analysis_bundle, write_analysis_bundle
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
MAIN_RUNS = ("E00", "E01", "E02", "E03", "E04", "P6A", "P6B", "P6AB")
ALL_RUNS = (*MAIN_RUNS, "E00R")
PAIRS = (
    ("E01", "E00"),
    ("E02", "E00"),
    ("E03", "E00"),
    ("E04", "E00"),
    ("P6A", "E04"),
    ("P6B", "E04"),
    ("P6AB", "P6A"),
    ("P6A", "zero"),
    ("E04", "zero"),
)
BOOTSTRAP_ITERS = 2000
SEED = 42
CODE_FILES = (
    "analyze.py",
    "experiment.py",
    "features.py",
    "metric.py",
    "models.py",
    "p6_experiment.py",
    "prepare.py",
    "split.py",
)


def _ci95(samples: np.ndarray) -> list[float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return [round(float(lo), 6), round(float(hi), 6)]


def _row_bootstrap_ci(diff: np.ndarray, *, seed: int = SEED) -> list[float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(diff)
    draws = rng.integers(0, n, size=(BOOTSTRAP_ITERS, n))
    return _ci95(np.mean(diff[draws], axis=1))


def _cluster_bootstrap_ci(
    diff: np.ndarray, clusters: list[str], *, seed: int = SEED
) -> list[float]:
    _, index = np.unique(np.asarray(clusters), return_inverse=True)
    k = int(index.max()) + 1
    counts = np.bincount(index, minlength=k).astype(np.float64)
    sums = np.bincount(index, weights=diff, minlength=k)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, k, size=(BOOTSTRAP_ITERS, k))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return _ci95(means)


def compute_p7_results(comp_dir: Path = ROOT) -> dict[str, object]:
    """保存済み OOF と正本データから P7 の全定量集計を決定的に計算する。"""
    dataset = load_dataset(comp_dir / "data")
    splits, eval_cts = build_celltype_anchor_splits(dataset)
    val_rows = np.concatenate([va_idx for _, va_idx in splits])
    y_val = dataset.y[val_rows]
    val_cts = [dataset.cell_type[int(i)] for i in val_rows]
    val_sms = [dataset.sm_name[int(i)] for i in val_rows]

    zero_pred = np.zeros_like(y_val)
    zero_r = row_rmse(y_val, zero_pred)

    per_run_r: dict[str, np.ndarray] = {"zero": zero_r}
    run_summary: dict[str, dict[str, object]] = {
        "zero": {
            "pooled_mrrmse": round(float(np.mean(zero_r)), 6),
            "median_row_rmse": round(float(np.median(zero_r)), 6),
            "p90_row_rmse": round(float(np.quantile(zero_r, 0.90)), 6),
            "max_row_rmse": round(float(np.max(zero_r)), 6),
            "by_cell_type": {
                ct: round(float(np.mean(zero_r[[c == ct for c in val_cts]])), 6) for ct in eval_cts
            },
        }
    }

    for run_id in ALL_RUNS:
        oof = np.load(comp_dir / "outputs" / "runs" / run_id / "oof.npy", allow_pickle=False)
        pred_val = oof[val_rows]
        r = row_rmse(y_val, pred_val)
        per_run_r[run_id] = r
        run_summary[run_id] = {
            "pooled_mrrmse": round(float(np.mean(r)), 6),
            "median_row_rmse": round(float(np.median(r)), 6),
            "p90_row_rmse": round(float(np.quantile(r, 0.90)), 6),
            "max_row_rmse": round(float(np.max(r)), 6),
            "by_cell_type": {
                ct: round(float(np.mean(r[[c == ct for c in val_cts]])), 6) for ct in eval_cts
            },
        }

    # ペア差の bootstrap（行単位 + 化合物クラスタ単位）
    pair_diffs: dict[str, dict[str, object]] = {}
    for left, right in PAIRS:
        diff = per_run_r[left] - per_run_r[right]
        pair_diffs[f"{left}_minus_{right}"] = {
            "mean_diff": round(float(np.mean(diff)), 6),
            "row_bootstrap_ci95": _row_bootstrap_ci(diff),
            "compound_cluster_bootstrap_ci95": _cluster_bootstrap_ci(diff, val_sms),
        }

    # 化合物の活性強度（ゼロ予測行 RMSE の四分位 Q1..Q4）別エラー分解
    quartiles = np.quantile(zero_r, [0.25, 0.5, 0.75])
    bins = np.digitize(zero_r, quartiles)
    quartile_labels = ("Q1_low", "Q2_mid_low", "Q3_mid_high", "Q4_high")
    by_activity_quartile: dict[str, dict[str, float]] = {}
    for b_idx, label in enumerate(quartile_labels):
        mask = bins == b_idx
        by_activity_quartile[label] = {
            "n_rows": float(int(mask.sum())),
            "zero": round(float(np.mean(zero_r[mask])), 6),
            "E00": round(float(np.mean(per_run_r["E00"][mask])), 6),
            "E04": round(float(np.mean(per_run_r["E04"][mask])), 6),
            "P6A": round(float(np.mean(per_run_r["P6A"][mask])), 6),
        }

    # 高変動遺伝子（分散上位 10%）vs 残余 90% の二乗誤差寄与比（E00 / E04 / P6A）
    gene_var = np.var(y_val, axis=0)
    top10_cut = float(np.quantile(gene_var, 0.90))
    top10_mask = gene_var >= top10_cut
    gene_band_mse_share: dict[str, dict[str, float]] = {}
    for run_id in ("zero", "E00", "E04", "P6A"):
        pred = (
            zero_pred
            if run_id == "zero"
            else np.load(comp_dir / "outputs" / "runs" / run_id / "oof.npy", allow_pickle=False)[
                val_rows
            ]
        )
        sq = (y_val - pred) ** 2
        total_sq = float(np.sum(sq))
        top10_sq = float(np.sum(sq[:, top10_mask]))
        gene_band_mse_share[run_id] = {
            "top10pct_var_genes_mse_share": round(top10_sq / total_sq, 6),
            "overall_mrrmse": round(mrrmse(y_val, pred), 6),
        }

    # P6A のワースト 5 行（細胞型×化合物）
    order = np.argsort(per_run_r["P6A"])[::-1][:5]
    worst_p6a_rows: list[dict[str, object]] = [
        {
            "cell_type": val_cts[int(i)],
            "sm_name": val_sms[int(i)],
            "zero_rmse": round(float(zero_r[int(i)]), 6),
            "E00_rmse": round(float(per_run_r["E00"][int(i)]), 6),
            "E04_rmse": round(float(per_run_r["E04"][int(i)]), 6),
            "P6A_rmse": round(float(per_run_r["P6A"][int(i)]), 6),
        }
        for i in order
    ]

    return {
        "n_eval_rows": len(val_rows),
        "n_unique_eval_compounds": len(set(val_sms)),
        "eval_cell_types": list(eval_cts),
        "runs": run_summary,
        "pair_diffs": pair_diffs,
        "by_activity_quartile": by_activity_quartile,
        "gene_band_mse_share": gene_band_mse_share,
        "worst_p6a_rows": worst_p6a_rows,
    }


def write_and_verify_p7(comp_dir: Path = ROOT, *, repo_root: Path = REPO_ROOT) -> Path:
    """analysis/p7.json を書き出し、原始 OOF からの完全再計算照合を検証する。"""
    results = compute_p7_results(comp_dir)
    input_runs: dict[str, dict[str, str]] = {}
    for run_id in ALL_RUNS:
        oof_path = comp_dir / "outputs" / "runs" / run_id / "oof.npy"
        input_runs[run_id] = {"oof.npy": file_sha256(oof_path)}

    code_files: dict[str, str] = {}
    for name in CODE_FILES:
        p = comp_dir / "src" / name
        rel = p.relative_to(repo_root).as_posix()
        code_files[rel] = file_sha256(p)

    manifest = AnalysisManifest(
        analysis_id="p7-error-analysis",
        competition_id="096",
        input_runs=input_runs,
        code_files=code_files,
        parameters={
            "split_version": MAIN_SPLIT,
            "bootstrap_iters": BOOTSTRAP_ITERS,
            "seed": SEED,
            "pairs": [list(p) for p in PAIRS],
        },
        results=results,
    )
    out_path = comp_dir / "analysis" / "p7.json"
    write_analysis_bundle(out_path, manifest)

    def recompute(_manifest: AnalysisManifest) -> dict[str, object]:
        return compute_p7_results(comp_dir)

    verify_analysis_bundle(
        out_path,
        cv_store=RunStore(comp_dir),
        repo_root=repo_root,
        recompute=recompute,
        require_level="analysis_reproduced",
    )
    return out_path


def main() -> int:
    out_path = write_and_verify_p7(ROOT)
    print(f"VERIFIED AnalysisManifest (analysis_reproduced): {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
