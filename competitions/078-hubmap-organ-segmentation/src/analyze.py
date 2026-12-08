"""#078 HuBMAP + HPA の P7 エラー分析・ペア bootstrap 集計・AnalysisManifest 生成。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from data import CacheConfig, load_or_build_dataset
from metric import ORGAN_NAMES, organ_breakdown_dice, per_image_dice_from_probs

from kumite.contracts import (
    AnalysisManifest,
    ReconciliationPolicy,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
ALL_RUNS: tuple[str, ...] = ("E00", "E01", "E02", "E03", "E04", "E05", "P6A", "P6B", "P6C")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 78


def _paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """`scores_b - scores_a` の画像単位ペア bootstrap 統計（平均差・95% CI・改善比率）を返す。"""
    diff = np.asarray(scores_b, dtype=np.float64) - np.asarray(scores_a, dtype=np.float64)
    n = diff.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": float(diff.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "improved_fraction": float(np.mean(diff > 0.0)),
        "worsened_fraction": float(np.mean(diff < 0.0)),
    }


def _compute_analysis_results(
    comp_dir: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, object]]:
    """全 9 run の保存 OOF・ホールドアウト予測から主要定量集計を再計算する。"""
    dataset = load_or_build_dataset(
        comp_dir,
        CacheConfig(name="hubmap_cache_512_v1", image_size=512, eval_size=512),
    )
    store = RunStore(comp_dir)
    cv_idx = dataset.split.cv_indices
    ho_idx = dataset.split.holdout_indices
    cv_targets = dataset.eval_masks[cv_idx]
    ho_targets = dataset.eval_masks[ho_idx]
    cv_organs = dataset.train_df.iloc[cv_idx]["organ"].astype(str).tolist()
    ho_organs = dataset.train_df.iloc[ho_idx]["organ"].astype(str).tolist()
    cv_ids = dataset.train_df.iloc[cv_idx]["id"].astype(int).tolist()

    input_runs: dict[str, dict[str, str]] = {}
    per_run_oof_scores: dict[str, np.ndarray] = {}
    run_summary: dict[str, dict[str, float]] = {}

    for run_id in ALL_RUNS:
        oof_path = store.artifact_path(run_id, "oof.npy")
        thr_path = store.artifact_path(run_id, "thresholds.npy")
        ho_path = store.artifact_path(run_id, "holdout_pred.npy")
        ho_thr_path = store.artifact_path(run_id, "holdout_thresholds.npy")
        input_runs[run_id] = {
            "oof.npy": file_sha256(oof_path),
            "thresholds.npy": file_sha256(thr_path),
            "holdout_pred.npy": file_sha256(ho_path),
            "holdout_thresholds.npy": file_sha256(ho_thr_path),
        }
        oof = np.load(oof_path)
        thr = np.load(thr_path)
        ho = np.load(ho_path)
        ho_thr = np.load(ho_thr_path)

        per_img = per_image_dice_from_probs(oof, cv_targets, thr)
        per_run_oof_scores[run_id] = per_img
        bd = organ_breakdown_dice(oof, cv_targets, cv_organs, thr)
        ho_bd = organ_breakdown_dice(ho, ho_targets, ho_organs, ho_thr)
        bd["holdout_mean_dice"] = ho_bd["mean_dice"]
        run_summary[run_id] = bd

    # ペア bootstrap 検定（主要仮説ごとの定量差）
    paired_tests: dict[str, dict[str, float]] = {
        "E01_vs_E00_res768_resnet": _paired_bootstrap_ci(
            per_run_oof_scores["E00"], per_run_oof_scores["E01"]
        ),
        "E02_vs_E00_stain_aug": _paired_bootstrap_ci(
            per_run_oof_scores["E00"], per_run_oof_scores["E02"]
        ),
        "E03_vs_E00_organ_thr": _paired_bootstrap_ci(
            per_run_oof_scores["E00"], per_run_oof_scores["E03"]
        ),
        "E04_vs_E00_convnext": _paired_bootstrap_ci(
            per_run_oof_scores["E00"], per_run_oof_scores["E04"]
        ),
        "P6A_vs_E04_res768_convnext": _paired_bootstrap_ci(
            per_run_oof_scores["E04"], per_run_oof_scores["P6A"]
        ),
        "P6B_vs_P6A_d4_tta": _paired_bootstrap_ci(
            per_run_oof_scores["P6A"], per_run_oof_scores["P6B"]
        ),
        "P6C_vs_P6B_organ_thr": _paired_bootstrap_ci(
            per_run_oof_scores["P6B"], per_run_oof_scores["P6C"]
        ),
        "P6C_vs_E00_total_gain": _paired_bootstrap_ci(
            per_run_oof_scores["E00"], per_run_oof_scores["P6C"]
        ),
    }

    # 勝者 P6C のエラー分析（臓器別 Precision/Recall/面積比 + 面積帯別 Dice + ワースト 10）
    p6c_oof = np.load(store.artifact_path("P6C", "oof.npy"))
    p6c_thr = np.load(store.artifact_path("P6C", "thresholds.npy"))
    p6c_scores = per_run_oof_scores["P6C"]
    true_ratios = cv_targets.mean(axis=(1, 2)).astype(np.float64)
    pred_masks = p6c_oof >= p6c_thr[:, None, None]
    pred_ratios = pred_masks.mean(axis=(1, 2)).astype(np.float64)

    organ_error: dict[str, dict[str, float]] = {}
    org_arr = np.asarray(cv_organs, dtype=object)
    for organ in ORGAN_NAMES:
        m = org_arr == organ
        t_sub = cv_targets[m].astype(bool)
        p_sub = pred_masks[m]
        tp = int(np.logical_and(t_sub, p_sub).sum())
        fp = int(np.logical_and(~t_sub, p_sub).sum())
        fn = int(np.logical_and(t_sub, ~p_sub).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        organ_error[organ] = {
            "n_images": int(m.sum()),
            "mean_dice": float(p6c_scores[m].mean()),
            "pixel_precision": float(prec),
            "pixel_recall": float(rec),
            "mean_true_fg_ratio": float(true_ratios[m].mean()),
            "mean_pred_fg_ratio": float(pred_ratios[m].mean()),
            "empty_pred_count": int(np.sum(pred_ratios[m] == 0.0)),
        }

    # 面積帯別（3 分位: 小・中・大）の Dice
    q1, q2 = np.quantile(true_ratios, [1.0 / 3.0, 2.0 / 3.0])
    area_bands: dict[str, dict[str, float]] = {}
    for band_name, mask_b in (
        ("small_fg", true_ratios <= q1),
        ("medium_fg", (true_ratios > q1) & (true_ratios <= q2)),
        ("large_fg", true_ratios > q2),
    ):
        area_bands[band_name] = {
            "n_images": int(mask_b.sum()),
            "E00_mean_dice": float(per_run_oof_scores["E00"][mask_b].mean()),
            "E01_mean_dice": float(per_run_oof_scores["E01"][mask_b].mean()),
            "P6C_mean_dice": float(p6c_scores[mask_b].mean()),
        }

    worst_order = np.argsort(p6c_scores)[:10]
    worst_images: list[dict[str, Any]] = [
        {
            "id": int(cv_ids[int(i)]),
            "organ": str(cv_organs[int(i)]),
            "dice": float(p6c_scores[int(i)]),
            "true_fg_ratio": float(true_ratios[int(i)]),
            "pred_fg_ratio": float(pred_ratios[int(i)]),
        }
        for i in worst_order.tolist()
    ]

    results: dict[str, object] = {
        "run_summary": run_summary,
        "paired_bootstrap": paired_tests,
        "p6c_organ_error": organ_error,
        "area_band_dice": area_bands,
        "p6c_worst10": worst_images,
    }
    return input_runs, results


def run_analysis(comp_dir: Path = COMPETITION_DIR) -> Path:
    """エラー分析を実行し、`analysis_p7.json` を書き出して `analysis_reproduced` 監査を行う。"""
    input_runs, results = _compute_analysis_results(comp_dir)
    code_files = {
        "src/analyze.py": file_sha256(comp_dir / "src" / "analyze.py"),
        "src/data.py": file_sha256(comp_dir / "src" / "data.py"),
        "src/metric.py": file_sha256(comp_dir / "src" / "metric.py"),
        "src/split.py": file_sha256(comp_dir / "src" / "split.py"),
    }
    manifest = AnalysisManifest(
        analysis_id="p7_error_analysis_v1",
        competition_id=comp_dir.name,
        input_runs=input_runs,
        code_files=code_files,
        parameters={
            "runs": list(ALL_RUNS),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        results=results,
        external_outputs={},
    )
    out_path = comp_dir / "analysis_p7.json"
    write_analysis_bundle(out_path, manifest)

    report = audit_analysis_bundle(
        out_path,
        cv_store=RunStore(comp_dir),
        repo_root=comp_dir,
        recompute=lambda _m: _compute_analysis_results(comp_dir)[1],
        policy=ReconciliationPolicy(tolerances={}),
        require_level="analysis_reproduced",
    )
    if report.level != "analysis_reproduced":
        raise ValueError(f"AnalysisManifest 監査レベル不足: {report.level}")
    return out_path


def main() -> int:
    out_path = run_analysis(COMPETITION_DIR)
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "output": str(out_path),
                "paired_bootstrap": doc["results"]["paired_bootstrap"],
                "p6c_organ_error": doc["results"]["p6c_organ_error"],
                "area_band_dice": doc["results"]["area_band_dice"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
