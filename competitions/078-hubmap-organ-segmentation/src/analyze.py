"""#078 HuBMAP + HPA の P7 エラー分析・原寸 Dice 診断・同一 checkpoint TTA 診断・cluster bootstrap。

主なコマンド:
- `--write --output analysis_p7_v2.json`: 最終選定 receipt と F00 を検証した上で新規生成（既存上書き拒否）
- `--verify --output analysis_p7_v2.json`: 既存証跡を書き換えずに読み取り専用で `analysis_reproduced` 検証
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from data import CacheConfig, load_or_build_dataset
from metric import (
    ORGAN_NAMES,
    decode_mask_rle,
    dice_coefficient,
    encode_mask_rle,
    organ_breakdown_dice,
    per_image_dice_from_probs,
)
from models import EncoderUNet, logits_to_probs, predict_logits_array
from PIL import Image
from split import make_donor_group_keys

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
DEFAULT_RECEIPT_REL = "outputs/selection-p6.json"
DEFAULT_EXPORT_ID = "F00"
DEFAULT_OUTPUT_REL = "analysis_p7_v2.json"


def verify_holdout_analysis_gate(
    comp_dir: Path,
    *,
    receipt_rel: str = DEFAULT_RECEIPT_REL,
    export_id: str = DEFAULT_EXPORT_ID,
) -> dict[str, str]:
    """隔離ホールドアウト採点の前提として、最終選定 receipt と検証済み export の存在・整合性を強制する。"""
    receipt_path = comp_dir / receipt_rel
    if not receipt_path.is_file():
        raise ValueError(
            f"最終選定 receipt が未確定のためホールドアウト分析を拒否しました: {receipt_path}"
        )
    receipt_doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner = receipt_doc.get("winner")
    if not isinstance(winner, str) or not winner:
        raise ValueError(f"最終選定 receipt に有効な winner がありません: {receipt_path}")

    export_store = RunStore(comp_dir / "outputs" / "exports")
    try:
        export_record = export_store.record(export_id)
    except LookupError as exc:
        raise ValueError(
            f"最終 export {export_id!r} が未公開のためホールドアウト分析を拒否しました"
        ) from exc

    ev_path = export_store.artifact_path(export_id, "holdout_evidence.json")
    if not ev_path.is_file():
        raise ValueError(f"export {export_id!r} に holdout_evidence.json がありません")
    ev_doc = json.loads(ev_path.read_text(encoding="utf-8"))
    if ev_doc.get("winner_run_id") != winner:
        raise ValueError(
            f"選定 receipt の winner ({winner!r}) と export {export_id!r} の winner "
            f"({ev_doc.get('winner_run_id')!r}) が一致しません"
        )
    if file_sha256(ev_path) != export_record.artifacts.get("holdout_evidence.json"):
        raise ValueError(f"export {export_id!r} の holdout_evidence.json ハッシュが不一致です")

    return {
        "winner": winner,
        "receipt_rel": receipt_rel,
        "receipt_sha256": file_sha256(receipt_path),
        "export_id": export_id,
        "export_holdout_evidence_sha256": file_sha256(ev_path),
    }


def _paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """`scores_b - scores_a` の画像単位ペア bootstrap 統計（参考値）を返す。"""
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


def paired_cluster_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    groups: Sequence[str],
    organs: Sequence[str],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """臓器内で `(organ, age, sex)` ドナー代理グループを復元抽出し、選ばれた全画像の平均差から 95% CI を求める。"""
    diff = np.asarray(scores_b, dtype=np.float64) - np.asarray(scores_a, dtype=np.float64)
    if diff.size != len(groups) or diff.size != len(organs):
        raise ValueError("scores・groups・organs の長さが一致しません")

    # 臓器ごとのグループ -> 画像インデックス配列
    organ_to_clusters: dict[str, list[np.ndarray]] = {}
    grp_arr = np.asarray(list(groups), dtype=object)
    org_arr = np.asarray(list(organs), dtype=object)
    for organ in sorted(set(org_arr.tolist())):
        organ_mask = org_arr == organ
        unique_grps = sorted(set(grp_arr[organ_mask].tolist()))
        clusters = [np.flatnonzero(grp_arr == g).astype(np.int64) for g in unique_grps]
        organ_to_clusters[organ] = clusters

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        total_sum = 0.0
        total_cnt = 0
        for clusters in organ_to_clusters.values():
            k = len(clusters)
            picks = rng.integers(0, k, size=k)
            for p in picks.tolist():
                c_idx = clusters[int(p)]
                total_sum += float(diff[c_idx].sum())
                total_cnt += int(c_idx.size)
        boot_means[r] = total_sum / total_cnt

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": float(diff.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_clusters": sum(len(v) for v in organ_to_clusters.values()),
    }


def _evaluate_orig_res_rle_dice(
    probs: np.ndarray,
    thresholds: np.ndarray,
    df_subset: pd.DataFrame,
) -> np.ndarray:
    """提出経路と同じ bilinear 原寸拡大 -> 二値化 -> RLE 往復で原寸正解マスクに対する画像別 Dice を計算する。"""
    n = len(df_subset)
    if probs.shape[0] != n or thresholds.shape != (n,):
        raise ValueError("probs / thresholds の件数が df_subset と一致しません")

    scores = np.empty(n, dtype=np.float64)
    for idx, (h, w, rle_val) in enumerate(
        zip(
            df_subset["img_height"].astype(int).tolist(),
            df_subset["img_width"].astype(int).tolist(),
            df_subset["rle"].tolist(),
            strict=True,
        )
    ):
        prob_map = np.clip(probs[idx], 0.0, 1.0).astype(np.float32)
        resized = Image.fromarray(prob_map).resize((w, h), resample=Image.Resampling.BILINEAR)
        prob_orig = np.asarray(resized, dtype=np.float32)
        pred_mask = prob_orig >= float(thresholds[idx])
        # 提出 CSV と同一の RLE 往復を経由
        pred_rle = encode_mask_rle(pred_mask)
        pred_decoded = decode_mask_rle(pred_rle, (h, w))
        true_str = "" if pd.isna(rle_val) else str(rle_val)
        true_mask = decode_mask_rle(true_str, (h, w))
        scores[idx] = dice_coefficient(pred_decoded, true_mask)
    return scores


def _compare_p6a_p6b_state_dicts(store: RunStore) -> dict[str, object]:
    """P6A と P6B の各 fold state_dict テンソル一致を検査する。"""
    b_a: dict[str, Any] = torch.load(
        store.artifact_path("P6A", "model_bundle.pt"), map_location="cpu", weights_only=False
    )
    b_b: dict[str, Any] = torch.load(
        store.artifact_path("P6B", "model_bundle.pt"), map_location="cpu", weights_only=False
    )
    fold_reports: list[dict[str, object]] = []
    all_exact = True
    for fold_i, (sa, sb) in enumerate(zip(b_a["folds"], b_b["folds"], strict=True)):
        f_exact = True
        f_max = 0.0
        for k in sa:
            ta, tb = sa[k], sb[k]
            if not torch.equal(ta, tb):
                f_exact = False
                all_exact = False
                diff_val = float((ta.float() - tb.float()).abs().max().item())
                if diff_val > f_max:
                    f_max = diff_val
        fold_reports.append({"fold": fold_i, "exact_equal": f_exact, "max_abs_diff": f_max})
    return {"all_folds_exact_equal": all_exact, "folds": fold_reports}


def _evaluate_same_checkpoint_tta_on_p6a(
    comp_dir: Path,
    store: RunStore,
    p6a_saved_oof: np.ndarray,
    cv_targets: np.ndarray,
    cv_organs: list[str],
    cv_groups: list[str],
) -> dict[str, object]:
    """P6A の保存済みモデル単体で 4-way geometric TTA なし vs ありを比較する（再学習なし）。"""
    ds768 = load_or_build_dataset(
        comp_dir,
        CacheConfig(name="hubmap_cache_768_v1", image_size=768, eval_size=512),
    )
    bundle_path = store.artifact_path("P6A", "model_bundle.pt")
    payload: dict[str, Any] = torch.load(bundle_path, map_location="cpu", weights_only=False)
    encoder_name = str(payload["encoder_name"])
    eval_size = int(payload["eval_size"])
    folds: list[dict[str, torch.Tensor]] = payload["folds"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cv_imgs_768 = ds768.train_images[ds768.split.cv_indices]
    n_cv = int(ds768.split.cv_indices.size)
    oof_tta_probs = np.zeros((n_cv, eval_size, eval_size), dtype=np.float32)

    for fold_i, (_, va_i) in enumerate(ds768.split.cv_splits):
        model = EncoderUNet(encoder_name, pretrained=False).to(device)
        model.load_state_dict(folds[fold_i], strict=True)
        va_logits = predict_logits_array(
            model,
            cv_imgs_768[va_i],
            eval_size=eval_size,
            batch_size=4,
            device=device,
            tta_mode="d4",
        )
        oof_tta_probs[va_i] = logits_to_probs(va_logits)

    thr_fixed = np.full((n_cv,), 0.5, dtype=np.float32)
    scores_no_tta = per_image_dice_from_probs(p6a_saved_oof, cv_targets, thr_fixed)
    scores_with_tta = per_image_dice_from_probs(oof_tta_probs, cv_targets, thr_fixed)
    bd_no = organ_breakdown_dice(p6a_saved_oof, cv_targets, cv_organs, thr_fixed)
    bd_with = organ_breakdown_dice(oof_tta_probs, cv_targets, cv_organs, thr_fixed)
    fold_diffs = [
        float(np.mean(scores_with_tta[va_i]) - np.mean(scores_no_tta[va_i]))
        for _, va_i in ds768.split.cv_splits
    ]

    return {
        "checkpoint_run_id": "P6A",
        "checkpoint_sha256": file_sha256(bundle_path),
        "no_tta": bd_no,
        "with_4way_tta": bd_with,
        "fold_diffs": fold_diffs,
        "n_folds_improved": int(sum(d > 0.0 for d in fold_diffs)),
        "image_bootstrap": _paired_bootstrap_ci(scores_no_tta, scores_with_tta),
        "cluster_bootstrap": paired_cluster_bootstrap_ci(
            scores_no_tta, scores_with_tta, cv_groups, cv_organs
        ),
    }


def _compute_analysis_v2(
    comp_dir: Path,
    *,
    receipt_rel: str = DEFAULT_RECEIPT_REL,
    export_id: str = DEFAULT_EXPORT_ID,
    runs: Sequence[str] = ALL_RUNS,
    cache_name: str = "hubmap_cache_512_v1",
    image_size: int = 512,
    eval_size: int = 512,
    include_same_checkpoint_tta: bool = True,
) -> tuple[dict[str, dict[str, str]], dict[str, object], dict[str, object]]:
    """P1-2 ガード通過後に全定量集計・原寸 Dice・cluster bootstrap・同一 checkpoint TTA 診断を計算する。"""
    gate_info = verify_holdout_analysis_gate(comp_dir, receipt_rel=receipt_rel, export_id=export_id)
    dataset = load_or_build_dataset(
        comp_dir,
        CacheConfig(name=cache_name, image_size=image_size, eval_size=eval_size),
    )
    store = RunStore(comp_dir)
    cv_idx = dataset.split.cv_indices
    ho_idx = dataset.split.holdout_indices
    cv_targets = dataset.eval_masks[cv_idx]
    ho_targets = dataset.eval_masks[ho_idx]
    cv_df = dataset.train_df.iloc[cv_idx].reset_index(drop=True)
    ho_df = dataset.train_df.iloc[ho_idx].reset_index(drop=True)
    cv_organs = cv_df["organ"].astype(str).tolist()
    ho_organs = ho_df["organ"].astype(str).tolist()
    all_groups = make_donor_group_keys(dataset.train_df)
    cv_groups = [all_groups[int(i)] for i in cv_idx.tolist()]

    input_runs: dict[str, dict[str, str]] = {}
    per_run_oof_scores: dict[str, np.ndarray] = {}
    per_run_orig_oof_scores: dict[str, np.ndarray] = {}
    run_summary: dict[str, dict[str, float]] = {}

    for run_id in runs:
        rec = store.record(run_id)
        oof_path = store.artifact_path(run_id, "oof.npy")
        thr_path = store.artifact_path(run_id, "thresholds.npy")
        ho_path = store.artifact_path(run_id, "holdout_pred.npy")
        ho_thr_path = store.artifact_path(run_id, "holdout_thresholds.npy")

        for art_name, art_path in (
            ("oof.npy", oof_path),
            ("thresholds.npy", thr_path),
            ("holdout_pred.npy", ho_path),
            ("holdout_thresholds.npy", ho_thr_path),
        ):
            if file_sha256(art_path) != rec.artifacts.get(art_name):
                raise ValueError(f"{run_id}/{art_name} のハッシュが experiments.jsonl と不一致です")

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
        for organ in ORGAN_NAMES:
            k = f"dice_{organ}"
            if k in ho_bd:
                bd[f"holdout_{k}"] = ho_bd[k]

        # P2-1: 提出経路と同一の原寸拡大・二値化・RLE 往復による原寸 Dice
        orig_oof = _evaluate_orig_res_rle_dice(oof, thr, cv_df)
        orig_ho = _evaluate_orig_res_rle_dice(ho, ho_thr, ho_df)
        per_run_orig_oof_scores[run_id] = orig_oof
        bd["orig_res_oof_mean_dice"] = float(orig_oof.mean())
        bd["orig_res_holdout_mean_dice"] = float(orig_ho.mean())
        bd["orig_minus_512_oof"] = float(orig_oof.mean() - bd["mean_dice"])
        bd["orig_minus_512_holdout"] = float(orig_ho.mean() - bd["holdout_mean_dice"])
        run_summary[run_id] = bd

    # ペア検定（画像単位 + ドナー代理グループ cluster bootstrap の両方を記録）
    pairs: tuple[tuple[str, str, str], ...] = (
        ("E01_vs_E00_res768_resnet", "E00", "E01"),
        ("E02_vs_E00_stain_aug", "E00", "E02"),
        ("E03_vs_E00_organ_thr", "E00", "E03"),
        ("E04_vs_E00_convnext", "E00", "E04"),
        ("P6A_vs_E04_res768_convnext", "E04", "P6A"),
        ("P6B_vs_P6A_retrained_4way_tta", "P6A", "P6B"),
        ("P6C_vs_P6B_organ_thr", "P6B", "P6C"),
        ("P6C_vs_E00_total_gain", "E00", "P6C"),
    )
    paired_image: dict[str, dict[str, float]] = {}
    paired_cluster: dict[str, dict[str, float]] = {}
    paired_orig_cluster: dict[str, dict[str, float]] = {}
    for label, a, b in pairs:
        if a in per_run_oof_scores and b in per_run_oof_scores:
            paired_image[label] = _paired_bootstrap_ci(per_run_oof_scores[a], per_run_oof_scores[b])
            paired_cluster[label] = paired_cluster_bootstrap_ci(
                per_run_oof_scores[a], per_run_oof_scores[b], cv_groups, cv_organs
            )
            paired_orig_cluster[label] = paired_cluster_bootstrap_ci(
                per_run_orig_oof_scores[a], per_run_orig_oof_scores[b], cv_groups, cv_organs
            )

    # P2-2: P6A/P6B state_dict 比較と同一 checkpoint TTA 診断
    p6a_p6b_parity: dict[str, object] = {}
    same_ckpt_tta: dict[str, object] = {}
    if "P6A" in runs and "P6B" in runs:
        p6a_p6b_parity = _compare_p6a_p6b_state_dicts(store)
        if include_same_checkpoint_tta:
            p6a_oof = np.load(store.artifact_path("P6A", "oof.npy"))
            same_ckpt_tta = _evaluate_same_checkpoint_tta_on_p6a(
                comp_dir, store, p6a_oof, cv_targets, cv_organs, cv_groups
            )

    eval_masks_path = dataset.cache_files_dir / "eval_masks.npy"
    provenance_params: dict[str, object] = {
        "runs": list(runs),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "data_hash": dataset.data_hash,
        "cv_split_hash": dataset.split.cv_split_hash,
        "holdout_hash": dataset.split.holdout_hash,
        "cache_name": cache_name,
        "image_size": image_size,
        "eval_size": eval_size,
        "cache_manifest_sha256": str(dataset.cache_receipt["manifest_sha256"]),
        "eval_masks_sha256": file_sha256(eval_masks_path),
        "holdout_gate": gate_info,
    }

    results: dict[str, object] = {
        "holdout_gate": gate_info,
        "run_summary": run_summary,
        "paired_image_bootstrap": paired_image,
        "paired_cluster_bootstrap": paired_cluster,
        "paired_orig_res_cluster_bootstrap": paired_orig_cluster,
        "p6a_p6b_state_dict_parity": p6a_p6b_parity,
        "p6a_same_checkpoint_4way_tta": same_ckpt_tta,
    }
    return input_runs, provenance_params, results


def write_analysis_v2(
    comp_dir: Path = COMPETITION_DIR,
    *,
    output_rel: str = DEFAULT_OUTPUT_REL,
    receipt_rel: str = DEFAULT_RECEIPT_REL,
    export_id: str = DEFAULT_EXPORT_ID,
    runs: Sequence[str] = ALL_RUNS,
    cache_name: str = "hubmap_cache_512_v1",
    image_size: int = 512,
    eval_size: int = 512,
    include_same_checkpoint_tta: bool = True,
) -> Path:
    """分析証跡を新規書き出しする（既存ファイルの上書きは拒否する）。"""
    out_path = comp_dir / output_rel
    if out_path.exists():
        raise FileExistsError(
            f"既存の分析証跡を上書きできません（別ファイル名を指定してください）: {out_path}"
        )

    input_runs, params, results = _compute_analysis_v2(
        comp_dir,
        receipt_rel=receipt_rel,
        export_id=export_id,
        runs=runs,
        cache_name=cache_name,
        image_size=image_size,
        eval_size=eval_size,
        include_same_checkpoint_tta=include_same_checkpoint_tta,
    )
    code_files = {
        "src/analyze.py": file_sha256(comp_dir / "src" / "analyze.py"),
        "src/data.py": file_sha256(comp_dir / "src" / "data.py"),
        "src/metric.py": file_sha256(comp_dir / "src" / "metric.py"),
        "src/models.py": file_sha256(comp_dir / "src" / "models.py"),
        "src/split.py": file_sha256(comp_dir / "src" / "split.py"),
    }
    manifest = AnalysisManifest(
        analysis_id="p7_error_analysis_v2",
        competition_id=comp_dir.name,
        input_runs=input_runs,
        code_files=code_files,
        parameters=params,
        results=results,
        external_outputs={},
    )
    write_analysis_bundle(out_path, manifest)
    return out_path


def verify_analysis_v2(
    comp_dir: Path = COMPETITION_DIR,
    *,
    output_rel: str = DEFAULT_OUTPUT_REL,
    receipt_rel: str = DEFAULT_RECEIPT_REL,
    export_id: str = DEFAULT_EXPORT_ID,
    include_same_checkpoint_tta: bool = True,
) -> dict[str, object]:
    """既存の分析証跡を書き換えずに読み取り専用で `analysis_reproduced` 検証する。"""
    out_path = comp_dir / output_rel
    if not out_path.is_file():
        raise FileNotFoundError(f"検証対象の分析証跡が存在しません: {out_path}")

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    runs = tuple(str(r) for r in doc["parameters"]["runs"])
    cache_name = str(doc["parameters"].get("cache_name", "hubmap_cache_512_v1"))
    image_size = int(doc["parameters"].get("image_size", 512))
    eval_size = int(doc["parameters"].get("eval_size", 512))

    # 同一 checkpoint TTA は GPU 浮動小数点の微小誤差（1e-5 程度）を許容する
    tolerances: dict[str, float] = {}
    if include_same_checkpoint_tta:
        for key in (
            "mean_dice",
            "dice_kidney",
            "dice_largeintestine",
            "dice_lung",
            "dice_prostate",
            "dice_spleen",
        ):
            tolerances[f"p6a_same_checkpoint_4way_tta.with_4way_tta.{key}"] = 1e-4
        for idx in range(5):
            tolerances[f"p6a_same_checkpoint_4way_tta.fold_diffs[{idx}]"] = 1e-4
        for bkey in ("image_bootstrap", "cluster_bootstrap"):
            for mkey in (
                "mean_diff",
                "ci95_low",
                "ci95_high",
                "improved_fraction",
                "worsened_fraction",
            ):
                tolerances[f"p6a_same_checkpoint_4way_tta.{bkey}.{mkey}"] = 1e-4

    report = audit_analysis_bundle(
        out_path,
        cv_store=RunStore(comp_dir),
        repo_root=comp_dir,
        recompute=lambda _m: _compute_analysis_v2(
            comp_dir,
            receipt_rel=receipt_rel,
            export_id=export_id,
            runs=runs,
            cache_name=cache_name,
            image_size=image_size,
            eval_size=eval_size,
            include_same_checkpoint_tta=include_same_checkpoint_tta,
        )[2],
        policy=ReconciliationPolicy(tolerances=tolerances),
        require_level="analysis_reproduced",
    )
    return {
        "output": str(out_path),
        "level": report.level,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#078 P7 分析証跡の生成・読み取り専用検証")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="新規に分析証跡を生成（既存上書き拒否）")
    mode.add_argument("--verify", action="store_true", help="既存証跡を読み取り専用で再構築検証")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_REL)
    parser.add_argument("--receipt", type=str, default=DEFAULT_RECEIPT_REL)
    parser.add_argument("--export-id", type=str, default=DEFAULT_EXPORT_ID)
    args = parser.parse_args(argv)

    if args.write:
        out_path = write_analysis_v2(
            COMPETITION_DIR,
            output_rel=args.output,
            receipt_rel=args.receipt,
            export_id=args.export_id,
        )
        print(json.dumps({"written": str(out_path)}, indent=2))
        return 0

    res = verify_analysis_v2(
        COMPETITION_DIR,
        output_rel=args.output,
        receipt_rel=args.receipt,
        export_id=args.export_id,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
