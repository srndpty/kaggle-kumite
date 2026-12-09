"""#078 HuBMAP + HPA の P7 エラー分析・原寸 Dice 診断・同一 checkpoint TTA 診断・cluster bootstrap。

主なコマンド:
- `--write --output analysis_p7_v3.json [--historical-export-audit]`:
  選定 receipt (`verify_selection`)・export (`audit_export`) の意味的監査を通過した上で新規生成（既存上書き拒否）
- `--verify --output analysis_p7_v3.json [--historical-export-audit]`:
  既存証跡を書き換えずに読み取り専用で入力契約（`input_runs` / `parameters`）および結果の `analysis_reproduced` 検証
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from data import CacheConfig, HubmapDatasetBundle, load_or_build_dataset
from experiment import (
    build_export_contract,
    build_holdout_reconciler,
    load_plan_bundle,
    make_oof_assessor,
    parse_recipe_and_attempt,
)
from metric import (
    ORGAN_NAMES,
    decode_mask_rle,
    dice_coefficient,
    encode_mask_rle,
    organ_breakdown_dice,
    per_image_dice_from_probs,
    thresholds_for_organs,
)
from models import EncoderUNet, logits_to_probs, predict_logits_array, reload_and_predict_probs
from PIL import Image
from split import make_donor_group_keys

from kumite.contracts import (
    AnalysisManifest,
    ReconciliationPolicy,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import audit_export, verify_selection
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
ALL_RUNS: tuple[str, ...] = ("E00", "E01", "E02", "E03", "E04", "E05", "P6A", "P6B", "P6C")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 78
DEFAULT_PLAN_FILE = "selection-p6.toml"
DEFAULT_RECEIPT_REL = "outputs/selection-p6.json"
DEFAULT_EXPORT_ID = "F00"
DEFAULT_OUTPUT_REL = "analysis_p7_v3.json"


def verify_holdout_analysis_gate(
    comp_dir: Path,
    *,
    plan_file: str = DEFAULT_PLAN_FILE,
    receipt_rel: str = DEFAULT_RECEIPT_REL,
    export_id: str = DEFAULT_EXPORT_ID,
    audit_mode: Literal["published_contract", "custom_audit"] = "published_contract",
    dataset: HubmapDatasetBundle | None = None,
) -> dict[str, object]:
    """隔離ホールドアウト採点の前提として、選定 receipt と export を Quality Gate v3 監査 API で意味的に検証する。"""
    receipt_path = comp_dir / receipt_rel
    if not receipt_path.is_file():
        raise ValueError(
            f"最終選定 receipt が未確定のためホールドアウト分析を拒否しました: {receipt_path}"
        )

    bundle = load_plan_bundle(comp_dir, plan_file)
    base_recipe = bundle.recipes[bundle.candidates[0]]
    ds = (
        dataset
        if dataset is not None
        else load_or_build_dataset(
            comp_dir,
            CacheConfig(
                name=base_recipe.cache_name,
                image_size=base_recipe.image_size,
                eval_size=bundle.common.eval_size,
            ),
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
            split_version=bundle.split_version,
        )
    )

    cv_store = RunStore(comp_dir)
    plan = bundle.to_selection_plan()
    assess = make_oof_assessor(ds)

    # 1. Selection receipt を事前計画・全候補 run の再採点結果と完全照合
    selected = verify_selection(cv_store, plan, receipt_path, assess)

    # 2. Export の存在と全成果物・スキーマ・holdout_evidence 再構築照合を監査
    export_store = RunStore(comp_dir / "outputs" / "exports")
    try:
        export_record = export_store.record(export_id)
    except LookupError as exc:
        raise ValueError(
            f"最終 export {export_id!r} が未公開のためホールドアウト分析を拒否しました"
        ) from exc

    winner_recipe_id, _ = parse_recipe_and_attempt(selected.winner, bundle.recipes)
    winner_recipe = bundle.recipes[winner_recipe_id]
    export_contract = build_export_contract(comp_dir, ds, winner_recipe)
    reconciler = build_holdout_reconciler(comp_dir, ds, winner_run_id=selected.winner)

    audit_report = audit_export(
        export_store,
        export_id,
        artifact_contract=export_contract,
        reconcilers={"holdout_evidence.json": reconciler},
        audit_mode=audit_mode,
    )
    expected_level = (
        "semantic_reverified" if audit_mode == "published_contract" else "custom_audited"
    )
    if audit_report.level != expected_level:
        raise ValueError(
            f"export {export_id!r} の監査レベルが要件を満たしません: "
            f"{audit_report.level!r} != {expected_level!r}"
        )

    # 3. Receipt と Export が同一の選定結果（全候補 cv_evidence.json ハッシュ集合）に由来することを照合
    export_ev_path = (
        export_store.artifact_path(export_id, "holdout_evidence.json").parent
        / "export_evidence.json"
    )
    if not export_ev_path.is_file():
        raise ValueError(f"export {export_id!r} に export_evidence.json がありません")
    export_ev_doc = json.loads(export_ev_path.read_text(encoding="utf-8"))
    export_inputs: dict[str, str] = dict(export_ev_doc["record"]["inputs"])
    export_candidate_ev = {
        k[len("cv:") : -len("/cv_evidence.json")]: v
        for k, v in export_inputs.items()
        if k.startswith("cv:") and k.endswith("/cv_evidence.json")
    }
    if export_candidate_ev != dict(selected.evidence):
        raise ValueError(
            f"選定 receipt ({receipt_rel}) と export {export_id!r} の候補証跡が一致しません: "
            f"receipt={sorted(selected.evidence)}, export={sorted(export_candidate_ev)}"
        )

    # 4. holdout_evidence.json とデータ・分割・勝者 run の対応を確認
    ho_ev_path = export_store.artifact_path(export_id, "holdout_evidence.json")
    ho_ev_doc = json.loads(ho_ev_path.read_text(encoding="utf-8"))
    if ho_ev_doc.get("winner_run_id") != selected.winner:
        raise ValueError(
            f"holdout_evidence.json の winner ({ho_ev_doc.get('winner_run_id')!r}) と "
            f"選定勝者 ({selected.winner!r}) が一致しません"
        )
    if ho_ev_doc.get("holdout_hash") != ds.split.holdout_hash:
        raise ValueError("holdout_evidence.json の holdout_hash が現在の分割と一致しません")
    if int(ho_ev_doc.get("n_holdout", -1)) != int(ds.split.holdout_indices.size):
        raise ValueError("holdout_evidence.json の n_holdout が現在の分割と一致しません")
    if export_record.data_hash != ds.data_hash:
        raise ValueError("export レコードの data_hash が現在の正本と一致しません")

    return {
        "winner": selected.winner,
        "plan_file": plan_file,
        "receipt_rel": receipt_rel,
        "receipt_sha256": file_sha256(receipt_path),
        "export_id": export_id,
        "export_audit_mode": audit_mode,
        "export_audit_level": audit_report.level,
        "export_evidence_sha256": file_sha256(export_ev_path),
        "export_holdout_evidence_sha256": file_sha256(ho_ev_path),
        "verified_candidate_evidence": dict(sorted(selected.evidence.items())),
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
        pred_rle = encode_mask_rle(pred_mask)
        pred_decoded = decode_mask_rle(pred_rle, (h, w))
        true_str = "" if pd.isna(rle_val) else str(rle_val)
        true_mask = decode_mask_rle(true_str, (h, w))
        scores[idx] = dice_coefficient(pred_decoded, true_mask)
    return scores


def _verified_model_bundle_path(store: RunStore, run_id: str, filename: str) -> tuple[Path, str]:
    """モデルバンドルの実ファイル SHA-256 を experiments.jsonl 登録ハッシュと照合してから返す。"""
    rec = store.record(run_id)
    path = store.artifact_path(run_id, filename)
    actual_sha = file_sha256(path)
    expected_sha = rec.artifacts.get(filename)
    if actual_sha != expected_sha:
        raise ValueError(
            f"{run_id}/{filename} のハッシュが experiments.jsonl と不一致です: "
            f"{actual_sha} != {expected_sha}"
        )
    return path, actual_sha


def _compare_p6a_p6b_state_dicts(p6a_bundle_path: Path, p6b_bundle_path: Path) -> dict[str, object]:
    """ハッシュ照合済みの P6A と P6B の各 fold state_dict テンソル一致を検査する。"""
    b_a: dict[str, Any] = torch.load(p6a_bundle_path, map_location="cpu", weights_only=False)
    b_b: dict[str, Any] = torch.load(p6b_bundle_path, map_location="cpu", weights_only=False)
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
    ds512: HubmapDatasetBundle,
    ds768: HubmapDatasetBundle,
    p6a_bundle_path: Path,
    p6a_bundle_sha: str,
    p6a_saved_oof: np.ndarray,
    cv_targets: np.ndarray,
    cv_organs: list[str],
    cv_groups: list[str],
) -> dict[str, object]:
    """512px/768px キャッシュの同一性を確認した上で、P6A 保存済みモデル単体の 4-way geometric TTA 効果を計測する。"""
    if ds768.data_hash != ds512.data_hash:
        raise ValueError("768px キャッシュと 512px キャッシュの data_hash が一致しません")
    if ds768.split.cv_split_hash != ds512.split.cv_split_hash:
        raise ValueError("768px キャッシュと 512px キャッシュの cv_split_hash が一致しません")
    if not np.array_equal(
        ds768.train_df["id"].astype(np.int64).to_numpy(),
        ds512.train_df["id"].astype(np.int64).to_numpy(),
    ):
        raise ValueError("768px キャッシュと 512px キャッシュの画像 ID 順序が一致しません")

    payload: dict[str, Any] = torch.load(p6a_bundle_path, map_location="cpu", weights_only=False)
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
        "checkpoint_sha256": p6a_bundle_sha,
        "cache_768_manifest_sha256": str(ds768.cache_receipt["manifest_sha256"]),
        "no_tta": bd_no,
        "with_4way_tta": bd_with,
        "fold_diffs": fold_diffs,
        "n_folds_improved": int(sum(d > 0.0 for d in fold_diffs)),
        "image_bootstrap": _paired_bootstrap_ci(scores_no_tta, scores_with_tta),
        "cluster_bootstrap": paired_cluster_bootstrap_ci(
            scores_no_tta, scores_with_tta, cv_groups, cv_organs
        ),
    }


def _evaluate_existing_export_rle_parity(
    comp_dir: Path,
    export_id: str,
    ds_infer: HubmapDatasetBundle,
) -> dict[str, object]:
    """保存済み export のモデル＋臓器別閾値からローカル test.csv を再推論し、submission.csv の復号マスクと厳密照合する。"""
    export_store = RunStore(comp_dir / "outputs" / "exports")
    cv_store = RunStore(comp_dir)
    sub_path = export_store.artifact_path(export_id, "submission.csv")
    export_dir = sub_path.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if (export_dir / "model_bundle.pt").is_file():
        bundle_pt = export_dir / "model_bundle.pt"
        pt_payload: dict[str, Any] = torch.load(bundle_pt, map_location="cpu", weights_only=False)
        org_thr = {str(k): float(v) for k, v in pt_payload.get("organ_thresholds", {}).items()}
        reloaded_probs = reload_and_predict_probs(bundle_pt, ds_infer.test_images, device=device)
    else:
        bundle_json = json.loads((export_dir / "model_bundle.json").read_text(encoding="utf-8"))
        parent_run_id = str(bundle_json["parents"][0])
        p_bundle_pt, _ = _verified_model_bundle_path(cv_store, parent_run_id, "model_bundle.pt")
        org_thr = {
            str(k): float(v) for k, v in bundle_json.get("mean_organ_thresholds", {}).items()
        }
        reloaded_probs = reload_and_predict_probs(p_bundle_pt, ds_infer.test_images, device=device)

    test_thrs = thresholds_for_organs(
        ds_infer.test_df["organ"].astype(str).tolist(), org_thr, default=0.5
    )
    sub_df = pd.read_csv(sub_path, dtype={"id": str, "rle": str}, keep_default_na=False)

    per_image: list[dict[str, object]] = []
    all_exact = True
    for t_idx, (img_id, h, w, sub_rle) in enumerate(
        zip(
            ds_infer.test_df["id"].astype(int).tolist(),
            ds_infer.test_df["img_height"].astype(int).tolist(),
            ds_infer.test_df["img_width"].astype(int).tolist(),
            sub_df["rle"].tolist(),
            strict=True,
        )
    ):
        sub_mask = decode_mask_rle(str(sub_rle), (h, w))
        prob_orig = np.asarray(
            Image.fromarray(np.clip(reloaded_probs[t_idx], 0.0, 1.0).astype(np.float32)).resize(
                (w, h), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        reloaded_rle = encode_mask_rle(prob_orig >= float(test_thrs[t_idx]))
        reloaded_mask = decode_mask_rle(reloaded_rle, (h, w))
        exact = bool(np.array_equal(sub_mask, reloaded_mask))
        mask_dice = dice_coefficient(sub_mask, reloaded_mask)
        if not exact:
            all_exact = False
        per_image.append(
            {
                "id": img_id,
                "exact_mask_equal": exact,
                "mask_dice": mask_dice,
                "sub_fg_pixels": int(sub_mask.sum()),
                "reloaded_fg_pixels": int(reloaded_mask.sum()),
                "sub_mask_sha256": array_sha256(sub_mask),
                "reloaded_mask_sha256": array_sha256(reloaded_mask),
            }
        )

    return {
        "export_id": export_id,
        "submission_csv_sha256": file_sha256(sub_path),
        "all_exact_mask_equal": all_exact,
        "images": per_image,
    }


def _compute_analysis_v2(
    comp_dir: Path,
    *,
    plan_file: str = DEFAULT_PLAN_FILE,
    receipt_rel: str = DEFAULT_RECEIPT_REL,
    export_id: str = DEFAULT_EXPORT_ID,
    audit_mode: Literal["published_contract", "custom_audit"] = "published_contract",
    runs: Sequence[str] = ALL_RUNS,
    cache_name: str = "hubmap_cache_512_v1",
    image_size: int = 512,
    eval_size: int = 512,
    include_same_checkpoint_tta: bool = True,
    include_export_rle_parity: bool = True,
) -> tuple[dict[str, dict[str, str]], dict[str, object], dict[str, object]]:
    """意味的ホールドアウトガード通過後に全定量集計・原寸 Dice・cluster bootstrap・TTA・エラー分析を計算する。"""
    dataset = load_or_build_dataset(
        comp_dir,
        CacheConfig(name=cache_name, image_size=image_size, eval_size=eval_size),
    )
    gate_info = verify_holdout_analysis_gate(
        comp_dir,
        plan_file=plan_file,
        receipt_rel=receipt_rel,
        export_id=export_id,
        audit_mode=audit_mode,
        dataset=dataset if not include_same_checkpoint_tta else None,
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
    cv_ids = cv_df["id"].astype(int).tolist()
    all_groups = make_donor_group_keys(dataset.train_df)
    cv_groups = [all_groups[int(i)] for i in cv_idx.tolist()]

    input_runs: dict[str, dict[str, str]] = {}
    per_run_oof_scores: dict[str, np.ndarray] = {}
    per_run_orig_oof_scores: dict[str, np.ndarray] = {}
    run_summary: dict[str, dict[str, float]] = {}

    for run_id in runs:
        rec = store.record(run_id)
        # P2-1: 各 run が現在の正本データ・CV 分割に対応していることを明示照合
        if rec.data_hash != dataset.data_hash:
            raise ValueError(
                f"{run_id} の data_hash が現在の正本と不一致です: {rec.data_hash} != {dataset.data_hash}"
            )
        if rec.split_hash != dataset.split.cv_split_hash:
            raise ValueError(
                f"{run_id} の split_hash が現在の CV 分割と不一致です: "
                f"{rec.split_hash} != {dataset.split.cv_split_hash}"
            )

        oof_path = store.artifact_path(run_id, "oof.npy")
        thr_path = store.artifact_path(run_id, "thresholds.npy")
        ho_path = store.artifact_path(run_id, "holdout_pred.npy")
        ho_thr_path = store.artifact_path(run_id, "holdout_thresholds.npy")

        run_hashes: dict[str, str] = {}
        for art_name, art_path in (
            ("oof.npy", oof_path),
            ("thresholds.npy", thr_path),
            ("holdout_pred.npy", ho_path),
            ("holdout_thresholds.npy", ho_thr_path),
        ):
            actual_sha = file_sha256(art_path)
            if actual_sha != rec.artifacts.get(art_name):
                raise ValueError(f"{run_id}/{art_name} のハッシュが experiments.jsonl と不一致です")
            run_hashes[art_name] = actual_sha
        input_runs[run_id] = run_hashes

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

        orig_oof = _evaluate_orig_res_rle_dice(oof, thr, cv_df)
        orig_ho = _evaluate_orig_res_rle_dice(ho, ho_thr, ho_df)
        per_run_orig_oof_scores[run_id] = orig_oof
        bd["orig_res_oof_mean_dice"] = float(orig_oof.mean())
        bd["orig_res_holdout_mean_dice"] = float(orig_ho.mean())
        bd["orig_minus_512_oof"] = float(orig_oof.mean() - bd["mean_dice"])
        bd["orig_minus_512_holdout"] = float(orig_ho.mean() - bd["holdout_mean_dice"])
        run_summary[run_id] = bd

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

    # P2-2: P6A/P6B モデルバンドルをロード前にハッシュ照合・input_runs へ登録し、768px キャッシュも固定
    p6a_p6b_parity: dict[str, object] = {}
    same_ckpt_tta: dict[str, object] = {}
    ds768: HubmapDatasetBundle | None = None
    if "P6A" in runs and "P6B" in runs:
        p6a_pt, p6a_sha = _verified_model_bundle_path(store, "P6A", "model_bundle.pt")
        p6b_pt, p6b_sha = _verified_model_bundle_path(store, "P6B", "model_bundle.pt")
        input_runs["P6A"]["model_bundle.pt"] = p6a_sha
        input_runs["P6B"]["model_bundle.pt"] = p6b_sha
        p6a_p6b_parity = _compare_p6a_p6b_state_dicts(p6a_pt, p6b_pt)
        if include_same_checkpoint_tta:
            ds768 = load_or_build_dataset(
                comp_dir,
                CacheConfig(name="hubmap_cache_768_v1", image_size=768, eval_size=512),
            )
            p6a_oof = np.load(store.artifact_path("P6A", "oof.npy"))
            same_ckpt_tta = _evaluate_same_checkpoint_tta_on_p6a(
                dataset, ds768, p6a_pt, p6a_sha, p6a_oof, cv_targets, cv_organs, cv_groups
            )

    # P3-1: 旧 v1 のエラー分析項目（臓器別 P/R・面積帯別 Dice・ワースト 10）も完全収録
    winner_id = str(gate_info["winner"])
    winner_organ_error: dict[str, dict[str, float]] = {}
    area_band_dice: dict[str, dict[str, float]] = {}
    winner_worst10: list[dict[str, Any]] = []
    if winner_id in per_run_oof_scores:
        w_oof = np.load(store.artifact_path(winner_id, "oof.npy"))
        w_thr = np.load(store.artifact_path(winner_id, "thresholds.npy"))
        w_scores = per_run_oof_scores[winner_id]
        true_ratios = cv_targets.mean(axis=(1, 2)).astype(np.float64)
        pred_masks = w_oof >= w_thr[:, None, None]
        pred_ratios = pred_masks.mean(axis=(1, 2)).astype(np.float64)
        org_arr = np.asarray(cv_organs, dtype=object)

        for organ in ORGAN_NAMES:
            m = org_arr == organ
            t_sub = cv_targets[m].astype(bool)
            p_sub = pred_masks[m]
            tp = int(np.logical_and(t_sub, p_sub).sum())
            fp = int(np.logical_and(~t_sub, p_sub).sum())
            fn = int(np.logical_and(t_sub, ~p_sub).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            winner_organ_error[organ] = {
                "n_images": int(m.sum()),
                "mean_dice": float(w_scores[m].mean()),
                "pixel_precision": float(prec),
                "pixel_recall": float(rec_v),
                "mean_true_fg_ratio": float(true_ratios[m].mean()),
                "mean_pred_fg_ratio": float(pred_ratios[m].mean()),
                "empty_pred_count": int(np.sum(pred_ratios[m] == 0.0)),
            }

        q1, q2 = np.quantile(true_ratios, [1.0 / 3.0, 2.0 / 3.0])
        for band_name, mask_b in (
            ("small_fg", true_ratios <= q1),
            ("medium_fg", (true_ratios > q1) & (true_ratios <= q2)),
            ("large_fg", true_ratios > q2),
        ):
            band_entry: dict[str, float] = {
                "n_images": int(mask_b.sum()),
                f"{winner_id}_mean_dice": float(w_scores[mask_b].mean()),
            }
            if "E00" in per_run_oof_scores:
                band_entry["E00_mean_dice"] = float(per_run_oof_scores["E00"][mask_b].mean())
            if "E01" in per_run_oof_scores:
                band_entry["E01_mean_dice"] = float(per_run_oof_scores["E01"][mask_b].mean())
            area_band_dice[band_name] = band_entry

        worst_order = np.argsort(w_scores)[:10]
        winner_worst10 = [
            {
                "id": int(cv_ids[int(i)]),
                "organ": str(cv_organs[int(i)]),
                "dice": float(w_scores[int(i)]),
                "true_fg_ratio": float(true_ratios[int(i)]),
                "pred_fg_ratio": float(pred_ratios[int(i)]),
            }
            for i in worst_order.tolist()
        ]

    # 補足: 既存 export の実データ最終 RLE マスクパリティ診断（読み取り専用）
    export_rle_parity: dict[str, object] = {}
    if include_export_rle_parity:
        infer_ds = ds768 if ds768 is not None else dataset
        export_rle_parity = _evaluate_existing_export_rle_parity(comp_dir, export_id, infer_ds)

    eval_masks_path = dataset.cache_files_dir / "eval_masks.npy"
    provenance_params: dict[str, object] = {
        "runs": list(runs),
        "plan_file": plan_file,
        "receipt_rel": receipt_rel,
        "export_id": export_id,
        "audit_mode": audit_mode,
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
    if ds768 is not None:
        provenance_params["cache_768_manifest_sha256"] = str(ds768.cache_receipt["manifest_sha256"])

    results: dict[str, object] = {
        "holdout_gate": gate_info,
        "run_summary": run_summary,
        "paired_image_bootstrap": paired_image,
        "paired_cluster_bootstrap": paired_cluster,
        "paired_orig_res_cluster_bootstrap": paired_orig_cluster,
        "p6a_p6b_state_dict_parity": p6a_p6b_parity,
        "p6a_same_checkpoint_4way_tta": same_ckpt_tta,
        "winner_organ_error": winner_organ_error,
        "area_band_dice": area_band_dice,
        "winner_worst10": winner_worst10,
        "export_rle_mask_parity": export_rle_parity,
    }
    return input_runs, provenance_params, results


def write_analysis_v2(
    comp_dir: Path = COMPETITION_DIR,
    *,
    output_rel: str = DEFAULT_OUTPUT_REL,
    plan_file: str = DEFAULT_PLAN_FILE,
    receipt_rel: str = DEFAULT_RECEIPT_REL,
    export_id: str = DEFAULT_EXPORT_ID,
    audit_mode: Literal["published_contract", "custom_audit"] = "published_contract",
    runs: Sequence[str] = ALL_RUNS,
    cache_name: str = "hubmap_cache_512_v1",
    image_size: int = 512,
    eval_size: int = 512,
    include_same_checkpoint_tta: bool = True,
    include_export_rle_parity: bool = True,
) -> Path:
    """分析証跡を新規書き出しする（既存ファイルの上書きは拒否する）。"""
    out_path = comp_dir / output_rel
    if out_path.exists():
        raise FileExistsError(
            f"既存の分析証跡を上書きできません（別ファイル名を指定してください）: {out_path}"
        )

    input_runs, params, results = _compute_analysis_v2(
        comp_dir,
        plan_file=plan_file,
        receipt_rel=receipt_rel,
        export_id=export_id,
        audit_mode=audit_mode,
        runs=runs,
        cache_name=cache_name,
        image_size=image_size,
        eval_size=eval_size,
        include_same_checkpoint_tta=include_same_checkpoint_tta,
        include_export_rle_parity=include_export_rle_parity,
    )
    code_files = {
        "src/analyze.py": file_sha256(comp_dir / "src" / "analyze.py"),
        "src/data.py": file_sha256(comp_dir / "src" / "data.py"),
        "src/experiment.py": file_sha256(comp_dir / "src" / "experiment.py"),
        "src/metric.py": file_sha256(comp_dir / "src" / "metric.py"),
        "src/models.py": file_sha256(comp_dir / "src" / "models.py"),
        "src/split.py": file_sha256(comp_dir / "src" / "split.py"),
    }
    manifest = AnalysisManifest(
        analysis_id="p7_error_analysis_v3",
        competition_id=comp_dir.name,
        input_runs=input_runs,
        code_files=code_files,
        parameters=params,
        results=results,
        external_outputs={},
    )
    write_analysis_bundle(out_path, manifest)
    return out_path


def _recompute_and_verify_provenance(
    manifest: AnalysisManifest,
    *,
    comp_dir: Path,
    plan_file: str,
    receipt_rel: str,
    export_id: str,
    audit_mode: Literal["published_contract", "custom_audit"],
    runs: Sequence[str],
    cache_name: str,
    image_size: int,
    eval_size: int,
    include_same_checkpoint_tta: bool,
    include_export_rle_parity: bool,
) -> Mapping[str, object]:
    """P2-1: 再計算した input_runs と parameters が保存済み manifest と完全一致することを検証してから結果を返す。"""
    actual_inputs, actual_params, actual_results = _compute_analysis_v2(
        comp_dir,
        plan_file=plan_file,
        receipt_rel=receipt_rel,
        export_id=export_id,
        audit_mode=audit_mode,
        runs=runs,
        cache_name=cache_name,
        image_size=image_size,
        eval_size=eval_size,
        include_same_checkpoint_tta=include_same_checkpoint_tta,
        include_export_rle_parity=include_export_rle_parity,
    )
    saved_inputs = {k: dict(v) for k, v in manifest.input_runs.items()}
    if actual_inputs != saved_inputs:
        raise ValueError("AnalysisManifest の input_runs 契約が現在の成果物と一致しません")
    if actual_params != dict(manifest.parameters):
        raise ValueError(
            "AnalysisManifest の parameters（入力 provenance 契約）が現在と一致しません"
        )
    return actual_results


def verify_analysis_v2(
    comp_dir: Path = COMPETITION_DIR,
    *,
    output_rel: str = DEFAULT_OUTPUT_REL,
    plan_file: str | None = None,
    receipt_rel: str | None = None,
    export_id: str | None = None,
    audit_mode: Literal["published_contract", "custom_audit"] | None = None,
    include_same_checkpoint_tta: bool = True,
    include_export_rle_parity: bool = True,
) -> dict[str, object]:
    """既存の分析証跡を書き換えずに読み取り専用で入力契約および `analysis_reproduced` を検証する。"""
    out_path = comp_dir / output_rel
    if not out_path.is_file():
        raise FileNotFoundError(f"検証対象の分析証跡が存在しません: {out_path}")

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    params = doc["parameters"]
    runs = tuple(str(r) for r in params["runs"])
    eff_plan = plan_file or str(params.get("plan_file", DEFAULT_PLAN_FILE))
    eff_receipt = receipt_rel or str(params.get("receipt_rel", DEFAULT_RECEIPT_REL))
    eff_export = export_id or str(params.get("export_id", DEFAULT_EXPORT_ID))
    eff_mode_raw = audit_mode or str(params.get("audit_mode", "published_contract"))
    eff_mode: Literal["published_contract", "custom_audit"] = (
        "custom_audit" if eff_mode_raw == "custom_audit" else "published_contract"
    )
    cache_name = str(params.get("cache_name", "hubmap_cache_512_v1"))
    image_size = int(params.get("image_size", 512))
    eval_size = int(params.get("eval_size", 512))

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

    def _recompute(manifest: AnalysisManifest) -> Mapping[str, object]:
        return _recompute_and_verify_provenance(
            manifest,
            comp_dir=comp_dir,
            plan_file=eff_plan,
            receipt_rel=eff_receipt,
            export_id=eff_export,
            audit_mode=eff_mode,
            runs=runs,
            cache_name=cache_name,
            image_size=image_size,
            eval_size=eval_size,
            include_same_checkpoint_tta=include_same_checkpoint_tta,
            include_export_rle_parity=include_export_rle_parity,
        )

    report = audit_analysis_bundle(
        out_path,
        cv_store=RunStore(comp_dir),
        repo_root=comp_dir,
        recompute=_recompute,
        policy=ReconciliationPolicy(tolerances=tolerances),
        require_level="analysis_reproduced",
    )
    return {
        "output": str(out_path),
        "level": report.level,
        "audit_mode": eff_mode,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#078 P7 分析証跡の生成・読み取り専用検証")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="新規に分析証跡を生成（既存上書き拒否）")
    mode.add_argument("--verify", action="store_true", help="既存証跡を読み取り専用で再構築検証")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_REL)
    parser.add_argument("--plan", type=str, default=DEFAULT_PLAN_FILE)
    parser.add_argument("--receipt", type=str, default=DEFAULT_RECEIPT_REL)
    parser.add_argument("--export-id", type=str, default=DEFAULT_EXPORT_ID)
    parser.add_argument(
        "--historical-export-audit",
        action="store_true",
        help="過去ソース時点で公開済みの historical export を custom_audit（全成果物ハッシュ・スキーマ・再構築照合）で監査する",
    )
    args = parser.parse_args(argv)
    audit_mode: Literal["published_contract", "custom_audit"] = (
        "custom_audit" if args.historical_export_audit else "published_contract"
    )

    if args.write:
        out_path = write_analysis_v2(
            COMPETITION_DIR,
            output_rel=args.output,
            plan_file=args.plan,
            receipt_rel=args.receipt,
            export_id=args.export_id,
            audit_mode=audit_mode,
        )
        print(json.dumps({"written": str(out_path), "audit_mode": audit_mode}, indent=2))
        return 0

    res = verify_analysis_v2(
        COMPETITION_DIR,
        output_rel=args.output,
        plan_file=args.plan,
        receipt_rel=args.receipt,
        export_id=args.export_id,
        audit_mode=audit_mode,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
