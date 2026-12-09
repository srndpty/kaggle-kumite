"""#087 BirdCLEF 2023 の P7 エラー分析と AnalysisManifest (`analysis_p7_v2.json`) 生成・再検証。

主なコマンド:
- `--write [--receipt outputs/selection-p6.json] [--plan selection-p6.toml] [--output analysis_p7_v2.json]`
- `--verify [--output analysis_p7_v2.json]`
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from data import (
    CacheConfig,
    build_mel_basis,
    is_east_africa,
    load_or_build_dataset,
    pad_or_crop_waveform,
    read_audio_mono,
    waveform_to_logmel,
)
from experiment import (
    cache_config_from_common,
    load_plan_bundle,
    make_oof_assessor,
)
from export import BUNDLE_FILENAME
from metric import group_bootstrap_padded_cmap_diff, padded_cmap, per_class_padded_ap
from model import reload_and_predict_probs
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from kumite.contracts import (
    AnalysisManifest,
    ReconciliationPolicy,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_selection
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
ALL_RUN_IDS: tuple[str, ...] = ("E00", "E01", "E02", "E03", "E04", "E05", "E08", "E07", "E06")
CODE_FILES: tuple[str, ...] = (
    "competitions/087-birdclef-2023/src/analyze.py",
    "competitions/087-birdclef-2023/src/data.py",
    "competitions/087-birdclef-2023/src/experiment.py",
    "competitions/087-birdclef-2023/src/export.py",
    "competitions/087-birdclef-2023/src/metric.py",
    "competitions/087-birdclef-2023/src/model.py",
    "competitions/087-birdclef-2023/src/split.py",
)
BOOTSTRAP_RESAMPLES = 200
BOOTSTRAP_SEED = 87
PREPROC_DIAG_SAMPLES = 16


def _unpadded_macro_ap(
    y_true: NDArray[np.uint8],
    y_pred: NDArray[np.floating],
    *,
    class_mask: NDArray[np.bool_] | None = None,
) -> tuple[float, int, int]:
    """実陽性が 1 件以上あるクラスのみに対する通常 macro AP とクラス数を返す。"""
    n_classes = y_true.shape[1]
    mask = np.ones(n_classes, dtype=bool) if class_mask is None else class_mask
    aps: list[float] = []
    n_pos_cls = 0
    n_zero_cls = 0
    for idx in range(n_classes):
        if not mask[idx]:
            continue
        col_y = y_true[:, idx]
        if int(col_y.sum()) == 0:
            n_zero_cls += 1
            continue
        n_pos_cls += 1
        aps.append(float(average_precision_score(col_y, y_pred[:, idx])))
    mean_ap = float(np.mean(aps)) if aps else 0.0
    return mean_ap, n_pos_cls, n_zero_cls


def _calibration_metrics(
    y_true: NDArray[np.uint8], y_pred: NDArray[np.floating]
) -> dict[str, float]:
    """BCE（Binary Cross-Entropy）と Brier score（MSE）を算出する。"""
    t = y_true.astype(np.float64)
    p = np.clip(y_pred.astype(np.float64), 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(t * np.log(p) + (1.0 - t) * np.log(1.0 - p)))
    brier = float(np.mean((y_pred.astype(np.float64) - t) ** 2))
    return {"bce": round(bce, 6), "brier_score": round(brier, 6)}


def _compute_sampler_budget(
    splits: list[tuple[NDArray[np.int64], NDArray[np.int64]]],
    *,
    batch_size: int,
    steps_per_epoch: int,
    epochs: int,
) -> dict[str, Any]:
    """E00 (uniform) と E03 (inv_sqrt) の各 fold 学習行数・ステップ数を厳密集計する。"""
    e03_epoch_size = max(batch_size, steps_per_epoch * batch_size)
    e03_batches = (e03_epoch_size + batch_size - 1) // batch_size
    rows: list[dict[str, int]] = []
    for f_idx, (tr_idx, _) in enumerate(splits):
        n_tr = len(tr_idx)
        e00_batches = (n_tr + batch_size - 1) // batch_size
        rows.append(
            {
                "fold": f_idx,
                "n_train_rows": n_tr,
                "e00_epoch_size": n_tr,
                "e00_batches_per_epoch": e00_batches,
                "e00_total_steps": e00_batches * epochs,
                "e03_epoch_size": e03_epoch_size,
                "e03_batches_per_epoch": e03_batches,
                "e03_total_steps": e03_batches * epochs,
                "step_diff_e03_minus_e00": (e03_batches - e00_batches) * epochs,
            }
        )
    return {"epochs": epochs, "batch_size": batch_size, "folds": rows}


def _compute_duration_stats(data_dir: Path, filenames: list[str]) -> dict[str, float | int]:
    """全学習音声の録音長統計（5秒超・10秒超の割合）を集計する。"""
    audio_root = data_dir / "train_audio"

    def _dur(fn: str) -> float:
        return float(sf.info(str(audio_root / fn)).duration)

    with ThreadPoolExecutor(max_workers=8) as pool:
        durs = np.asarray(list(pool.map(_dur, filenames)), dtype=np.float64)
    return {
        "n_files": len(filenames),
        "median_sec": round(float(np.median(durs)), 2),
        "frac_gt_5s": round(float(np.mean(durs > 5.0)), 6),
        "frac_gt_10s": round(float(np.mean(durs > 10.0)), 6),
    }


def _compute_preprocessing_diff_diag(
    comp_dir: Path,
    *,
    dataset: Any,
    cache_cfg: CacheConfig,
    winner_bundle_path: Path,
    n_samples: int = PREPROC_DIAG_SAMPLES,
) -> dict[str, Any]:
    """学習用キャッシュ（10s STFT->5s slice, fp16）と推論用（5s 独立 STFT, fp32）の差分を診断する。"""
    k = min(n_samples, len(dataset.train_df))
    mel_basis = build_mel_basis(
        sample_rate=cache_cfg.sample_rate,
        n_fft=cache_cfg.n_fft,
        n_mels=cache_cfg.n_mels,
        fmin=cache_cfg.fmin,
        fmax=cache_cfg.fmax,
    )
    win_samples = cache_cfg.sample_rate * cache_cfg.window_seconds
    win_frames = cache_cfg.n_frames_window
    cached_mels = dataset.train_mels[:k, :, :win_frames].astype(np.float32)
    infer_mels = np.empty((k, cache_cfg.n_mels, win_frames), dtype=np.float32)
    audio_root = comp_dir / "data" / "train_audio"
    for idx, fn in enumerate(dataset.train_df["filename"].astype(str).iloc[:k].tolist()):
        wav = read_audio_mono(
            audio_root / fn, sample_rate=cache_cfg.sample_rate, max_samples=win_samples
        )
        wav = pad_or_crop_waveform(wav, win_samples)
        infer_mels[idx] = waveform_to_logmel(
            wav,
            mel_basis=mel_basis,
            n_fft=cache_cfg.n_fft,
            hop_length=cache_cfg.hop_length,
            expected_frames=win_frames,
        )

    mel_diff = np.abs(cached_mels - infer_mels)
    probs_cached = reload_and_predict_probs(
        winner_bundle_path, cached_mels, crop_frames=win_frames, device=torch.device("cpu")
    )
    probs_infer = reload_and_predict_probs(
        winner_bundle_path, infer_mels, crop_frames=win_frames, device=torch.device("cpu")
    )
    prob_diff = np.abs(probs_cached.astype(np.float64) - probs_infer.astype(np.float64))
    return {
        "n_samples": k,
        "mel_max_abs_diff": round(float(mel_diff.max()), 6),
        "mel_mean_abs_diff": round(float(mel_diff.mean()), 6),
        "prob_max_abs_diff": round(float(prob_diff.max()), 6),
        "prob_mean_abs_diff": round(float(prob_diff.mean()), 6),
    }


def _verify_runs_and_receipt(
    comp_dir: Path,
    *,
    dataset: Any,
    store: RunStore,
    run_ids: tuple[str, ...],
    plan_file: str,
    receipt_rel: str,
    expected_winner: str | None = None,
    expected_cache_manifest: str | None = None,
) -> tuple[str, str]:
    """全分析対象 run の data_hash/split_hash、キャッシュハッシュ、最終選定 receipt を検証する。"""
    current_cache_manifest = str(dataset.cache_receipt["manifest_sha256"])
    if expected_cache_manifest is not None and current_cache_manifest != expected_cache_manifest:
        raise ValueError(
            f"派生キャッシュマニフェスト不一致: expected={expected_cache_manifest}, "
            f"actual={current_cache_manifest}"
        )

    for rid in run_ids:
        rec = store.record(rid)
        if rec.data_hash != dataset.data_hash:
            raise ValueError(
                f"run {rid} の data_hash が正本と一致しません: {rec.data_hash} != {dataset.data_hash}"
            )
        if rec.split_hash != dataset.split_hash:
            raise ValueError(
                f"run {rid} の split_hash が現在の分割と一致しません: "
                f"{rec.split_hash} != {dataset.split_hash}"
            )

    receipt_path = comp_dir / receipt_rel
    if not receipt_path.is_file():
        raise FileNotFoundError(f"最終選定 receipt が見つかりません: {receipt_path}")
    plan_bundle = load_plan_bundle(comp_dir, plan_file)
    plan = plan_bundle.to_selection_plan()
    assess = make_oof_assessor(dataset)
    selected = verify_selection(store, plan, receipt_path, assess)
    if expected_winner is not None and selected.winner != expected_winner:
        raise ValueError(
            f"指定 winner ({expected_winner}) が選定 receipt の勝者 ({selected.winner}) と一致しません"
        )
    return selected.winner, file_sha256(receipt_path)


def _compute_results_v2(
    comp_dir: Path,
    *,
    run_ids: tuple[str, ...],
    plan_file: str,
    receipt_rel: str,
    expected_winner: str | None = None,
    expected_cache_manifest: str | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    include_preproc_diag: bool = True,
) -> tuple[dict[str, Any], str, str, str]:
    base_bundle = load_plan_bundle(comp_dir, "selection.toml")
    cache_cfg: CacheConfig = cache_config_from_common(base_bundle.common)
    dataset = load_or_build_dataset(
        comp_dir, cache_cfg, n_folds=base_bundle.common.n_folds, seed=base_bundle.common.seed
    )
    store = RunStore(comp_dir)
    winner_run_id, receipt_sha256 = _verify_runs_and_receipt(
        comp_dir,
        dataset=dataset,
        store=store,
        run_ids=run_ids,
        plan_file=plan_file,
        receipt_rel=receipt_rel,
        expected_winner=expected_winner,
        expected_cache_manifest=expected_cache_manifest,
    )

    y_true = dataset.primary_targets
    n_train, n_classes = y_true.shape
    ea_mask = is_east_africa(dataset.train_df)
    non_ea_mask = ~ea_mask
    ratings = (
        pd.to_numeric(dataset.train_df["rating"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    low_q_mask = (ratings > 0.0) & (ratings <= 2.0)
    high_q_mask = ratings >= 4.0
    cls_counts = y_true.sum(axis=0)
    rare_cls_mask = cls_counts < 10
    common_cls_mask = ~rare_cls_mask

    oofs: dict[str, NDArray[np.float32]] = {
        rid: store.load_array(rid, "oof.npy") for rid in run_ids
    }
    uniform_dummy = np.full((n_train, n_classes), 1.0 / float(n_classes), dtype=np.float32)

    # 1. 全 run の全体スコア・通常 AP・較正指標（BCE / Brier）
    run_summaries: dict[str, Any] = {}
    for rid in run_ids:
        oof = oofs[rid]
        unpad_all, n_pos_all, n_zero_all = _unpadded_macro_ap(y_true, oof)
        unpad_rare, _, _ = _unpadded_macro_ap(y_true, oof, class_mask=rare_cls_mask)
        unpad_common, _, _ = _unpadded_macro_ap(y_true, oof, class_mask=common_cls_mask)
        cls_pad = per_class_padded_ap(y_true, oof, padding_factor=5)
        cal = _calibration_metrics(y_true, oof)
        run_summaries[rid] = {
            "oof_padded_cmap5": round(padded_cmap(y_true, oof, padding_factor=5), 6),
            "oof_unpadded_macro_ap": round(unpad_all, 6),
            "n_classes_with_pos": n_pos_all,
            "n_classes_zero_pos": n_zero_all,
            "rare_class_padded_ap5": round(float(np.mean(cls_pad[rare_cls_mask])), 6)
            if np.any(rare_cls_mask)
            else 0.0,
            "rare_class_unpadded_ap": round(unpad_rare, 6),
            "common_class_padded_ap5": round(float(np.mean(cls_pad[common_cls_mask])), 6)
            if np.any(common_cls_mask)
            else 0.0,
            "common_class_unpadded_ap": round(unpad_common, 6),
            "bce": cal["bce"],
            "brier_score": cal["brier_score"],
        }

    # 2. 部分集団別の厳密診断（録音件数・実陽性クラス数・0件クラス数・ダミー基準・通常AP・paired差分）
    subgroup_masks: dict[str, NDArray[np.bool_]] = {
        "all": np.ones(n_train, dtype=bool),
        "east_africa": ea_mask,
        "non_east_africa": non_ea_mask,
        "low_quality_le2": low_q_mask,
        "high_quality_ge4": high_q_mask,
    }
    subgroups: dict[str, Any] = {}
    for sg_name, row_mask in subgroup_masks.items():
        if not bool(np.any(row_mask)):
            continue
        yt_sub = y_true[row_mask]
        dum_sub = uniform_dummy[row_mask]
        dum_pad = padded_cmap(yt_sub, dum_sub, padding_factor=5)
        dum_unpad, n_pos_c, n_zero_c = _unpadded_macro_ap(yt_sub, dum_sub)
        sg_runs: dict[str, Any] = {}
        for rid in run_ids:
            op = oofs[rid][row_mask]
            p_sc = padded_cmap(yt_sub, op, padding_factor=5)
            u_sc, _, _ = _unpadded_macro_ap(yt_sub, op)
            sg_runs[rid] = {
                "padded_cmap5": round(p_sc, 6),
                "unpadded_macro_ap": round(u_sc, 6),
            }
        paired_diff: dict[str, float] | None = None
        if "E00" in sg_runs and winner_run_id in sg_runs:
            paired_diff = {
                "padded_cmap5": round(
                    sg_runs[winner_run_id]["padded_cmap5"] - sg_runs["E00"]["padded_cmap5"], 6
                ),
                "unpadded_macro_ap": round(
                    sg_runs[winner_run_id]["unpadded_macro_ap"]
                    - sg_runs["E00"]["unpadded_macro_ap"],
                    6,
                ),
            }
        subgroups[sg_name] = {
            "n_rows": int(np.sum(row_mask)),
            "n_classes_with_pos": n_pos_c,
            "n_classes_zero_pos": n_zero_c,
            "uniform_dummy_padded_cmap5": round(dum_pad, 6),
            "uniform_dummy_unpadded_macro_ap": round(dum_unpad, 6),
            "runs": sg_runs,
            "paired_diff_winner_minus_e00": paired_diff,
        }

    # 3. 希少種の外側学習 fold 陽性件数別分解（0件 / 1-4件 / 5-9件）
    # 各クラスについて「検証行が含まれる fold の学習側陽性件数の最小値」で分類
    min_train_pos_per_class = np.full(n_classes, n_train, dtype=np.int64)
    for tr_idx, va_idx in dataset.splits:
        va_has_pos = y_true[va_idx].sum(axis=0) > 0
        tr_pos_counts = y_true[tr_idx].sum(axis=0)
        min_train_pos_per_class = np.where(
            va_has_pos, np.minimum(min_train_pos_per_class, tr_pos_counts), min_train_pos_per_class
        )
    rare_buckets = {
        "train_pos_0": min_train_pos_per_class == 0,
        "train_pos_1_to_4": (min_train_pos_per_class >= 1) & (min_train_pos_per_class <= 4),
        "train_pos_5_to_9": (min_train_pos_per_class >= 5) & (min_train_pos_per_class <= 9),
    }
    rare_train_pos_breakdown: dict[str, Any] = {}
    for b_name, c_mask in rare_buckets.items():
        b_info: dict[str, Any] = {"n_classes": int(np.sum(c_mask)), "runs": {}}
        if int(np.sum(c_mask)) > 0:
            for rid in [r for r in ("E00", "E03", winner_run_id) if r in oofs]:
                cls_pad = per_class_padded_ap(y_true, oofs[rid], padding_factor=5)
                u_ap, _, _ = _unpadded_macro_ap(y_true, oofs[rid], class_mask=c_mask)
                b_info["runs"][rid] = {
                    "padded_ap5": round(float(np.mean(cls_pad[c_mask])), 6),
                    "unpadded_ap": round(u_ap, 6),
                }
        rare_train_pos_breakdown[b_name] = b_info

    # 4. ブロック bootstrap (winner - E00)
    bootstrap_vs_e00: dict[str, float] | None = None
    if winner_run_id != "E00" and "E00" in oofs:
        raw_boot = group_bootstrap_padded_cmap_diff(
            y_true,
            oofs["E00"],
            oofs[winner_run_id],
            dataset.groups,
            padding_factor=5,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        bootstrap_vs_e00 = {k: round(float(v), 6) for k, v in raw_boot.items()}

    # 5. サンプラー学習予算・録音長統計・前処理差分診断
    sampler_budget = _compute_sampler_budget(
        dataset.splits,
        batch_size=base_bundle.common.batch_size,
        steps_per_epoch=base_bundle.common.steps_per_epoch,
        epochs=base_bundle.common.epochs,
    )
    duration_stats = _compute_duration_stats(
        comp_dir / "data", dataset.train_df["filename"].astype(str).tolist()
    )
    preproc_diag: dict[str, Any] | None = None
    if include_preproc_diag:
        preproc_diag = _compute_preprocessing_diff_diag(
            comp_dir,
            dataset=dataset,
            cache_cfg=cache_cfg,
            winner_bundle_path=store.artifact_path(winner_run_id, BUNDLE_FILENAME),
        )

    results = {
        "data_hash": dataset.data_hash,
        "split_hash": dataset.split_hash,
        "cache_manifest_sha256": str(dataset.cache_receipt["manifest_sha256"]),
        "selection_receipt_rel": receipt_rel,
        "selection_receipt_sha256": receipt_sha256,
        "winner_run_id": winner_run_id,
        "n_train": n_train,
        "n_classes": n_classes,
        "runs": run_summaries,
        "subgroups": subgroups,
        "rare_train_pos_breakdown": rare_train_pos_breakdown,
        "bootstrap_winner_minus_e00": bootstrap_vs_e00,
        "sampler_budget_e00_vs_e03": sampler_budget,
        "duration_stats": duration_stats,
        "preprocessing_diff_diag": preproc_diag,
    }
    return results, winner_run_id, str(dataset.cache_receipt["manifest_sha256"]), receipt_sha256


def write_p7_analysis(
    comp_dir: Path,
    *,
    output_path: Path,
    run_ids: tuple[str, ...] = ALL_RUN_IDS,
    plan_file: str = "selection-p6.toml",
    receipt_rel: str = "outputs/selection-p6.json",
    expected_winner: str | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    include_preproc_diag: bool = True,
) -> Path:
    if output_path.exists():
        raise FileExistsError(f"既存の分析証跡ファイルの上書きは禁止されています: {output_path}")
    store = RunStore(comp_dir)
    results, winner_run_id, cache_manifest_sha256, receipt_sha256 = _compute_results_v2(
        comp_dir,
        run_ids=run_ids,
        plan_file=plan_file,
        receipt_rel=receipt_rel,
        expected_winner=expected_winner,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        include_preproc_diag=include_preproc_diag,
    )
    input_runs: dict[str, dict[str, str]] = {}
    for rid in run_ids:
        entry: dict[str, str] = {"oof.npy": file_sha256(store.artifact_path(rid, "oof.npy"))}
        if rid == winner_run_id and include_preproc_diag:
            entry[BUNDLE_FILENAME] = file_sha256(store.artifact_path(rid, BUNDLE_FILENAME))
        input_runs[rid] = entry

    code_hashes = {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES}
    manifest = AnalysisManifest(
        analysis_id="p7_error_analysis_v2",
        competition_id=comp_dir.name,
        input_runs=input_runs,
        code_files=code_hashes,
        parameters={
            "run_ids": list(run_ids),
            "plan_file": plan_file,
            "receipt_rel": receipt_rel,
            "selection_receipt_sha256": receipt_sha256,
            "cache_manifest_sha256": cache_manifest_sha256,
            "winner_run_id": winner_run_id,
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "include_preproc_diag": include_preproc_diag,
        },
        results=results,
    )
    return write_analysis_bundle(output_path, manifest)


def verify_p7_analysis(comp_dir: Path, *, output_path: Path) -> dict[str, Any]:
    store = RunStore(comp_dir)

    def _recompute(manifest: AnalysisManifest) -> Mapping[str, object]:
        params = manifest.parameters
        run_ids = tuple(str(r) for r in params["run_ids"])  # type: ignore[union-attr]
        plan_file = str(params["plan_file"])
        receipt_rel = str(params["receipt_rel"])
        expected_winner = str(params["winner_run_id"])
        expected_cache = str(params["cache_manifest_sha256"])
        expected_receipt_sha = str(params["selection_receipt_sha256"])
        resamples = int(params["bootstrap_resamples"])  # type: ignore[arg-type]
        seed = int(params["bootstrap_seed"])  # type: ignore[arg-type]
        inc_preproc = bool(params.get("include_preproc_diag", True))
        results, _, _, actual_receipt_sha = _compute_results_v2(
            comp_dir,
            run_ids=run_ids,
            plan_file=plan_file,
            receipt_rel=receipt_rel,
            expected_winner=expected_winner,
            expected_cache_manifest=expected_cache,
            bootstrap_resamples=resamples,
            bootstrap_seed=seed,
            include_preproc_diag=inc_preproc,
        )
        if actual_receipt_sha != expected_receipt_sha:
            raise ValueError(
                f"選定 receipt の SHA-256 が一致しません: {actual_receipt_sha} != {expected_receipt_sha}"
            )
        return results

    rep = audit_analysis_bundle(
        output_path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=_recompute,
        policy=ReconciliationPolicy(),
        require_level="analysis_reproduced",
    )
    return {"level": rep.level, "unverified_aspects": list(rep.unverified_aspects)}


def main() -> None:
    parser = argparse.ArgumentParser(description="#087 BirdCLEF 2023 P7 v2 エラー分析")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--plan", default="selection-p6.toml")
    parser.add_argument("--receipt", default="outputs/selection-p6.json")
    parser.add_argument("--winner", default=None)
    parser.add_argument("--output", default="analysis_p7_v2.json")
    args = parser.parse_args()

    out_path = COMPETITION_DIR / args.output
    if args.write:
        written = write_p7_analysis(
            COMPETITION_DIR,
            output_path=out_path,
            plan_file=args.plan,
            receipt_rel=args.receipt,
            expected_winner=args.winner,
        )
        print(json.dumps({"written": str(written)}, indent=2))
        return
    if args.verify:
        rep = verify_p7_analysis(COMPETITION_DIR, output_path=out_path)
        print(json.dumps(rep, indent=2))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
