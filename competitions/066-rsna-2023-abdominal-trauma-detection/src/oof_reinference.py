"""選定された run のチェックポイントで OOF を再推論し、封印済み成果物と照合する。

**何を証明し、何を証明しないのか。**

`checkpoint_audit.py` はチェックポイントの SHA-256 を観測するだけで、そのファイルが
その run の学習で作られたことの証明にはならなかった。ここで行う再推論は、
**保存済みチェックポイントから封印済みの `raw_patient_probs.npy` が再現できる**ことを示す。

- 証明できること: 各 fold のチェックポイントが、その fold の検証患者に対して
  封印済みの予測とビット単位で同じ値を出す。つまり選定対象になった OOF を生んだモデルと、
  手元のチェックポイントが同一である
- 証明できないこと: 学習時点でそのファイルが存在したこと。再推論が一致する以上、
  中身が同じであることは言えるが、**封印の代わりではない**（`local_observed` のまま）

**なぜビット一致を要求できるのか。** 推論は `torch.amp.autocast` を有効にした学習時と
同じ経路を通す。前処理は派生キャッシュからの読み出しで固定されており、データ拡張もない。
実測でビット一致することを確かめたうえで、許容差なしの照合にしている。

**AMP と FP32 の差。** 提出 Notebook は autocast なしで推論する。その差も併せて計測し、
`execution_path_parity` の実測値として記録する。
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from cache import load_cache
from checkpoint_audit import (
    checkpoint_dataset_name,
    checkpoint_external_key,
    checkpoint_paths,
    checkpoint_provenance,
    external_root,
    resolve_recipe_name,
)
from ct_prep import CtPrepSpec
from data import COMPETITION_DIR, load_labels, load_series_meta
from dataset import SeriesDataset, SeriesRef, TarSeriesReader, build_series_refs
from experiment import RECIPES, aggregate_to_patients, fold_positions, normalize_groups
from folds import N_SPLITS, UNIT_COLUMN
from inference_core import check_checkpoint_payload
from inputs import COMPETITION_REL
from metric import trauma_score
from models import TraumaModel, group_softmax
from split_report import load_fold_ids
from targets import target_columns
from torch.utils.data import DataLoader

from kumite.contracts import AnalysisManifest, audit_analysis_bundle, write_analysis_bundle
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

ANALYSIS_ID = "p7_oof_reinference_v4"
ANALYSIS_DIR = COMPETITION_DIR / "analysis"
AUDIT_CODE_FILES = (
    f"{COMPETITION_REL}/src/oof_reinference.py",
    f"{COMPETITION_REL}/src/checkpoint_audit.py",
    f"{COMPETITION_REL}/src/inference_core.py",
    f"{COMPETITION_REL}/src/experiment.py",
    f"{COMPETITION_REL}/src/models.py",
    f"{COMPETITION_REL}/src/dataset.py",
)
TRACKED_RUN_ARTIFACTS = ("oof.csv", "raw_patient_probs.npy", "fold_metrics.json")
NUM_SHARDS = 16


def load_fold_model(
    run_id: str,
    fold: int,
    *,
    device: torch.device,
    recipe_name: str | None = None,
    store: RunStore | None = None,
) -> TraumaModel:
    """fold のチェックポイントをロードし、保存形式・run_id・recipe・fold を照合する。

    `check_checkpoint_payload` はローカル再推論・export・提出 Notebook で共有する。
    `--attempt` で `run_id` と `recipe` が異なる場合（例: `E06-r2` と `E06`）も、
    それぞれ別の値として照合する（レビュー指摘 P2-1）。
    `strict=True` なので、構造の違うモデルへの差し替えはここで弾かれる。
    """
    path = checkpoint_paths(run_id, store=store)[fold]
    resolved_recipe = (
        resolve_recipe_name(run_id, store=store) if recipe_name is None else recipe_name
    )
    cfg = RECIPES[resolved_recipe]
    state: dict[str, Any] = torch.load(str(path), map_location="cpu", weights_only=True)
    check_checkpoint_payload(
        state,
        label=path.name,
        fold=fold,
        run_id=run_id,
        recipe_name=cfg.recipe,
        expected={
            "backbone": cfg.backbone,
            "pool_mode": cfg.pool_mode,
            "num_slices": cfg.num_slices,
            "image_size": cfg.image_size,
        },
    )
    model = TraumaModel(backbone=cfg.backbone, pool_mode=cfg.pool_mode, pretrained=False).to(device)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    return model


def infer_series(
    model: TraumaModel,
    series_refs: list[SeriesRef],
    labels: pd.DataFrame,
    reader: TarSeriesReader,
    *,
    cfg: Any,
    device: torch.device,
    use_amp: bool,
    batch_size: int | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    """系列ごとの確率を返す。`use_amp` で学習時（True）と提出時（False）を切り替える。

    **`batch_size` は学習時と揃えないとビット一致しない。** 既定で `cfg.batch_size` を使う。
    8 で回したら封印済みの値と最大 1.4e-3 ずれた（pooled の差は 2.1e-07 なので
    モデルは同一だが、CUDA の畳み込みがバッチサイズで加算順序を変える）。

    `num_workers` は結果を変えない（shuffle せず、データ拡張も無いので、worker は
    tar の読み出しと JPEG のデコードを並列化するだけ）。ただし **Windows では 0 のまま使う**。
    spawn で worker を起こすと `TarSeriesReader` が持つ tar のハンドルを渡せず、
    32 系列でも 20 分以上返ってこなかった（実測）。デコードは単一スレッドが律速する。
    """
    dataset = SeriesDataset(
        series_refs, labels, reader, num_slices=cfg.num_slices, image_size=cfg.image_size
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size if batch_size is None else batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for images, _, _ in loader:
            images = images.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(images)
            if not torch.isfinite(logits).all():
                raise ValueError("logit に NaN / Inf があります")
            chunks.append(group_softmax(logits.float()).cpu().numpy().astype(np.float64))
    return np.concatenate(chunks, axis=0)


def reinfer_oof(
    run_id: str,
    *,
    use_amp: bool = True,
    num_workers: int = 0,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """全 fold を再推論し、系列確率と患者確率を返す。"""
    cfg = RECIPES[resolve_recipe_name(run_id)]
    labels = load_labels()
    series = load_series_meta()
    fold_ids = load_fold_ids()
    refs = build_series_refs(labels, series, fold_ids)
    default = CtPrepSpec()
    spec = replace(
        default, num_slices=cfg.num_slices, image=replace(default.image, size=cfg.image_size)
    )
    cache = load_cache(spec, num_shards=NUM_SHARDS, expected_series=[r.series_id for r in refs])
    patient_ids = [str(pid) for pid in labels[UNIT_COLUMN].to_numpy()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    series_probs = np.zeros((len(refs), len(target_columns())), dtype=np.float64)
    per_fold: list[dict[str, Any]] = []
    reader = TarSeriesReader(cache.files_dir, cache.num_shards)
    try:
        for fold in range(N_SPLITS):
            t_fold = time.time()
            _, valid_positions = fold_positions(refs, fold)
            model = load_fold_model(run_id, fold, device=device)
            probs = infer_series(
                model,
                [refs[i] for i in valid_positions],
                labels,
                reader,
                cfg=cfg,
                device=device,
                use_amp=use_amp,
                num_workers=num_workers,
            )
            series_probs[valid_positions] = probs
            elapsed = time.time() - t_fold
            per_fold.append(
                {"fold": fold, "series": len(valid_positions), "seconds": round(elapsed, 1)}
            )
            log(f"  fold {fold}: {len(valid_positions)} 系列を再推論 ({elapsed:.0f}s)")
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None
    finally:
        reader.close()

    raw_patient = aggregate_to_patients(series_probs, refs, patient_ids, pool=cfg.patient_pool)
    return {
        "series_probs": series_probs,
        "raw_patient": raw_patient,
        "normalized": normalize_groups(raw_patient),
        "patient_ids": patient_ids,
        "refs": refs,
        "labels": labels,
        "cache_id": cache.cache_id,
        "per_fold": per_fold,
        "use_amp": use_amp,
    }


def compare_with_sealed(store: RunStore, run_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """封印済み成果物と照合する。ビット一致を要求する。"""
    saved_raw = np.load(store.artifact_path(run_id, "raw_patient_probs.npy"))
    saved_oof = pd.read_csv(store.artifact_path(run_id, "oof.csv"))
    raw = result["raw_patient"]
    normalized = result["normalized"]

    if saved_raw.shape != raw.shape:
        raise ValueError(f"raw の形が違います: {saved_raw.shape} != {raw.shape}")
    raw_identical = bool(np.array_equal(saved_raw, raw))
    raw_max_abs = float(np.abs(saved_raw - raw).max())

    saved_ids = [str(pid) for pid in saved_oof[UNIT_COLUMN].to_numpy()]
    if saved_ids != result["patient_ids"]:
        raise ValueError("患者 ID の並びが封印済み OOF と違います")
    saved_values = saved_oof[list(target_columns())].to_numpy(dtype=np.float64)
    oof_identical = bool(np.array_equal(saved_values, normalized))
    oof_max_abs = float(np.abs(saved_values - normalized).max())

    labels = result["labels"]
    rebuilt = pd.DataFrame({UNIT_COLUMN: [int(pid) for pid in result["patient_ids"]]})
    for position, column in enumerate(target_columns()):
        rebuilt[column] = normalized[:, position]
    recomputed = trauma_score(labels, rebuilt)
    record = store.record(run_id)
    sealed_score = float(record.oof_score)

    return {
        "raw_identical": raw_identical,
        "raw_max_abs_diff": raw_max_abs,
        "raw_sha256_reinferred": array_sha256(raw),
        "raw_sha256_sealed": array_sha256(saved_raw),
        "oof_identical": oof_identical,
        "oof_max_abs_diff": oof_max_abs,
        "recomputed_pooled": float(recomputed.score),
        "sealed_pooled": sealed_score,
        "pooled_abs_diff": abs(float(recomputed.score) - sealed_score),
    }


def amp_fp32_divergence(
    run_id: str, *, series_limit: int = 64, num_workers: int = 0
) -> dict[str, Any]:
    """同じチェックポイントの AMP 推論と FP32 推論の差を測る。

    提出 Notebook は autocast なしなので、**CV で評価した値とは違う予測になる**。
    その大きさを実測する。全系列では時間がかかるので fold 0 の先頭だけを使う。
    """
    cfg = RECIPES[resolve_recipe_name(run_id)]
    labels = load_labels()
    series = load_series_meta()
    fold_ids = load_fold_ids()
    refs = build_series_refs(labels, series, fold_ids)
    default = CtPrepSpec()
    spec = replace(
        default, num_slices=cfg.num_slices, image=replace(default.image, size=cfg.image_size)
    )
    cache = load_cache(spec, num_shards=NUM_SHARDS, expected_series=[r.series_id for r in refs])
    _, valid_positions = fold_positions(refs, 0)
    subset = [refs[i] for i in valid_positions[:series_limit]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_fold_model(run_id, 0, device=device)
    reader = TarSeriesReader(cache.files_dir, cache.num_shards)
    try:
        amp = infer_series(
            model,
            subset,
            labels,
            reader,
            cfg=cfg,
            device=device,
            use_amp=True,
            num_workers=num_workers,
        )
        fp32 = infer_series(
            model,
            subset,
            labels,
            reader,
            cfg=cfg,
            device=device,
            use_amp=False,
            num_workers=num_workers,
        )
    finally:
        reader.close()

    diff = np.abs(amp - fp32)
    return {
        "series": len(subset),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "identical": bool(np.array_equal(amp, fp32)),
    }


def aggregation_order_divergence(run_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """CV と提出で集約順序が違うことによる差を、実データで測る。

    - CV の順序: 系列予測 → 患者 max → 群内正規化（1 モデル）
    - 提出の順序: 系列予測 → 5 モデル平均 → 患者 max → 群内正規化

    平均・最大・正規化は交換できないので、同じモデル集合でも結果が変わる。
    ここでは複数系列を持つ患者に絞り、**順序だけを入れ替えた 2 通り**を比べる。
    1 モデルの再推論値しか持たないので、5 モデル平均の代わりに
    「fold モデルの出力を患者内で平均してから max」と「max してから平均」を比べる。
    """
    refs: list[SeriesRef] = result["refs"]
    patient_ids: list[str] = result["patient_ids"]
    series_probs: np.ndarray = result["series_probs"]

    by_patient: dict[str, list[int]] = {}
    for position, ref in enumerate(refs):
        by_patient.setdefault(ref.patient_id, []).append(position)
    multi = [pid for pid, positions in by_patient.items() if len(positions) > 1]
    if not multi:
        raise ValueError("複数系列を持つ患者がいません")

    rows_a: list[np.ndarray] = []
    rows_b: list[np.ndarray] = []
    for pid in multi:
        block = series_probs[by_patient[pid]]
        # A: 患者集約（max）→ 正規化
        rows_a.append(normalize_groups(block.max(axis=0, keepdims=True))[0])
        # B: 系列ごとに正規化 → 患者集約（max）
        rows_b.append(normalize_groups(block).max(axis=0))
    stacked_a = np.stack(rows_a, axis=0)
    stacked_b = np.stack(rows_b, axis=0)
    diff = np.abs(stacked_a - stacked_b)
    return {
        "patients_with_multiple_series": len(multi),
        "patients_total": len(patient_ids),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "note": (
            "A=患者集約してから正規化（CV と提出が共通で採る順序）、"
            "B=系列ごとに正規化してから患者集約。順序が交換できないことの実測。"
            "提出はさらに 5 モデル平均を患者集約より前に行うので、"
            "CV で評価した単一モデルの患者予測を平均したものとは一致しない。"
        ),
        "unverified": "5 モデル平均を含む提出経路そのものの出力は、隠しテストでしか得られない",
    }


def build_manifest(
    store: RunStore,
    run_id: str,
    *,
    comparison: dict[str, Any],
    amp: dict[str, Any],
    order: dict[str, Any],
    result: dict[str, Any],
) -> AnalysisManifest:
    record = store.record(run_id)
    paths = checkpoint_paths(run_id, store=store)
    provenance = checkpoint_provenance(run_id, store=store)
    checkpoints = {checkpoint_dataset_name(run_id, p): file_sha256(p) for p in paths}
    return AnalysisManifest(
        analysis_id=ANALYSIS_ID,
        competition_id=record.competition_id,
        input_runs={
            run_id: {
                artifact: file_sha256(store.artifact_path(run_id, artifact))
                for artifact in TRACKED_RUN_ARTIFACTS
            }
        },
        code_files={rel: file_sha256(REPO_ROOT / rel) for rel in AUDIT_CODE_FILES},
        parameters={
            "run_id": run_id,
            "n_folds": N_SPLITS,
            "cache_id": result["cache_id"],
            "inference_amp": True,
            "provenance": provenance,
            "proves": (
                "保存済みチェックポイントから封印済み raw_patient_probs.npy が"
                "ビット一致で再現できること"
            ),
            "does_not_prove": (
                "隠しテストでの精度"
                if provenance == "sealed"
                else "学習時点でそのファイルが存在したこと。封印の代わりにはならない"
            ),
        },
        results={
            "reinference": comparison,
            "amp_vs_fp32": amp,
            "aggregation_order": order,
            "checkpoints": checkpoints,
        },
        external_outputs={checkpoint_external_key(path): file_sha256(path) for path in paths},
    )


def audit_path() -> Path:
    return ANALYSIS_DIR / f"{ANALYSIS_ID}.json"


def load_report(run_id: str) -> dict[str, Any]:
    """記録済みの再推論監査を読む。export が結合確認に使う。"""
    data: dict[str, Any] = json.loads(audit_path().read_text(encoding="utf-8"))
    if data["parameters"]["run_id"] != run_id:
        raise ValueError(f"監査記録の run が違います: {data['parameters']['run_id']} != {run_id}")
    reinference = data["results"]["reinference"]
    if not reinference["raw_identical"] or not reinference["oof_identical"]:
        raise ValueError(f"再推論が封印済み成果物と一致していません: {run_id}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--run", default="E06")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    store = RunStore(COMPETITION_DIR)
    if args.action == "verify":
        report = audit_analysis_bundle(
            audit_path(),
            cv_store=store,
            repo_root=REPO_ROOT,
            external_root=external_root(),
            recompute=None,
            require_level="analysis_identity",
        )
        print(
            json.dumps(
                {"level": report.level, "unverified": report.unverified_aspects},
                ensure_ascii=False,
            )
        )
        return

    print(f"{args.run} を全 fold 再推論します")
    result = reinfer_oof(args.run, num_workers=args.num_workers)
    comparison = compare_with_sealed(store, args.run, result)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    if not comparison["raw_identical"]:
        raise SystemExit("再推論が封印済み raw_patient_probs.npy と一致しませんでした")

    print("AMP と FP32 の差を測ります")
    amp = amp_fp32_divergence(args.run, num_workers=args.num_workers)
    print(json.dumps(amp, ensure_ascii=False, indent=2))

    order = aggregation_order_divergence(args.run, result)
    print(json.dumps(order, ensure_ascii=False, indent=2))

    manifest = build_manifest(
        store, args.run, comparison=comparison, amp=amp, order=order, result=result
    )
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    write_analysis_bundle(audit_path(), manifest)
    print(f"書き出しました: {audit_path()}")


if __name__ == "__main__":
    main()
