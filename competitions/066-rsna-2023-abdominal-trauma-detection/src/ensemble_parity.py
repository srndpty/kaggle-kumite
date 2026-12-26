"""提出のアンサンブル順序と、患者集約後に平均する順序の差を実測する。

**なぜ要るのか。** 前回のレビュー（P1-2）で指摘されたのは、CV と提出で
**5 モデル平均を入れる位置**が違うことだった。

- 提出（実装されている方式）: 系列予測 → **5 モデル平均** → 患者 max → 群内正規化
- もう一方: 各モデルで患者 max → 群内正規化 → **5 モデル平均**

`oof_reinference.aggregation_order_divergence` が測ったのは
「患者集約してから正規化」と「正規化してから患者集約」の差であって、
**平均の位置の差ではない**（再レビュー P2-1）。ここで実際の 5 モデルを回して測る。

**方式は選び直さない。** 提出は既存方式のままにする。ここで出すのは
「2 つの順序がどれだけ違うか」という観測だけで、ラベルもスコアも使わない。
学習データの複数系列患者を決定論的に抽出して回す（隠しテストは要らない）。

実行:

    uv run python src/ensemble_parity.py write
    uv run python src/ensemble_parity.py verify
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cache import load_cache
from checkpoint_audit import (
    checkpoint_external_key,
    checkpoint_paths,
    checkpoint_provenance,
    external_root,
    resolve_recipe_name,
)
from ct_prep import CtPrepSpec
from data import COMPETITION_DIR, load_labels, load_series_meta
from dataset import SeriesRef, TarSeriesReader, build_series_refs
from experiment import RECIPES, normalize_groups
from folds import N_SPLITS
from inference_core import aggregate_series_to_patient, normalize_group_block
from models import group_slices
from oof_reinference import NUM_SHARDS, infer_series, load_fold_model
from split_report import load_fold_ids

from kumite.contracts import AnalysisManifest, audit_analysis_bundle, write_analysis_bundle
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ANALYSIS_ID = "p7_ensemble_parity_v3"
AUDIT_CODE_FILES = (
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/ensemble_parity.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/oof_reinference.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/inference_core.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/models.py",
)
TRACKED_RUN_ARTIFACTS = ("oof.csv", "raw_patient_probs.npy", "fold_metrics.json")

# 抽出する患者数。決定論的に選ぶ（先頭から、患者 ID 昇順）。
# 5 モデル × 系列数の推論になるので、確認に足りる範囲で小さく保つ。
NUM_PATIENTS = 32
PATIENT_POOL = "max"


def audit_path() -> Path:
    return COMPETITION_DIR / "analysis" / f"{ANALYSIS_ID}.json"


def pick_multi_series_patients(refs: list[SeriesRef], *, limit: int) -> list[str]:
    """複数系列を持つ患者を、患者 ID 昇順で決定論的に抽出する。

    無作為抽出にしないのは、再実行で同じ患者を選ぶため。
    """
    by_patient: dict[str, list[int]] = {}
    for position, ref in enumerate(refs):
        by_patient.setdefault(ref.patient_id, []).append(position)
    multi = sorted(pid for pid, positions in by_patient.items() if len(positions) > 1)
    if not multi:
        raise ValueError("複数系列を持つ患者がいません")
    return multi[:limit]


def compare_orders(
    run_id: str, *, limit: int = NUM_PATIENTS, num_workers: int = 0, log: Any = print
) -> dict[str, Any]:
    """5 モデル全部で推論し、平均の位置だけが違う 2 つの順序を比べる。"""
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
    picked = pick_multi_series_patients(refs, limit=limit)
    log(f"複数系列患者を {len(picked)} 人抽出しました")

    by_patient: dict[str, list[int]] = {}
    for position, ref in enumerate(refs):
        if ref.patient_id in set(picked):
            by_patient.setdefault(ref.patient_id, []).append(position)
    positions = sorted(p for group in by_patient.values() for p in group)
    subset = [refs[p] for p in positions]
    index_of = {p: i for i, p in enumerate(positions)}
    log(f"対象系列: {len(subset)} 件")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = TarSeriesReader(cache.files_dir, cache.num_shards)
    per_fold: list[np.ndarray] = []
    try:
        for fold in range(N_SPLITS):
            model = load_fold_model(run_id, fold, device=device)
            probs = infer_series(
                model,
                subset,
                labels,
                reader,
                cfg=cfg,
                device=device,
                use_amp=True,
                num_workers=num_workers,
            )
            per_fold.append(probs)
            log(f"  fold {fold}: {probs.shape}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        reader.close()
    stacked = np.stack(per_fold, axis=0)

    rows_submit: list[np.ndarray] = []
    rows_pooled_first: list[np.ndarray] = []
    for patient_id in picked:
        slots = [index_of[p] for p in by_patient[patient_id]]
        block = stacked[:, slots, :]  # [fold, series, 13]

        # A: 提出が実際に採る順序。系列ごとに 5 モデル平均 → 患者 max → 群内正規化。
        #    Notebook と同じ共通関数を、同じ群ごとのループで通す。
        averaged = block.mean(axis=0)  # [series, 13]
        pooled = aggregate_series_to_patient(averaged, PATIENT_POOL)
        rows_submit.append(submit_normalize(pooled))

        # B: 各モデルで患者 max → 群内正規化 → 5 モデル平均。
        per_model = np.stack(
            [normalize_groups(block[f].max(axis=0, keepdims=True))[0] for f in range(N_SPLITS)],
            axis=0,
        )
        rows_pooled_first.append(per_model.mean(axis=0))

    a = np.stack(rows_submit, axis=0)
    b = np.stack(rows_pooled_first, axis=0)
    diff = np.abs(a - b)

    # 提出側は群内行和が 1 であること。B は平均後なので和は 1 に戻る（各項が和 1 のため）。
    group_sums_a = float(np.abs(a.reshape(len(picked), -1).sum(axis=1) - 5.0).max())
    group_sums_b = float(np.abs(b.reshape(len(picked), -1).sum(axis=1) - 5.0).max())

    return {
        "patients": len(picked),
        "series": len(subset),
        "folds": N_SPLITS,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "identical": bool(diff.max() == 0.0),
        "row_sum_deviation_submit": group_sums_a,
        "row_sum_deviation_pooled_first": group_sums_b,
        "patient_ids": picked,
        "note": (
            "A=提出が採る順序（系列ごとに 5 モデル平均 → 患者 max → 群内正規化、"
            "Notebook と同じ aggregate_series_to_patient / normalize_group_block を通す）、"
            "B=各モデルで患者 max → 群内正規化 → 5 モデル平均。"
            "ラベルもスコアも使っておらず、方式の選び直しはしていない。"
        ),
    }


def submit_normalize(probs: np.ndarray) -> np.ndarray:
    """提出 Notebook と同じ手順で群内正規化する。

    `normalize_group_block` は **1 群だけ**を見る関数で、13 列をまとめて渡すと
    全体を 1 群として正規化してしまう。提出側は `group_slices()` で群ごとに
    呼んでいるので、比較するならこの手順をそのまま再現しなければならない。
    """
    out = np.empty_like(probs, dtype=np.float64)
    for start, end in group_slices():
        out[start:end] = normalize_group_block(probs[start:end].reshape(1, -1))[0]
    return out


def shared_function_parity(result: dict[str, Any]) -> dict[str, Any]:
    """Notebook の共通関数と、CV 側の正規化が同じ値を出すことを確かめる。

    提出経路（`group_slices()` ごとに `normalize_group_block`）と
    CV 経路（`normalize_groups`）は別々に書かれているので、
    同じ入力で同じ値になることを検査する。
    """
    rng = np.random.default_rng(0)
    sample = rng.uniform(0.01, 1.0, size=(64, 13))
    left = np.stack([submit_normalize(row) for row in sample], axis=0)
    right = normalize_groups(sample)
    diff = float(np.abs(left - right).max())
    if diff != 0.0:
        raise ValueError(f"提出経路と CV 経路の正規化が一致しません: 最大差 {diff}")
    sums = np.abs(
        np.stack([left[:, s:e].sum(axis=1) for s, e in group_slices()], axis=1) - 1.0
    ).max()
    return {
        "normalize_max_abs_diff": diff,
        "group_row_sum_deviation": float(sums),
        "rows": int(sample.shape[0]),
    }


def build_manifest(
    store: RunStore, run_id: str, *, orders: dict[str, Any], shared: dict[str, Any]
) -> AnalysisManifest:
    record = store.record(run_id)
    paths = checkpoint_paths(run_id, store=store)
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
            "patients": orders["patients"],
            "patient_pool": PATIENT_POOL,
            "provenance": checkpoint_provenance(run_id, store=store),
            "proves": (
                "提出が採るアンサンブル順序と、患者集約後に平均する順序が"
                "どれだけ違うかを、保存済み 5 モデルの実推論で測ったこと"
            ),
            "does_not_prove": (
                "どちらの順序が良いか。ラベルもスコアも使っておらず、"
                "提出方式の選び直しはしていない。隠しテストでの挙動も保証しない"
            ),
        },
        external_outputs={checkpoint_external_key(path): file_sha256(path) for path in paths},
        results={"orders": orders, "shared_functions": shared},
    )


def load_report(run_id: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(audit_path().read_text(encoding="utf-8"))
    if data["parameters"]["run_id"] != run_id:
        raise ValueError(f"監査記録の run が違います: {data['parameters']['run_id']} != {run_id}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--run", default="E06")
    parser.add_argument("--patients", type=int, default=NUM_PATIENTS)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    store = RunStore(COMPETITION_DIR)
    if args.action == "verify":
        report = audit_analysis_bundle(
            audit_path(),
            cv_store=store,
            repo_root=REPO_ROOT,
            external_root=external_root(),
            require_level="analysis_identity",
        )
        print(f"{ANALYSIS_ID}: {report.level}")
        return

    orders = compare_orders(args.run, limit=args.patients, num_workers=args.num_workers)
    shared = shared_function_parity(orders)
    manifest = build_manifest(store, args.run, orders=orders, shared=shared)
    write_analysis_bundle(audit_path(), manifest)
    print(json.dumps(orders, ensure_ascii=False, indent=2, default=str))
    print(f"wrote {audit_path()}")


if __name__ == "__main__":
    main()
