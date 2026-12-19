"""#064 RSNA Breast Cancer Detection — Quality Gate v3 対応の学習・評価・OOF 公開入口。

使い方:
    uv run python competitions/064-rsna-breast-cancer-detection/src/experiment.py --recipe E00
    uv run python competitions/064-rsna-breast-cancer-detection/src/experiment.py --recipe E04 --parent-run E00
    uv run python competitions/064-rsna-breast-cancer-detection/src/experiment.py --recipe E01 --parent-run E00 --inner-epochs 2
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from cache import RegisteredShardCache, verify_registered_shard_cache
from dataset import ShardImageDataset, build_tar_offset_index
from dicom_prep import DicomPrepSpec
from folds import N_SPLITS, SPLIT_SEED, SPLIT_VERSION, make_patient_folds, validate_patient_folds
from inputs import (
    COMPETITION_DIR,
    COMPETITION_SLUG,
    DATA_DIR,
    DATA_VERSION,
    OUTPUTS_DIR,
    P4_SELECTION_CANDIDATES,
    P6_LEGACY_SEALED_CANDIDATES,
    P6_SELECTION_CANDIDATES,
    LoadedTables,
    build_p4_selection_plan,
    build_p6_legacy_sealed_selection_plan,
    build_p6_selection_plan,
    build_source_spec,
    kumite_source_files,
    load_verified_tables,
)
from metric import (
    INNER_OOF_COLUMNS,
    ThresholdFitEvidence,
    aggregate_strict_prediction_id,
    audit_threshold_inner_oof,
    compute_metrics,
    fit_fold_threshold_train_only,
    inner_oof_relpath,
    probabilistic_f1,
    validate_probabilities,
    verify_threshold_fit_evidence,
    write_inner_oof_table,
)
from models import (
    DEFAULT_BACKBONE,
    PINNED_PRETRAINED_MODELS,
    build_classifier,
    load_checkpoint_strict,
    provenance_path_for,
    resolve_and_verify_pretrained_weights,
    verify_checkpoint_provenance,
    verify_model_weights_after_load,
    write_checkpoint_with_provenance,
)
from torch import nn
from torch.utils.data import DataLoader

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
    ArtifactRule,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    ValidatorContract,
    verify_pinned_asset,
)
from kumite.experiments import ExperimentRecord
from kumite.image_prep import ImagePrepSpec
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
)
from kumite.runs import RunStore

STORE_ROOT = OUTPUTS_DIR / "derived_cache"
DEFAULT_NUM_SHARDS = 16

# 既公開 E01（内側 OOF CSV 保存機能導入前に公開）のみを許容する厳密 allowlist。
# (run_id, cv_evidence.json の SHA-256) の完全一致が必要。新規 run（E01-r2 等）には一切適用されない。
LEGACY_MISSING_INNER_OOF_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("E01", "54feb1c5dcccdcd3309f790d81549e492c0eda657bc2fd1f8423f1417cec51e0"),
    }
)


@dataclass(frozen=True)
class RecipeConfig:
    """実験レシピの完全な実効設定（変更は一度に 1 因子）。"""

    recipe: str
    hypothesis: str
    changed_one_thing: str
    backbone: str = DEFAULT_BACKBONE
    image_size: int = 512
    crop_breast_roi: bool = False
    epochs: int = 3
    batch_size: int = 32
    grad_accum_steps: int = 1
    grad_checkpointing: bool = False
    lr: float = 1.5e-4
    weight_decay: float = 1e-2
    pos_weight: float = 1.0
    aggregation: str = "mean"  # "mean" or "max"
    binarize_with_inner_oof: bool = False
    inner_folds: int = 3
    inner_epochs: int = 2
    reuse_parent_predictions: bool = False
    seed: int = 42
    num_workers: int = 0
    drop_rate: float = 0.2
    drop_path_rate: float = 0.1
    label_smoothing: float = 0.0
    grad_clip_norm: float = 1.0

    def dicom_spec(self) -> DicomPrepSpec:
        return DicomPrepSpec(
            image=ImagePrepSpec(
                size=self.image_size, mode="square", interpolation="lanczos", jpeg_quality=90
            ),
            crop_breast_roi=self.crop_breast_roi,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RECIPES: dict[str, RecipeConfig] = {
    "E00": RecipeConfig(
        recipe="E00",
        hypothesis="Baseline: 512px square 縮小 DICOM の 2D ConvNeXt-Tiny + BCE + mean 集約",
        changed_one_thing="Baseline",
    ),
    "E01": RecipeConfig(
        recipe="E01",
        hypothesis="H1: E00 の生確率に対し外側 train の内側 3-fold OOF で厳密最適化した閾値で二値化すると pF1 が大きく向上する",
        changed_one_thing="E00 予測 + 内側 OOF 閾値二値化",
        binarize_with_inner_oof=True,
        reuse_parent_predictions=True,
    ),
    "E02": RecipeConfig(
        recipe="E02",
        hypothesis="H2: 原寸 DICOM の乳房 ROI 先行クロップにより同解像度 512px での有効解像度が上がり pF1 / AUC が改善する",
        changed_one_thing="crop_breast_roi: False -> True（別派生キャッシュ）",
        crop_breast_roi=True,
    ),
    "E03": RecipeConfig(
        recipe="E03",
        hypothesis="H3: 陽性率 2.1% に対し pos_weight=5.0 を与えると陽性表現の学習が進み AUC / pF1 が改善する",
        changed_one_thing="pos_weight: 1.0 -> 5.0",
        pos_weight=5.0,
    ),
    "E04": RecipeConfig(
        recipe="E04",
        hypothesis="H4: prediction_id 単位集約を mean から max に変えると片側ビューのみに写る病変を拾い改善する",
        changed_one_thing="aggregation: mean -> max（E00 予測を再利用）",
        aggregation="max",
        reuse_parent_predictions=True,
    ),
    # P6 上位着眼点（P5 調査後に確定する候補）
    "P6A": RecipeConfig(
        recipe="P6A",
        hypothesis="P6: 上位解法で標準的な tf_efficientnetv2_s バックボーン＋高ドロップ率で汎化・AUC を改善する",
        changed_one_thing="backbone: convnext_tiny -> tf_efficientnetv2_s.in21k_ft_in1k",
        backbone="tf_efficientnetv2_s.in21k_ft_in1k",
    ),
    "P6B": RecipeConfig(
        recipe="P6B",
        hypothesis="P6: P6A（EfficientNetV2-S）の予測に対し mean -> max 集約へ変更すると片側ビューのみの病変を拾い改善する",
        changed_one_thing="P6A 予測 + aggregation: mean -> max",
        backbone="tf_efficientnetv2_s.in21k_ft_in1k",
        aggregation="max",
        reuse_parent_predictions=True,
    ),
}


EXPECTED_PARENT_RECIPE: dict[str, str] = {
    "E01": "E00",
    "E04": "E00",
    "P6B": "P6A",
}

_HARDWARE_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {"batch_size", "num_workers", "grad_accum_steps", "grad_checkpointing"}
)


def logits_to_probs_checked(logits: torch.Tensor, *, context: str) -> np.ndarray:
    """`sigmoid` 適用前に生ロジットの有限性を検査し、確率配列（float64）を返す。"""
    logits_f = logits.detach().float()
    if not torch.isfinite(logits_f).all():
        raise ValueError(f"{context}: sigmoid 前の生ロジットに NaN または Inf が含まれます")
    probs = torch.sigmoid(logits_f).cpu().numpy().astype(np.float64)
    validate_probabilities(probs)
    return probs


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_and_predict_single_split(
    *,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    shard_paths: list[Path],
    offset_index: dict[str, tuple[int, int, int]],
    cfg: RecipeConfig,
    epochs: int,
    seed: int,
    device: torch.device,
    save_checkpoint_path: Path | None = None,
    checkpoint_meta: dict[str, str] | None = None,
    fold_id: int | None = None,
    recorder: CheckRecorder | None = None,
    log_prefix: str = "",
) -> np.ndarray:
    """単一 (train, val) 分割でモデルを学習し、最終 epoch の val 生確率（float64）を返す。

    外側検証ラベルは early stopping や checkpoint 選択には一切使用しない（固定 epoch）。
    """
    seed_everything(seed)
    tr_ds = ShardImageDataset(train_df, shard_paths, offset_index, is_train=True, has_label=True)
    va_ds = ShardImageDataset(val_df, shard_paths, offset_index, is_train=False, has_label=False)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(cfg.num_workers > 0),
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )

    model = build_classifier(
        cfg.backbone,
        pretrained=True,
        drop_rate=cfg.drop_rate,
        drop_path_rate=cfg.drop_path_rate,
    )
    if cfg.grad_checkpointing:
        set_gc = getattr(model, "set_grad_checkpointing", None)
        if callable(set_gc):
            set_gc(True)
    model = model.to(device)

    pos_w = torch.tensor([cfg.pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    accum = max(1, cfg.grad_accum_steps)
    total_steps = max(1, (len(tr_loader) // accum) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    try:
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            n_batches = 0
            optimizer.zero_grad(set_to_none=True)
            for step_idx, (images, labels) in enumerate(tr_loader, start=1):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).unsqueeze(1)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise ValueError(f"{log_prefix} epoch {epoch}: 非有限の損失を検出しました")
                (loss / accum).backward()
                running_loss += float(loss.detach().cpu())
                n_batches += 1
                if step_idx % accum == 0 or step_idx == len(tr_loader):
                    if cfg.grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
            print(
                f"{log_prefix} epoch {epoch}/{epochs} loss={running_loss / max(1, n_batches):.5f} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

        if save_checkpoint_path is not None:
            if checkpoint_meta is None or fold_id is None:
                raise ValueError(
                    "save_checkpoint_path を指定する場合は checkpoint_meta と fold_id が必須です"
                )
            write_checkpoint_with_provenance(
                checkpoint_path=save_checkpoint_path,
                state_dict=model.state_dict(),
                fold_id=fold_id,
                train_patient_ids=train_df["patient_id"].to_numpy(),
                recipe=cfg.recipe,
                backbone=cfg.backbone,
                config=cfg.to_dict(),
                cache_id=checkpoint_meta["cache_id"],
                cache_generation=checkpoint_meta["cache_generation"],
                pretrained_sha256=checkpoint_meta["pretrained_sha256"],
            )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        model.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for images, _ in va_loader:
                images = images.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(images).squeeze(1)
                probs = logits_to_probs_checked(logits, context=f"{log_prefix} val")
                preds.append(probs)
        out = np.concatenate(preds, axis=0).astype(np.float64)
        validate_probabilities(out)
        if len(out) != len(val_df):
            raise ValueError(f"予測件数不一致: {len(out)} != {len(val_df)}")
        return out
    finally:
        tr_ds.close()
        va_ds.close()
        del model, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def validate_pt_checkpoint(path: Path) -> dict[str, str]:
    """`ValidatorContract` 用: `.pt` チェックポイントの読み出し可能性と SHA-256 を検証する。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"不正なチェックポイントです: {path}")
    return {"sha256": file_sha256(path)}


def build_cv_artifact_contract(
    *,
    n_images: int,
    n_breasts: int,
    save_models: bool,
    save_inner_oof: bool = False,
) -> ArtifactContract:
    """CV 公開成果物の `ArtifactContract` を構築する。"""
    rules: dict[str, ArtifactRule] = {
        "oof_image.npy": ArraySchema(
            shape=(n_images,), dtype="float64", min_value=0.0, max_value=1.0
        ),
        "raw_oof_breast.npy": ArraySchema(
            shape=(n_breasts,), dtype="float64", min_value=0.0, max_value=1.0
        ),
        "oof_breast.npy": ArraySchema(
            shape=(n_breasts,), dtype="float64", min_value=0.0, max_value=1.0
        ),
        "metrics.json": JsonSchema(
            required_keys=("raw_pooled", "final_pooled", "fold_scores", "recipe"),
            root_type="object",
        ),
    }
    roles: dict[str, ArtifactRole] = {}
    if save_inner_oof:
        for f in range(N_SPLITS):
            rel = inner_oof_relpath(f)
            rules[rel] = TableSchema(
                columns=INNER_OOF_COLUMNS,
                min_rows=1,
                non_null_columns=INNER_OOF_COLUMNS,
                finite_numeric_columns=("inner_fold", "raw_prob"),
                numeric_bounds={"raw_prob": (0.0, 1.0)},
            )
    if save_models:
        src = SourceSpec(
            root=REPO_ROOT,
            files=(
                "competitions/064-rsna-breast-cancer-detection/src/cache.py",
                "competitions/064-rsna-breast-cancer-detection/src/dataset.py",
                "competitions/064-rsna-breast-cancer-detection/src/dicom_prep.py",
                "competitions/064-rsna-breast-cancer-detection/src/experiment.py",
                "competitions/064-rsna-breast-cancer-detection/src/folds.py",
                "competitions/064-rsna-breast-cancer-detection/src/inputs.py",
                "competitions/064-rsna-breast-cancer-detection/src/metric.py",
                "competitions/064-rsna-breast-cancer-detection/src/models.py",
                "competitions/064-rsna-breast-cancer-detection/src/preprocess_kernel.py",
                *kumite_source_files(),
            ),
            settings={"validator": "rsna064_pt_v1"},
            import_roots=("src", "competitions/064-rsna-breast-cancer-detection/src"),
        )
        pt_validator = ValidatorContract(
            validator_id="rsna064_pt_v1",
            source=src,
            validate=validate_pt_checkpoint,
        )
        for f in range(N_SPLITS):
            name = f"fold_{f}.pt"
            rules[name] = pt_validator
            roles[name] = "model"
            prov_name = f"fold_{f}.provenance.json"
            rules[prov_name] = JsonSchema(
                required_keys=(
                    "schema_version",
                    "fold_id",
                    "train_patient_ids_sha256",
                    "recipe",
                    "backbone",
                    "config_sha256",
                    "cache_id",
                    "cache_generation",
                    "pretrained_sha256",
                    "weights_sha256",
                ),
                root_type="object",
            )
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def _breast_targets(train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    s = train_df.groupby("prediction_id", sort=True)["cancer"].first()
    return s.index.astype(str).to_numpy(), s.to_numpy(dtype=np.int64)


def _breast_fold_ids(train_df: pd.DataFrame, fold_ids: np.ndarray) -> np.ndarray:
    tmp = pd.DataFrame({"prediction_id": train_df["prediction_id"].astype(str), "fold": fold_ids})
    return tmp.groupby("prediction_id", sort=True)["fold"].first().to_numpy(dtype=np.int32)


def make_assess_oof(
    tables: LoadedTables,
    fold_ids: np.ndarray,
    *,
    require_inner_oof_table: bool = True,
    legacy_missing_inner_oof_allowlist: frozenset[tuple[str, str]] = (
        LEGACY_MISSING_INNER_OOF_ALLOWLIST
    ),
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    """保存済み `oof_image.npy` → `raw_oof_breast.npy` → `oof_breast.npy` を再現・独立再採点する。

    既定は fail-closed（`require_inner_oof_table=True`）であり、閾値二値化 run には
    全 fold 分の `threshold/fold_{0..K-1}_inner_oof.csv` と完全再監査を必須とする。
    例外は `legacy_missing_inner_oof_allowlist` に登録された `(run_id, cv_evidence_sha256)`
    のみ（かつ 5 fold すべてが欠損している既公開状態に限る）。一部 fold のみの存在は常に拒否する。
    """
    train_df = tables.train
    splits = [
        (np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f)) for f in range(N_SPLITS)
    ]
    breast_ids_exp, y_breast = _breast_targets(train_df)
    b_folds = _breast_fold_ids(train_df, fold_ids)
    expected_split_hash = array_sha256(fold_ids)

    def _assess(
        resolve: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if record.data_hash != tables.data_hash:
            raise ValueError(f"data_hash 不一致: {record.data_hash} != {tables.data_hash}")
        if record.split_hash != expected_split_hash:
            raise ValueError("split_hash 不一致")

        metrics_doc = cast(
            dict[str, object], json.loads(resolve("metrics.json").read_text(encoding="utf-8"))
        )
        recipe_name = str(metrics_doc["recipe"])
        if recipe_name not in RECIPES:
            raise ValueError(f"未知の recipe です: {recipe_name!r}")
        cfg = RECIPES[recipe_name]

        oof_img = np.load(resolve("oof_image.npy"))
        if oof_img.shape != (len(train_df),) or oof_img.dtype != np.float64:
            raise ValueError(f"oof_image.npy の形/型が不正: {oof_img.shape}, {oof_img.dtype}")
        validate_probabilities(oof_img)

        raw_oof_b = np.load(resolve("raw_oof_breast.npy"))
        if raw_oof_b.shape != y_breast.shape or raw_oof_b.dtype != np.float64:
            raise ValueError(
                f"raw_oof_breast.npy の形/型が不正: {raw_oof_b.shape}, {raw_oof_b.dtype}"
            )
        validate_probabilities(raw_oof_b)

        re_ids, re_raw_b = aggregate_strict_prediction_id(
            train_df["prediction_id"].astype(str).to_numpy(),
            oof_img,
            patient_ids=train_df["patient_id"].to_numpy(),
            image_ids=train_df["image_id"].to_numpy(),
            expected_metadata=train_df,
            method=cfg.aggregation,
        )
        if not np.array_equal(re_ids.astype(str), breast_ids_exp):
            raise ValueError("再集約した prediction_id 順序が正本と一致しません")
        if not np.array_equal(re_raw_b, raw_oof_b):
            raise ValueError(
                f"{record.run_id}: oof_image.npy から再構成した raw_oof_breast.npy が保存値と一致しません"
            )

        oof_b = np.load(resolve("oof_breast.npy"))
        if oof_b.shape != y_breast.shape or oof_b.dtype != np.float64:
            raise ValueError(f"oof_breast.npy の形/型が不正: {oof_b.shape}, {oof_b.dtype}")
        validate_probabilities(oof_b)

        if cfg.binarize_with_inner_oof:
            raw_evs = cast(list[dict[str, object]], metrics_doc.get("threshold_evidences") or [])
            if len(raw_evs) != N_SPLITS:
                raise ValueError(
                    f"{record.run_id}: threshold_evidences の件数が不正 ({len(raw_evs)} != {N_SPLITS})"
                )
            present_rels = [
                inner_oof_relpath(f)
                for f in range(N_SPLITS)
                if inner_oof_relpath(f) in record.artifacts
            ]
            if 0 < len(present_rels) < N_SPLITS:
                raise ValueError(
                    f"{record.run_id}: 内側 OOF CSV が一部 fold のみ存在します "
                    f"({len(present_rels)}/{N_SPLITS}): {present_rels}"
                )
            ev_sha = record.artifacts.get(CV_EVIDENCE, "")
            is_allowlisted_legacy = (record.run_id, ev_sha) in legacy_missing_inner_oof_allowlist
            if len(present_rels) == 0 and require_inner_oof_table and not is_allowlisted_legacy:
                raise FileNotFoundError(
                    f"{record.run_id}: 内側 OOF CSV が保存されていません（新規 run では必須）: "
                    f"{inner_oof_relpath(0)}"
                )
            for f, ev_dict in enumerate(raw_evs):
                ev = ThresholdFitEvidence.from_dict(ev_dict)
                if ev.fold != f:
                    raise ValueError(f"threshold_evidences の fold 順序不正: {ev.fold} != {f}")
                rel = inner_oof_relpath(f)
                if rel in record.artifacts:
                    inner_path = resolve(rel)
                    audit_threshold_inner_oof(
                        ev,
                        train_df=train_df,
                        outer_splits=splits,
                        outer_fold_ids=fold_ids,
                        inner_oof_path=inner_path,
                        raw_oof_breast=raw_oof_b,
                        oof_breast=oof_b,
                        breast_fold_ids=b_folds,
                    )
                else:
                    # allowlist 登録済み既公開 E01 のみ: 保存済み閾値の適用結果までを再検証
                    va_mask = b_folds == f
                    expected_outer = (raw_oof_b[va_mask] >= ev.threshold).astype(np.float64)
                    if not np.array_equal(expected_outer, oof_b[va_mask]):
                        raise ValueError(
                            f"{record.run_id} fold {f}: 外側 OOF 二値化結果が保存閾値と一致しません"
                        )
        elif not np.array_equal(raw_oof_b, oof_b):
            raise ValueError(
                f"{record.run_id}: 非二値化 run で raw_oof_breast.npy と oof_breast.npy が不一致です"
            )

        fold_scores = [
            probabilistic_f1(y_breast[b_folds == f], oof_b[b_folds == f]) for f in range(N_SPLITS)
        ]
        pooled = probabilistic_f1(y_breast, oof_b)
        return fold_scores, pooled

    return _assess


def _load_runtime(store_root: Path, cache_id: str) -> dict[str, str]:
    rt_path = store_root / f"{cache_id}_runtime.json"
    if not rt_path.is_file():
        raise FileNotFoundError(
            f"キャッシュの runtime JSON がありません（先に register_cache.py register を実行してください）: {rt_path}"
        )
    return cast(dict[str, str], json.loads(rt_path.read_text(encoding="utf-8")))


def build_p4_plan() -> SelectionPlan:
    return build_p4_selection_plan({k: RECIPES[k].to_dict() for k in P4_SELECTION_CANDIDATES})


def build_p6_plan() -> SelectionPlan:
    return build_p6_selection_plan({k: RECIPES[k].to_dict() for k in P6_SELECTION_CANDIDATES})


def build_p6_legacy_sealed_plan() -> SelectionPlan:
    return build_p6_legacy_sealed_selection_plan(
        {k: RECIPES[k].to_dict() for k in P6_LEGACY_SEALED_CANDIDATES}
    )


def plan_for_recipe(
    recipe: str,
    *,
    run_id: str | None = None,
    effective_cfg: RecipeConfig | None = None,
) -> SelectionPlan:
    """実行する `run_id`（`--attempt` 含む）を選定計画へ反映して返す。"""
    base_plan = build_p6_plan() if recipe.startswith("P6") else build_p4_plan()
    if run_id is None or run_id == recipe:
        return base_plan
    cands = tuple(run_id if c == recipe else c for c in base_plan.candidates)
    if run_id not in cands:
        cands = (*cands, run_id)
    cfg_map = dict(base_plan.configuration or {})
    cfg_map.pop(recipe, None)
    cfg_map[run_id] = (effective_cfg or RECIPES[recipe]).to_dict()
    return SelectionPlan(
        candidates=cands,
        tolerance=base_plan.tolerance,
        score_basis=base_plan.score_basis,
        configuration=cfg_map,
    )


def build_expected_parent_contract(
    *,
    consumer_recipe: str,
    parent_record: ExperimentRecord,
    expected_data_hash: str,
    expected_split_hash: str,
) -> ExecutionContract:
    """利用側レシピが想定する親モデル契約を独立に構築し、誤った親 run の指定を拒否する。"""
    if consumer_recipe not in EXPECTED_PARENT_RECIPE:
        raise ValueError(f"{consumer_recipe} には親 run の想定レシピ定義がありません")
    expected_parent = EXPECTED_PARENT_RECIPE[consumer_recipe]
    expected_cfg = RECIPES[expected_parent].to_dict()
    actual_params = dict(parent_record.params)

    # 計算資源のみの違い（batch_size 等）を除き、親のモデル・データ・損失・前処理契約を厳密照合
    for key, exp_val in expected_cfg.items():
        if key in _HARDWARE_OVERRIDE_KEYS:
            continue
        if actual_params.get(key) != exp_val:
            raise ValueError(
                f"親 run ({parent_record.run_id}) の {key} が {consumer_recipe} の想定親 "
                f"({expected_parent}) と一致しません: "
                f"actual={actual_params.get(key)!r}, expected={exp_val!r}"
            )
    if parent_record.data_hash != expected_data_hash:
        raise ValueError(
            f"親 run ({parent_record.run_id}) の data_hash が一致しません: "
            f"{parent_record.data_hash} != {expected_data_hash}"
        )
    if parent_record.split_hash != expected_split_hash:
        raise ValueError(f"親 run ({parent_record.run_id}) の split_hash が一致しません")

    # 既知のハードウェア実行パラメータ（および既公開 E00 の旧フィールド有無）を反映した期待契約を組み立てる
    reconstructed_recipe: dict[str, Any] = {}
    for key, exp_val in expected_cfg.items():
        if key in _HARDWARE_OVERRIDE_KEYS:
            if key in actual_params:
                reconstructed_recipe[key] = actual_params[key]
        else:
            reconstructed_recipe[key] = exp_val
    parent_cache_id = RECIPES[expected_parent].dicom_spec().cache_id()
    return ExecutionContract(
        data_hash=expected_data_hash,
        training={
            "recipe": reconstructed_recipe,
            "cache_id": parent_cache_id,
            "split_version": SPLIT_VERSION,
            "split_hash": expected_split_hash,
            "parent_run": None,
        },
    )


def run_experiment(
    *,
    recipe_name: str,
    attempt: str | None = None,
    parent_run: str | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    grad_checkpointing: bool = False,
    num_workers: int = 0,
    store_root: Path = STORE_ROOT,
    resume_checkpoints_dir: Path | None = None,
) -> str:
    if recipe_name not in RECIPES:
        raise KeyError(f"未定義のレシピです: {recipe_name!r} (候補: {sorted(RECIPES)})")
    base_cfg = RECIPES[recipe_name]
    cfg = replace(
        base_cfg,
        epochs=epochs_override if epochs_override is not None else base_cfg.epochs,
        batch_size=batch_size_override if batch_size_override is not None else base_cfg.batch_size,
        grad_accum_steps=(
            grad_accum_override if grad_accum_override is not None else base_cfg.grad_accum_steps
        ),
        grad_checkpointing=grad_checkpointing or base_cfg.grad_checkpointing,
        num_workers=num_workers,
    )
    run_id = f"{recipe_name}-{attempt}" if attempt else recipe_name
    print(f"=== Running {run_id} ({cfg.changed_one_thing}) ===", flush=True)

    tables = load_verified_tables(DATA_DIR)
    train_df = tables.train
    splits, fold_ids, split_hash = make_patient_folds(train_df, n_splits=N_SPLITS, seed=SPLIT_SEED)
    breast_ids_exp, y_breast = _breast_targets(train_df)
    b_folds = _breast_fold_ids(train_df, fold_ids)
    dicom_spec = cfg.dicom_spec()
    cache_id = dicom_spec.cache_id()
    runtime = _load_runtime(store_root, cache_id)

    store = RunStore(COMPETITION_DIR)
    inputs: dict[str, str] = {}
    if cfg.reuse_parent_predictions:
        if not parent_run:
            raise ValueError(f"{recipe_name} には --parent-run の指定が必要です")
        inputs = store.input_hashes(parent_run, "oof_image.npy")

    extra_files = (
        "competitions/064-rsna-breast-cancer-detection/src/dataset.py",
        "competitions/064-rsna-breast-cancer-detection/src/experiment.py",
        "competitions/064-rsna-breast-cancer-detection/src/models.py",
        "competitions/064-rsna-breast-cancer-detection/src/preprocess_kernel.py",
    )
    exec_contract = ExecutionContract(
        data_hash=tables.data_hash,
        training={
            "recipe": cfg.to_dict(),
            "cache_id": cache_id,
            "split_version": SPLIT_VERSION,
            "split_hash": split_hash,
            "parent_run": parent_run,
        },
    )
    source = build_source_spec(
        extra_files=extra_files,
        settings={"recipe": cfg.to_dict(), "cache_id": cache_id, "parent_run": parent_run},
        execution=exec_contract,
    )
    plan = plan_for_recipe(recipe_name, run_id=run_id, effective_cfg=cfg)

    dep_contracts: dict[str, ExecutionContract] | None = None
    if parent_run:
        parent_rec = store.record(parent_run)
        dep_contracts = {
            parent_run: build_expected_parent_contract(
                consumer_recipe=recipe_name,
                parent_record=parent_rec,
                expected_data_hash=tables.data_hash,
                expected_split_hash=split_hash,
            )
        }

    tmp_ckpt_dir = OUTPUTS_DIR / f".tmp_ckpt_{run_id}"
    save_models = not cfg.reuse_parent_predictions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, cache_id={cache_id}", flush=True)

    with reserve_cv(store, run_id, source, inputs, plan, dependency_contracts=dep_contracts) as (
        reservation,
        start,
    ):
        recorder = start.recorder
        assert recorder is not None

        # 1. external_assets
        verify_pinned_asset(DATA_DIR, tables.pinned_assets, recorder=recorder)
        recorder.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={
                "data_hash": tables.data_hash,
                "train.csv": tables.pinned_assets.files["train.csv"],
            },
            check=lambda: {"asset": tables.pinned_assets.name},
        )

        # 2. derived_cache
        reg_cache: RegisteredShardCache = verify_registered_shard_cache(
            store_root=store_root,
            num_shards=DEFAULT_NUM_SHARDS,
            spec=dicom_spec,
            remote_runtime=runtime,
            data_dir=DATA_DIR,
            verify_jpeg_decode=False,
            recorder=recorder,
        )
        cache_files = cast(dict[str, str], reg_cache.receipt["files"])
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={
                "data_hash": tables.data_hash,
                "cache_manifest": cache_files["manifest.json"],
                "shard_000.tar": cache_files["shard_000.tar"],
            },
            check=lambda: {
                "cache_id": cache_id,
                "generation": str(reg_cache.receipt["generation"]),
            },
        )

        # 3. derived_image_coverage_complete & patient_group_disjoint
        recorder.run(
            "derived_image_coverage_complete",
            kind="invariant",
            boundary="prepare",
            subject_hashes={
                "data_hash": tables.data_hash,
                "cache_manifest": str(reg_cache.receipt["manifest_sha256"]),
            },
            check=lambda: {"cache_id": cache_id, "num_shards": DEFAULT_NUM_SHARDS},
        )
        recorder.run(
            "patient_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": tables.data_hash, "split_hash": split_hash},
            check=lambda: validate_patient_folds(train_df, splits, fold_ids),
        )

        # 4. 学習 or 親 OOF 読み込み
        cache_generation = str(reg_cache.receipt["generation"])
        pretrained_sha256 = ""
        if cfg.backbone in PINNED_PRETRAINED_MODELS and (
            not cfg.reuse_parent_predictions or cfg.binarize_with_inner_oof
        ):
            _, pinned_spec = resolve_and_verify_pretrained_weights(cfg.backbone)
            pretrained_sha256 = pinned_spec.sha256
            recorder.register_asset_hashes({f"pretrained:{cfg.backbone}": pretrained_sha256})
            recorder.run(
                "pretrained_weights_pinned",
                kind="asset",
                boundary="prepare",
                subject_hashes={
                    "data_hash": tables.data_hash,
                    f"pretrained:{cfg.backbone}": pretrained_sha256,
                },
                check=lambda: pinned_spec.to_dict(),
            )
        checkpoint_meta = {
            "cache_id": cache_id,
            "cache_generation": cache_generation,
            "pretrained_sha256": pretrained_sha256,
        }

        oof_image = np.full(len(train_df), np.nan, dtype=np.float64)
        ckpt_paths: list[Path] = []
        if cfg.reuse_parent_predictions:
            assert parent_run is not None
            oof_image = np.asarray(store.load_array(parent_run, "oof_image.npy"), dtype=np.float64)
            parent_hash = array_sha256(oof_image)
            recorder.register_asset_hashes({f"parent:{parent_run}/oof_image.npy": parent_hash})
            recorder.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                subject_hashes={
                    "data_hash": tables.data_hash,
                    "parent_oof": parent_hash,
                },
                check=lambda: {"reused_parent": parent_run},
            )
            shard_paths, offset_index = build_tar_offset_index(
                reg_cache.files_dir, DEFAULT_NUM_SHARDS
            )
        else:
            shard_paths, offset_index = build_tar_offset_index(
                reg_cache.files_dir, DEFAULT_NUM_SHARDS
            )
            for f, (tr_idx, va_idx) in enumerate(splits):
                ckpt_p = tmp_ckpt_dir / f"fold_{f}.pt"
                if resume_checkpoints_dir is not None:
                    src_ckpt = resume_checkpoints_dir / f"fold_{f}.pt"
                    verify_checkpoint_provenance(
                        checkpoint_path=src_ckpt,
                        expected_fold_id=f,
                        expected_train_patient_ids=train_df.iloc[tr_idx]["patient_id"].to_numpy(),
                        expected_recipe=cfg.recipe,
                        expected_backbone=cfg.backbone,
                        expected_config=cfg.to_dict(),
                        expected_cache_id=cache_id,
                        expected_cache_generation=cache_generation,
                        expected_pretrained_sha256=pretrained_sha256,
                    )
                    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
                    src_prov = provenance_path_for(src_ckpt)
                    dst_prov = provenance_path_for(ckpt_p)
                    if src_ckpt.resolve() != ckpt_p.resolve():
                        ckpt_p.write_bytes(src_ckpt.read_bytes())
                        dst_prov.write_bytes(src_prov.read_bytes())
                    va_ds = ShardImageDataset(
                        train_df.iloc[va_idx].reset_index(drop=True),
                        shard_paths,
                        offset_index,
                        is_train=False,
                        has_label=False,
                    )
                    va_loader = DataLoader(
                        va_ds,
                        batch_size=cfg.batch_size,
                        shuffle=False,
                        num_workers=cfg.num_workers,
                        pin_memory=(device.type == "cuda"),
                    )
                    model = load_checkpoint_strict(
                        build_classifier(cfg.backbone, pretrained=False), str(ckpt_p), device
                    ).to(device)
                    model.eval()
                    use_amp = device.type == "cuda"
                    amp_dtype = (
                        torch.bfloat16
                        if (use_amp and torch.cuda.is_bf16_supported())
                        else torch.float16
                    )
                    preds_list: list[np.ndarray] = []
                    with torch.no_grad():
                        for imgs, _ in va_loader:
                            imgs = imgs.to(device, non_blocking=True)
                            with torch.amp.autocast(
                                device_type=device.type, dtype=amp_dtype, enabled=use_amp
                            ):
                                logits = model(imgs).squeeze(1)
                            preds_list.append(
                                logits_to_probs_checked(logits, context=f"[{run_id} f{f}] resume")
                            )
                    va_ds.close()
                    del model
                    preds_va = np.concatenate(preds_list, axis=0).astype(np.float64)
                    validate_probabilities(preds_va)
                    print(f"[{run_id} f{f}] resumed inference from {src_ckpt.name}", flush=True)
                else:
                    preds_va = _train_and_predict_single_split(
                        train_df=train_df.iloc[tr_idx].reset_index(drop=True),
                        val_df=train_df.iloc[va_idx].reset_index(drop=True),
                        shard_paths=shard_paths,
                        offset_index=offset_index,
                        cfg=cfg,
                        epochs=cfg.epochs,
                        seed=cfg.seed + f,
                        device=device,
                        save_checkpoint_path=ckpt_p,
                        checkpoint_meta=checkpoint_meta,
                        fold_id=f,
                        recorder=recorder,
                        log_prefix=f"[{run_id} f{f}]",
                    )
                oof_image[va_idx] = preds_va
                ckpt_paths.append(ckpt_p)
                f_b_ids, f_b_pred = aggregate_strict_prediction_id(
                    train_df.iloc[va_idx]["prediction_id"].astype(str).to_numpy(),
                    preds_va,
                    patient_ids=train_df.iloc[va_idx]["patient_id"].to_numpy(),
                    image_ids=train_df.iloc[va_idx]["image_id"].to_numpy(),
                    expected_metadata=train_df.iloc[va_idx],
                    method=cfg.aggregation,
                )
                f_y = (
                    train_df.iloc[va_idx]
                    .groupby("prediction_id", sort=True)["cancer"]
                    .first()
                    .loc[f_b_ids]
                    .to_numpy(dtype=np.int64)
                )
                fm = compute_metrics(f_y, f_b_pred)
                print(
                    f"[{run_id} f{f}] val pF1={fm.pf1:.5f} AUC={fm.roc_auc:.5f} "
                    f"PR={fm.pr_auc:.5f} Brier={fm.brier:.5f}",
                    flush=True,
                )

            ckpt_hashes = {p.name: file_sha256(p) for p in ckpt_paths}
            recorder.register_asset_hashes(ckpt_hashes, paths={p.name: p for p in ckpt_paths})

            def _check_all_loaded_checkpoints() -> dict[str, object]:
                summary: dict[str, object] = {}
                for p in ckpt_paths:
                    loaded = load_checkpoint_strict(
                        build_classifier(cfg.backbone, pretrained=False),
                        str(p),
                        torch.device("cpu"),
                    )
                    summary[p.name] = verify_model_weights_after_load(loaded)
                    del loaded
                return summary

            recorder.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                subject_hashes={
                    "data_hash": tables.data_hash,
                    "pretrained_sha256": pretrained_sha256,
                    **ckpt_hashes,
                },
                check=_check_all_loaded_checkpoints,
            )

        # 5. 生予測境界検査（pre_postprocess / raw_probability_finite_and_bounded）
        raw_oof_hash = array_sha256(oof_image)
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": tables.data_hash, "oof_image": raw_oof_hash},
            check=lambda: {"min": float(validate_probabilities(oof_image).min())},
        )
        recorder.run(
            "raw_probability_finite_and_bounded",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": tables.data_hash, "oof_image": raw_oof_hash},
            check=lambda: {"max": float(validate_probabilities(oof_image).max())},
        )

        # 6. 乳房単位厳密集約
        b_ids, raw_oof_breast = aggregate_strict_prediction_id(
            train_df["prediction_id"].astype(str).to_numpy(),
            oof_image,
            patient_ids=train_df["patient_id"].to_numpy(),
            image_ids=train_df["image_id"].to_numpy(),
            expected_metadata=train_df,
            method=cfg.aggregation,
        )
        assert np.array_equal(b_ids.astype(str), breast_ids_exp)
        recorder.run(
            "prediction_id_aggregation_complete",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={
                "data_hash": tables.data_hash,
                "raw_oof_breast": array_sha256(raw_oof_breast),
            },
            check=lambda: {"n_breasts": len(b_ids), "method": cfg.aggregation},
        )

        # 7. 閾値二値化（E01 のみ: 外側 train の内側 3-fold OOF で厳密学習し CSV 保存）
        threshold_evidences: list[dict[str, object]] = []
        inner_oof_frames: dict[int, pd.DataFrame] = {}
        if cfg.binarize_with_inner_oof:
            oof_breast = np.empty_like(raw_oof_breast)
            for f, (tr_idx, _va_idx) in enumerate(splits):
                outer_tr = train_df.iloc[tr_idx].copy().reset_index(drop=True)
                inner_splits, inner_fold_ids, _ = make_patient_folds(
                    outer_tr, n_splits=cfg.inner_folds, seed=cfg.seed + 100 + f
                )
                inner_probs = np.full(len(outer_tr), np.nan, dtype=np.float64)
                for inf, (itr, iva) in enumerate(inner_splits):
                    inner_probs[iva] = _train_and_predict_single_split(
                        train_df=outer_tr.iloc[itr].reset_index(drop=True),
                        val_df=outer_tr.iloc[iva].reset_index(drop=True),
                        shard_paths=shard_paths,
                        offset_index=offset_index,
                        cfg=cfg,
                        epochs=cfg.inner_epochs,
                        seed=cfg.seed + 1000 + f * 10 + inf,
                        device=device,
                        save_checkpoint_path=None,
                        log_prefix=f"[{run_id} f{f} inner{inf}]",
                    )
                inner_oof_df = pd.DataFrame(
                    {
                        "patient_id": outer_tr["patient_id"],
                        "image_id": outer_tr["image_id"],
                        "prediction_id": outer_tr["prediction_id"],
                        "inner_fold": inner_fold_ids,
                        "raw_prob": inner_probs,
                    }
                )
                inner_oof_frames[f] = inner_oof_df
                ev: ThresholdFitEvidence = fit_fold_threshold_train_only(
                    fold=f,
                    train_df=train_df,
                    outer_splits=splits,
                    outer_fold_ids=fold_ids,
                    inner_oof_df=inner_oof_df,
                    aggregation=cfg.aggregation,
                )
                verify_threshold_fit_evidence(
                    ev,
                    train_df=train_df,
                    outer_splits=splits,
                    outer_fold_ids=fold_ids,
                    inner_oof_df=inner_oof_df,
                )
                threshold_evidences.append(ev.to_dict())
                va_mask = b_folds == f
                oof_breast[va_mask] = (raw_oof_breast[va_mask] >= ev.threshold).astype(np.float64)
                print(
                    f"[{run_id} f{f}] inner_th={ev.threshold:.5f} inner_pF1={ev.inner_pf1:.5f} "
                    f"outer_pF1={probabilistic_f1(y_breast[va_mask], oof_breast[va_mask]):.5f}",
                    flush=True,
                )
        else:
            oof_breast = raw_oof_breast.copy()

        recorder.run(
            "threshold_fit_train_only",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={"data_hash": tables.data_hash, "oof_breast": array_sha256(oof_breast)},
            check=lambda: {
                "binarized": cfg.binarize_with_inner_oof,
                "n_folds_verified": len(threshold_evidences),
            },
        )

        # 8. execution_path_parity & submission_id_alignment
        # 注: CV 公開時はローカルのチェックポイント再ロード整合性を検証する。
        # Kaggle 提出 Notebook 経路（DICOM→JPEG→Tensor→ロジット→集約→提出行）との
        # 端到端パリティは export.py の verify_dicom_export_parity で別途検証する。
        if save_models and ckpt_paths:
            probe_n = min(cfg.batch_size, len(splits[0][1]))
            probe_va_idx = splits[0][1][:probe_n]
            probe_ds = ShardImageDataset(
                train_df.iloc[probe_va_idx].reset_index(drop=True),
                shard_paths,
                offset_index,
                is_train=False,
                has_label=False,
            )
            probe_loader = DataLoader(
                probe_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0
            )
            reloaded = load_checkpoint_strict(
                build_classifier(cfg.backbone, pretrained=False), str(ckpt_paths[0]), device
            ).to(device)
            reloaded.eval()
            use_amp = device.type == "cuda"
            amp_dtype = (
                torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
            )
            r_preds: list[np.ndarray] = []
            with torch.no_grad():
                for imgs, _ in probe_loader:
                    imgs = imgs.to(device)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        logits = reloaded(imgs).squeeze(1)
                    r_preds.append(
                        logits_to_probs_checked(logits, context=f"[{run_id} f0] reload_probe")
                    )
            probe_ds.close()
            reloaded_arr = np.concatenate(r_preds, axis=0).astype(np.float64)
            del reloaded
            recorder.verify_parity(
                "execution_path_parity",
                boundary="cv_publish",
                left_label="oof_image_fold0_probe",
                left=oof_image[probe_va_idx],
                right_label="reloaded_fold0_probe",
                right=reloaded_arr,
                subject_hashes={
                    "data_hash": tables.data_hash,
                    "fold_0.pt": file_sha256(ckpt_paths[0]),
                },
                rtol=2e-2,
                atol=5e-3,
            )
        else:
            # 親予測再利用 run: 独立集約関数との厳密一致を検証
            _, re_agg = aggregate_strict_prediction_id(
                train_df["prediction_id"].astype(str).to_numpy(),
                oof_image,
                patient_ids=train_df["patient_id"].to_numpy(),
                image_ids=train_df["image_id"].to_numpy(),
                expected_metadata=train_df,
                method=cfg.aggregation,
            )
            recorder.verify_parity(
                "execution_path_parity",
                boundary="cv_publish",
                left_label="raw_oof_breast_strict_agg",
                left=raw_oof_breast,
                right_label="recomputed_raw_oof_breast",
                right=re_agg,
                subject_hashes={"data_hash": tables.data_hash},
                rtol=0.0,
                atol=0.0,
            )
        recorder.run(
            "submission_id_alignment",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={"data_hash": tables.data_hash},
            check=lambda: {
                "sample_sub_cols": list(tables.sample_submission.columns),
                "sample_sub_rows": len(tables.sample_submission),
            },
        )

        raw_pooled = compute_metrics(y_breast, raw_oof_breast)
        final_pooled = compute_metrics(y_breast, oof_breast)
        fold_scores = [
            probabilistic_f1(y_breast[b_folds == f], oof_breast[b_folds == f])
            for f in range(N_SPLITS)
        ]
        metrics_doc = {
            "recipe": cfg.recipe,
            "run_id": run_id,
            "cache_id": cache_id,
            "cache_generation": cache_generation,
            "pretrained_sha256": pretrained_sha256,
            "raw_pooled": raw_pooled.to_dict(),
            "final_pooled": final_pooled.to_dict(),
            "fold_scores": fold_scores,
            "threshold_evidences": threshold_evidences,
        }

        def _write(stage: Path) -> None:
            np.save(stage / "oof_image.npy", oof_image.astype(np.float64))
            np.save(stage / "raw_oof_breast.npy", raw_oof_breast.astype(np.float64))
            np.save(stage / "oof_breast.npy", oof_breast.astype(np.float64))
            (stage / "metrics.json").write_text(
                json.dumps(metrics_doc, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8",
                newline="\n",
            )
            for p in ckpt_paths:
                (stage / p.name).write_bytes(p.read_bytes())
                prov_p = provenance_path_for(p)
                if prov_p.is_file():
                    (stage / prov_p.name).write_bytes(prov_p.read_bytes())
            for f_idx, frame in inner_oof_frames.items():
                write_inner_oof_table(stage / inner_oof_relpath(f_idx), frame)

        record = ExperimentRecord(
            competition_id=COMPETITION_SLUG,
            run_id=run_id,
            metric="pf1",
            greater_is_better=True,
            data_version=DATA_VERSION,
            data_hash=tables.data_hash,
            split_version=SPLIT_VERSION,
            split_hash=split_hash,
            seed=cfg.seed,
            hypothesis=cfg.hypothesis,
            changed_one_thing=cfg.changed_one_thing,
            model=cfg.backbone,
            params=cfg.to_dict(),
            fold_scores=fold_scores,
            oof_score=final_pooled.pf1,
            inputs=inputs,
            code_version=code_version(REPO_ROOT),
        )
        contract = build_cv_artifact_contract(
            n_images=len(train_df),
            n_breasts=len(y_breast),
            save_models=save_models,
            save_inner_oof=cfg.binarize_with_inner_oof,
        )
        valid_mask_img = np.ones(len(train_df), dtype=bool)
        valid_mask_b = np.ones(len(y_breast), dtype=bool)
        publish_gated_cv(
            store,
            reservation,
            record,
            _write,
            source=source,
            before_training=start,
            assess=make_assess_oof(
                tables,
                fold_ids,
                require_inner_oof_table=True,
                legacy_missing_inner_oof_allowlist=frozenset(),
            ),
            artifact_contract=contract,
            valid_masks={
                "oof_image.npy": valid_mask_img,
                "raw_oof_breast.npy": valid_mask_b,
                "oof_breast.npy": valid_mask_b,
            },
        )
        print(
            f"PUBLISHED {run_id}: final_pF1={final_pooled.pf1:.5f} "
            f"(raw_pF1={raw_pooled.pf1:.5f}, raw_AUC={raw_pooled.roc_auc:.5f}, "
            f"raw_Brier={raw_pooled.brier:.5f}, final_Brier={final_pooled.brier:.5f})",
            flush=True,
        )

    if tmp_ckpt_dir.exists():
        for p in tmp_ckpt_dir.iterdir():
            p.unlink()
        tmp_ckpt_dir.rmdir()
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--parent-run", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume-checkpoints-dir", type=Path, default=None)
    args = parser.parse_args()
    run_experiment(
        recipe_name=args.recipe,
        attempt=args.attempt,
        parent_run=args.parent_run,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum_steps,
        grad_checkpointing=args.grad_checkpointing,
        num_workers=args.num_workers,
        resume_checkpoints_dir=args.resume_checkpoints_dir,
    )


if __name__ == "__main__":
    main()
