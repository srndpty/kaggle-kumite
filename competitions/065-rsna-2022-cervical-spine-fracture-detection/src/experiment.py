"""#065 RSNA 2022 Cervical Spine Fracture Detection — Quality Gate v3 学習・評価・OOF 公開入口。

使い方:
    uv run python competitions/065-rsna-2022-cervical-spine-fracture-detection/src/experiment.py --recipe E00
    uv run python competitions/065-rsna-2022-cervical-spine-fracture-detection/src/experiment.py --recipe E01 --parent-run E00
    uv run python competitions/065-rsna-2022-cervical-spine-fracture-detection/src/experiment.py --recipe E00 --attempt r2
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import random
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn.functional as F
from cache import RegisteredShardCache, audit_cache_slice_metadata, verify_registered_shard_cache
from ct_prep import CtPrepSpec
from dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    InputMode,
    StudySliceDataset,
    build_tar_offset_index,
    stack_slices_to_3ch,
)
from folds import N_SPLITS, SPLIT_SEED, SPLIT_VERSION, build_study_folds, validate_study_folds
from inputs import (
    COMPETITION_DIR,
    COMPETITION_SLUG,
    DATA_DIR,
    DATA_VERSION,
    OUTPUTS_DIR,
    P4_SELECTION_CANDIDATES,
    P6_SELECTION_CANDIDATES,
    TARGET_COLUMNS,
    LoadedTables,
    build_p4_selection_plan,
    build_p6_selection_plan,
    build_source_spec,
    format_submission_rows,
    load_verified_tables,
    validate_submission_alignment,
)
from metric import (
    NEG_WEIGHTS,
    NUM_TARGETS,
    POS_WEIGHTS,
    apply_k083_weight_calibration,
    evaluate_predictions,
    sigmoid_stable,
    validate_probabilities,
    validate_raw_logits,
    weighted_multilabel_logloss,
)
from models import (
    DEFAULT_BACKBONE,
    CervicalSpineMILModel,
    PoolMode,
    load_checkpoint_strict,
    predict_study_logits,
    provenance_path_for,
    resolve_and_verify_pretrained_weights,
    verify_model_weights_after_load,
    write_checkpoint_with_provenance,
)
from PIL import Image
from torch.utils.data import DataLoader

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
    ArtifactRule,
    CheckRecorder,
    JsonSchema,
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
    verify_cv_run,
)
from kumite.runs import RunStore

STORE_ROOT = OUTPUTS_DIR / "derived_cache"
DEFAULT_NUM_SHARDS = 16
LossMode = Literal["bce", "weighted_bce"]


@dataclass(frozen=True)
class RecipeConfig:
    """実験レシピの完全な実効設定（変更は一度に 1 因子）。"""

    recipe: str
    hypothesis: str
    changed_one_thing: str
    backbone: str = DEFAULT_BACKBONE
    cached_num_slices: int = 64
    image_size: int = 256
    window_center: float = 500.0
    window_width: float = 2000.0
    seq_len: int = 32
    input_mode: InputMode = "2d"
    pool_mode: PoolMode = "mean"
    loss_mode: LossMode = "bce"
    calibrate_k083: bool = False
    reuse_parent_predictions: bool = False
    required_parent_recipe: str | None = None
    epochs: int = 5
    batch_size: int = 4
    grad_accum_steps: int = 4
    grad_checkpointing: bool = True
    lr: float = 1.5e-4
    weight_decay: float = 1e-2
    drop_rate: float = 0.2
    drop_path_rate: float = 0.1
    grad_clip_norm: float = 1.0
    seed: int = 42
    num_workers: int = 0

    def ct_spec(self) -> CtPrepSpec:
        return CtPrepSpec(
            num_slices=self.cached_num_slices,
            window_center=self.window_center,
            window_width=self.window_width,
            image=ImagePrepSpec(
                size=self.image_size,
                mode="square",
                interpolation="lanczos",
                jpeg_quality=90,
                subsampling=2,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RECIPES: dict[str, RecipeConfig] = {
    "E00": RecipeConfig(
        recipe="E00",
        hypothesis="Baseline: 2D 3ch 複製 + 平均プーリング + 標準 BCE で 8 ターゲット同時予測の基準を固定する",
        changed_one_thing="Baseline (convnext_tiny, 256px, K=32/64, 2D, mean pool, BCE)",
    ),
    "E01": RecipeConfig(
        recipe="E01",
        hypothesis="H1 (K083): 標準 BCE の事後確率に重み比 2:1 の最適ベイズ補正を適用すると順位を変えず Weighted LogLoss が改善する",
        changed_one_thing="E00 生予測に K083 クラス重み最適補正 p'=2q/(2q+1-q) を適用",
        calibrate_k083=True,
        reuse_parent_predictions=True,
        required_parent_recipe="E00",
    ),
    "E02": RecipeConfig(
        recipe="E02",
        hypothesis="H2 (K083): 損失関数を公式評価重み (1/2/7/14・外側 train 固定平均重み正規化) の重み付き BCE に変更すると標準 BCE より OOF が改善する",
        changed_one_thing="損失関数を標準 BCE -> 公式重み付き BCE (1/2/7/14・固定平均重み分母) に変更",
        loss_mode="weighted_bce",
    ),
    "E03": RecipeConfig(
        recipe="E03",
        hypothesis="H3 (K068・疎サンプリング条件): 単一スライス複製 2D から疎サンプリング 64 枚キャッシュ上の隣接 3 スライス 2.5D 入力へ変更すると空間文脈が加わり OOF が改善する",
        changed_one_thing="入力表現を 2D (s_t,s_t,s_t) -> 疎サンプリング 2.5D (s_{t-1},s_t,s_{t+1}) に変更",
        input_mode="2.5d",
    ),
    "E04": RecipeConfig(
        recipe="E04",
        hypothesis="H4: 単純平均プーリングから Gated Attention MIL へ変更すると骨折スライスへの注目が可能になり OOF が改善する",
        changed_one_thing="スライス集約を mean -> Gated Attention MIL に変更",
        pool_mode="attention",
    ),
}


# 親予測再利用レシピ（E01）が親（E00）から変えてよい項目。これ以外の学習条件は全て一致を要求する。
REUSE_INTERVENTION_FIELDS = frozenset(
    {
        "recipe",
        "hypothesis",
        "changed_one_thing",
        "calibrate_k083",
        "reuse_parent_predictions",
        "required_parent_recipe",
    }
)
PARENT_RAW_LOGITS = "raw_oof_logits.npy"


# P6 レシピは P5 の調査後に `recipes_p6.json` へ定義する。experiment.py 自体を変更しないことで、
# E00..E04 の CV ソース指紋（export 時に勝者証跡と照合される）を P6 追加後も保つ。
# このファイルは P6 run の `SourceSpec` にだけ宣言する。
P6_RECIPES_REL = "competitions/065-rsna-2022-cervical-spine-fracture-detection/recipes_p6.json"


def load_p6_recipes() -> dict[str, RecipeConfig]:
    """`recipes_p6.json` から P6 候補レシピを読み込む（候補名・項目名を厳密照合）。"""
    path = REPO_ROOT / P6_RECIPES_REL
    raw = cast(dict[str, dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))
    if set(raw) != set(P6_SELECTION_CANDIDATES):
        raise ValueError(
            f"recipes_p6.json の候補が P6 計画と一致しません: {sorted(raw)} != "
            f"{sorted(P6_SELECTION_CANDIDATES)}"
        )
    fields = set(RecipeConfig.__dataclass_fields__)
    out: dict[str, RecipeConfig] = {}
    for name, body in raw.items():
        if body.get("recipe") != name or not set(body) <= fields:
            raise ValueError(f"recipes_p6.json の {name!r} の定義が不正です: {sorted(body)}")
        out[name] = RecipeConfig(**body)
    return out


def resolve_recipe(name: str) -> RecipeConfig:
    """P4 レシピ（コード内固定）または P6 レシピ（`recipes_p6.json`）を返す。"""
    if name in RECIPES:
        return RECIPES[name]
    if name in P6_SELECTION_CANDIDATES:
        return load_p6_recipes()[name]
    raise KeyError(f"未登録のレシピです: {name!r}")


def require_canonical_parent(parent_run_id: str, child: RecipeConfig) -> None:
    """親 run ID 自体を事前固定の正規 run（例: `E00`）に限定する。診断用 run（`E00-r2` 等）は親にできない。"""
    if parent_run_id != child.required_parent_recipe:
        raise ValueError(
            f"{child.recipe} の親 run は正規 run {child.required_parent_recipe!r} に固定されています "
            f"(指定: {parent_run_id!r})"
        )


def verify_parent_recipe_identity(parent_params: dict[str, Any], child: RecipeConfig) -> None:
    """親 run の学習条件が事前固定の親レシピと完全一致し、子との差が介入項目だけであることを強制する。"""
    expected_parent = child.required_parent_recipe
    if expected_parent is None:
        raise ValueError(f"レシピ {child.recipe} に required_parent_recipe が定義されていません")
    expected_params = resolve_recipe(expected_parent).to_dict()
    if parent_params != expected_params:
        diff = sorted(
            k
            for k in set(parent_params) | set(expected_params)
            if parent_params.get(k) != expected_params.get(k)
        )
        raise ValueError(
            f"{child.recipe} の親 run は事前固定の {expected_parent!r} 条件と一致する必要があります "
            f"(相違項目: {diff})"
        )
    child_params = child.to_dict()
    leaked = sorted(
        k
        for k in child_params
        if k not in REUSE_INTERVENTION_FIELDS and child_params[k] != parent_params.get(k)
    )
    if leaked:
        raise ValueError(f"{child.recipe} と親 run で介入項目以外の条件が異なります: {leaked}")


def parent_run_of(record: ExperimentRecord) -> str:
    """親予測再利用 run の `inputs` から、生 logit を供給した唯一の親 run_id を取り出す。"""
    suffix = f"/{PARENT_RAW_LOGITS}"
    if len(record.inputs) != 1 or not next(iter(record.inputs)).endswith(suffix):
        raise ValueError(
            f"{record.run_id}: 親予測再利用 run の inputs は親の {PARENT_RAW_LOGITS} 1 件だけが必要です: "
            f"{sorted(record.inputs)}"
        )
    return next(iter(record.inputs)).removesuffix(suffix)


def resolve_run_id(recipe: str, attempt: str | None) -> str:
    """レシピ名と保存用 `run_id` を分離し、再実行時に既存ログを書き換えないようにする。"""
    resolve_recipe(recipe)
    if attempt is None or not attempt.strip():
        return recipe
    suffix = attempt.strip()
    if not all(ch.isalnum() or ch in "-_" for ch in suffix):
        raise ValueError(f"attempt は英数字・'-'・'_' のみ許可されます: {suffix!r}")
    return f"{recipe}-{suffix}"


def _p4_plan_configuration() -> dict[str, Any]:
    """P4 選定計画の構成。全候補 `E00..E04` が単一の安定した `plan_hash` を共有する。"""
    return {
        "stage": "P4",
        "metric": "weighted_multilabel_logloss",
        "direction": "minimize",
        "candidates_in_priority_order": list(P4_SELECTION_CANDIDATES),
        "recipes": {name: RECIPES[name].to_dict() for name in P4_SELECTION_CANDIDATES},
    }


def build_selection_plan_for_recipe(recipe: str, *, attempt: str | None = None) -> SelectionPlan:
    """レシピに対応する事前固定 `SelectionPlan` を返す。

    - `attempt is None`: 標準 P4 計画 (`E00..E04`)。選定はこの計画だけで行う。
      未公開 run の失敗は `dev orphans --delete` 後に同一 run_id で再実行する。
    - `attempt is not None`: 公開済み run の再実行（例: `E00-r2`）は診断用 run とし、
      自身だけを候補にした選定対象外の計画に所属させる。選定候補の差し替えが必要になった場合は、
      全候補を含む正式な改訂計画を別途定義する（汎用的な計画移行は行わない）。
    """
    if recipe in P6_SELECTION_CANDIDATES and (attempt is None or not attempt.strip()):
        return build_p6_selection_plan(
            {
                "stage": "P6",
                "metric": "weighted_multilabel_logloss",
                "direction": "minimize",
                "candidates_in_priority_order": list(P6_SELECTION_CANDIDATES),
                "recipes": {n: c.to_dict() for n, c in sorted(load_p6_recipes().items())},
            }
        )
    if recipe not in P4_SELECTION_CANDIDATES and recipe not in P6_SELECTION_CANDIDATES:
        raise KeyError(f"選定計画が未定義のレシピです: {recipe!r}")
    p4 = build_p4_selection_plan(_p4_plan_configuration())
    if attempt is None or not attempt.strip():
        return p4
    retry_id = resolve_run_id(recipe, attempt)
    return SelectionPlan(
        candidates=(retry_id,),
        tolerance=p4.tolerance,
        score_basis=p4.score_basis,
        configuration={
            "stage": "P4-diagnostic",
            "selection_eligible": False,
            "retry_of": recipe,
            "recipe": resolve_recipe(recipe).to_dict(),
        },
    )


def record_derived_cache_check(
    rec: CheckRecorder, cache: RegisteredShardCache, data_hash: str
) -> None:
    """`verify_registered_shard_cache(recorder=rec)` が登録した派生ファイルのハッシュを対象に
    必須検査 `derived_cache` を記録する（`verify_cached` 自体は資産登録のみで検査名を記録しない）。"""
    files = cast(dict[str, str], cache.receipt["files"])
    rec.run(
        "derived_cache",
        kind="asset",
        boundary="prepare",
        subject_hashes={
            "data_hash": data_hash,
            "manifest_sha256": str(cache.receipt["manifest_sha256"]),
            **{f"files/{name}": files[name] for name in sorted(files)},
        },
        check=lambda: {
            "cache_id": cache.cache_id,
            "generation": str(cache.receipt["generation"]),
            "num_files": len(files),
        },
    )


def build_execution_contract(
    *,
    cfg: RecipeConfig,
    tables: LoadedTables,
    split_hash: str,
    cache: RegisteredShardCache,
    pretrained_spec_dict: dict[str, str],
) -> ExecutionContract:
    """CV と export で共有する `ExecutionContract` を構築する。"""
    return ExecutionContract(
        data_hash=tables.data_hash,
        training={
            "recipe": cfg.to_dict(),
            "split_version": SPLIT_VERSION,
            "split_hash": split_hash,
            "n_splits": N_SPLITS,
            "split_seed": SPLIT_SEED,
            "cache_id": cache.cache_id,
            "cache_generation": cache.receipt["generation"],
            "cache_manifest_sha256": cache.receipt["manifest_sha256"],
            "pretrained_model": pretrained_spec_dict,
            "export_retrain_policy": "cv_fold_ensemble_from_sealed_checkpoints",
        },
    )


def build_cv_source_spec(
    *,
    cfg: RecipeConfig,
    execution: ExecutionContract,
) -> SourceSpec:
    rel_comp = "competitions/065-rsna-2022-cervical-spine-fracture-detection"
    return build_source_spec(
        extra_files=(
            f"{rel_comp}/src/dataset.py",
            f"{rel_comp}/src/models.py",
            f"{rel_comp}/src/experiment.py",
            f"{rel_comp}/src/preprocess_kernel.py",
            *((P6_RECIPES_REL,) if cfg.recipe in P6_SELECTION_CANDIDATES else ()),
        ),
        settings={
            "recipe": cfg.to_dict(),
            "split_version": SPLIT_VERSION,
            "n_splits": N_SPLITS,
            "split_seed": SPLIT_SEED,
        },
        execution=execution,
    )


def validate_checkpoint_file(path: Path) -> dict[str, str]:
    """`ValidatorContract` 用: チェックポイントの非空・SHA-256 と provenance 整合を検証する。"""
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"チェックポイントファイルが空または存在しません: {path}")
    sha = file_sha256(path)
    prov_path = path.with_name(f"{path.stem}_provenance.json")
    if not prov_path.is_file():
        raise FileNotFoundError(f"チェックポイント provenance が存在しません: {prov_path}")
    prov = cast(dict[str, object], json.loads(prov_path.read_text(encoding="utf-8")))
    if prov.get("checkpoint_sha256") != sha:
        raise ValueError(f"チェックポイントと provenance の SHA-256 が一致しません: {path.name}")
    meta = cast(dict[str, object], prov.get("metadata", {}))
    for req_key in (
        "run_id",
        "fold",
        "train_study_ids_sha256",
        "split_hash",
        "cache_id",
        "cache_generation",
        "pretrained_sha256",
    ):
        if req_key not in meta:
            raise ValueError(f"チェックポイント provenance に必須項目 {req_key!r} が不足しています")
    return {"sha256": sha}


def _ckpt_validator_source() -> SourceSpec:
    rel_comp = "competitions/065-rsna-2022-cervical-spine-fracture-detection"
    return build_source_spec(
        extra_files=(
            f"{rel_comp}/src/dataset.py",
            f"{rel_comp}/src/models.py",
            f"{rel_comp}/src/experiment.py",
            f"{rel_comp}/src/preprocess_kernel.py",
        ),
        settings={"validator_version": 2},
    )


def build_cv_artifact_contract(
    *,
    n_studies: int,
    has_checkpoints: bool,
) -> ArtifactContract:
    """CV 公開成果物の `ArtifactContract`（allow_extra=False + roles 明示）。"""
    rules: dict[str, ArtifactRule] = {
        "oof.npy": ArraySchema(
            shape=(n_studies, NUM_TARGETS),
            dtype="float64",
            finite="all",
            min_value=0.0,
            max_value=1.0,
        ),
        "raw_oof_logits.npy": ArraySchema(
            shape=(n_studies, NUM_TARGETS),
            dtype="float64",
            finite="all",
        ),
        "fold_metrics.json": JsonSchema(
            required_keys=(
                "pooled_weighted_logloss",
                "pooled_weighted_logloss_patient_norm",
                "pooled_weighted_logloss_column_norm",
                "fold_weighted_logloss",
                "macro_auc",
                "overall_brier",
                "mean_brier",
                "per_target_weighted_logloss",
                "per_target_auc",
                "auc_undefined_reasons",
            ),
            root_type="object",
        ),
    }
    roles: dict[str, ArtifactRole] = {
        "oof.npy": "oof",
        "raw_oof_logits.npy": "other",
        "fold_metrics.json": "other",
    }
    if has_checkpoints:
        ckpt_validator = ValidatorContract(
            validator_id="rsna065_checkpoint_v2",
            source=_ckpt_validator_source(),
            validate=validate_checkpoint_file,
        )
        for fold in range(N_SPLITS):
            ckpt_name = f"model_fold_{fold}.pt"
            prov_name = f"model_fold_{fold}_provenance.json"
            rules[ckpt_name] = ckpt_validator
            rules[prov_name] = JsonSchema(
                required_keys=(
                    "checkpoint_file",
                    "checkpoint_sha256",
                    "state_dict_sha256",
                    "backbone",
                    "pool_mode",
                    "num_targets",
                    "metadata",
                ),
                root_type="object",
            )
            roles[ckpt_name] = "model"
            roles[prov_name] = "other"
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def reconstruct_oof_from_raw_logits(raw_logits: np.ndarray, *, calibrate_k083: bool) -> np.ndarray:
    """`raw_oof_logits.npy` から後処理経路（sigmoid + 必要時 K083 補正）を独立再構成する。"""
    probs = sigmoid_stable(raw_logits)
    if calibrate_k083:
        probs = apply_k083_weight_calibration(probs)
    validate_probabilities(probs)
    return probs


def make_assess_oof(
    tables: LoadedTables,
    splits: list[tuple[np.ndarray, np.ndarray]],
    split_hash: str,
    *,
    calibrate_k083: bool | None = None,
    parent_store: RunStore | None = None,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    """保存 `raw_oof_logits.npy` から `oof.npy` を独立再構成・照合し、fold 別・pooled を再採点する。

    親予測再利用 run（`reuse_parent_predictions=True`）では、さらに公開対象の生 logit ファイルが
    親 run の公開済み生 logit とバイト単位で同一であること、親 run 自体の再検証、
    親の学習条件が事前固定の親レシピと一致することを `parent_store` から独立に照合する。
    """
    y_true = tables.train[list(TARGET_COLUMNS)].to_numpy(dtype=np.float64)
    n_studies = len(y_true)

    def verify_reused_parent_logits(
        get_path: Callable[[str], Path], record: ExperimentRecord
    ) -> None:
        if parent_store is None:
            raise ValueError(
                f"{record.run_id}: 親予測再利用 run の採点には parent_store が必要です"
            )
        recipe = str(record.params.get("recipe", ""))
        try:
            child = resolve_recipe(recipe)
        except KeyError as exc:
            raise ValueError(f"{record.run_id}: 未登録のレシピです: {recipe!r}") from exc
        if record.params != child.to_dict():
            raise ValueError(
                f"{record.run_id}: 記録された設定が事前固定レシピ {recipe!r} と一致しません"
            )
        parent_id = parent_run_of(record)
        require_canonical_parent(parent_id, child)
        parent_record = parent_store.record(parent_id)
        verify_parent_recipe_identity(dict(parent_record.params), child)
        parent_sha = parent_record.artifacts[PARENT_RAW_LOGITS]
        declared_sha = record.inputs[f"{parent_id}/{PARENT_RAW_LOGITS}"]
        actual_sha = file_sha256(get_path(PARENT_RAW_LOGITS))
        if not (actual_sha == declared_sha == parent_sha):
            raise ValueError(
                f"{record.run_id}: 生 logit が親 run {parent_id!r} の公開済み生 logit と一致しません "
                f"(actual={actual_sha[:12]}, declared={declared_sha[:12]}, parent={parent_sha[:12]})"
            )
        parent_assess = make_assess_oof(tables, splits, split_hash, calibrate_k083=False)
        verify_cv_run(parent_store, parent_id, parent_assess)

    def _assess(
        get_path: Callable[[str], Path],
        record: ExperimentRecord,
    ) -> tuple[list[float], float]:
        if record.data_hash != tables.data_hash:
            raise ValueError(
                f"data_hash が正本と一致しません: {record.data_hash} != {tables.data_hash}"
            )
        if record.split_hash != split_hash:
            raise ValueError(
                f"split_hash が正本分割と一致しません: {record.split_hash} != {split_hash}"
            )
        raw_logits = np.load(get_path("raw_oof_logits.npy"))
        if raw_logits.dtype != np.float64 or raw_logits.shape != (n_studies, NUM_TARGETS):
            raise ValueError(
                f"raw_oof_logits.npy の形状・dtype が不正です: "
                f"shape={raw_logits.shape}, dtype={raw_logits.dtype}"
            )
        validate_raw_logits(raw_logits)
        if bool(record.params.get("reuse_parent_predictions", False)):
            verify_reused_parent_logits(get_path, record)
        elif record.inputs:
            raise ValueError(f"{record.run_id}: 親予測を再利用しない run に inputs があります")

        oof = np.load(get_path("oof.npy"))
        if oof.dtype != np.float64 or oof.shape != (n_studies, NUM_TARGETS):
            raise ValueError(
                f"oof.npy の形状・dtype が不正です: shape={oof.shape}, dtype={oof.dtype}"
            )
        validate_probabilities(oof)

        effective_k083 = (
            bool(record.params.get("calibrate_k083", False))
            if calibrate_k083 is None
            else calibrate_k083
        )
        reconstructed = reconstruct_oof_from_raw_logits(raw_logits, calibrate_k083=effective_k083)
        if not np.allclose(oof, reconstructed, atol=1e-12, rtol=0.0):
            max_diff = float(np.max(np.abs(oof - reconstructed)))
            raise ValueError(
                f"保存 oof.npy が raw_oof_logits.npy からの独立再構成結果と一致しません: "
                f"max_abs_diff={max_diff:.3e} (calibrate_k083={effective_k083})"
            )

        fold_scores = [
            weighted_multilabel_logloss(y_true[val_idx], oof[val_idx]) for _, val_idx in splits
        ]
        pooled = weighted_multilabel_logloss(y_true, oof)
        return fold_scores, pooled

    return _assess


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_mean_train_weight(y_train: np.ndarray) -> float:
    """外側学習 fold の全セル平均重みを計算する（P2-3: 固定分母正規化用）。"""
    weights = np.where(y_train > 0.5, POS_WEIGHTS, NEG_WEIGHTS)
    mean_w = float(np.mean(weights))
    if not np.isfinite(mean_w) or mean_w <= 0.0:
        raise ValueError(f"不正な平均重みです: {mean_w!r}")
    return mean_w


def compute_training_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_mode: LossMode,
    weight_normalizer: float | None = None,
) -> torch.Tensor:
    """標準 BCE または公式評価重み (1/2/7/14) 付き BCE を計算する。

    `loss_mode == "weighted_bce"` では `weight_normalizer`（外側 train fold の固定平均重み）で
    除算することで、ミニバッチのラベル分布に依存する分母ブレを排除し、pooled 指標勾配と一致させる。
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if loss_mode == "bce":
        return bce.mean()
    pos_w = torch.as_tensor(POS_WEIGHTS, dtype=bce.dtype, device=bce.device)
    neg_w = torch.as_tensor(NEG_WEIGHTS, dtype=bce.dtype, device=bce.device)
    weights = torch.where(targets > 0.5, pos_w, neg_w)
    if weight_normalizer is not None:
        if weight_normalizer <= 0.0:
            raise ValueError(f"weight_normalizer は正の値が必要です: {weight_normalizer}")
        return (bce * weights).mean() / float(weight_normalizer)
    return (bce * weights).sum() / weights.sum()


def _load_parent_contract(store: RunStore, parent_run_id: str) -> ExecutionContract:
    ev_path = store.artifact_path(parent_run_id, CV_EVIDENCE)
    payload = cast(dict[str, Any], json.loads(ev_path.read_text(encoding="utf-8")))
    raw_src = payload["source"]
    src = cast(dict[str, Any], json.loads(raw_src) if isinstance(raw_src, str) else raw_src)
    ex = cast(dict[str, Any], src["execution"])
    return ExecutionContract(data_hash=str(ex["data_hash"]), training=dict(ex["training"]))


def validate_parent_run_for_reuse(
    *,
    cv_store: RunStore,
    parent_run_id: str,
    cfg: RecipeConfig,
    tables: LoadedTables,
    splits: list[tuple[np.ndarray, np.ndarray]],
    split_hash: str,
    cache: RegisteredShardCache,
    pretrained_sha256: str,
) -> ExecutionContract:
    """親 run を `verify_cv_run` で検証し、事前固定の親レシピ条件と全契約の一致を予約前に強制する。

    公開時・再検証時の生 logit 同一性は `make_assess_oof(..., parent_store=...)` が独立に照合する。
    """
    require_canonical_parent(parent_run_id, cfg)
    parent_contract = _load_parent_contract(cv_store, parent_run_id)
    parent_training = parent_contract.training
    verify_parent_recipe_identity(cast(dict[str, Any], parent_training.get("recipe", {})), cfg)
    verify_parent_recipe_identity(dict(cv_store.record(parent_run_id).params), cfg)
    if parent_contract.data_hash != tables.data_hash:
        raise ValueError("親 run の data_hash が現行データと一致しません")
    if parent_training.get("split_hash") != split_hash:
        raise ValueError("親 run の split_hash が現行分割と一致しません")
    if parent_training.get("cache_id") != cache.cache_id:
        raise ValueError("親 run の cache_id が現行キャッシュと一致しません")
    if parent_training.get("cache_generation") != cache.receipt["generation"]:
        raise ValueError("親 run の cache_generation が現行キャッシュ世代と一致しません")
    parent_pretrained = cast(dict[str, Any], parent_training.get("pretrained_model", {}))
    if parent_pretrained.get("sha256") != pretrained_sha256:
        raise ValueError("親 run の事前学習重み SHA-256 が一致しません")
    parent_assess = make_assess_oof(tables, splits, split_hash, calibrate_k083=False)
    verify_cv_run(cv_store, parent_run_id, parent_assess)
    return parent_contract


def _build_direct_probe_tensor(
    *,
    study_id: str,
    shard_paths: list[Path],
    offset_index: dict[str, tuple[int, int, int]],
    cached_num_slices: int,
    seq_len: int,
    input_mode: InputMode,
) -> np.ndarray:
    """推論直接経路（`stack_slices_to_3ch` + ImageNet 正規化）で 1 症例テンソルを構築する。"""
    slices: list[np.ndarray] = []
    for idx in range(cached_num_slices):
        key = f"{study_id}/{idx:03d}.jpg"
        s_idx, offset, size = offset_index[key]
        with shard_paths[s_idx].open("rb") as fh:
            fh.seek(offset)
            raw = fh.read(size)
        with Image.open(io.BytesIO(raw)) as img:
            slices.append(np.asarray(img.convert("L"), dtype=np.uint8))
    vol = np.stack(slices, axis=0)
    arr = stack_slices_to_3ch(vol, seq_len=seq_len, input_mode=input_mode)
    tensor = (torch.from_numpy(arr) - IMAGENET_MEAN) / IMAGENET_STD
    return tensor.numpy().astype(np.float32)


def _study_ids_sha256(study_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(study_ids).encode("utf-8")).hexdigest()


def expected_checkpoint_metadata(
    *,
    run_id: str,
    fold: int,
    cfg: RecipeConfig,
    execution: ExecutionContract,
    train_study_ids: list[str],
) -> dict[str, object]:
    """封印される `ExecutionContract` から、fold チェックポイントの provenance 期待値を導出する。"""
    training = execution.training
    pretrained = cast(dict[str, Any], training["pretrained_model"])
    return {
        "run_id": run_id,
        "fold": fold,
        "recipe": cfg.recipe,
        "epochs": cfg.epochs,
        "seed": cfg.seed + fold,
        "train_study_count": len(train_study_ids),
        "train_study_ids_sha256": _study_ids_sha256(train_study_ids),
        "split_hash": training["split_hash"],
        "cache_id": training["cache_id"],
        "cache_generation": training["cache_generation"],
        "pretrained_sha256": pretrained["sha256"],
    }


def verify_checkpoint_provenance(
    ckpt_path: Path, *, cfg: RecipeConfig, expected_metadata: dict[str, object]
) -> str:
    """保存済みチェックポイントの provenance が実行契約の期待値と完全一致することを検証し SHA-256 を返す。"""
    sha = validate_checkpoint_file(ckpt_path)["sha256"]
    prov = cast(
        dict[str, object],
        json.loads(provenance_path_for(ckpt_path).read_text(encoding="utf-8")),
    )
    if prov.get("backbone") != cfg.backbone or prov.get("pool_mode") != cfg.pool_mode:
        raise ValueError(f"チェックポイントのモデル構成が設定と一致しません: {ckpt_path.name}")
    if prov.get("metadata") != expected_metadata:
        meta = cast(dict[str, object], prov.get("metadata", {}))
        diff = sorted(
            k for k in set(meta) | set(expected_metadata) if meta.get(k) != expected_metadata.get(k)
        )
        raise ValueError(
            f"チェックポイント provenance が実行契約と一致しません ({ckpt_path.name}): {diff}"
        )
    return sha


def run_experiment(
    *,
    recipe: str,
    attempt: str | None = None,
    parent_run: str | None = None,
    runtime_json: Path | None = None,
    data_dir: Path = DATA_DIR,
    store_root: Path = STORE_ROOT,
    num_shards: int = DEFAULT_NUM_SHARDS,
) -> str:
    """Quality Gate v3 の下で指定レシピを学習（または親予測再利用）し公開する。"""
    run_id = resolve_run_id(recipe, attempt)
    cfg = resolve_recipe(recipe)
    tables = load_verified_tables(data_dir)
    fold_ids, splits, split_hash = build_study_folds(tables.train)

    ct_spec = cfg.ct_spec()
    rt_path = runtime_json or (store_root / f"{ct_spec.cache_id()}_runtime.json")
    if not rt_path.is_file():
        raise FileNotFoundError(f"キャッシュ runtime JSON が見つかりません: {rt_path}")
    remote_runtime = cast(dict[str, str], json.loads(rt_path.read_text(encoding="utf-8")))

    cache_pre = verify_registered_shard_cache(
        store_root=store_root,
        num_shards=num_shards,
        spec=ct_spec,
        remote_runtime=remote_runtime,
        data_dir=data_dir,
        verify_item_decode=False,
    )
    pretrained_weight_path, pretrained_spec = resolve_and_verify_pretrained_weights(cfg.backbone)

    execution = build_execution_contract(
        cfg=cfg,
        tables=tables,
        split_hash=split_hash,
        cache=cache_pre,
        pretrained_spec_dict=pretrained_spec.to_dict(),
    )
    source = build_cv_source_spec(cfg=cfg, execution=execution)
    plan = build_selection_plan_for_recipe(recipe, attempt=attempt)

    cv_store = RunStore(COMPETITION_DIR)
    inputs: dict[str, str] = {}
    dependency_contracts: dict[str, ExecutionContract] = {}
    if cfg.reuse_parent_predictions:
        if not parent_run:
            raise ValueError(f"レシピ {recipe} は --parent-run の指定が必須です")
        parent_contract = validate_parent_run_for_reuse(
            cv_store=cv_store,
            parent_run_id=parent_run,
            cfg=cfg,
            tables=tables,
            splits=splits,
            split_hash=split_hash,
            cache=cache_pre,
            pretrained_sha256=pretrained_spec.sha256,
        )
        inputs = cv_store.input_hashes(parent_run, PARENT_RAW_LOGITS)
        dependency_contracts[parent_run] = parent_contract

    n_studies = len(tables.train)
    study_ids = tables.train["StudyInstanceUID"].astype(str).tolist()
    y_true = tables.train[list(TARGET_COLUMNS)].to_numpy(dtype=np.float64)
    assess = make_assess_oof(
        tables, splits, split_hash, calibrate_k083=cfg.calibrate_k083, parent_store=cv_store
    )

    t0 = time.time()
    with (
        tempfile.TemporaryDirectory(prefix="ckpt_verified_") as ckpt_tmp,
        reserve_cv(
            cv_store,
            run_id,
            source,
            inputs,
            plan,
            dependency_contracts=dependency_contracts or None,
        ) as (reservation, start),
    ):
        assert start.recorder is not None
        rec: CheckRecorder = start.recorder

        rec.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"data_hash": tables.data_hash},
            subject_paths={"train.csv": data_dir / "train.csv"},
            check=lambda: verify_pinned_asset(data_dir, tables.pinned_assets),
        )
        cache = verify_registered_shard_cache(
            store_root=store_root,
            num_shards=num_shards,
            spec=ct_spec,
            remote_runtime=remote_runtime,
            data_dir=data_dir,
            verify_item_decode=False,
            recorder=rec,
        )
        record_derived_cache_check(rec, cache, tables.data_hash)
        rec.run(
            "study_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": tables.data_hash, "split_hash": split_hash},
            check=lambda: validate_study_folds(tables.train, fold_ids, splits),
        )

        shard_paths, offset_index = build_tar_offset_index(cache.files_dir, cache.num_shards)

        def _check_coverage() -> dict[str, int]:
            missing = 0
            for sid in study_ids:
                if f"{sid}/meta.json" not in offset_index:
                    missing += 1
                for idx in range(cfg.cached_num_slices):
                    if f"{sid}/{idx:03d}.jpg" not in offset_index:
                        missing += 1
            if missing > 0:
                raise ValueError(f"シャード索引に欠落エントリがあります: {missing} 件")
            return {"studies": n_studies, "slices_per_study": cfg.cached_num_slices}

        rec.run(
            "derived_study_coverage_complete",
            kind="invariant",
            boundary="prepare",
            subject_hashes={
                "data_hash": tables.data_hash,
                "manifest_sha256": str(cache.receipt["manifest_sha256"]),
            },
            check=_check_coverage,
        )
        # P1-3: 全症例 meta.json の位置・型・単調性・Z 座標を実監査
        rec.run(
            "slice_order_deterministic",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={
                "data_hash": tables.data_hash,
                "manifest_sha256": str(cache.receipt["manifest_sha256"]),
            },
            check=lambda: audit_cache_slice_metadata(
                cache.files_dir, cache.num_shards, study_ids, ct_spec
            ),
        )
        # P1-5: test.csv と sample_submission.csv の row_id・重複・対応を厳密監査
        rec.run(
            "submission_id_alignment",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={
                "data_hash": tables.data_hash,
                "test_csv_sha256": tables.pinned_assets.files["test.csv"],
                "sample_sub_sha256": tables.pinned_assets.files["sample_submission.csv"],
            },
            check=lambda: validate_submission_alignment(tables.test, tables.sample_submission),
        )

        # P1-5: キャッシュ Dataset 経路 vs 直接配列変換経路のパリティを検証
        probe_df = tables.train.iloc[:1].reset_index(drop=True)
        probe_ds = StudySliceDataset(
            probe_df,
            shard_paths,
            offset_index,
            cached_num_slices=cfg.cached_num_slices,
            seq_len=cfg.seq_len,
            input_mode=cfg.input_mode,
            is_train=False,
        )
        probe_from_ds = probe_ds[0][0].numpy().astype(np.float32)
        probe_ds.close()
        probe_direct = _build_direct_probe_tensor(
            study_id=str(probe_df.loc[0, "StudyInstanceUID"]),
            shard_paths=shard_paths,
            offset_index=offset_index,
            cached_num_slices=cfg.cached_num_slices,
            seq_len=cfg.seq_len,
            input_mode=cfg.input_mode,
        )
        rec.verify_parity(
            "execution_path_parity",
            boundary="pre_postprocess",
            left=probe_from_ds,
            right=probe_direct,
            left_label="dataset_shard_path",
            right_label="direct_slice_array_path",
            atol=1e-6,
            rtol=0.0,
            subject_hashes={
                "data_hash": tables.data_hash,
                "left_probe": array_sha256(probe_from_ds),
                "right_probe": array_sha256(probe_direct),
            },
        )

        raw_oof_logits = np.full((n_studies, NUM_TARGETS), np.nan, dtype=np.float64)
        # fold -> (一度だけ保存したチェックポイントのパス, 保存前の probe logit)。検証済みの同一ファイルを公開する
        ckpt_root = Path(ckpt_tmp)
        saved_ckpts: dict[int, tuple[Path, np.ndarray]] = {}
        verified_ckpt_sha: dict[int, str] = {}

        if cfg.reuse_parent_predictions:
            assert parent_run is not None
            # 親の生 logit をそのまま公開する（同一性は assess が公開ファイルのハッシュで照合する）
            raw_oof_logits = cv_store.load_array(parent_run, PARENT_RAW_LOGITS)
            rec.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                subject_hashes={
                    "data_hash": tables.data_hash,
                    "parent_raw_logits_file": inputs[f"{parent_run}/{PARENT_RAW_LOGITS}"],
                    "pretrained_sha256": pretrained_spec.sha256,
                },
                subject_paths={"pretrained_weights": pretrained_weight_path},
                check=lambda: {
                    "reused_from": parent_run,
                    "backbone": cfg.backbone,
                },
            )
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            use_amp = device.type == "cuda"
            model_checked = False
            probe_batch = np.expand_dims(probe_direct, axis=0)

            for fold, (tr_idx, va_idx) in enumerate(splits):
                _seed_everything(cfg.seed + fold)
                tr_df = tables.train.iloc[tr_idx].reset_index(drop=True)
                va_df = tables.train.iloc[va_idx].reset_index(drop=True)
                mean_train_weight = compute_mean_train_weight(y_true[tr_idx])

                tr_ds = StudySliceDataset(
                    tr_df,
                    shard_paths,
                    offset_index,
                    cached_num_slices=cfg.cached_num_slices,
                    seq_len=cfg.seq_len,
                    input_mode=cfg.input_mode,
                    is_train=True,
                )
                va_ds = StudySliceDataset(
                    va_df,
                    shard_paths,
                    offset_index,
                    cached_num_slices=cfg.cached_num_slices,
                    seq_len=cfg.seq_len,
                    input_mode=cfg.input_mode,
                    is_train=False,
                )
                tr_loader = DataLoader(
                    tr_ds,
                    batch_size=cfg.batch_size,
                    shuffle=True,
                    num_workers=cfg.num_workers,
                    pin_memory=use_amp,
                    drop_last=False,
                )
                va_loader = DataLoader(
                    va_ds,
                    batch_size=cfg.batch_size,
                    shuffle=False,
                    num_workers=cfg.num_workers,
                    pin_memory=use_amp,
                )

                model = CervicalSpineMILModel(
                    backbone=cfg.backbone,
                    pool_mode=cfg.pool_mode,
                    pretrained=True,
                    drop_rate=cfg.drop_rate,
                    drop_path_rate=cfg.drop_path_rate,
                    grad_checkpointing=cfg.grad_checkpointing,
                    verify_pinned=True,
                )
                if not model_checked:
                    rec.run(
                        "model_load",
                        kind="invariant",
                        boundary="model_load",
                        subject_hashes={
                            "data_hash": tables.data_hash,
                            "pretrained_sha256": pretrained_spec.sha256,
                        },
                        subject_paths={"pretrained_weights": pretrained_weight_path},
                        check=lambda m=model: verify_model_weights_after_load(m),
                    )
                    model_checked = True
                else:
                    verify_model_weights_after_load(model)

                model = model.to(device)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
                )
                n_batches = len(tr_loader)
                total_steps = max(
                    1,
                    ((n_batches + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps) * cfg.epochs,
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=total_steps, eta_min=cfg.lr * 0.05
                )
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

                # 外側検証ラベルを early stopping / checkpoint 選択に使わない（固定エポック完走）
                for epoch in range(cfg.epochs):
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    running_loss = 0.0
                    for step, (xb, yb) in enumerate(tr_loader):
                        # P2-3: 最終の grad_accum 区間が grad_accum_steps 未満のとき実ステップ数で割る
                        window_start = (step // cfg.grad_accum_steps) * cfg.grad_accum_steps
                        window_steps = min(cfg.grad_accum_steps, n_batches - window_start)

                        xb = xb.to(device, non_blocking=True)
                        yb = yb.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                            logits = model(xb)
                            loss = compute_training_loss(
                                logits,
                                yb,
                                loss_mode=cfg.loss_mode,
                                weight_normalizer=mean_train_weight
                                if cfg.loss_mode == "weighted_bce"
                                else None,
                            )
                            scaled = loss / float(window_steps)
                        scaler.scale(scaled).backward()
                        running_loss += float(loss.detach().item())
                        is_update = (step + 1) % cfg.grad_accum_steps == 0 or (
                            step + 1
                        ) == n_batches
                        if is_update:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad(set_to_none=True)
                            scheduler.step()
                    print(
                        f"[{run_id}] fold={fold} epoch={epoch + 1}/{cfg.epochs} "
                        f"train_loss={running_loss / max(1, n_batches):.5f}"
                    )

                model.eval()
                val_chunks: list[np.ndarray] = []
                with torch.no_grad():
                    for xb, _ in va_loader:
                        xb = xb.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                            logits = model(xb)
                        val_chunks.append(logits.detach().float().cpu().numpy())
                fold_logits = np.concatenate(val_chunks, axis=0).astype(np.float64)
                raw_oof_logits[va_idx] = fold_logits

                fold_probs = reconstruct_oof_from_raw_logits(
                    fold_logits, calibrate_k083=cfg.calibrate_k083
                )
                fold_score = weighted_multilabel_logloss(y_true[va_idx], fold_probs)
                print(f"[{run_id}] fold={fold} val_weighted_logloss={fold_score:.6f}")

                cpu_model = model.to("cpu")
                pre_save_probe_logits = predict_study_logits(
                    cpu_model, probe_batch, device=torch.device("cpu")
                )
                ckpt_path = ckpt_root / f"model_fold_{fold}.pt"
                write_checkpoint_with_provenance(
                    cpu_model,
                    ckpt_path,
                    metadata=expected_checkpoint_metadata(
                        run_id=run_id,
                        fold=fold,
                        cfg=cfg,
                        execution=execution,
                        train_study_ids=tr_df["StudyInstanceUID"].astype(str).tolist(),
                    ),
                )
                saved_ckpts[fold] = (ckpt_path, pre_save_probe_logits)
                del cpu_model, model
                tr_ds.close()
                va_ds.close()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # 保存済みの各 fold チェックポイントを provenance 照合 -> strict 再ロード -> 再推論一致で検証する
            pre_list: list[np.ndarray] = []
            post_list: list[np.ndarray] = []
            for fold, (ckpt_path, pre_logits) in sorted(saved_ckpts.items()):
                tr_idx = splits[fold][0]
                sha = verify_checkpoint_provenance(
                    ckpt_path,
                    cfg=cfg,
                    expected_metadata=expected_checkpoint_metadata(
                        run_id=run_id,
                        fold=fold,
                        cfg=cfg,
                        execution=execution,
                        train_study_ids=[study_ids[i] for i in tr_idx],
                    ),
                )
                reloaded = CervicalSpineMILModel(
                    backbone=cfg.backbone,
                    pool_mode=cfg.pool_mode,
                    pretrained=False,
                    verify_pinned=False,
                )
                load_checkpoint_strict(reloaded, ckpt_path, expected_sha256=sha)
                post_list.append(
                    predict_study_logits(reloaded, probe_batch, device=torch.device("cpu"))
                )
                pre_list.append(pre_logits)
                verified_ckpt_sha[fold] = sha
            pre_cat = np.concatenate(pre_list, axis=0)
            post_cat = np.concatenate(post_list, axis=0)
            rec.verify_parity(
                "checkpoint_reload_parity",
                boundary="cv_publish",
                left=pre_cat,
                right=post_cat,
                left_label="pre_save_fold_logits",
                right_label="strict_reloaded_fold_logits",
                atol=1e-6,
                rtol=0.0,
                subject_hashes={
                    "data_hash": tables.data_hash,
                    "pre_save_logits": array_sha256(pre_cat),
                    "reloaded_logits": array_sha256(post_cat),
                    **{f"model_fold_{f}.pt": h for f, h in sorted(verified_ckpt_sha.items())},
                },
            )

        # pre_postprocess: sigmoid / K083 補正前の生 logit 境界で有限性・形状を検査
        rec.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": tables.data_hash,
                "raw_oof_logits": array_sha256(raw_oof_logits),
            },
            check=lambda: validate_raw_logits(raw_oof_logits),
        )
        rec.run(
            "raw_logit_finite",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": tables.data_hash,
                "raw_oof_logits": array_sha256(raw_oof_logits),
            },
            check=lambda: validate_raw_logits(raw_oof_logits),
        )

        oof_probs = reconstruct_oof_from_raw_logits(
            raw_oof_logits, calibrate_k083=cfg.calibrate_k083
        )

        rec.run(
            "probability_bounded",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={"data_hash": tables.data_hash, "oof": array_sha256(oof_probs)},
            check=lambda: validate_probabilities(oof_probs),
        )

        # 提出整形共通関数の動作をサンプル test_df 相当で検証
        sample_studies = tables.test["StudyInstanceUID"].astype(str).unique().tolist()
        dummy_sub = format_submission_rows(
            tables.test,
            sample_studies,
            np.full((len(sample_studies), NUM_TARGETS), 0.5, dtype=np.float64),
        )
        if list(dummy_sub["row_id"]) != tables.sample_submission["row_id"].astype(str).tolist():
            raise ValueError(
                "format_submission_rows の出力 row_id が sample_submission と不一致です"
            )

        summary = evaluate_predictions(y_true, oof_probs)
        fold_scores = [
            weighted_multilabel_logloss(y_true[val_idx], oof_probs[val_idx])
            for _, val_idx in splits
        ]
        metrics_payload = {
            "pooled_weighted_logloss": summary.weighted_logloss,
            "pooled_weighted_logloss_patient_norm": summary.weighted_logloss_patient_norm,
            "pooled_weighted_logloss_column_norm": summary.weighted_logloss_column_norm,
            "fold_weighted_logloss": fold_scores,
            "macro_auc": summary.macro_auc,
            "overall_brier": summary.overall_brier,
            "mean_brier": summary.mean_brier,
            "per_target_weighted_logloss": summary.per_target_weighted_logloss,
            "per_target_auc": summary.per_target_auc,
            "auc_undefined_reasons": summary.auc_undefined_reasons,
        }

        has_ckpts = bool(verified_ckpt_sha)
        artifact_contract = build_cv_artifact_contract(
            n_studies=n_studies, has_checkpoints=has_ckpts
        )

        def _write_outputs(stage: Path) -> None:
            np.save(stage / "oof.npy", oof_probs)
            np.save(stage / "raw_oof_logits.npy", raw_oof_logits)
            (stage / "fold_metrics.json").write_text(
                json.dumps(metrics_payload, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8",
                newline="\n",
            )
            for fold, sha in sorted(verified_ckpt_sha.items()):
                src_ckpt = saved_ckpts[fold][0]
                for src in (src_ckpt, provenance_path_for(src_ckpt)):
                    shutil.copy2(src, stage / src.name)
                if file_sha256(stage / src_ckpt.name) != sha:
                    raise ValueError(
                        f"公開チェックポイントが検証済みファイルと一致しません: fold={fold}"
                    )

        record = ExperimentRecord(
            competition_id=COMPETITION_SLUG,
            run_id=run_id,
            metric="weighted_multilabel_logloss",
            greater_is_better=False,
            data_version=DATA_VERSION,
            data_hash=tables.data_hash,
            split_version=SPLIT_VERSION,
            split_hash=split_hash,
            seed=cfg.seed,
            hypothesis=cfg.hypothesis,
            changed_one_thing=cfg.changed_one_thing,
            model=f"{cfg.backbone}:{cfg.pool_mode}:{cfg.input_mode}",
            params=cfg.to_dict(),
            fold_scores=fold_scores,
            oof_score=summary.weighted_logloss,
            runtime_sec=round(time.time() - t0, 2),
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
        )
        publish_gated_cv(
            cv_store,
            reservation,
            record,
            _write_outputs,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=artifact_contract,
        )
        print(
            f"PUBLISHED {run_id}: pooled_weighted_logloss={summary.weighted_logloss:.6f} "
            f"(patient_norm={summary.weighted_logloss_patient_norm:.6f}, "
            f"col_norm={summary.weighted_logloss_column_norm:.6f}) "
            f"macro_auc={summary.macro_auc} mean_brier={summary.mean_brier:.6f}"
        )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--parent-run", default=None)
    parser.add_argument("--runtime-json", type=Path, default=None)
    args = parser.parse_args()
    cast(Any, sys.stdout).reconfigure(line_buffering=True)
    run_experiment(
        recipe=args.recipe,
        attempt=args.attempt,
        parent_run=args.parent_run,
        runtime_json=args.runtime_json,
    )


if __name__ == "__main__":
    main()
