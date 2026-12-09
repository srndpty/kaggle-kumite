"""#078 HuBMAP + HPA - Hacking the Human Body の Quality Gate v3 実験入口。

主なコマンド:
- `--prepare-cache --size 512|768`
- `--recipe <E00..E05> [--attempt r2] [--plan selection.toml]`
- `--select [--plan selection.toml] [--receipt outputs/selection-p4.json]`
- `--export <F00> --receipt <outputs/selection-p4.json> [--plan selection.toml]`
- `--verify-cv <run_id> [--plan selection.toml]`
- `--verify-export <export_id> --receipt <outputs/selection-p4.json> [--plan selection.toml]`
"""

from __future__ import annotations

import argparse
import json
import re
import time
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from data import (
    CacheConfig,
    HubmapDatasetBundle,
    load_or_build_dataset,
    submission_table_schema,
    validate_submission_csv,
    write_submission_csv,
)
from metric import (
    ORGAN_NAMES,
    decode_mask_rle,
    encode_mask_rle,
    fit_organ_thresholds,
    organ_breakdown_dice,
    per_image_dice_from_probs,
    thresholds_for_organs,
    verify_rle_roundtrip_and_metric,
)
from models import (
    CommonConfig,
    ModelFamily,
    RecipeConfig,
    assert_finite_logits,
    fit_predict_fold,
    logits_to_probs,
    probs_to_logits,
    reload_and_predict_probs,
    reload_single_fold_probs,
    save_fold_bundle,
)
from split import verify_donor_group_disjoint

from kumite.checks import check_label_independence
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    ReconcilerContract,
    ReconciliationPolicy,
    ValidatorContract,
)
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    AssessOOF,
    ExecutionContract,
    Selection,
    SelectionPlan,
    SourceSpec,
    audit_cv_run,
    audit_export,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PLAN_NAME = "selection.toml"
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
EXPORT_PARITY_SAMPLE = 4

SOURCE_FILES: tuple[str, ...] = (
    "quality-gates.toml",
    "src/data.py",
    "src/experiment.py",
    "src/metric.py",
    "src/models.py",
    "src/split.py",
)

VALIDATOR_SOURCE_FILES: tuple[str, ...] = (
    "src/data.py",
    "src/experiment.py",
    "src/metric.py",
    "src/models.py",
    "src/split.py",
)


@dataclass(frozen=True)
class PlanBundle:
    plan_file: str
    split_version: str
    metric: str
    higher_is_better: bool
    score_basis: str
    tolerance: float
    candidates: tuple[str, ...]
    common: CommonConfig
    recipes: dict[str, RecipeConfig]
    descriptions: dict[str, str]

    def to_selection_plan(self, attempt: str | None = None) -> SelectionPlan:
        candidates = tuple(format_run_id(c, attempt) for c in self.candidates)
        return SelectionPlan(
            candidates=candidates,
            tolerance=self.tolerance,
            score_basis="mean_fold" if self.score_basis == "mean_fold" else "pooled",
            configuration={
                "attempt": attempt,
                "split_version": self.split_version,
                "metric": self.metric,
                "higher_is_better": self.higher_is_better,
                "common": self.common.to_dict(),
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )


def format_run_id(recipe_id: str, attempt: str | None = None) -> str:
    if attempt is None:
        return recipe_id
    if _ATTEMPT_RE.fullmatch(attempt) is None:
        raise ValueError(f"attempt の書式が不正です: {attempt!r}")
    return f"{recipe_id}-{attempt}"


def parse_recipe_and_attempt(
    run_id: str, known_recipes: Mapping[str, Any]
) -> tuple[str, str | None]:
    if run_id in known_recipes:
        return run_id, None
    if "-" in run_id:
        base, attempt = run_id.split("-", 1)
        if base in known_recipes:
            return base, attempt
    raise ValueError(f"既知のレシピに対応しない run_id です: {run_id}")


def load_plan_bundle(comp_dir: Path, plan_file: str = DEFAULT_PLAN_NAME) -> PlanBundle:
    path = comp_dir / plan_file
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    common_raw = raw["common"]
    common = CommonConfig(
        seed=int(common_raw["seed"]),
        n_folds=int(common_raw["n_folds"]),
        eval_size=int(common_raw["eval_size"]),
    )
    recipes: dict[str, RecipeConfig] = {}
    descriptions: dict[str, str] = {}
    for recipe_id, r_raw in raw["recipes"].items():
        recipes[recipe_id] = RecipeConfig(
            recipe_id=recipe_id,
            family=cast(ModelFamily, str(r_raw["family"])),
            encoder_name=str(r_raw["encoder_name"]),
            image_size=int(r_raw["image_size"]),
            cache_name=str(r_raw["cache_name"]),
            params=dict(r_raw.get("params", {})),
            parents=tuple(str(p) for p in r_raw.get("parents", [])),
            weights=tuple(float(w) for w in r_raw.get("weights", [])),
        )
        descriptions[recipe_id] = str(r_raw.get("description", recipe_id))

    return PlanBundle(
        plan_file=plan_file,
        split_version=str(raw["split_version"]),
        metric=str(raw["metric"]),
        higher_is_better=bool(raw["higher_is_better"]),
        score_basis=str(raw["score_basis"]),
        tolerance=float(raw["tolerance"]),
        candidates=tuple(str(c) for c in raw["candidates"]),
        common=common,
        recipes=recipes,
        descriptions=descriptions,
    )


def _model_bundle_filename(family: ModelFamily) -> str:
    if family == "encoder_unet":
        return "model_bundle.pt"
    return "model_bundle.json"


def _validate_torch_bundle_file(path: Path) -> Mapping[str, str]:
    """PyTorch モデルバンドル `.pt` の読み取り専用バリデータ（トップレベル関数）。"""
    payload: Any = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "family" not in payload or "folds" not in payload:
        raise ValueError(f"不正な PyTorch モデルバンドルです: {path}")
    folds = payload["folds"]
    if not isinstance(folds, list) or not folds:
        raise ValueError("モデルバンドルの folds が空です")
    return {path.name: file_sha256(path)}


def build_torch_bundle_validator() -> ValidatorContract:
    return ValidatorContract(
        validator_id="hubmap_torch_bundle_v1",
        validate=_validate_torch_bundle_file,
        source=SourceSpec(
            root=COMPETITION_DIR,
            files=VALIDATOR_SOURCE_FILES,
            settings={"kind": "hubmap_torch_bundle_v1"},
            import_roots=("src",),
        ),
    )


def _build_expected_holdout_evidence(
    directory: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, object]:
    """`holdout_pred.npy` + `holdout_thresholds.npy` + 正本キャッシュから `holdout_evidence.json` を再構築する。"""
    holdout_pred = np.load(directory / "holdout_pred.npy")
    holdout_thr = np.load(directory / "holdout_thresholds.npy")
    eval_masks = np.load(input_paths["eval_masks"])

    holdout_indices = np.asarray(settings["holdout_indices"], dtype=np.int64)
    holdout_organs = [str(o) for o in cast(list[Any], settings["holdout_organs"])]
    ho_targets = eval_masks[holdout_indices]

    breakdown = organ_breakdown_dice(holdout_pred, ho_targets, holdout_organs, holdout_thr)
    out: dict[str, object] = {
        "winner_run_id": str(settings["winner_run_id"]),
        "n_holdout": int(holdout_indices.size),
        "holdout_hash": str(settings["holdout_hash"]),
        "holdout_mean_dice": float(breakdown["mean_dice"]),
    }
    for organ in ORGAN_NAMES:
        key = f"dice_{organ}"
        if key in breakdown:
            out[f"holdout_{key}"] = float(breakdown[key])
    return out


def build_holdout_reconciler(
    comp_dir: Path,
    dataset: HubmapDatasetBundle,
    *,
    winner_run_id: str,
) -> ReconcilerContract:
    """隔離ホールドアウト証跡の全キー再構築照合契約を返す。"""
    eval_masks_path = dataset.cache_files_dir / "eval_masks.npy"
    ho_organs = dataset.train_df.iloc[dataset.split.holdout_indices]["organ"].astype(str).tolist()
    tolerances: dict[str, float] = {"holdout_mean_dice": 1e-10}
    for organ in ORGAN_NAMES:
        tolerances[f"holdout_dice_{organ}"] = 1e-10

    return ReconcilerContract(
        reconciler_id="hubmap_holdout_evidence_v1",
        source=SourceSpec(
            root=COMPETITION_DIR,
            files=VALIDATOR_SOURCE_FILES,
            settings={"kind": "hubmap_holdout_evidence_v1"},
            import_roots=("src",),
        ),
        build_expected=_build_expected_holdout_evidence,
        settings={
            "winner_run_id": winner_run_id,
            "holdout_indices": [int(i) for i in dataset.split.holdout_indices.tolist()],
            "holdout_organs": ho_organs,
            "holdout_hash": dataset.split.holdout_hash,
        },
        input_paths={"eval_masks": eval_masks_path},
        policy=ReconciliationPolicy(tolerances=tolerances),
    )


def build_execution_contract(
    dataset: HubmapDatasetBundle,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    split_version: str,
    plan_file: str,
    parent_run_ids: tuple[str, ...] = (),
) -> ExecutionContract:
    return ExecutionContract(
        data_hash=dataset.data_hash,
        training={
            "plan_file": plan_file,
            "split_version": split_version,
            "common": common.to_dict(),
            "recipe": recipe.to_dict(),
            "parents": list(parent_run_ids),
            "cache_manifest_sha256": str(dataset.cache_receipt["manifest_sha256"]),
            "retrain_policy": {
                "mode": "fold_bagged_export",
                "description": "CV で学習・保存した 5-fold モデル群をそのまま export し、隔離ホールドアウト評価・再ロードパリティ・ローカル test.csv 再生を検証する",
            },
        },
    )


def build_source_spec(
    comp_dir: Path,
    dataset: HubmapDatasetBundle,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    split_version: str,
    plan_file: str,
    parent_run_ids: tuple[str, ...] = (),
) -> SourceSpec:
    files = set(SOURCE_FILES)
    files.add(plan_file)
    execution = build_execution_contract(
        dataset,
        recipe,
        common,
        split_version=split_version,
        plan_file=plan_file,
        parent_run_ids=parent_run_ids,
    )
    settings: dict[str, object] = {
        "plan_file": plan_file,
        "split_version": split_version,
        "recipe": recipe.to_dict(),
        "common": common.to_dict(),
        "parents": list(parent_run_ids),
    }
    return SourceSpec(
        root=comp_dir,
        files=tuple(sorted(files)),
        settings=settings,
        import_roots=("src",),
        execution=execution,
    )


def build_cv_contract(
    comp_dir: Path, dataset: HubmapDatasetBundle, recipe: RecipeConfig
) -> ArtifactContract:
    n_cv = int(dataset.split.cv_indices.size)
    n_ho = int(dataset.split.holdout_indices.size)
    n_te = len(dataset.test_df)
    e = int(dataset.eval_size)
    bundle_name = _model_bundle_filename(recipe.family)

    rules: dict[str, Any] = {
        "oof.npy": ArraySchema(
            shape=(n_cv, e, e), dtype="float32", finite="masked", min_value=0.0, max_value=1.0
        ),
        "thresholds.npy": ArraySchema(
            shape=(n_cv,), dtype="float32", finite="all", min_value=0.0, max_value=1.0
        ),
        "holdout_pred.npy": ArraySchema(
            shape=(n_ho, e, e), dtype="float32", finite="all", min_value=0.0, max_value=1.0
        ),
        "holdout_thresholds.npy": ArraySchema(
            shape=(n_ho,), dtype="float32", finite="all", min_value=0.0, max_value=1.0
        ),
        "test_pred.npy": ArraySchema(
            shape=(n_te, e, e), dtype="float32", finite="all", min_value=0.0, max_value=1.0
        ),
        "test_thresholds.npy": ArraySchema(
            shape=(n_te,), dtype="float32", finite="all", min_value=0.0, max_value=1.0
        ),
        "diagnostics.json": JsonSchema(
            required_keys=(
                "mean_dice",
                "dice_kidney",
                "dice_largeintestine",
                "dice_lung",
                "dice_prostate",
                "dice_spleen",
            )
        ),
    }
    if bundle_name.endswith(".json"):
        rules[bundle_name] = JsonSchema(required_keys=("family", "recipe", "parents"))
    else:
        rules[bundle_name] = build_torch_bundle_validator()
    return ArtifactContract(rules=rules, roles={bundle_name: "model"}, allow_extra=False)


def build_export_contract(
    comp_dir: Path, dataset: HubmapDatasetBundle, recipe: RecipeConfig
) -> ArtifactContract:
    n_ho = int(dataset.split.holdout_indices.size)
    n_te = len(dataset.test_df)
    e = int(dataset.eval_size)
    bundle_name = _model_bundle_filename(recipe.family)

    rules: dict[str, Any] = {
        "submission.csv": submission_table_schema(n_te),
        "holdout_pred.npy": ArraySchema(
            shape=(n_ho, e, e), dtype="float32", finite="all", min_value=0.0, max_value=1.0
        ),
        "holdout_thresholds.npy": ArraySchema(
            shape=(n_ho,), dtype="float32", finite="all", min_value=0.0, max_value=1.0
        ),
        "holdout_evidence.json": JsonSchema(
            required_keys=(
                "winner_run_id",
                "n_holdout",
                "holdout_hash",
                "holdout_mean_dice",
                "holdout_dice_kidney",
                "holdout_dice_largeintestine",
                "holdout_dice_lung",
                "holdout_dice_prostate",
                "holdout_dice_spleen",
            )
        ),
        "export_meta.json": JsonSchema(
            required_keys=("winner_run_id", "family", "n_test_rows", "parity_sample_size")
        ),
    }
    if bundle_name.endswith(".json"):
        rules[bundle_name] = JsonSchema(required_keys=("family", "recipe", "parents"))
    else:
        rules[bundle_name] = build_torch_bundle_validator()

    return ArtifactContract(
        rules=rules,
        roles={
            bundle_name: "model",
            "submission.csv": "submission",
            "holdout_pred.npy": "holdout_prediction",
            "holdout_evidence.json": "holdout_evidence",
        },
        allow_extra=False,
    )


def make_oof_assessor(dataset: HubmapDatasetBundle) -> AssessOOF:
    """`oof.npy` と `thresholds.npy` から fold 別・全体 Mean Dice を再計算する AssessOOF。"""
    cv_targets = dataset.eval_masks[dataset.split.cv_indices]
    n_cv = int(cv_targets.shape[0])
    e = int(dataset.eval_size)
    splits = dataset.split.cv_splits

    def assess(load_path: Any, record: ExperimentRecord) -> tuple[list[float], float]:
        if record.data_hash != dataset.data_hash:
            raise ValueError(
                f"data_hash が正本と不一致です: {record.data_hash} != {dataset.data_hash}"
            )
        if record.split_hash != dataset.split.cv_split_hash:
            raise ValueError(
                f"split_hash が正本と不一致です: {record.split_hash} != {dataset.split.cv_split_hash}"
            )
        oof = np.load(load_path("oof.npy"))
        thr = np.load(load_path("thresholds.npy"))
        if oof.shape != (n_cv, e, e) or oof.dtype != np.dtype(np.float32):
            raise ValueError(f"oof.npy の形状/dtype が不正です: {oof.shape}, {oof.dtype}")
        if thr.shape != (n_cv,) or thr.dtype != np.dtype(np.float32):
            raise ValueError(f"thresholds.npy の形状/dtype が不正です: {thr.shape}, {thr.dtype}")
        if not np.all(np.isfinite(oof)) or np.any((oof < 0.0) | (oof > 1.0)):
            raise ValueError("oof.npy に範囲外または非有限値があります")
        if not np.all(np.isfinite(thr)) or np.any((thr < 0.0) | (thr > 1.0)):
            raise ValueError("thresholds.npy に範囲外または非有限値があります")

        per_img = per_image_dice_from_probs(oof, cv_targets, thr)
        fold_scores = [float(np.mean(per_img[va_idx])) for _, va_idx in splits]
        pooled_score = float(np.mean(per_img))
        return fold_scores, pooled_score

    return assess


def _run_threshold_label_independence_check(
    dataset: HubmapDatasetBundle,
) -> dict[str, object]:
    """外側学習 fold のみを用いる臓器別閾値決定が検証ラベルに依存しないことを検証する。"""
    cv_targets = dataset.eval_masks[dataset.split.cv_indices]
    cv_organs = dataset.train_df.iloc[dataset.split.cv_indices]["organ"].astype(str).tolist()
    n_cv = int(cv_targets.shape[0])
    # 決定論的な擬似確率マップ（形状を軽量化しつつ全 CV 行と全 5 臓器を網羅）
    rng = np.random.default_rng(78)
    small_probs = rng.uniform(0.1, 0.9, size=(n_cv, 8, 8)).astype(np.float32)
    small_targets = cv_targets[:, :8, :8].astype(np.uint8)
    splits = dataset.split.cv_splits

    for tr_idx, va_idx in splits:
        perturbed = small_targets.copy()
        perturbed[va_idx] = (1 - perturbed[va_idx]).astype(perturbed.dtype)

        def build_for_fold(y_all: np.ndarray, _tr: np.ndarray = tr_idx) -> list[np.ndarray]:
            tr_organs = [cv_organs[int(i)] for i in _tr.tolist()]
            fitted = fit_organ_thresholds(small_probs[_tr], y_all[_tr], tr_organs)
            return [np.asarray([fitted[o] for o in ORGAN_NAMES], dtype=np.float64)]

        check_label_independence(build_for_fold, small_targets, perturbed)
    return {"checked_folds": len(splits), "n_cv": n_cv}


def _record_common_invariants(
    recorder: CheckRecorder,
    dataset: HubmapDatasetBundle,
) -> None:
    """CV と export の両方で要求される 3 件のドメイン不変条件を実行・記録する。"""
    recorder.run(
        "split_donor_group_disjoint",
        kind="invariant",
        boundary="prepare",
        subject_hashes={
            "data_hash": dataset.data_hash,
            "cv_split_hash": dataset.split.cv_split_hash,
            "holdout_hash": dataset.split.holdout_hash,
        },
        check=lambda: verify_donor_group_disjoint(dataset.train_df, dataset.split),
    )
    recorder.run(
        "rle_roundtrip_and_metric_exact",
        kind="invariant",
        boundary="cv_publish",
        subject_hashes={"data_hash": dataset.data_hash},
        check=verify_rle_roundtrip_and_metric,
    )
    recorder.run(
        "threshold_label_independence",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={
            "data_hash": dataset.data_hash,
            "cv_split_hash": dataset.split.cv_split_hash,
        },
        check=lambda: _run_threshold_label_independence_check(dataset),
    )


def _select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_prepare_cache(
    comp_dir: Path, *, image_size: int, eval_size: int = 512, cache_name: str | None = None
) -> HubmapDatasetBundle:
    name = cache_name or f"hubmap_cache_{image_size}_v1"
    cfg = CacheConfig(name=name, image_size=image_size, eval_size=eval_size)
    return load_or_build_dataset(comp_dir, cfg)


def run_cv_recipe(
    comp_dir: Path,
    recipe_id: str,
    *,
    attempt: str | None = None,
    plan_file: str = DEFAULT_PLAN_NAME,
) -> ExperimentRecord:
    """指定レシピを Quality Gate v3 (`reserve_cv` -> `publish_gated_cv`) 経由で実行・公開する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    if recipe_id not in bundle.recipes:
        raise KeyError(f"未定義のレシピです: {recipe_id}")
    recipe = bundle.recipes[recipe_id]
    run_id = format_run_id(recipe_id, attempt)
    store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)

    # 先にキャッシュ契約を解決して SourceSpec / ExecutionContract を構築
    cache_cfg = CacheConfig(
        name=recipe.cache_name,
        image_size=recipe.image_size,
        eval_size=bundle.common.eval_size,
    )
    pre_dataset = load_or_build_dataset(
        comp_dir,
        cache_cfg,
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
        split_version=bundle.split_version,
    )

    parent_run_ids = tuple(format_run_id(p, attempt) for p in recipe.parents)
    inputs: dict[str, str] = {}
    dependency_contracts: dict[str, ExecutionContract] = {}

    for p_recipe_id, p_run_id in zip(recipe.parents, parent_run_ids, strict=True):
        p_recipe = bundle.recipes[p_recipe_id]
        p_bundle_name = _model_bundle_filename(p_recipe.family)
        p_artifacts = ["oof.npy", "holdout_pred.npy", "test_pred.npy", p_bundle_name]
        inputs.update(store.input_hashes(p_run_id, *p_artifacts))
        p_cache_cfg = CacheConfig(
            name=p_recipe.cache_name,
            image_size=p_recipe.image_size,
            eval_size=bundle.common.eval_size,
        )
        p_dataset = (
            pre_dataset
            if p_cache_cfg == cache_cfg
            else load_or_build_dataset(
                comp_dir,
                p_cache_cfg,
                n_folds=bundle.common.n_folds,
                seed=bundle.common.seed,
                split_version=bundle.split_version,
            )
        )
        p_parents = tuple(format_run_id(gp, attempt) for gp in p_recipe.parents)
        dependency_contracts[p_run_id] = build_execution_contract(
            p_dataset,
            p_recipe,
            bundle.common,
            split_version=bundle.split_version,
            plan_file=plan_file,
            parent_run_ids=p_parents,
        )

    source = build_source_spec(
        comp_dir,
        pre_dataset,
        recipe,
        bundle.common,
        split_version=bundle.split_version,
        plan_file=plan_file,
        parent_run_ids=parent_run_ids,
    )
    cv_contract = build_cv_contract(comp_dir, pre_dataset, recipe)
    assess = make_oof_assessor(pre_dataset)
    device = _select_device()

    t0 = time.perf_counter()
    with reserve_cv(
        store,
        run_id,
        source,
        inputs,
        plan,
        dependency_contracts=dependency_contracts or None,
    ) as (reservation, start):
        assert start.recorder is not None
        recorder = start.recorder

        # 予約内で DerivedAssetStore の契約検証を記録してデータをロード
        dataset = load_or_build_dataset(
            comp_dir,
            cache_cfg,
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
            split_version=bundle.split_version,
            recorder=recorder,
        )
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": str(dataset.cache_receipt["manifest_sha256"])},
            check=lambda: {
                "name": cache_cfg.name,
                "cache_hit": bool(dataset.cache_receipt.get("cache_hit", False)),
            },
        )
        _record_common_invariants(recorder, dataset)

        cv_idx = dataset.split.cv_indices
        ho_idx = dataset.split.holdout_indices
        cv_imgs = dataset.train_images[cv_idx]
        cv_msks = dataset.train_masks[cv_idx]
        cv_eval_msks = dataset.eval_masks[cv_idx]
        cv_organs = dataset.train_df.iloc[cv_idx]["organ"].astype(str).tolist()
        ho_imgs = dataset.train_images[ho_idx]
        ho_organs = dataset.train_df.iloc[ho_idx]["organ"].astype(str).tolist()
        te_imgs = dataset.test_images
        te_organs = dataset.test_df["organ"].astype(str).tolist()

        n_cv = len(cv_idx)
        n_ho = len(ho_idx)
        n_te = len(dataset.test_df)
        e = dataset.eval_size

        oof_logits = np.full((n_cv, e, e), np.nan, dtype=np.float32)
        ho_logits = np.zeros((n_ho, e, e), dtype=np.float32)
        te_logits = np.zeros((n_te, e, e), dtype=np.float32)
        oof_thresholds = np.full((n_cv,), 0.5, dtype=np.float32)
        ho_thresholds = np.full((n_ho,), 0.5, dtype=np.float32)
        te_thresholds = np.full((n_te,), 0.5, dtype=np.float32)

        fold_states: list[dict[str, torch.Tensor]] = []
        bundle_json_payload: dict[str, object] = {}

        if recipe.family == "encoder_unet":
            pretrained = bool(recipe.params.get("pretrained", True))
            ho_sum = np.zeros((n_ho, e, e), dtype=np.float64)
            te_sum = np.zeros((n_te, e, e), dtype=np.float64)
            load_infos: list[dict[str, object]] = []

            for fold_i, (tr_i, va_i) in enumerate(dataset.split.cv_splits):
                va_l, ho_l, te_l, state, load_info = fit_predict_fold(
                    encoder_name=recipe.encoder_name,
                    pretrained=pretrained,
                    tr_images=cv_imgs[tr_i],
                    tr_masks=cv_msks[tr_i],
                    va_images=cv_imgs[va_i],
                    ho_images=ho_imgs,
                    te_images=te_imgs,
                    eval_size=e,
                    params=recipe.params,
                    seed=bundle.common.seed + fold_i * 1009,
                    device=device,
                )
                oof_logits[va_i] = va_l
                ho_sum += ho_l.astype(np.float64)
                te_sum += te_l.astype(np.float64)
                fold_states.append(state)
                load_infos.append(load_info)

            ho_logits = (ho_sum / len(dataset.split.cv_splits)).astype(np.float32)
            te_logits = (te_sum / len(dataset.split.cv_splits)).astype(np.float32)

            first_sha = str(load_infos[0]["first_weight_sha256"])
            recorder.register_asset_hashes({f"pretrained:{recipe.encoder_name}": first_sha})
            recorder.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                subject_hashes={
                    "data_hash": dataset.data_hash,
                    "first_weight_sha256": first_sha,
                },
                check=lambda: {
                    "n_folds_loaded": len(load_infos),
                    "encoder_name": recipe.encoder_name,
                    "n_encoder_params": load_infos[0]["n_encoder_params"],
                    "feature_channels": load_infos[0]["feature_channels"],
                },
            )

        elif recipe.family == "organ_threshold":
            parent_run_id = parent_run_ids[0]
            parent_bundle = store.artifact_path(parent_run_id, "model_bundle.pt")
            parent_oof = store.load_array(parent_run_id, "oof.npy")
            parent_ho = store.load_array(parent_run_id, "holdout_pred.npy")
            parent_te = store.load_array(parent_run_id, "test_pred.npy")

            recorder.register_asset_hashes({"parent_model_bundle": file_sha256(parent_bundle)})
            recorder.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                subject_paths={"parent_model_bundle": parent_bundle},
                check=lambda: _validate_torch_bundle_file(parent_bundle),
            )

            oof_logits = probs_to_logits(parent_oof)
            ho_logits = probs_to_logits(parent_ho)
            te_logits = probs_to_logits(parent_te)

            # 各 fold のモデルを学習データのみに適用して臓器別閾値をフィット（検証ラベル完全独立）
            fold_organ_thrs: list[dict[str, float]] = []
            for fold_i, (tr_i, va_i) in enumerate(dataset.split.cv_splits):
                tr_probs = reload_single_fold_probs(
                    parent_bundle, fold_i, cv_imgs[tr_i], device=device
                )
                tr_organs = [cv_organs[int(i)] for i in tr_i.tolist()]
                fitted = fit_organ_thresholds(tr_probs, cv_eval_msks[tr_i], tr_organs)
                fold_organ_thrs.append(fitted)
                va_organs = [cv_organs[int(i)] for i in va_i.tolist()]
                oof_thresholds[va_i] = thresholds_for_organs(va_organs, fitted)

            mean_organ_thr = {
                organ: float(np.mean([f[organ] for f in fold_organ_thrs])) for organ in ORGAN_NAMES
            }
            ho_thresholds = thresholds_for_organs(ho_organs, mean_organ_thr)
            te_thresholds = thresholds_for_organs(te_organs, mean_organ_thr)
            bundle_json_payload = {
                "family": recipe.family,
                "recipe": recipe.to_dict(),
                "parents": list(parent_run_ids),
                "fold_organ_thresholds": fold_organ_thrs,
                "mean_organ_thresholds": mean_organ_thr,
            }

        elif recipe.family == "blend":
            weights = recipe.weights
            if len(weights) != len(parent_run_ids) or abs(sum(weights) - 1.0) > 1e-6:
                raise ValueError(f"ブレンド重みが不正です: {weights}")

            parent_bundle_paths: dict[str, Path] = {}
            oof_blend = np.zeros((n_cv, e, e), dtype=np.float64)
            ho_blend = np.zeros((n_ho, e, e), dtype=np.float64)
            te_blend = np.zeros((n_te, e, e), dtype=np.float64)

            for p_recipe_id, p_run_id, w in zip(
                recipe.parents, parent_run_ids, weights, strict=True
            ):
                p_bundle_name = _model_bundle_filename(bundle.recipes[p_recipe_id].family)
                parent_bundle_paths[p_run_id] = store.artifact_path(p_run_id, p_bundle_name)
                p_oof = store.load_array(p_run_id, "oof.npy")
                p_ho = store.load_array(p_run_id, "holdout_pred.npy")
                p_te = store.load_array(p_run_id, "test_pred.npy")
                oof_blend += float(w) * probs_to_logits(p_oof).astype(np.float64)
                ho_blend += float(w) * probs_to_logits(p_ho).astype(np.float64)
                te_blend += float(w) * probs_to_logits(p_te).astype(np.float64)

            recorder.register_asset_hashes(
                {k: file_sha256(p) for k, p in sorted(parent_bundle_paths.items())}
            )
            recorder.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                subject_paths=parent_bundle_paths,
                check=lambda: {k: file_sha256(p) for k, p in sorted(parent_bundle_paths.items())},
            )

            oof_logits = oof_blend.astype(np.float32)
            ho_logits = ho_blend.astype(np.float32)
            te_logits = te_blend.astype(np.float32)
            bundle_json_payload = {
                "family": recipe.family,
                "recipe": recipe.to_dict(),
                "parents": list(parent_run_ids),
                "weights": list(weights),
                "space": "logit",
                "organ_thresholds": {o: 0.5 for o in ORGAN_NAMES},
            }
        else:
            raise ValueError(f"未対応のモデル族です: {recipe.family}")

        # 後処理（sigmoid・二値化）前境界の有限性検査
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": dataset.data_hash,
                "oof_logits": array_sha256(oof_logits),
                "ho_logits": array_sha256(ho_logits),
                "te_logits": array_sha256(te_logits),
            },
            check=lambda: {
                "oof": assert_finite_logits(oof_logits, label="oof_logits"),
                "holdout": assert_finite_logits(ho_logits, label="ho_logits"),
                "test": assert_finite_logits(te_logits, label="te_logits"),
            },
        )

        oof_probs = logits_to_probs(oof_logits)
        ho_probs = logits_to_probs(ho_logits)
        te_probs = logits_to_probs(te_logits)

        per_img = per_image_dice_from_probs(oof_probs, cv_eval_msks, oof_thresholds)
        fold_scores = [float(np.mean(per_img[va_i])) for _, va_i in dataset.split.cv_splits]
        pooled_score = float(np.mean(per_img))
        diagnostics = organ_breakdown_dice(oof_probs, cv_eval_msks, cv_organs, oof_thresholds)
        diagnostics["elapsed_sec"] = float(time.perf_counter() - t0)

        def write_outputs(stage_dir: Path) -> None:
            np.save(stage_dir / "oof.npy", oof_probs)
            np.save(stage_dir / "thresholds.npy", oof_thresholds)
            np.save(stage_dir / "holdout_pred.npy", ho_probs)
            np.save(stage_dir / "holdout_thresholds.npy", ho_thresholds)
            np.save(stage_dir / "test_pred.npy", te_probs)
            np.save(stage_dir / "test_thresholds.npy", te_thresholds)
            (stage_dir / "diagnostics.json").write_text(
                json.dumps(diagnostics, indent=2, sort_keys=True), encoding="utf-8"
            )
            if recipe.family == "encoder_unet":
                save_fold_bundle(
                    stage_dir / "model_bundle.pt",
                    recipe=recipe,
                    eval_size=e,
                    fold_states=fold_states,
                    organ_thresholds={o: 0.5 for o in ORGAN_NAMES},
                )
            else:
                (stage_dir / "model_bundle.json").write_text(
                    json.dumps(bundle_json_payload, indent=2, sort_keys=True), encoding="utf-8"
                )

        record = ExperimentRecord(
            competition_id=comp_dir.name,
            run_id=run_id,
            created_at=datetime.now(UTC).isoformat(),
            metric=bundle.metric,
            greater_is_better=bundle.higher_is_better,
            data_version=recipe.cache_name,
            data_hash=dataset.data_hash,
            split_version=bundle.split_version,
            split_hash=dataset.split.cv_split_hash,
            seed=bundle.common.seed,
            hypothesis=bundle.descriptions.get(recipe_id, recipe_id),
            changed_one_thing=bundle.descriptions.get(recipe_id, recipe_id),
            model=recipe.encoder_name if recipe.family == "encoder_unet" else recipe.family,
            params=recipe.to_dict(),
            fold_scores=fold_scores,
            oof_score=pooled_score,
            runtime_sec=float(diagnostics["elapsed_sec"]),
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
            artifacts={},
        )

        valid_mask = np.ones((n_cv, e, e), dtype=bool)
        publish_gated_cv(
            store,
            reservation,
            record,
            write_outputs,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=cv_contract,
            valid_masks={"oof.npy": valid_mask},
        )
        return record


def run_select(
    comp_dir: Path,
    *,
    plan_file: str = DEFAULT_PLAN_NAME,
    receipt_path: Path,
    attempt: str | None = None,
) -> Selection:
    """事前計画に従い全候補を再採点・検証し、選定記録を保存する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    base_recipe = bundle.recipes[bundle.candidates[0]]
    dataset = load_or_build_dataset(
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
    store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)
    assess = make_oof_assessor(dataset)
    selection = select_runs(store, plan, assess)
    write_selection(receipt_path, selection)
    return selection


def _reload_winner_probs_on_images(
    stage_dir: Path,
    cv_store: RunStore,
    bundle: PlanBundle,
    winner_recipe: RecipeConfig,
    comp_dir: Path,
    *,
    target_split: str,
    sample_indices: np.ndarray | None,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    """export 済みモデル成果物をディスクから再ロードし、指定画像群の確率マップと臓器別閾値を返す。"""

    def _select_imgs(ds: HubmapDatasetBundle) -> np.ndarray:
        if target_split == "holdout":
            assert sample_indices is not None
            return ds.train_images[ds.split.holdout_indices[sample_indices]]
        if target_split == "test":
            return ds.test_images
        raise ValueError(f"未対応の target_split です: {target_split}")

    if winner_recipe.family == "encoder_unet":
        ds = load_or_build_dataset(
            comp_dir,
            CacheConfig(
                name=winner_recipe.cache_name,
                image_size=winner_recipe.image_size,
                eval_size=bundle.common.eval_size,
            ),
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
            split_version=bundle.split_version,
        )
        bundle_pt = stage_dir / "model_bundle.pt"
        pt_payload: dict[str, Any] = torch.load(bundle_pt, map_location="cpu", weights_only=False)
        org_thr = {str(k): float(v) for k, v in pt_payload.get("organ_thresholds", {}).items()}
        return reload_and_predict_probs(bundle_pt, _select_imgs(ds), device=device), org_thr

    payload = json.loads((stage_dir / "model_bundle.json").read_text(encoding="utf-8"))
    parents = [str(p) for p in payload["parents"]]
    if winner_recipe.family == "organ_threshold":
        p_run_id = parents[0]
        p_recipe_id, _ = parse_recipe_and_attempt(p_run_id, bundle.recipes)
        p_recipe = bundle.recipes[p_recipe_id]
        ds = load_or_build_dataset(
            comp_dir,
            CacheConfig(
                name=p_recipe.cache_name,
                image_size=p_recipe.image_size,
                eval_size=bundle.common.eval_size,
            ),
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
            split_version=bundle.split_version,
        )
        p_bundle = cv_store.artifact_path(p_run_id, "model_bundle.pt")
        org_thr = {str(k): float(v) for k, v in payload.get("mean_organ_thresholds", {}).items()}
        return reload_and_predict_probs(p_bundle, _select_imgs(ds), device=device), org_thr

    if winner_recipe.family == "blend":
        weights = [float(w) for w in payload["weights"]]
        e = bundle.common.eval_size
        n_out = (
            len(sample_indices)
            if (target_split == "holdout" and sample_indices is not None)
            else None
        )
        logits_acc: np.ndarray | None = None
        for p_run_id, w in zip(parents, weights, strict=True):
            p_recipe_id, _ = parse_recipe_and_attempt(p_run_id, bundle.recipes)
            p_recipe = bundle.recipes[p_recipe_id]
            ds = load_or_build_dataset(
                comp_dir,
                CacheConfig(
                    name=p_recipe.cache_name,
                    image_size=p_recipe.image_size,
                    eval_size=bundle.common.eval_size,
                ),
                n_folds=bundle.common.n_folds,
                seed=bundle.common.seed,
                split_version=bundle.split_version,
            )
            imgs = _select_imgs(ds)
            if logits_acc is None:
                logits_acc = np.zeros((imgs.shape[0], e, e), dtype=np.float64)
            p_bundle = cv_store.artifact_path(p_run_id, "model_bundle.pt")
            p_probs = reload_and_predict_probs(p_bundle, imgs, device=device)
            logits_acc += w * probs_to_logits(p_probs).astype(np.float64)
        assert logits_acc is not None and (n_out is None or logits_acc.shape[0] == n_out)
        org_thr = {str(k): float(v) for k, v in payload.get("organ_thresholds", {}).items()}
        return logits_to_probs(logits_acc.astype(np.float32)), org_thr

    raise ValueError(f"未対応の export モデル族です: {winner_recipe.family}")


def run_export(
    comp_dir: Path,
    export_id: str,
    *,
    receipt_path: Path,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
) -> Path:
    """選定済み勝者の隔離ホールドアウト評価・ローカル test.csv 再生・再ロードパリティを export 公開する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    receipt_raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner_run_id = str(receipt_raw["winner"])
    winner_recipe_id, winner_attempt = parse_recipe_and_attempt(winner_run_id, bundle.recipes)
    if attempt is None:
        attempt = winner_attempt
    winner_recipe = bundle.recipes[winner_recipe_id]

    cache_cfg = CacheConfig(
        name=winner_recipe.cache_name,
        image_size=winner_recipe.image_size,
        eval_size=bundle.common.eval_size,
    )
    dataset = load_or_build_dataset(
        comp_dir,
        cache_cfg,
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
        split_version=bundle.split_version,
    )
    cv_store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)
    assess = make_oof_assessor(dataset)

    parent_run_ids = tuple(format_run_id(p, attempt) for p in winner_recipe.parents)
    source = build_source_spec(
        comp_dir,
        dataset,
        winner_recipe,
        bundle.common,
        split_version=bundle.split_version,
        plan_file=plan_file,
        parent_run_ids=parent_run_ids,
    )
    export_contract = build_export_contract(comp_dir, dataset, winner_recipe)
    reconciler = build_holdout_reconciler(comp_dir, dataset, winner_run_id=winner_run_id)
    bundle_name = _model_bundle_filename(winner_recipe.family)
    device = _select_device()

    ho_probs = cv_store.load_array(winner_run_id, "holdout_pred.npy")
    ho_thr = cv_store.load_array(winner_run_id, "holdout_thresholds.npy")
    te_probs = cv_store.load_array(winner_run_id, "test_pred.npy")
    te_thr = cv_store.load_array(winner_run_id, "test_thresholds.npy")
    src_model_bundle = cv_store.artifact_path(winner_run_id, bundle_name)

    ho_targets = dataset.eval_masks[dataset.split.holdout_indices]
    ho_organs = dataset.train_df.iloc[dataset.split.holdout_indices]["organ"].astype(str).tolist()
    ho_breakdown = organ_breakdown_dice(ho_probs, ho_targets, ho_organs, ho_thr)
    parity_n = min(EXPORT_PARITY_SAMPLE, int(ho_probs.shape[0]))

    def write_export_outputs(stage_dir: Path, winner: ExperimentRecord) -> None:
        (stage_dir / bundle_name).write_bytes(src_model_bundle.read_bytes())
        np.save(stage_dir / "holdout_pred.npy", ho_probs)
        np.save(stage_dir / "holdout_thresholds.npy", ho_thr)

        evidence: dict[str, object] = {
            "winner_run_id": winner.run_id,
            "n_holdout": int(dataset.split.holdout_indices.size),
            "holdout_hash": dataset.split.holdout_hash,
            "holdout_mean_dice": float(ho_breakdown["mean_dice"]),
        }
        for organ in ORGAN_NAMES:
            key = f"dice_{organ}"
            if key in ho_breakdown:
                evidence[f"holdout_{key}"] = float(ho_breakdown[key])
        (stage_dir / "holdout_evidence.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8"
        )

        sub_info = write_submission_csv(
            stage_dir / "submission.csv", dataset.test_df, te_probs, te_thr
        )
        meta = {
            "winner_run_id": winner.run_id,
            "family": winner_recipe.family,
            "n_test_rows": sub_info["n_rows"],
            "parity_sample_size": parity_n,
        }
        (stage_dir / "export_meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )

    def validate_outputs(stage_dir: Path) -> None:
        validate_submission_csv(stage_dir / "submission.csv", dataset.test_df)

    def check_outputs(stage_dir: Path, recorder: CheckRecorder) -> None:
        # derived_cache を export 側 recorder にも結合
        verified_ds = load_or_build_dataset(
            comp_dir,
            cache_cfg,
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
            split_version=bundle.split_version,
            recorder=recorder,
        )
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={
                "cache_manifest_sha256": str(verified_ds.cache_receipt["manifest_sha256"])
            },
            check=lambda: {
                "name": cache_cfg.name,
                "cache_hit": bool(verified_ds.cache_receipt.get("cache_hit", False)),
            },
        )
        _record_common_invariants(recorder, verified_ds)

        staged_bundle = stage_dir / bundle_name
        recorder.register_asset_hashes({bundle_name: file_sha256(staged_bundle)})
        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"model_bundle": staged_bundle},
            check=lambda: (
                _validate_torch_bundle_file(staged_bundle)
                if bundle_name.endswith(".pt")
                else {bundle_name: file_sha256(staged_bundle)}
            ),
        )
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": dataset.data_hash,
                "holdout_pred": array_sha256(ho_probs),
                "test_pred": array_sha256(te_probs),
            },
            check=lambda: {
                "holdout": assert_finite_logits(probs_to_logits(ho_probs), label="export_holdout"),
                "test": assert_finite_logits(probs_to_logits(te_probs), label="export_test"),
            },
        )

        sample_idx = np.arange(parity_n, dtype=np.int64)
        reloaded_ho_probs, _ = _reload_winner_probs_on_images(
            stage_dir,
            cv_store,
            bundle,
            winner_recipe,
            comp_dir,
            target_split="holdout",
            sample_indices=sample_idx,
            device=device,
        )
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=ho_probs[sample_idx],
            right=reloaded_ho_probs,
            left_label="saved_holdout_probs",
            right_label="reloaded_holdout_probs",
            atol=1e-3,
            rtol=1e-3,
            subject_paths={
                "model_bundle": staged_bundle,
                "holdout_pred": stage_dir / "holdout_pred.npy",
                "submission": stage_dir / "submission.csv",
            },
        )

        # P2-6: 保存モデル＋臓器別閾値からローカル test.csv 画像を再推論 -> 原寸拡大 -> 二値化 -> RLE 復号し、
        # 実際の submission.csv の復号マスクと厳密一致（bool）することを検証する
        reloaded_test_probs, reloaded_org_thr = _reload_winner_probs_on_images(
            stage_dir,
            cv_store,
            bundle,
            winner_recipe,
            comp_dir,
            target_split="test",
            sample_indices=None,
            device=device,
        )
        reloaded_test_thr = thresholds_for_organs(
            dataset.test_df["organ"].astype(str).tolist(), reloaded_org_thr, default=0.5
        )
        import pandas as pd
        from PIL import Image

        sub_df = pd.read_csv(
            stage_dir / "submission.csv", dtype={"id": str, "rle": str}, keep_default_na=False
        )
        for t_idx, (h, w, sub_rle) in enumerate(
            zip(
                dataset.test_df["img_height"].astype(int).tolist(),
                dataset.test_df["img_width"].astype(int).tolist(),
                sub_df["rle"].tolist(),
                strict=True,
            )
        ):
            sub_mask = decode_mask_rle(str(sub_rle), (h, w))
            prob_orig = np.asarray(
                Image.fromarray(
                    np.clip(reloaded_test_probs[t_idx], 0.0, 1.0).astype(np.float32)
                ).resize((w, h), resample=Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            reloaded_rle = encode_mask_rle(prob_orig >= float(reloaded_test_thr[t_idx]))
            reloaded_mask = decode_mask_rle(reloaded_rle, (h, w))
            recorder.verify_parity(
                f"export_reload_submission_mask_{t_idx}",
                boundary="export_reload",
                left=sub_mask,
                right=reloaded_mask,
                left_label="submission_csv_decoded_mask",
                right_label="reloaded_model_decoded_mask",
                subject_paths={
                    "model_bundle": staged_bundle,
                    "submission": stage_dir / "submission.csv",
                },
            )

    return publish_export(
        cv_store,
        export_id,
        plan=plan,
        receipt=receipt_path,
        assess=assess,
        source=source,
        write=write_export_outputs,
        required_outputs=(
            bundle_name,
            "submission.csv",
            "holdout_pred.npy",
            "holdout_thresholds.npy",
            "holdout_evidence.json",
            "export_meta.json",
        ),
        validate_outputs=validate_outputs,
        check_outputs=check_outputs,
        artifact_contract=export_contract,
        reconcilers={"holdout_evidence.json": reconciler},
    )


def run_verify_cv(
    comp_dir: Path, run_id: str, *, plan_file: str = DEFAULT_PLAN_NAME
) -> dict[str, object]:
    bundle = load_plan_bundle(comp_dir, plan_file)
    recipe_id, _ = parse_recipe_and_attempt(run_id, bundle.recipes)
    recipe = bundle.recipes[recipe_id]
    dataset = load_or_build_dataset(
        comp_dir,
        CacheConfig(
            name=recipe.cache_name,
            image_size=recipe.image_size,
            eval_size=bundle.common.eval_size,
        ),
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
        split_version=bundle.split_version,
    )
    store = RunStore(comp_dir)
    assess = make_oof_assessor(dataset)
    cv_contract = build_cv_contract(comp_dir, dataset, recipe)
    valid_mask = np.ones(
        (dataset.split.cv_indices.size, dataset.eval_size, dataset.eval_size), dtype=bool
    )
    report = audit_cv_run(
        store,
        run_id,
        assess,
        artifact_contract=cv_contract,
        valid_masks={"oof.npy": valid_mask},
    )
    if report.level != "semantic_reverified":
        raise ValueError(f"CV 監査レベル不足: {report.level}")
    return {
        "run_id": run_id,
        "level": report.level,
        "unverified_aspects": list(report.unverified_aspects),
    }


def run_verify_export(
    comp_dir: Path,
    export_id: str,
    *,
    receipt_path: Path,
    plan_file: str = DEFAULT_PLAN_NAME,
) -> dict[str, object]:
    bundle = load_plan_bundle(comp_dir, plan_file)
    receipt_raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner_run_id = str(receipt_raw["winner"])
    winner_recipe_id, _ = parse_recipe_and_attempt(winner_run_id, bundle.recipes)
    winner_recipe = bundle.recipes[winner_recipe_id]

    dataset = load_or_build_dataset(
        comp_dir,
        CacheConfig(
            name=winner_recipe.cache_name,
            image_size=winner_recipe.image_size,
            eval_size=bundle.common.eval_size,
        ),
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
        split_version=bundle.split_version,
    )
    export_store = RunStore(comp_dir / "outputs" / "exports")
    export_contract = build_export_contract(comp_dir, dataset, winner_recipe)
    reconciler = build_holdout_reconciler(comp_dir, dataset, winner_run_id=winner_run_id)
    report = audit_export(
        export_store,
        export_id,
        artifact_contract=export_contract,
        reconcilers={"holdout_evidence.json": reconciler},
    )
    if report.level != "semantic_reverified":
        raise ValueError(f"Export 監査レベル不足: {report.level}")
    return {
        "export_id": export_id,
        "winner": winner_run_id,
        "level": report.level,
        "unverified_aspects": list(report.unverified_aspects),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#078 HuBMAP + HPA Quality Gate v3 実験入口")
    parser.add_argument("--prepare-cache", action="store_true")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--recipe", type=str, default=None)
    parser.add_argument("--attempt", type=str, default=None)
    parser.add_argument("--plan", type=str, default=DEFAULT_PLAN_NAME)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--receipt", type=str, default="outputs/selection-p4.json")
    parser.add_argument("--export", type=str, default=None)
    parser.add_argument("--verify-cv", type=str, default=None)
    parser.add_argument("--verify-export", type=str, default=None)
    args = parser.parse_args(argv)

    if args.prepare_cache:
        ds = run_prepare_cache(COMPETITION_DIR, image_size=args.size)
        print(json.dumps({"cache": ds.cache_receipt["name"], "data_hash": ds.data_hash}, indent=2))
        return 0
    if args.recipe is not None:
        rec = run_cv_recipe(COMPETITION_DIR, args.recipe, attempt=args.attempt, plan_file=args.plan)
        print(
            json.dumps(
                {
                    "run_id": rec.run_id,
                    "oof_score": rec.oof_score,
                    "fold_scores": rec.fold_scores,
                },
                indent=2,
            )
        )
        return 0
    if args.select:
        sel = run_select(
            COMPETITION_DIR,
            plan_file=args.plan,
            receipt_path=COMPETITION_DIR / args.receipt,
            attempt=args.attempt,
        )
        print(json.dumps({"winner": sel.winner, "scores": sel.scores}, indent=2))
        return 0
    if args.export is not None:
        out_dir = run_export(
            COMPETITION_DIR,
            args.export,
            receipt_path=COMPETITION_DIR / args.receipt,
            plan_file=args.plan,
            attempt=args.attempt,
        )
        print(json.dumps({"export_dir": str(out_dir)}, indent=2))
        return 0
    if args.verify_cv is not None:
        res = run_verify_cv(COMPETITION_DIR, args.verify_cv, plan_file=args.plan)
        print(json.dumps(res, indent=2))
        return 0
    if args.verify_export is not None:
        res = run_verify_export(
            COMPETITION_DIR,
            args.verify_export,
            receipt_path=COMPETITION_DIR / args.receipt,
            plan_file=args.plan,
        )
        print(json.dumps(res, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
