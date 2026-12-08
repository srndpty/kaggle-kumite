"""#098 NeurIPS 2024 - Predict New Medicines with BELKA の Quality Gate v3 実験入口。

主なコマンド:
- `--prepare-cache`
- `--recipe <E00..E05> [--attempt r2] [--split bb-group-v1|random-mol-v1]`
- `--select [--plan selection.toml] [--receipt outputs/selection-p4.json]`
- `--export <F00> --receipt <outputs/selection-p4.json>`
- `--verify-cv <run_id>` / `--verify-export <export_id>`
"""

from __future__ import annotations

import argparse
import json
import re
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from features import FeatureMode, extract_tabular_features, label_independent_feature_fn
from metric import detailed_metrics, mean_average_precision
from models import (
    CommonConfig,
    ModelFamily,
    RecipeConfig,
    assert_finite_logits,
    build_compact_graph_store,
    fit_predict_lgbm_fold,
    fit_predict_mpnn_fold,
    fit_predict_torch_array_fold,
    logits_to_probs,
    probs_to_logits,
    reload_and_predict_subset,
    runtime_environment_info,
    save_fold_bundle,
)
from prepare import (
    BelkaDataset,
    CacheConfig,
    load_or_build_dataset,
    submission_table_schema,
    validate_submission_csv,
    write_submission,
)
from split import (
    MAIN_SPLIT,
    build_splits,
    verify_nonshare_bb_disjoint,
)

from kumite.checks import check_label_independence, shift_labels
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    ValidatorContract,
)
from kumite.crossfit import Split, split_roles
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    AssessOOF,
    ExecutionContract,
    Selection,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_export,
    write_selection,
)
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PLAN_NAME = "selection.toml"
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
EXPORT_PARITY_SAMPLE = 512

SOURCE_FILES: tuple[str, ...] = (
    "quality-gates.toml",
    "selection.toml",
    "src/experiment.py",
    "src/features.py",
    "src/metric.py",
    "src/models.py",
    "src/prepare.py",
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

    def cache_config(self) -> CacheConfig:
        return CacheConfig(
            name=self.common.cache_name,
            nonshare_per_fold=self.common.nonshare_per_fold,
            share_per_fold=self.common.share_per_fold,
            train_pool_size=self.common.train_pool_size,
            n_folds=self.common.n_folds,
            seed=self.common.seed,
        )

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


def load_plan_bundle(comp_dir: Path, plan_file: str = DEFAULT_PLAN_NAME) -> PlanBundle:
    path = comp_dir / plan_file
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    common_raw = raw["common"]
    common = CommonConfig(
        seed=int(common_raw["seed"]),
        n_folds=int(common_raw["n_folds"]),
        cache_name=str(common_raw["cache_name"]),
        nonshare_per_fold=int(common_raw["nonshare_per_fold"]),
        share_per_fold=int(common_raw["share_per_fold"]),
        train_pool_size=int(common_raw["train_pool_size"]),
    )
    recipes: dict[str, RecipeConfig] = {}
    descriptions: dict[str, str] = {}
    for recipe_id, r_raw in raw["recipes"].items():
        recipes[recipe_id] = RecipeConfig(
            recipe_id=recipe_id,
            family=cast(ModelFamily, str(r_raw["family"])),
            feature_mode=cast(FeatureMode | Literal["blend"], str(r_raw["feature_mode"])),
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
    if family in ("lgbm", "blend"):
        return "model_bundle.json"
    return "model_bundle.pt"


def _validate_torch_bundle_file(path: Path) -> Mapping[str, str]:
    """PyTorch モデルバンドル `.pt` の読み取り専用バリデータ。"""
    import torch

    payload: Any = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "family" not in payload or "folds" not in payload:
        raise ValueError(f"不正な PyTorch モデルバンドルです: {path}")
    folds = payload["folds"]
    if not isinstance(folds, list) or not folds:
        raise ValueError("モデルバンドルの folds が空です")
    return {path.name: file_sha256(path)}


def _build_torch_bundle_validator() -> ValidatorContract:
    return ValidatorContract(
        validator_id="torch_model_bundle_v1",
        validate=_validate_torch_bundle_file,
        source=SourceSpec(
            root=COMPETITION_DIR,
            files=(
                "src/experiment.py",
                "src/features.py",
                "src/metric.py",
                "src/models.py",
                "src/prepare.py",
                "src/split.py",
            ),
            settings={"kind": "torch_model_bundle_v1"},
            import_roots=("src",),
        ),
    )


def build_execution_contract(
    dataset: BelkaDataset,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    split_name: str,
    plan_file: str,
    parent_run_ids: tuple[str, ...] = (),
) -> ExecutionContract:
    return ExecutionContract(
        data_hash=dataset.data_hash,
        training={
            "plan_file": plan_file,
            "split_version": split_name,
            "common": common.to_dict(),
            "recipe": recipe.to_dict(),
            "parents": list(parent_run_ids),
            "cache_manifest_sha256": str(dataset.cache_receipt["manifest_sha256"]),
            "retrain_policy": {
                "mode": "fold_bagged_export",
                "description": "CV で学習・保存した 5-fold モデル群をそのまま export し、再ロードパリティを検証する",
            },
        },
    )


def build_source_spec(
    comp_dir: Path,
    dataset: BelkaDataset,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    split_name: str,
    plan_file: str,
    parent_run_ids: tuple[str, ...] = (),
) -> SourceSpec:
    files = set(SOURCE_FILES)
    files.add(plan_file)
    execution = build_execution_contract(
        dataset,
        recipe,
        common,
        split_name=split_name,
        plan_file=plan_file,
        parent_run_ids=parent_run_ids,
    )
    settings: dict[str, object] = {
        "plan_file": plan_file,
        "split_version": split_name,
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
    comp_dir: Path, dataset: BelkaDataset, recipe: RecipeConfig
) -> ArtifactContract:
    n_tr = int(dataset.train_y.shape[0])
    n_te_mol = int(dataset.test_bb_idx.shape[0])
    bundle_name = _model_bundle_filename(recipe.family)
    rules: dict[str, Any] = {
        "oof.npy": ArraySchema(
            shape=(n_tr, 3), dtype="float64", finite="masked", min_value=0.0, max_value=1.0
        ),
        "test_pred.npy": ArraySchema(
            shape=(n_te_mol, 3), dtype="float64", finite="all", min_value=0.0, max_value=1.0
        ),
        "diagnostics.json": JsonSchema(
            required_keys=("map", "share_map", "nonshare_map", "ap_BRD4", "ap_HSA", "ap_sEH")
        ),
    }
    if bundle_name.endswith(".json"):
        rules[bundle_name] = JsonSchema(required_keys=("family", "recipe"))
    else:
        rules[bundle_name] = _build_torch_bundle_validator()
    return ArtifactContract(rules=rules, roles={bundle_name: "model"}, allow_extra=False)


def build_export_contract(
    comp_dir: Path, dataset: BelkaDataset, recipe: RecipeConfig
) -> ArtifactContract:
    bundle_name = _model_bundle_filename(recipe.family)
    n_rows = int(dataset.test_row_id.size)
    rules: dict[str, Any] = {
        "submission.csv": submission_table_schema(n_rows),
        "export_meta.json": JsonSchema(
            required_keys=("winner_run_id", "family", "n_rows", "parity_sample_size")
        ),
    }
    if bundle_name.endswith(".json"):
        rules[bundle_name] = JsonSchema(required_keys=("family", "recipe"))
    else:
        rules[bundle_name] = _build_torch_bundle_validator()
    return ArtifactContract(
        rules=rules,
        roles={bundle_name: "model", "submission.csv": "submission"},
        allow_extra=False,
    )


def make_assess_oof(dataset: BelkaDataset, splits: Sequence[Split]) -> AssessOOF:
    return dense_oof(
        y=dataset.train_y,
        splits=splits,
        score=mean_average_precision,
        data_hash=dataset.data_hash,
        expected_shape=(int(dataset.train_y.shape[0]), 3),
        expected_dtype="float64",
        value_range=(0.0, 1.0),
    )


def _run_label_independence_check(
    dataset: BelkaDataset,
    mode: FeatureMode,
    splits: Sequence[Split],
    seed: int,
) -> dict[str, int]:
    """ラベル独立性検査を外側 fold 0 のサブサンプル上で実行する。"""
    tr_idx, va_idx = splits[0]
    rng = np.random.default_rng(seed + 777)
    tr_sub = np.sort(rng.choice(tr_idx, size=min(64, int(tr_idx.size)), replace=False))
    va_sub = np.sort(rng.choice(va_idx, size=min(32, int(va_idx.size)), replace=False))
    y_bin = dataset.train_y[:, 0].astype(np.int64)
    va_mask = np.zeros(y_bin.size, dtype=bool)
    va_mask[va_sub] = True
    y_perturbed = shift_labels(y_bin, va_mask, n_classes=2, seed=seed)
    fn = label_independent_feature_fn(dataset, mode)

    def _build(y_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return cast(tuple[np.ndarray, np.ndarray], fn(tr_sub, y_all[tr_sub], va_sub))

    check_label_independence(_build, y_bin, y_perturbed)
    return {"checked_train": int(tr_sub.size), "checked_val": int(va_sub.size)}


def run_cv_experiment(
    recipe_id: str,
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
    split_override: str | None = None,
    allow_build_cache: bool = False,
) -> ExperimentRecord:
    """Quality Gate v3 契約のもとで 1 レシピの CV を実行・公開・再検証する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    if recipe_id not in bundle.recipes:
        raise KeyError(f"未定義のレシピです: {recipe_id!r}")
    recipe = bundle.recipes[recipe_id]
    run_id = format_run_id(recipe_id, attempt)
    eff_split = bundle.split_version if split_override is None else split_override
    is_diagnostic = split_override is not None and split_override != bundle.split_version

    # まずキャッシュをロード（予約前に data_hash と契約を構築するため）
    dataset = load_or_build_dataset(
        comp_dir=comp_dir,
        cfg=bundle.cache_config(),
        allow_build=allow_build_cache,
    )
    splits = build_splits(
        dataset.train_bb_idx,
        dataset.train_val_fold,
        dataset.train_is_nonshare,
        dataset.bb1_fold,
        dataset.bb23_fold,
        split_version=eff_split,
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
    )
    split_hash = array_sha256(split_roles(int(dataset.train_y.shape[0]), splits))
    valid_mask = dataset.train_val_fold >= 0

    store = RunStore(comp_dir)
    inputs: dict[str, str] = {}
    dependency_contracts: dict[str, ExecutionContract] = {}
    parent_run_ids: tuple[str, ...] = ()
    if recipe.family == "blend":
        base_bundle = (
            load_plan_bundle(comp_dir, DEFAULT_PLAN_NAME)
            if plan_file != DEFAULT_PLAN_NAME
            else bundle
        )
        parent_run_ids = tuple(format_run_id(p, attempt) for p in recipe.parents)
        for p_id in parent_run_ids:
            p_key = p_id.split("-", 1)[0]
            if p_key in bundle.recipes:
                parent_recipe = bundle.recipes[p_key]
                parent_plan = plan_file
            elif p_key in base_bundle.recipes:
                parent_recipe = base_bundle.recipes[p_key]
                parent_plan = DEFAULT_PLAN_NAME
            else:
                raise KeyError(f"親レシピ {p_key!r} が見つかりません")
            inputs.update(
                store.input_hashes(
                    p_id, "oof.npy", "test_pred.npy", _model_bundle_filename(parent_recipe.family)
                )
            )
            dependency_contracts[p_id] = build_execution_contract(
                dataset,
                parent_recipe,
                bundle.common,
                split_name=eff_split,
                plan_file=parent_plan,
            )

    source = build_source_spec(
        comp_dir,
        dataset,
        recipe,
        bundle.common,
        split_name=eff_split,
        plan_file=plan_file,
        parent_run_ids=parent_run_ids,
    )
    if is_diagnostic:
        plan = SelectionPlan(
            candidates=(run_id,),
            tolerance=bundle.tolerance,
            score_basis="mean_fold" if bundle.score_basis == "mean_fold" else "pooled",
            configuration={
                "diagnostic": True,
                "split_version": eff_split,
                "recipe": recipe.to_dict(),
                "common": bundle.common.to_dict(),
            },
        )
    else:
        plan = bundle.to_selection_plan(attempt=attempt)
    cv_contract = build_cv_contract(comp_dir, dataset, recipe)
    assess = make_assess_oof(dataset, splits)

    t0 = time.perf_counter()
    with reserve_cv(
        store,
        run_id,
        source,
        inputs,
        plan,
        dependency_contracts=dependency_contracts if dependency_contracts else None,
    ) as (reservation, start):
        assert start.recorder is not None
        recorder = start.recorder

        # 予約内で派生キャッシュを検証し、derived_cache 証跡を recorder に結合する
        dataset = load_or_build_dataset(
            comp_dir=comp_dir,
            cfg=bundle.cache_config(),
            recorder=recorder,
            allow_build=False,
        )
        cache_manifest_sha = str(dataset.cache_receipt["manifest_sha256"])
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": cache_manifest_sha},
            check=lambda: {"name": bundle.common.cache_name, "cache_hit": True},
        )

        # 不変条件 1: 主分割における non-share BB 非重複（診断ランダム分割時は主分割との比較メタのみ確認）
        if eff_split == MAIN_SPLIT:
            recorder.run(
                "split_nonshare_bb_disjoint",
                kind="invariant",
                boundary="prepare",
                subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
                check=lambda: verify_nonshare_bb_disjoint(
                    splits=splits,
                    bb_idx=dataset.train_bb_idx,
                    is_nonshare=dataset.train_is_nonshare,
                    mol_id=dataset.train_mol_id,
                ),
            )
        else:
            main_splits = build_splits(
                dataset.train_bb_idx,
                dataset.train_val_fold,
                dataset.train_is_nonshare,
                dataset.bb1_fold,
                dataset.bb23_fold,
                split_version=MAIN_SPLIT,
                n_folds=bundle.common.n_folds,
                seed=bundle.common.seed,
            )
            recorder.run(
                "split_nonshare_bb_disjoint",
                kind="invariant",
                boundary="prepare",
                subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
                check=lambda: verify_nonshare_bb_disjoint(
                    splits=main_splits,
                    bb_idx=dataset.train_bb_idx,
                    is_nonshare=dataset.train_is_nonshare,
                    mol_id=dataset.train_mol_id,
                ),
            )

        # 不変条件 2: ラベル独立性
        check_mode: FeatureMode = (
            "mol_ecfp4" if recipe.feature_mode == "blend" else recipe.feature_mode
        )
        recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: _run_label_independence_check(
                dataset, check_mode, splits, bundle.common.seed
            ),
        )

        n_tr = int(dataset.train_y.shape[0])
        n_te_mol = int(dataset.test_bb_idx.shape[0])
        oof = np.full((n_tr, 3), np.nan, dtype=np.float64)
        test_preds = np.zeros((n_te_mol, 3), dtype=np.float64)
        fold_scores: list[float] = []
        fold_artifacts: list[dict[str, Any]] = []
        raw_val_blocks: list[np.ndarray] = []
        raw_test_blocks: list[np.ndarray] = []

        if recipe.family == "blend":
            if len(parent_run_ids) != len(recipe.weights) or not parent_run_ids:
                raise ValueError("blend の parents と weights の長さが一致しません")
            weight_sum = sum(recipe.weights)
            norm_weights = [w / weight_sum for w in recipe.weights]
            raw_oof_blend = np.zeros((int(np.sum(valid_mask)), 3), dtype=np.float64)
            raw_te_blend = np.zeros((n_te_mol, 3), dtype=np.float64)
            for p_id, w in zip(parent_run_ids, norm_weights, strict=True):
                p_oof = store.load_array(p_id, "oof.npy")
                p_te = store.load_array(p_id, "test_pred.npy")
                raw_oof_blend += w * probs_to_logits(p_oof[valid_mask])
                raw_te_blend += w * probs_to_logits(p_te)
            raw_val_blocks.append(raw_oof_blend)
            raw_test_blocks.append(raw_te_blend)
            oof[valid_mask] = logits_to_probs(raw_oof_blend)
            test_preds = logits_to_probs(raw_te_blend)
            for _, va_idx in splits:
                fold_scores.append(mean_average_precision(dataset.train_y[va_idx], oof[va_idx]))
        elif recipe.family == "mol_mpnn":
            train_graphs = build_compact_graph_store(
                dataset.train_smiles_tok, dataset.train_smiles_len
            )
            test_graphs = build_compact_graph_store(
                dataset.test_smiles_tok, dataset.test_smiles_len
            )
            for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                va_logits, te_logits, art = fit_predict_mpnn_fold(
                    train_graphs,
                    test_graphs,
                    tr_idx,
                    dataset.train_y[tr_idx],
                    va_idx,
                    dataset.train_y[va_idx],
                    recipe.params,
                    seed=bundle.common.seed + fold_idx * 17,
                )
                raw_val_blocks.append(va_logits)
                raw_test_blocks.append(te_logits)
                va_probs = logits_to_probs(va_logits)
                te_probs = logits_to_probs(te_logits)
                oof[va_idx] = va_probs
                test_preds += te_probs / float(len(splits))
                fold_scores.append(mean_average_precision(dataset.train_y[va_idx], va_probs))
                fold_artifacts.append(art)
                print(
                    f"[{run_id}] fold {fold_idx}: mAP={fold_scores[-1]:.5f} (best_epoch={art['best_epoch']})",
                    flush=True,
                )
        else:
            feat_mode = cast(FeatureMode, recipe.feature_mode)
            all_te_idx = np.arange(n_te_mol, dtype=np.int64)
            x_te = extract_tabular_features(dataset, all_te_idx, feat_mode, is_test=True)
            for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                x_tr = extract_tabular_features(dataset, tr_idx, feat_mode, is_test=False)
                x_va = extract_tabular_features(dataset, va_idx, feat_mode, is_test=False)
                y_tr = dataset.train_y[tr_idx]
                y_va = dataset.train_y[va_idx]
                if recipe.family == "lgbm":
                    va_logits, te_logits, art = fit_predict_lgbm_fold(
                        x_tr,
                        y_tr,
                        x_va,
                        y_va,
                        x_te,
                        recipe.params,
                        seed=bundle.common.seed + fold_idx * 17,
                    )
                else:
                    aux_ecfp = (
                        dataset.train_ecfp4[tr_idx]
                        if recipe.family == "smiles_cnn"
                        and float(recipe.params.get("aux_ecfp_weight", 0.0)) > 0.0
                        else None
                    )
                    va_logits, te_logits, art = fit_predict_torch_array_fold(
                        recipe.family,
                        x_tr,
                        y_tr,
                        x_va,
                        y_va,
                        x_te,
                        recipe.params,
                        seed=bundle.common.seed + fold_idx * 17,
                        aux_ecfp_tr=aux_ecfp,
                    )
                raw_val_blocks.append(va_logits)
                raw_test_blocks.append(te_logits)
                va_probs = logits_to_probs(va_logits)
                te_probs = logits_to_probs(te_logits)
                oof[va_idx] = va_probs
                test_preds += te_probs / float(len(splits))
                fold_scores.append(mean_average_precision(y_va, va_probs))
                fold_artifacts.append(art)
                print(f"[{run_id}] fold {fold_idx}: mAP={fold_scores[-1]:.5f}", flush=True)

        # 後処理前（pre_postprocess）境界での有限性検査
        raw_concat = np.concatenate([*raw_val_blocks, *raw_test_blocks], axis=0)
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": dataset.data_hash, "raw_logits": array_sha256(raw_concat)},
            check=lambda: assert_finite_logits(raw_concat, label="cv_raw_logits"),
        )

        diag = detailed_metrics(
            dataset.train_y[valid_mask],
            oof[valid_mask],
            is_nonshare=dataset.train_is_nonshare[valid_mask],
        )
        oof_score = diag["map"]
        elapsed = round(time.perf_counter() - t0, 3)

        record = ExperimentRecord(
            competition_id="098",
            run_id=run_id,
            split_version=eff_split,
            metric=bundle.metric,
            greater_is_better=bundle.higher_is_better,
            data_version=bundle.common.cache_name,
            fold_scores=fold_scores,
            oof_score=oof_score,
            model=f"{recipe.family}:{recipe.feature_mode}",
            seed=bundle.common.seed,
            data_hash=dataset.data_hash,
            split_hash=split_hash,
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
            hypothesis=bundle.descriptions[recipe_id],
            changed_one_thing=bundle.descriptions[recipe_id],
            params={
                "recipe": recipe.to_dict(),
                "common": bundle.common.to_dict(),
                "diagnostics": diag,
                "runtime_env": runtime_environment_info(),
            },
            runtime_sec=elapsed,
        )

        bundle_name = _model_bundle_filename(recipe.family)

        def write_outputs(out_dir: Path) -> None:
            np.save(out_dir / "oof.npy", oof)
            np.save(out_dir / "test_pred.npy", test_preds)
            (out_dir / "diagnostics.json").write_text(
                json.dumps(diag, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            save_fold_bundle(out_dir / bundle_name, recipe, fold_artifacts)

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

    verify_cv_run(
        store,
        run_id,
        assess=assess,
        artifact_contract=cv_contract,
        valid_masks={"oof.npy": valid_mask},
        require_level="semantic_reverified",
    )
    print(
        f"[{run_id}] DONE in {elapsed:.1f}s | OOF mAP={oof_score:.5f} "
        f"(share={diag['share_map']:.5f}, nonshare={diag['nonshare_map']:.5f}) "
        f"[BRD4={diag['ap_BRD4']:.5f}, HSA={diag['ap_HSA']:.5f}, sEH={diag['ap_sEH']:.5f}]",
        flush=True,
    )
    return store.record(run_id)


def run_selection(
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
    receipt_path: Path | None = None,
) -> Selection:
    """事前計画に従い全候補の OOF を再採点して勝者を確定・保存する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    dataset = load_or_build_dataset(comp_dir=comp_dir, cfg=bundle.cache_config(), allow_build=False)
    splits = build_splits(
        dataset.train_bb_idx,
        dataset.train_val_fold,
        dataset.train_is_nonshare,
        dataset.bb1_fold,
        dataset.bb23_fold,
        split_version=bundle.split_version,
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
    )
    assess = make_assess_oof(dataset, splits)
    store = RunStore(comp_dir)
    selection = select_runs(store, bundle.to_selection_plan(attempt=attempt), assess)
    out = comp_dir / "outputs" / "selection-p4.json" if receipt_path is None else receipt_path
    write_selection(out, selection)
    return selection


def select_stratified_parity_indices(
    dataset: BelkaDataset,
    sample_size: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """export_reload パリティ検証用に、先頭・末尾・share/non-share・SMILES 長四分位を網羅する決定論的サンプルを選ぶ。"""
    n_te = int(dataset.test_bb_idx.shape[0])
    target_n = min(sample_size, n_te)
    if target_n <= 0:
        raise ValueError("パリティサンプル数が 0 以下です")
    if target_n == n_te:
        return np.arange(n_te, dtype=np.int64)

    picked: set[int] = set()
    # 先頭・末尾の境界分子を必ず含める
    edge_n = min(8, max(1, target_n // 8)) if target_n >= 2 else 0
    for i in range(edge_n):
        picked.add(i)
        picked.add(n_te - 1 - i)

    # (is_share in {0, 1}) x (SMILES 長四分位 in 0..3) の最大 8 層から均等に抽出
    rng = np.random.default_rng(seed + 2026)
    lens = dataset.test_smiles_len
    q_edges = np.quantile(lens, [0.0, 0.25, 0.5, 0.75, 1.0])
    strata: list[np.ndarray] = []
    for sh_val in (0, 1):
        sh_mask = dataset.test_is_share == sh_val
        for qi in range(4):
            lo, hi = float(q_edges[qi]), float(q_edges[qi + 1])
            len_mask = (lens >= lo) & (lens < hi) if qi < 3 else (lens >= lo) & (lens <= hi)
            idx = np.flatnonzero(sh_mask & len_mask)
            if idx.size > 0:
                strata.append(idx)

    if strata:
        per_stratum = max(1, (target_n - len(picked)) // len(strata))
        for idx in strata:
            rem = [int(i) for i in idx if int(i) not in picked]
            if not rem:
                continue
            take = min(per_stratum, len(rem), max(0, target_n - len(picked)))
            if take > 0:
                chosen = rng.choice(rem, size=take, replace=False)
                picked.update(int(c) for c in chosen)

    # 端数があれば全体から決定論的に補填
    if len(picked) < target_n:
        pool = np.array([i for i in range(n_te) if i not in picked], dtype=np.int64)
        extra = rng.choice(pool, size=target_n - len(picked), replace=False)
        picked.update(int(c) for c in extra)

    return np.array(sorted(picked), dtype=np.int64)


def run_export(
    export_id: str,
    receipt_path: Path,
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
    parity_sample_size: int = EXPORT_PARITY_SAMPLE,
) -> Path:
    """選定記録とソース・契約を照合したうえで提出 CSV とモデルを export し、export_reload パリティを検証する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    dataset = load_or_build_dataset(comp_dir=comp_dir, cfg=bundle.cache_config(), allow_build=False)
    splits = build_splits(
        dataset.train_bb_idx,
        dataset.train_val_fold,
        dataset.train_is_nonshare,
        dataset.bb1_fold,
        dataset.bb23_fold,
        split_version=bundle.split_version,
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
    )
    split_hash = array_sha256(split_roles(int(dataset.train_y.shape[0]), splits))
    assess = make_assess_oof(dataset, splits)
    store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)

    receipt_doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner_id = str(receipt_doc["winner"])
    recipe_key = winner_id.split("-", 1)[0]
    if recipe_key not in bundle.recipes:
        raise ValueError(f"勝者 run_id {winner_id!r} に対応するレシピが見つかりません")
    recipe = bundle.recipes[recipe_key]
    parent_run_ids = (
        tuple(format_run_id(p, attempt) for p in recipe.parents) if recipe.family == "blend" else ()
    )

    source = build_source_spec(
        comp_dir,
        dataset,
        recipe,
        bundle.common,
        split_name=bundle.split_version,
        plan_file=plan_file,
        parent_run_ids=parent_run_ids,
    )
    export_contract = build_export_contract(comp_dir, dataset, recipe)
    bundle_name = _model_bundle_filename(recipe.family)
    sample_idx = select_stratified_parity_indices(
        dataset, parity_sample_size, seed=bundle.common.seed
    )
    sample_n = int(sample_idx.size)
    holder: dict[str, np.ndarray] = {}

    def write_export(out_dir: Path, winner: ExperimentRecord) -> None:
        test_preds = store.load_array(winner.run_id, "test_pred.npy")
        raw_logits = probs_to_logits(test_preds)
        holder["raw_test"] = raw_logits
        holder["test_preds"] = test_preds

        src_bundle = store.artifact_path(winner.run_id, bundle_name)
        (out_dir / bundle_name).write_bytes(src_bundle.read_bytes())

        sub_stats = write_submission(out_dir / "submission.csv", test_preds, dataset)
        export_meta = {
            "winner_run_id": winner.run_id,
            "family": recipe.family,
            "feature_mode": recipe.feature_mode,
            "n_rows": sub_stats["n_rows"],
            "mean": sub_stats["mean"],
            "min": sub_stats["min"],
            "max": sub_stats["max"],
            "parity_sample_size": sample_n,
        }
        (out_dir / "export_meta.json").write_text(
            json.dumps(export_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def validate_outputs(out_dir: Path) -> None:
        validate_submission_csv(
            out_dir / "submission.csv",
            dataset,
            expected_test_mol_preds=holder["test_preds"],
        )

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        # 派生キャッシュ検証を export recorder にも結合する
        verified_ds = load_or_build_dataset(
            comp_dir=comp_dir,
            cfg=bundle.cache_config(),
            recorder=recorder,
            allow_build=False,
        )
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={
                "cache_manifest_sha256": str(verified_ds.cache_receipt["manifest_sha256"])
            },
            check=lambda: {"name": bundle.common.cache_name, "cache_hit": True},
        )
        recorder.run(
            "split_nonshare_bb_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: verify_nonshare_bb_disjoint(
                splits=splits,
                bb_idx=dataset.train_bb_idx,
                is_nonshare=dataset.train_is_nonshare,
                mol_id=dataset.train_mol_id,
            ),
        )
        check_mode: FeatureMode = (
            "mol_ecfp4" if recipe.feature_mode == "blend" else recipe.feature_mode
        )
        recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: _run_label_independence_check(
                dataset, check_mode, splits, bundle.common.seed
            ),
        )
        raw_test = holder["raw_test"]
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": dataset.data_hash, "raw_test": array_sha256(raw_test)},
            check=lambda: assert_finite_logits(raw_test, label="export_raw_test"),
        )

        model_path = out_dir / bundle_name
        sub_path = out_dir / "submission.csv"
        if recipe.family == "blend":
            base_bundle = (
                load_plan_bundle(comp_dir, DEFAULT_PLAN_NAME)
                if plan_file != DEFAULT_PLAN_NAME
                else bundle
            )
            weight_sum = sum(recipe.weights)
            norm_weights = [w / weight_sum for w in recipe.weights]
            reloaded_logits = np.zeros((sample_n, 3), dtype=np.float64)
            for p_id, w in zip(parent_run_ids, norm_weights, strict=True):
                p_key = p_id.split("-", 1)[0]
                p_recipe = (
                    bundle.recipes[p_key] if p_key in bundle.recipes else base_bundle.recipes[p_key]
                )
                p_model_path = store.artifact_path(p_id, _model_bundle_filename(p_recipe.family))
                p_pred = reload_and_predict_subset(p_model_path, dataset, sample_idx, is_test=True)
                reloaded_logits += w * probs_to_logits(p_pred)
            reloaded_pred = logits_to_probs(reloaded_logits)
        else:
            reloaded_pred = reload_and_predict_subset(model_path, dataset, sample_idx, is_test=True)

        saved_pred = holder["test_preds"][sample_idx]
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=reloaded_pred,
            right=saved_pred,
            left_label="reloaded_model_subset",
            right_label="saved_test_pred_subset",
            atol=1e-5,
            rtol=1e-5,
            subject_paths={bundle_name: model_path, "submission.csv": sub_path},
        )

    out_dir = publish_export(
        store,
        export_id,
        plan=plan,
        receipt=receipt_path,
        assess=assess,
        source=source,
        write=write_export,
        required_outputs=(bundle_name, "export_meta.json", "submission.csv"),
        validate_outputs=validate_outputs,
        check_outputs=check_outputs,
        artifact_contract=export_contract,
    )
    export_store = RunStore(comp_dir / "outputs" / "exports")
    verify_export(
        export_store,
        export_id,
        artifact_contract=export_contract,
        require_level="semantic_reverified",
    )
    return out_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="#098 leash-BELKA Quality Gate v3 実験入口")
    parser.add_argument("--plan", default=DEFAULT_PLAN_NAME)
    parser.add_argument("--prepare-cache", action="store_true")
    parser.add_argument("--recipe", default=None)
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--receipt", default=None)
    parser.add_argument("--export", default=None)
    parser.add_argument("--verify-cv", default=None)
    parser.add_argument("--verify-export", default=None)
    args = parser.parse_args(argv)

    bundle = load_plan_bundle(COMPETITION_DIR, args.plan)

    if args.prepare_cache:
        ds = load_or_build_dataset(
            comp_dir=COMPETITION_DIR, cfg=bundle.cache_config(), allow_build=True
        )
        print(f"cache_hit={ds.cache_receipt['cache_hit']} data_hash={ds.data_hash}")
        return

    if args.recipe is not None:
        run_cv_experiment(
            args.recipe,
            comp_dir=COMPETITION_DIR,
            plan_file=args.plan,
            attempt=args.attempt,
            split_override=args.split,
        )
        return

    if args.select:
        receipt = Path(args.receipt) if args.receipt else None
        sel = run_selection(
            comp_dir=COMPETITION_DIR,
            plan_file=args.plan,
            attempt=args.attempt,
            receipt_path=receipt,
        )
        print(f"winner={sel.winner} score={sel.scores[sel.winner]:.6f}")
        return

    if args.export is not None:
        if not args.receipt:
            raise ValueError("--export には --receipt が必要です")
        out_dir = run_export(
            args.export,
            Path(args.receipt),
            comp_dir=COMPETITION_DIR,
            plan_file=args.plan,
            attempt=args.attempt,
        )
        print(f"exported: {out_dir}")
        return

    if args.verify_cv is not None:
        ds = load_or_build_dataset(
            comp_dir=COMPETITION_DIR, cfg=bundle.cache_config(), allow_build=False
        )
        splits = build_splits(
            ds.train_bb_idx,
            ds.train_val_fold,
            ds.train_is_nonshare,
            ds.bb1_fold,
            ds.bb23_fold,
            split_version=bundle.split_version,
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
        )
        recipe_key = args.verify_cv.split("-", 1)[0]
        cv_contract = build_cv_contract(COMPETITION_DIR, ds, bundle.recipes[recipe_key])
        res = verify_cv_run(
            RunStore(COMPETITION_DIR),
            args.verify_cv,
            assess=make_assess_oof(ds, splits),
            artifact_contract=cv_contract,
            valid_masks={"oof.npy": ds.train_val_fold >= 0},
            require_level="semantic_reverified",
        )
        print(f"verified cv {res.run_id}: oof={res.oof_score:.6f}")
        return

    if args.verify_export is not None:
        ds = load_or_build_dataset(
            comp_dir=COMPETITION_DIR, cfg=bundle.cache_config(), allow_build=False
        )
        exp_store = RunStore(COMPETITION_DIR / "outputs" / "exports")
        meta = json.loads(
            exp_store.artifact_path(args.verify_export, "export_meta.json").read_text(
                encoding="utf-8"
            )
        )
        winner_key = str(meta["winner_run_id"]).split("-", 1)[0]
        exp_contract = build_export_contract(COMPETITION_DIR, ds, bundle.recipes[winner_key])
        res = verify_export(
            exp_store,
            args.verify_export,
            artifact_contract=exp_contract,
            require_level="semantic_reverified",
        )
        print(f"verified export {res.run_id}: metric={res.metric}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
