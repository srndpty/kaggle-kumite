"""#096 Open Problems – Single-Cell Perturbations の Quality Gate v3 実験入口。

- `--recipe <E00..E04> [--attempt r2] [--split celltype-anchor-v1|random-kfold-v1]`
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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from features import FeatureSpec, fit_feature_transform
from metric import mrrmse
from models import (
    CommonConfig,
    FittedModel,
    ModelFamily,
    RecipeConfig,
    expected_model_array_shapes,
    fit_model,
    runtime_environment_info,
)
from prepare import Dataset, load_dataset, read_submission_matrix, write_submission
from split import (
    DIAGNOSTIC_SPLIT,
    MAIN_SPLIT,
    build_splits,
    verify_no_target_pair_overlap,
)

from kumite.checks import check_label_independence
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    NpzSchema,
    TableSchema,
)
from kumite.crossfit import Split, split_roles
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version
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

SOURCE_FILES = (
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


def load_plan_bundle(comp_dir: Path, plan_file: str = DEFAULT_PLAN_NAME) -> PlanBundle:
    path = comp_dir / plan_file
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    common_raw = raw["common"]
    common = CommonConfig(
        seed=int(common_raw["seed"]),
        n_folds=int(common_raw["n_folds"]),
        ridge_alpha=float(common_raw["ridge_alpha"]),
        svd_components=int(common_raw["svd_components"]),
        smiles_ngram_min=int(common_raw["smiles_ngram_min"]),
        smiles_ngram_max=int(common_raw["smiles_ngram_max"]),
        smiles_max_features=int(common_raw["smiles_max_features"]),
        mlp_hidden_dim=int(common_raw["mlp_hidden_dim"]),
        mlp_dropout=float(common_raw["mlp_dropout"]),
        mlp_epochs=int(common_raw["mlp_epochs"]),
        mlp_batch_size=int(common_raw["mlp_batch_size"]),
        mlp_lr=float(common_raw["mlp_lr"]),
        mlp_weight_decay=float(common_raw["mlp_weight_decay"]),
        mrrmse_eps=float(common_raw["mrrmse_eps"]),
        full_refit_rule=str(common_raw["full_refit_rule"]),
    )
    recipes: dict[str, RecipeConfig] = {}
    for name, item in raw["recipes"].items():
        family = cast(ModelFamily, str(item["model_family"]))
        recipes[str(name)] = RecipeConfig(
            name=str(name),
            description=str(item["description"]),
            model_family=family,
            exclude_control=bool(item.get("exclude_control", False)),
            use_svd_target=bool(item.get("use_svd_target", False)),
            use_smiles_tfidf=bool(item.get("use_smiles_tfidf", False)),
            ridge_alpha=(float(item["ridge_alpha"]) if "ridge_alpha" in item else None),
            svd_components=(int(item["svd_components"]) if "svd_components" in item else None),
            mlp_hidden_dim=(int(item["mlp_hidden_dim"]) if "mlp_hidden_dim" in item else None),
            mlp_epochs=(int(item["mlp_epochs"]) if "mlp_epochs" in item else None),
        )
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
    )


def format_run_id(recipe: str, attempt: str | None = None, *, split_name: str = MAIN_SPLIT) -> str:
    """レシピ名と試行識別子から追記専用の run_id を作る。"""
    base = f"{recipe}R" if split_name == DIAGNOSTIC_SPLIT else recipe
    if attempt is None:
        return base
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"attempt は英数字・_ のみ許可されます: {attempt!r}")
    return f"{base}-{attempt}"


def build_source_spec(
    comp_dir: Path,
    dataset: Dataset,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    split_name: str,
    plan_file: str = DEFAULT_PLAN_NAME,
) -> SourceSpec:
    files: list[str] = list(SOURCE_FILES)
    if plan_file not in files:
        files.append(plan_file)
    settings: dict[str, object] = {
        "common": common.to_dict(),
        "recipe": recipe.to_dict(),
        "split_version": split_name,
    }
    execution = ExecutionContract(
        data_hash=dataset.data_hash,
        training={
            "recipe": recipe.name,
            "recipe_config": recipe.to_dict(),
            "common": common.to_dict(),
            "split_version": split_name,
            "file_hashes": dataset.file_hashes,
        },
    )
    return SourceSpec(
        root=comp_dir,
        files=tuple(sorted(files)),
        settings=settings,
        import_roots=("src",),
        execution=execution,
    )


def build_cv_contract(dataset: Dataset) -> ArtifactContract:
    return ArtifactContract(
        rules={
            "oof.npy": ArraySchema(
                shape=(dataset.n_train, dataset.n_genes),
                dtype="float64",
                finite="masked",
            ),
            "test_pred.npy": ArraySchema(
                shape=(dataset.n_test, dataset.n_genes),
                dtype="float64",
                finite="all",
            ),
        },
        allow_extra=False,
    )


def build_export_contract(dataset: Dataset, recipe: RecipeConfig) -> ArtifactContract:
    expected_shapes = expected_model_array_shapes(recipe.model_family, recipe.use_svd_target)
    npz_members = {
        key: ArraySchema(shape=shape, dtype="float64", finite="all")
        for key, shape in expected_shapes.items()
    }
    expected_ids = [str(int(v)) for v in dataset.test_id.tolist()]
    return ArtifactContract(
        rules={
            "model.npz": NpzSchema(members=npz_members, exact_members=True),
            "model_meta.json": JsonSchema(
                required_keys=(
                    "array_keys",
                    "feature_transform",
                    "model_family",
                    "n_genes",
                    "seed",
                    "use_svd_target",
                ),
                allowed_keys=(
                    "array_keys",
                    "feature_transform",
                    "model_family",
                    "n_genes",
                    "seed",
                    "use_svd_target",
                ),
            ),
            "submission.csv": TableSchema(
                columns=dataset.submission_columns,
                id_column="id",
                unique_id=True,
                expected_ids=expected_ids,
                expected_rows=dataset.n_test,
                non_null_columns=("id",),
            ),
        },
        roles={
            "model.npz": "model",
            "model_meta.json": "model",
            "submission.csv": "submission",
        },
        allow_extra=False,
    )


def check_finite_before_postprocess(
    raw_arrays: Sequence[np.ndarray], *, expected_cols: int
) -> dict[str, object]:
    """後処理・逆変換前の生予測配列の形状と有限性を検査する。"""
    if not raw_arrays:
        raise ValueError("検査対象の生予測配列が空です")
    total_rows = 0
    min_val = float("inf")
    max_val = float("-inf")
    for idx, arr in enumerate(raw_arrays):
        if arr.ndim != 2 or arr.shape[1] != expected_cols:
            raise ValueError(
                f"生予測配列[{idx}] の形状が不正です: {arr.shape} (期待列数 {expected_cols})"
            )
        if not bool(np.isfinite(arr).all()):
            raise ValueError(f"生予測配列[{idx}] に NaN または Inf が含まれています")
        total_rows += int(arr.shape[0])
        min_val = min(min_val, float(np.min(arr)))
        max_val = max(max_val, float(np.max(arr)))
    return {
        "n_blocks": len(raw_arrays),
        "total_rows": total_rows,
        "expected_cols": expected_cols,
        "min": min_val,
        "max": max_val,
    }


def check_features_label_independent(
    dataset: Dataset,
    splits: Sequence[Split],
    spec: FeatureSpec,
) -> dict[str, object]:
    """外側検証ラベルを改変しても、特徴変換器の出力が 1 ビットも変わらないことを検査する。"""
    val_mask = np.zeros(dataset.n_train, dtype=bool)
    for _, va_idx in splits:
        val_mask[va_idx] = True
    y_flat = dataset.y[:, 0].copy()
    y_perturbed = y_flat.copy()
    y_perturbed[val_mask] = y_perturbed[val_mask] + 100.0 + np.abs(y_perturbed[val_mask])

    def build_features(_y_unused: np.ndarray) -> list[np.ndarray]:
        outputs: list[np.ndarray] = []
        for tr_idx, va_idx in splits:
            tr_ct = [dataset.cell_type[int(i)] for i in tr_idx]
            tr_sm = [dataset.sm_name[int(i)] for i in tr_idx]
            tr_smi = [dataset.smiles[int(i)] for i in tr_idx]
            va_ct = [dataset.cell_type[int(i)] for i in va_idx]
            va_sm = [dataset.sm_name[int(i)] for i in va_idx]
            va_smi = [dataset.smiles[int(i)] for i in va_idx]
            ft = fit_feature_transform(tr_ct, tr_sm, tr_smi, spec)
            outputs.append(ft.transform(va_ct, va_sm, va_smi))
        return outputs

    check_label_independence(build_features, y_flat, y_perturbed, atol=0.0)
    return {"checked_folds": len(splits), "use_smiles_tfidf": spec.use_smiles_tfidf}


def _check_export_features_label_independent(
    dataset: Dataset,
    spec: FeatureSpec,
) -> dict[str, object]:
    """全学習データから構築するテスト特徴量が学習ラベルに依存しないことを検査する。"""
    y_flat = dataset.y[:, 0].copy()
    y_perturbed = y_flat + 100.0 + np.abs(y_flat)

    def build_test_features(_y_unused: np.ndarray) -> list[np.ndarray]:
        ft = fit_feature_transform(dataset.cell_type, dataset.sm_name, dataset.smiles, spec)
        return [ft.transform(dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles)]

    check_label_independence(build_test_features, y_flat, y_perturbed, atol=0.0)
    return {"scope": "export", "use_smiles_tfidf": spec.use_smiles_tfidf}


def make_assess_oof(dataset: Dataset, splits: Sequence[Split]) -> AssessOOF:
    return dense_oof(
        dataset.y,
        splits,
        mrrmse,
        expected_shape=(dataset.n_train, dataset.n_genes),
        data_hash=dataset.data_hash,
        expected_dtype="float64",
    )


def _select_training_indices(
    dataset: Dataset, tr_idx: np.ndarray, *, exclude_control: bool
) -> np.ndarray:
    if not exclude_control:
        return tr_idx
    keep = ~dataset.control[tr_idx]
    filtered = tr_idx[keep]
    if len(filtered) < 2:
        raise ValueError("control=True 除外後の学習行が不足しています")
    return filtered


def run_cv_recipe(
    recipe_name: str,
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
    split_name: str | None = None,
) -> ExperimentRecord:
    """単一レシピを Quality Gate v3 の下で CV 学習・公開・再検証する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    if recipe_name not in bundle.recipes:
        raise KeyError(f"未定義のレシピです: {recipe_name!r}")
    recipe = bundle.recipes[recipe_name]
    eff_split = bundle.split_version if split_name is None else split_name
    run_id = format_run_id(recipe_name, attempt, split_name=eff_split)

    dataset = load_dataset(comp_dir / "data")
    splits = build_splits(dataset, eff_split, seed=bundle.common.seed)
    roles = split_roles(dataset.n_train, splits)
    split_hash = array_sha256(roles)
    valid_mask = (roles == 2).any(axis=0)
    assess = make_assess_oof(dataset, splits)
    cv_contract = build_cv_contract(dataset)

    store = RunStore(comp_dir)
    source = build_source_spec(
        comp_dir, dataset, recipe, bundle.common, split_name=eff_split, plan_file=plan_file
    )
    plan_for_gate = (
        bundle.to_selection_plan(attempt=attempt)
        if eff_split == bundle.split_version
        else SelectionPlan(
            candidates=(run_id,),
            tolerance=0.0,
            score_basis="pooled",
            configuration={
                "diagnostic": True,
                "split_version": eff_split,
                "common": bundle.common.to_dict(),
                "recipe": recipe.to_dict(),
            },
        )
    )
    feature_spec = recipe.feature_spec(bundle.common)

    t0 = time.perf_counter()
    with reserve_cv(store, run_id, source, {}, plan_for_gate) as (reservation, start):
        assert start.recorder is not None
        start.recorder.run(
            "split_no_target_celltype_compound_overlap",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: verify_no_target_pair_overlap(dataset, splits),
        )
        start.recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: check_features_label_independent(dataset, splits, feature_spec),
        )

        oof = np.full((dataset.n_train, dataset.n_genes), np.nan, dtype=np.float64)
        test_preds = np.zeros((dataset.n_test, dataset.n_genes), dtype=np.float64)
        raw_val_blocks: list[np.ndarray] = []
        raw_test_blocks: list[np.ndarray] = []
        fold_scores: list[float] = []

        for fold_idx, (tr_idx_raw, va_idx) in enumerate(splits):
            tr_idx = _select_training_indices(
                dataset, tr_idx_raw, exclude_control=recipe.exclude_control
            )
            tr_ct = [dataset.cell_type[int(i)] for i in tr_idx]
            tr_sm = [dataset.sm_name[int(i)] for i in tr_idx]
            tr_smi = [dataset.smiles[int(i)] for i in tr_idx]
            va_ct = [dataset.cell_type[int(i)] for i in va_idx]
            va_sm = [dataset.sm_name[int(i)] for i in va_idx]
            va_smi = [dataset.smiles[int(i)] for i in va_idx]

            ft = fit_feature_transform(tr_ct, tr_sm, tr_smi, feature_spec)
            x_tr = ft.transform(tr_ct, tr_sm, tr_smi)
            x_va = ft.transform(va_ct, va_sm, va_smi)
            x_te = ft.transform(dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles)

            model = fit_model(
                x_tr,
                dataset.y[tr_idx],
                ft,
                recipe,
                bundle.common,
                seed=bundle.common.seed + fold_idx,
            )
            raw_va = model.predict_raw(x_va)
            raw_te = model.predict_raw(x_te)
            raw_val_blocks.append(raw_va)
            raw_test_blocks.append(raw_te)

            pred_va = model.postprocess(raw_va)
            pred_te = model.postprocess(raw_te)
            oof[va_idx] = pred_va
            test_preds += pred_te / float(len(splits))
            fold_scores.append(mrrmse(dataset.y[va_idx], pred_va))

        expected_raw_cols = raw_val_blocks[0].shape[1]
        raw_concat = np.concatenate([*raw_val_blocks, *raw_test_blocks], axis=0)
        start.recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": dataset.data_hash, "raw_preds": array_sha256(raw_concat)},
            check=lambda: check_finite_before_postprocess(
                [*raw_val_blocks, *raw_test_blocks], expected_cols=expected_raw_cols
            ),
        )

        oof_score = mrrmse(dataset.y[valid_mask], oof[valid_mask])
        elapsed = round(time.perf_counter() - t0, 3)

        record = ExperimentRecord(
            competition_id="096",
            run_id=run_id,
            split_version=eff_split,
            metric=bundle.metric,
            greater_is_better=bundle.higher_is_better,
            data_version="de_train-v1",
            fold_scores=fold_scores,
            oof_score=oof_score,
            model=f"{recipe.model_family}:{recipe.name}",
            seed=bundle.common.seed,
            data_hash=dataset.data_hash,
            split_hash=split_hash,
            code_version=code_version(REPO_ROOT),
            hypothesis=recipe.description,
            changed_one_thing=recipe.description,
            params={
                "recipe": recipe.to_dict(),
                "common": bundle.common.to_dict(),
                "runtime_env": runtime_environment_info(),
            },
            runtime_sec=elapsed,
        )

        def write_outputs(out_dir: Path) -> None:
            np.save(out_dir / "oof.npy", oof)
            np.save(out_dir / "test_pred.npy", test_preds)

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
    dataset = load_dataset(comp_dir / "data")
    splits = build_splits(dataset, bundle.split_version, seed=bundle.common.seed)
    assess = make_assess_oof(dataset, splits)
    store = RunStore(comp_dir)
    selection = select_runs(store, bundle.to_selection_plan(attempt=attempt), assess)
    out = comp_dir / "outputs" / "selection-p4.json" if receipt_path is None else receipt_path
    write_selection(out, selection)
    return selection


def run_export(
    export_id: str,
    receipt_path: Path,
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
) -> Path:
    """選定記録とソース・契約を照合したうえで全量再学習し、export_reload パリティ込みで公開する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    dataset = load_dataset(comp_dir / "data")
    splits = build_splits(dataset, bundle.split_version, seed=bundle.common.seed)
    assess = make_assess_oof(dataset, splits)
    store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)

    # 選定記録を先行照合し勝者レシピを特定（export 入口で記録は自動生成しない）
    receipt_doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner_id = str(receipt_doc["winner"])
    recipe_key = winner_id.split("-", 1)[0]
    if recipe_key not in bundle.recipes:
        raise ValueError(f"勝者 run_id {winner_id!r} に対応するレシピが見つかりません")
    recipe = bundle.recipes[recipe_key]

    source = build_source_spec(
        comp_dir,
        dataset,
        recipe,
        bundle.common,
        split_name=bundle.split_version,
        plan_file=plan_file,
    )
    export_contract = build_export_contract(dataset, recipe)
    feature_spec = recipe.feature_spec(bundle.common)
    all_idx = np.arange(dataset.n_train, dtype=np.int64)
    raw_holder: dict[str, np.ndarray] = {}

    def write_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        tr_idx = _select_training_indices(dataset, all_idx, exclude_control=recipe.exclude_control)
        tr_ct = [dataset.cell_type[int(i)] for i in tr_idx]
        tr_sm = [dataset.sm_name[int(i)] for i in tr_idx]
        tr_smi = [dataset.smiles[int(i)] for i in tr_idx]
        ft = fit_feature_transform(tr_ct, tr_sm, tr_smi, feature_spec)
        x_tr = ft.transform(tr_ct, tr_sm, tr_smi)
        model = fit_model(
            x_tr,
            dataset.y[tr_idx],
            ft,
            recipe,
            bundle.common,
            seed=bundle.common.seed,
        )
        raw_test, final_test = model.predict_from_metadata(
            dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles
        )
        raw_holder["raw_test"] = raw_test
        model.save(out_dir / "model.npz", out_dir / "model_meta.json")
        write_submission(
            out_dir / "submission.csv", dataset.test_id, dataset.gene_names, final_test
        )

    def validate_outputs(out_dir: Path) -> None:
        _ = read_submission_matrix(out_dir / "submission.csv", dataset.test_id, dataset.gene_names)

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        recorder.run(
            "split_no_target_celltype_compound_overlap",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": dataset.data_hash},
            check=lambda: verify_no_target_pair_overlap(dataset, None),
        )
        recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": dataset.data_hash},
            check=lambda: _check_export_features_label_independent(dataset, feature_spec),
        )
        raw_test = raw_holder["raw_test"]
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": dataset.data_hash, "raw_test": array_sha256(raw_test)},
            check=lambda: check_finite_before_postprocess(
                [raw_test], expected_cols=raw_test.shape[1]
            ),
        )
        model_path = out_dir / "model.npz"
        meta_path = out_dir / "model_meta.json"
        sub_path = out_dir / "submission.csv"
        reloaded = FittedModel.load(model_path, meta_path)
        _, reloaded_pred = reloaded.predict_from_metadata(
            dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles
        )
        saved_sub = read_submission_matrix(sub_path, dataset.test_id, dataset.gene_names)
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=reloaded_pred,
            right=saved_sub,
            left_label="reloaded_model",
            right_label="saved_submission",
            atol=1e-9,
            rtol=1e-9,
            subject_paths={
                "model.npz": model_path,
                "model_meta.json": meta_path,
                "submission.csv": sub_path,
            },
        )

    out_dir = publish_export(
        store,
        export_id,
        plan=plan,
        receipt=receipt_path,
        assess=assess,
        source=source,
        write=write_export,
        required_outputs=("model.npz", "model_meta.json", "submission.csv"),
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#096 Quality Gate v3 実験入口")
    parser.add_argument("--recipe", help="実行するレシピ名（例: E00）")
    parser.add_argument("--attempt", default=None, help="再実行時の試行識別子（例: r2）")
    parser.add_argument("--split", default=None, help="検証分割名（既定は計画の主分割）")
    parser.add_argument("--plan", default=DEFAULT_PLAN_NAME, help="選定計画 TOML ファイル名")
    parser.add_argument("--select", action="store_true", help="事前計画の選定を実行して保存")
    parser.add_argument("--export", default=None, help="export run_id（例: F00）")
    parser.add_argument("--receipt", default=None, help="選定記録 JSON パス")
    args = parser.parse_args(argv)

    if args.recipe:
        rec = run_cv_recipe(
            args.recipe,
            plan_file=args.plan,
            attempt=args.attempt,
            split_name=args.split,
        )
        print(
            f"PUBLISHED CV {rec.run_id}: {rec.metric}={rec.oof_score:.6f} "
            f"folds={[round(s, 6) for s in rec.fold_scores]} runtime={rec.runtime_sec}s"
        )
        return 0

    if args.select:
        receipt = Path(args.receipt) if args.receipt else None
        sel = run_selection(plan_file=args.plan, attempt=args.attempt, receipt_path=receipt)
        print(f"SELECTED winner={sel.winner} scores={sel.scores}")
        return 0

    if args.export:
        if not args.receipt:
            raise SystemExit("--export には --receipt の指定が必要です")
        out_dir = run_export(
            args.export, Path(args.receipt), plan_file=args.plan, attempt=args.attempt
        )
        print(f"PUBLISHED EXPORT {args.export}: {out_dir}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
