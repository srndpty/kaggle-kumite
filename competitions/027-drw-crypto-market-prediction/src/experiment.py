"""#027 DRW Crypto の Quality Gate v3 実験入口。

- `--recipe <E00..> [--attempt r2] [--split time-60d-x3-gap3d-v1] [--plan selection.toml]`
- `--select [--plan selection.toml] --receipt outputs/selection-p4.json`
- `--export <F00> --receipt <選定記録> [--plan ...]`

レシピ名と run_id を分ける。run_id は `<レシピ>[G3][-<attempt>]`（G3 は 3 日 embargo の感度分析）。
"""

from __future__ import annotations

import argparse
import json
import re
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from data import (
    N_TEST,
    SUBMISSION_COLUMNS,
    Dataset,
    load_dataset,
    read_submission,
    write_submission,
)
from features import FeatureSpec
from metric import pearson
from models import (
    CommonConfig,
    FittedModel,
    RecipeConfig,
    TrainState,
    fit_model,
    prepare_training,
    validate_lgb_model,
)
from split import DIAGNOSTIC_SPLIT, SPLIT_VERSION, build_splits, verify_time_order_with_embargo

from kumite.checks import check_label_independence
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    ValidatorContract,
)
from kumite.crossfit import Split, split_roles
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, peak_memory_mb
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

COMPETITION_ID = "027"
COMPETITION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = "selection.toml"
DATA_VERSION = "drw-crypto-v1"
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
SOURCE_FILES = (
    "quality-gates.toml",
    "src/data.py",
    "src/experiment.py",
    "src/features.py",
    "src/metric.py",
    "src/models.py",
    "src/split.py",
)
LGB_VALIDATOR_FILES = ("src/data.py", "src/features.py", "src/models.py")


# --- 計画 ---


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
        return SelectionPlan(
            candidates=tuple(format_run_id(c, attempt) for c in self.candidates),
            tolerance=self.tolerance,
            score_basis="mean_fold" if self.score_basis == "mean_fold" else "pooled",
            configuration={
                "plan_file": self.plan_file,
                "attempt": attempt,
                "split_version": self.split_version,
                "metric": self.metric,
                "higher_is_better": self.higher_is_better,
                "common": self.common.to_dict(),
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )


def _recipe(name: str, item: dict[str, Any]) -> RecipeConfig:
    drift = item.get("drift_threshold")
    clip = item.get("clip_quantile")
    half_life = item.get("half_life_days")
    cluster = item.get("cluster_threshold")
    alpha = item.get("ridge_alpha_rel")
    return RecipeConfig(
        name=name,
        description=str(item["description"]),
        changed_one_thing=str(item["changed_one_thing"]),
        features=FeatureSpec(
            drift_threshold=None if drift is None else float(drift),
            add_market_features=bool(item.get("add_market_features", False)),
            cluster_threshold=None if cluster is None else float(cluster),
            standardize=bool(item.get("standardize", False)),
        ),
        clip_quantile=None if clip is None else float(clip),
        half_life_days=None if half_life is None else float(half_life),
        lgb_overrides=dict(item.get("lgb_overrides", {})),
        model_kind=str(item.get("model_kind", "lgb")),
        n_subsets=int(item.get("n_subsets", 1)),
        ridge_alpha_rel=None if alpha is None else float(alpha),
        loss_corr_weight=float(item.get("loss_corr_weight", 0.0)),
    )


def load_plan(comp_dir: Path = COMPETITION_DIR, plan_file: str = DEFAULT_PLAN) -> PlanBundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    common_raw = raw["common"]
    common = CommonConfig(
        seed=int(common_raw["seed"]),
        lgb_params=dict(common_raw["lgb_params"]),
        full_refit_rule=str(common_raw["full_refit_rule"]),
        mlp_params=dict(common_raw.get("mlp_params", {})),
    )
    recipes = {str(k): _recipe(str(k), v) for k, v in raw["recipes"].items()}
    candidates = tuple(str(c) for c in raw["candidates"])
    missing = [c for c in candidates if c not in recipes]
    if missing:
        raise ValueError(f"候補 {missing} のレシピが計画にありません")
    return PlanBundle(
        plan_file=plan_file,
        split_version=str(raw["split_version"]),
        metric=str(raw["metric"]),
        higher_is_better=bool(raw["higher_is_better"]),
        score_basis=str(raw["score_basis"]),
        tolerance=float(raw["tolerance"]),
        candidates=candidates,
        common=common,
        recipes=recipes,
    )


def format_run_id(
    recipe: str, attempt: str | None = None, *, split_version: str = SPLIT_VERSION
) -> str:
    base = f"{recipe}G3" if split_version == DIAGNOSTIC_SPLIT else recipe
    if attempt is None:
        return base
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"attempt は英数字と _ のみ: {attempt!r}")
    return f"{base}-{attempt}"


def recipe_of(run_id: str, bundle: PlanBundle) -> RecipeConfig:
    base = run_id.split("-", 1)[0]
    base = base[:-2] if base.endswith("G3") else base
    if base not in bundle.recipes:
        raise KeyError(f"run_id {run_id!r} のレシピが計画 {bundle.plan_file} にありません")
    return bundle.recipes[base]


def effective_lgb_params(recipe: RecipeConfig, common: CommonConfig) -> dict[str, Any]:
    return {**common.lgb_params, **recipe.lgb_overrides}


def build_source_spec(
    dataset: Dataset, recipe: RecipeConfig, bundle: PlanBundle, split_version: str
) -> SourceSpec:
    files = sorted({*SOURCE_FILES, bundle.plan_file})
    training: dict[str, object] = {
        "recipe": recipe.to_dict(),
        "common": bundle.common.to_dict(),
        "effective_lgb_params": dict(sorted(effective_lgb_params(recipe, bundle.common).items())),
        "split_version": split_version,
        "file_hashes": dataset.file_hashes,
    }
    return SourceSpec(
        root=COMPETITION_DIR,
        files=tuple(files),
        settings={"recipe": recipe.name, "split_version": split_version, "plan": bundle.plan_file},
        import_roots=("src",),
        execution=ExecutionContract(data_hash=dataset.data_hash, training=training),
    )


# --- 契約 ---


def build_cv_contract(n_train: int) -> ArtifactContract:
    return ArtifactContract(
        rules={
            "oof.npy": ArraySchema(shape=(n_train,), dtype="float64", finite="masked"),
            "test_pred.npy": ArraySchema(shape=(N_TEST,), dtype="float64", finite="all"),
            "fold_states.json": JsonSchema(required_keys=("folds",), root_type="object"),
        },
        allow_extra=False,
    )


def build_export_contract(dataset: Dataset, num_trees: int) -> ArtifactContract:
    validator = ValidatorContract(
        validator_id="drw027_lgb_v1",
        source=SourceSpec(
            root=COMPETITION_DIR,
            files=LGB_VALIDATOR_FILES,
            settings={"validator": "drw027_lgb_v1"},
            import_roots=("src",),
        ),
        validate=validate_lgb_model,
        settings={"num_trees": num_trees},
    )
    return ArtifactContract(
        rules={
            "model.txt": validator,
            "model_meta.json": JsonSchema(
                required_keys=("preprocessor", "feature_names", "num_trees", "model_sha256"),
                allowed_keys=("preprocessor", "feature_names", "num_trees", "model_sha256"),
            ),
            "submission.csv": TableSchema(
                columns=SUBMISSION_COLUMNS,
                id_column="ID",
                unique_id=True,
                expected_ids=[str(int(i)) for i in dataset.test_ids],
                expected_rows=N_TEST,
                non_null_columns=SUBMISSION_COLUMNS,
                finite_numeric_columns=("prediction",),
            ),
        },
        roles={"model.txt": "model", "model_meta.json": "model", "submission.csv": "submission"},
        allow_extra=False,
    )


def make_assess(dataset: Dataset, splits: Sequence[Split]) -> AssessOOF:
    return dense_oof(
        dataset.y,
        splits,
        pearson,
        expected_shape=(len(dataset.y),),
        data_hash=dataset.data_hash,
        expected_dtype="float64",
    )


# --- 不変条件 ---


def _perturbed_labels(y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    out = y.copy()
    out[rows] = out[rows] + 100.0 + np.abs(out[rows])
    return out


def check_features_label_independent(
    dataset: Dataset, splits: Sequence[Split], recipe: RecipeConfig
) -> dict[str, object]:
    """label を変えても、各 fold の学習行・検証行・test の特徴量が 1 ビットも変わらないこと。"""
    all_rows = np.arange(len(dataset.y))

    def build(y: np.ndarray) -> list[np.ndarray]:
        outputs: list[np.ndarray] = []
        for tr, va in splits:
            pre, x_fit, _, _, _ = prepare_training(
                dataset.x[tr], y[tr], dataset.time.iloc[tr], recipe
            )
            outputs += [x_fit, pre.transform(dataset.x[va]), pre.transform(dataset.x_test)]
        return outputs

    check_label_independence(build, dataset.y, _perturbed_labels(dataset.y, all_rows), atol=0.0)
    return {"checked_folds": len(splits), "features": recipe.features.to_dict()}


def fold_train_state(
    dataset: Dataset, x: np.ndarray, y: np.ndarray, tr: np.ndarray, recipe: RecipeConfig
) -> dict[str, object]:
    _, x_fit, _, _, state = prepare_training(x[tr], y[tr], dataset.time.iloc[tr], recipe)
    return {**state.to_dict(), "x_fit_sha": array_sha256(x_fit)}


def check_train_state_validation_independent(
    dataset: Dataset, splits: Sequence[Split], recipe: RecipeConfig
) -> dict[str, object]:
    """fold ごとに、学習行以外（その fold の検証窓・embargo・より後の期間）の特徴量と label を壊しても、
    学習側の状態（残す列・ドリフト判定・クリップ境界・重み・学習ラベル・学習行の特徴行列）が
    変わらないこと。検証データを前処理の fit に使うリークを検出する。

    expanding window なので、ある fold の学習行には前の fold の検証窓が含まれる。壊すのは、
    その fold の学習行に入らない行だけにする。
    """
    rng = np.random.default_rng(0)
    states: list[dict[str, object]] = []
    for k, (tr, va) in enumerate(splits):
        outside = np.setdiff1d(np.arange(len(dataset.y)), tr)
        if not np.isin(va, outside).all():
            raise ValueError(f"fold {k}: 検証行が学習行に含まれています")
        base = fold_train_state(dataset, dataset.x, dataset.y, tr, recipe)
        x_bad = dataset.x.copy()
        x_bad[outside] = rng.normal(50.0, 10.0, size=(len(outside), x_bad.shape[1])).astype(
            np.float32
        )
        bad = fold_train_state(dataset, x_bad, _perturbed_labels(dataset.y, outside), tr, recipe)
        if bad != base:
            raise ValueError(f"fold {k}: 学習行以外を変えると学習側の状態が変わります")
        states.append({"fold": k, "perturbed_rows": len(outside), **base})
    return {"checked_folds": len(splits), "states": states}


def _check_export_label_independent(dataset: Dataset, recipe: RecipeConfig) -> dict[str, object]:
    all_rows = np.arange(len(dataset.y))

    def build(y: np.ndarray) -> list[np.ndarray]:
        pre, x_fit, _, _, _ = prepare_training(dataset.x, y, dataset.time, recipe)
        return [x_fit, pre.transform(dataset.x_test)]

    check_label_independence(build, dataset.y, _perturbed_labels(dataset.y, all_rows), atol=0.0)
    return {"scope": "export", "features": recipe.features.to_dict()}


def full_training_inputs(dataset: Dataset) -> tuple[np.ndarray, np.ndarray, Any]:
    """全量学習（export）に渡す入力。train の全行だけを使い、test は含めない。"""
    return dataset.x, dataset.y, dataset.time


def _check_export_state_test_independent(
    dataset: Dataset, recipe: RecipeConfig
) -> dict[str, object]:
    """export の学習入口と同じ関数で、test の特徴量を壊しても学習側の状態が変わらないこと。"""

    def state_of(ds: Dataset) -> dict[str, object]:
        _, x_fit, _, _, state = prepare_training(*full_training_inputs(ds), recipe)
        return {**state.to_dict(), "x_fit_sha": array_sha256(x_fit)}

    base = state_of(dataset)
    broken = replace(dataset, x_test=np.full_like(dataset.x_test, 7.0))
    if state_of(broken) != base:
        raise ValueError("test の特徴量を変えると全量学習の状態が変わります")
    return {"scope": "export", "state": base}


# --- CV ---


def run_cv(
    recipe_name: str,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    split_version: str | None = None,
    dataset: Dataset | None = None,
) -> ExperimentRecord:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    if recipe_name not in bundle.recipes:
        raise KeyError(f"未定義のレシピ: {recipe_name!r}")
    recipe = bundle.recipes[recipe_name]
    split_name = bundle.split_version if split_version is None else split_version
    run_id = format_run_id(recipe_name, attempt, split_version=split_name)

    data = load_dataset() if dataset is None else dataset
    splits = build_splits(data.time, split_name)
    roles = split_roles(len(data.y), splits)
    split_hash = array_sha256(roles)
    valid_mask = (roles == 2).any(axis=0)
    assess = make_assess(data, splits)
    contract = build_cv_contract(len(data.y))
    store = RunStore(COMPETITION_DIR)
    source = build_source_spec(data, recipe, bundle, split_name)
    if split_name == bundle.split_version:
        plan = bundle.to_selection_plan(attempt)
    else:
        plan = SelectionPlan(
            candidates=(run_id,),
            tolerance=0.0,
            score_basis="mean_fold",
            configuration={
                "diagnostic": True,
                "split_version": split_name,
                "common": bundle.common.to_dict(),
                "recipe": recipe.to_dict(),
            },
        )

    t0 = time.perf_counter()
    with reserve_cv(store, run_id, source, {}, plan) as (reservation, start):
        assert start.recorder is not None
        recorder = start.recorder
        hashes = {"data_hash": data.data_hash, "split_hash": split_hash}
        recorder.run(
            "split_time_order_with_embargo",
            kind="invariant",
            boundary="prepare",
            subject_hashes=hashes,
            check=lambda: verify_time_order_with_embargo(data.time, splits, split_name),
        )
        recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes=hashes,
            check=lambda: check_features_label_independent(data, splits, recipe),
        )
        recorder.run(
            "train_state_validation_independence",
            kind="invariant",
            boundary="prepare",
            subject_hashes=hashes,
            check=lambda: check_train_state_validation_independent(data, splits, recipe),
        )

        oof = np.full(len(data.y), np.nan, dtype=np.float64)
        test_pred = np.zeros(N_TEST, dtype=np.float64)
        fold_scores: list[float] = []
        fold_states: list[dict[str, object]] = []
        for k, (tr, va) in enumerate(splits):
            model, state = fit_model(
                data.x[tr],
                data.y[tr],
                data.time.iloc[tr],
                recipe,
                bundle.common,
                bundle.common.seed + k,
            )
            pred_va = model.predict(data.x[va])
            pred_te = model.predict(data.x_test)
            for pred, n in ((pred_va, len(va)), (pred_te, N_TEST)):
                if pred.shape != (n,) or not np.isfinite(pred).all():
                    raise ValueError(f"fold {k}: 予測の形状または有限性が不正です")
            oof[va] = pred_va
            test_pred += pred_te / len(splits)
            score = pearson(data.y[va], pred_va)
            fold_scores.append(score)
            fold_states.append({"fold": k, "score": score, **_state_summary(state)})
            print(
                f"[{run_id}] fold {k}: pearson={score:.5f} features={len(model.preprocessor.names)}"
            )

        oof_score = pearson(data.y[valid_mask], oof[valid_mask])
        record = ExperimentRecord(
            competition_id=COMPETITION_ID,
            run_id=run_id,
            metric=bundle.metric,
            greater_is_better=bundle.higher_is_better,
            data_version=DATA_VERSION,
            data_hash=data.data_hash,
            split_version=split_name,
            split_hash=split_hash,
            seed=bundle.common.seed,
            hypothesis=recipe.description,
            changed_one_thing=recipe.changed_one_thing,
            model={"lgb": "lightgbm", "ridge": "ridge", "mlp": "mlp"}[recipe.model_kind],
            params={
                "recipe": recipe.to_dict(),
                "effective_lgb_params": effective_lgb_params(recipe, bundle.common),
                "plan": bundle.plan_file,
                "mean_fold": float(np.mean(fold_scores)),
            },
            fold_scores=fold_scores,
            oof_score=oof_score,
            runtime_sec=round(time.perf_counter() - t0, 3),
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(REPO_ROOT),
        )

        def write(out_dir: Path) -> None:
            np.save(out_dir / "oof.npy", oof)
            np.save(out_dir / "test_pred.npy", test_pred)
            (out_dir / "fold_states.json").write_text(
                json.dumps({"folds": fold_states}, ensure_ascii=False, indent=1), encoding="utf-8"
            )

        publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=contract,
            valid_masks={"oof.npy": valid_mask},
        )

    verify_cv_run(
        store,
        run_id,
        assess=assess,
        artifact_contract=contract,
        valid_masks={"oof.npy": valid_mask},
        require_level="semantic_reverified",
    )
    return store.record(run_id)


def _state_summary(state: TrainState) -> dict[str, object]:
    pre = state.preprocessor
    return {
        "n_kept": len(pre["keep"]),  # type: ignore[arg-type]
        "duplicated": pre["duplicated"],
        "drifted": pre["drifted"],
        "clip_bounds": None if state.clip_bounds is None else list(state.clip_bounds),
        "weights_sha": state.weights_sha,
    }


# --- 選定と export ---


def run_selection(
    receipt_path: Path, *, plan_file: str = DEFAULT_PLAN, attempt: str | None = None
) -> Selection:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset()
    splits = build_splits(data.time, bundle.split_version)
    assess = make_assess(data, splits)
    selection = select_runs(RunStore(COMPETITION_DIR), bundle.to_selection_plan(attempt), assess)
    write_selection(receipt_path, selection)
    return selection


def run_export(
    export_id: str, receipt_path: Path, *, plan_file: str = DEFAULT_PLAN, attempt: str | None = None
) -> Path:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset()
    splits = build_splits(data.time, bundle.split_version)
    assess = make_assess(data, splits)
    store = RunStore(COMPETITION_DIR)
    plan = bundle.to_selection_plan(attempt)
    winner = str(json.loads(receipt_path.read_text(encoding="utf-8"))["winner"])
    recipe = recipe_of(winner, bundle)
    params = effective_lgb_params(recipe, bundle.common)
    source = build_source_spec(data, recipe, bundle, bundle.split_version)
    contract = build_export_contract(data, int(params["num_boost_round"]))

    def write(out_dir: Path, _winner: ExperimentRecord) -> None:
        x_all, y_all, time_all = full_training_inputs(data)
        model, _ = fit_model(x_all, y_all, time_all, recipe, bundle.common, bundle.common.seed)
        if not isinstance(model, FittedModel):
            raise TypeError(f"export は単一の LightGBM だけに対応しています: {recipe.name}")
        model.save(out_dir / "model.txt", out_dir / "model_meta.json")
        write_submission(out_dir / "submission.csv", data.test_ids, model.predict(data.x_test))

    def validate_outputs(out_dir: Path) -> None:
        read_submission(out_dir / "submission.csv", data.test_ids)

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        hashes = {"data_hash": data.data_hash}
        recorder.run(
            "split_time_order_with_embargo",
            kind="invariant",
            boundary="prepare",
            subject_hashes=hashes,
            check=lambda: verify_time_order_with_embargo(data.time, splits, bundle.split_version),
        )
        recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes=hashes,
            check=lambda: _check_export_label_independent(data, recipe),
        )
        recorder.run(
            "train_state_validation_independence",
            kind="invariant",
            boundary="prepare",
            subject_hashes=hashes,
            check=lambda: _check_export_state_test_independent(data, recipe),
        )
        model_path, meta_path, sub_path = (
            out_dir / "model.txt",
            out_dir / "model_meta.json",
            out_dir / "submission.csv",
        )
        reloaded = FittedModel.load(model_path, meta_path).predict(data.x_test)
        saved = read_submission(sub_path, data.test_ids)
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=reloaded,
            right=saved,
            left_label="reloaded_model",
            right_label="saved_submission",
            atol=0.0,
            rtol=0.0,
            subject_paths={
                "model.txt": model_path,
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
        write=write,
        required_outputs=("model.txt", "model_meta.json", "submission.csv"),
        validate_outputs=validate_outputs,
        check_outputs=check_outputs,
        artifact_contract=contract,
    )
    verify_export(
        RunStore(COMPETITION_DIR / "outputs" / "exports"),
        export_id,
        artifact_contract=contract,
        require_level="semantic_reverified",
    )
    return out_dir


def write_cv_submission(run_id: str, out_path: Path) -> np.ndarray:
    """公開済み CV run の test 予測（fold モデルの平均）から提出 CSV を作る（P3 の初回 Late 用）。"""
    data = load_dataset()
    store = RunStore(COMPETITION_DIR)
    if store.record(run_id).data_hash != data.data_hash:
        raise ValueError(f"{run_id}: data_hash が一致しません")
    pred = store.load_array(run_id, "test_pred.npy")
    write_submission(out_path, data.test_ids, pred)
    return read_submission(out_path, data.test_ids)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#027 Quality Gate v3 実験入口")
    parser.add_argument("--recipe", nargs="+", help="実行するレシピ名（複数可）")
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--export", default=None)
    parser.add_argument("--receipt", default=None)
    parser.add_argument("--submission-from-cv", nargs=2, metavar=("RUN_ID", "OUT"))
    args = parser.parse_args(argv)

    if args.submission_from_cv:
        run_id, out = args.submission_from_cv
        pred = write_cv_submission(run_id, Path(out))
        print(f"WROTE {out}: rows={len(pred)} std={pred.std():.6f}")
        return 0

    if args.recipe:
        data = load_dataset()
        for name in args.recipe:
            rec = run_cv(
                name,
                plan_file=args.plan,
                attempt=args.attempt,
                split_version=args.split,
                dataset=data,
            )
            print(
                f"PUBLISHED {rec.run_id}: mean_fold={np.mean(rec.fold_scores):.5f} "
                f"pooled={rec.oof_score:.5f} folds={[round(s, 5) for s in rec.fold_scores]}"
            )
        return 0
    if args.select:
        if not args.receipt:
            raise SystemExit("--select には --receipt が必要です")
        sel = run_selection(Path(args.receipt), plan_file=args.plan, attempt=args.attempt)
        print(f"SELECTED winner={sel.winner} scores={sel.scores}")
        return 0
    if args.export:
        if not args.receipt:
            raise SystemExit("--export には --receipt が必要です")
        out = run_export(args.export, Path(args.receipt), plan_file=args.plan, attempt=args.attempt)
        print(f"PUBLISHED EXPORT {args.export}: {out}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
