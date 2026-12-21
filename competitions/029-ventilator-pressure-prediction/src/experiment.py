"""#029 Ventilator の Quality Gate v3 実験入口。

- `--recipe <E00..> [--attempt r2] [--plan selection.toml]`
- `--select --receipt outputs/selection-p4.json [--plan ...]`
- `--export <F00> --receipt <選定記録> [--plan ...]`
- `--submission-from-cv <run_id> <出力 CSV>`（P3 の初回 Late 用。公開済み run の test 予測から作る）

レシピ名と run_id を分ける。run_id は `<レシピ>[-<attempt>]`。

CV の契約（P3 で固定。README の P2・P3）:
- 主指標は pooled OOF masked MAE（全採点時刻を等しく重み付け）。fold ごとの値は安定性の確認用
- 反復回数は内側 holdout の採点時刻 MAE で選ぶ（全レシピ共通）。外側検証 breath は採点だけに使う
- test の予測は 5 fold モデルの生予測の平均。後処理（格子への丸め）は平均の後に 1 回だけ行う
- export は選定 run の fold モデルを（ハッシュを照合して）読み込み、同じ規則で test を予測する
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
    STEPS,
    SUBMISSION_COLUMNS,
    Dataset,
    load_dataset,
    read_submission,
    write_submission,
)
from features import build_features
from metric import pooled_mae, scored_target
from models import (
    CommonConfig,
    LgbFold,
    RecipeConfig,
    RnnFold,
    describe_fold,
    dumps,
    fit_lgb,
    fit_rnn,
    load_fold_model,
    model_file_name,
    validate_model_file,
)
from pipeline import (
    check_feature_breath_locality,
    check_feature_label_independent,
    check_train_state_validation_independent,
    perturb_all_fields,
    prepare_fold,
    subset,
)
from postprocess import PressureGrid, check_raw_predictions, postprocess_predictions
from split import SPLIT_VERSION, build_splits, verify_breath_group_split

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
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

COMPETITION_ID = "029"
# CODE_DIR は検証器などの関数の定義元。COMPETITION_DIR は計画・実験ログ・成果物の置き場とソースの根。
# 本番では同じディレクトリ（テストでは COMPETITION_DIR だけを一時ディレクトリに差し替える）。
CODE_DIR = Path(__file__).resolve().parents[1]
COMPETITION_DIR = CODE_DIR
DEFAULT_PLAN = "selection.toml"
DATA_VERSION = "ventilator-v1"
METRIC = "masked_mae"
N_FOLDS = 5
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
SOURCE_FILES = (
    "quality-gates.toml",
    "src/data.py",
    "src/experiment.py",
    "src/features.py",
    "src/metric.py",
    "src/models.py",
    "src/pipeline.py",
    "src/postprocess.py",
    "src/split.py",
)
RAW_ARTIFACTS = ("oof_raw.npy", "test_raw.npy")


# --- 計画 ---


@dataclass(frozen=True)
class PlanBundle:
    plan_file: str
    split_version: str
    tolerance: float
    candidates: tuple[str, ...]
    common: CommonConfig
    recipes: dict[str, RecipeConfig]

    def to_selection_plan(self, attempt: str | None = None) -> SelectionPlan:
        return SelectionPlan(
            candidates=tuple(format_run_id(c, attempt) for c in self.candidates),
            tolerance=self.tolerance,
            score_basis="pooled",
            configuration={
                "plan_file": self.plan_file,
                "attempt": attempt,
                "split_version": self.split_version,
                "metric": METRIC,
                "higher_is_better": False,
                "common": self.common.to_dict(),
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )


RECIPE_KEYS = frozenset(
    {
        "description",
        "changed_one_thing",
        "model_kind",
        "train_rows",
        "loss",
        "postprocess",
        "parent_rule",
        "rc_onehot",
        "mixup_prob",
        "aux_diff",
        "lgb_overrides",
        "rnn_overrides",
    }
)


def _recipe(name: str, item: dict[str, Any]) -> RecipeConfig:
    unknown = sorted(set(item) - RECIPE_KEYS)
    if unknown:
        raise ValueError(f"レシピ {name} に未知のキーがあります: {unknown}")
    return RecipeConfig(
        name=name,
        description=str(item["description"]),
        changed_one_thing=str(item["changed_one_thing"]),
        model_kind=str(item["model_kind"]),
        train_rows=str(item.get("train_rows", "all")),
        loss=str(item.get("loss", "l1")),
        postprocess=str(item.get("postprocess", "none")),
        parent_rule=str(item.get("parent_rule", "")),
        rc_onehot=bool(item.get("rc_onehot", False)),
        mixup_prob=float(item.get("mixup_prob", 0.0)),
        aux_diff=int(item.get("aux_diff", 0)),
        lgb_overrides=dict(item.get("lgb_overrides", {})),
        rnn_overrides=dict(item.get("rnn_overrides", {})),
    )


def load_plan(comp_dir: Path = COMPETITION_DIR, plan_file: str = DEFAULT_PLAN) -> PlanBundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    if raw["split_version"] != SPLIT_VERSION or raw["metric"] != METRIC:
        raise ValueError("計画の split_version / metric がコードと一致しません")
    if raw["score_basis"] != "pooled" or bool(raw["higher_is_better"]):
        raise ValueError("このコンペの選定は pooled の MAE（小さいほど良い）に固定しています")
    c = raw["common"]
    common = CommonConfig(
        seed=int(c["seed"]),
        fit_rule=str(c["fit_rule"]),
        lgb_params=dict(c["lgb_params"]),
        rnn_params=dict(c["rnn_params"]),
    )
    recipes = {str(k): _recipe(str(k), v) for k, v in raw["recipes"].items()}
    candidates = tuple(str(x) for x in raw["candidates"])
    missing = [x for x in candidates if x not in recipes]
    if missing:
        raise ValueError(f"候補 {missing} のレシピが計画にありません")
    return PlanBundle(
        plan_file=plan_file,
        split_version=str(raw["split_version"]),
        tolerance=float(raw["tolerance"]),
        candidates=candidates,
        common=common,
        recipes=recipes,
    )


def format_run_id(recipe: str, attempt: str | None = None) -> str:
    if attempt is None:
        return recipe
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"attempt は英数字と _ のみ: {attempt!r}")
    return f"{recipe}-{attempt}"


def recipe_of(run_id: str, bundle: PlanBundle) -> RecipeConfig:
    base = run_id.split("-", 1)[0]
    if base not in bundle.recipes:
        raise KeyError(f"run_id {run_id!r} のレシピが計画 {bundle.plan_file} にありません")
    return bundle.recipes[base]


def attempt_of(run_id: str) -> str | None:
    parts = run_id.split("-", 1)
    return parts[1] if len(parts) == 2 else None


def resolve_parent(
    recipe: RecipeConfig, bundle: PlanBundle, attempt: str | None, store: RunStore
) -> str:
    """snap レシピの親 run を、学習前に計画へ書いた規則で決める。

    規則 `best_pooled:<レシピ,...>`: 列挙したレシピの公開済み run（同じ attempt）のうち、
    pooled OOF MAE が最小のもの（同点なら列挙順で先のもの）。
    """
    kind, _, names = recipe.parent_rule.partition(":")
    if kind != "best_pooled" or not names:
        raise ValueError(f"{recipe.name}: 未知の parent_rule {recipe.parent_rule!r}")
    best: tuple[float, str] | None = None
    for name in names.split(","):
        if bundle.recipes[name].model_kind == "snap":
            raise ValueError("snap レシピを親にはできません")
        run_id = format_run_id(name, attempt)
        score = float(store.record(run_id).oof_score)
        if best is None or score < best[0]:
            best = (score, run_id)
    assert best is not None
    return best[1]


def build_source_spec(
    dataset: Dataset,
    recipe: RecipeConfig,
    bundle: PlanBundle,
    parent: str | None = None,
) -> SourceSpec:
    training: dict[str, object] = {
        "recipe": recipe.to_dict(),
        "common": bundle.common.to_dict(),
        "split_version": bundle.split_version,
        "file_hashes": dataset.file_hashes,
        "parent": parent,
    }
    return SourceSpec(
        root=COMPETITION_DIR,
        files=tuple(sorted({*SOURCE_FILES, bundle.plan_file})),
        settings={"recipe": recipe.name, "plan": bundle.plan_file, "parent": parent or ""},
        import_roots=("src",),
        execution=ExecutionContract(data_hash=dataset.data_hash, training=training),
    )


# --- 契約 ---


MODEL_VALIDATOR_FILES = ("src/data.py", "src/features.py", "src/models.py")


def model_validator(kind: str, rc_onehot: bool) -> ValidatorContract:
    """fold モデルの検証器。特徴量の数は settings から決める（P4 の run は R・C が数値の 19 列）。"""
    settings: dict[str, object] = {"kind": kind}
    if rc_onehot:
        settings["rc_onehot"] = True
    return ValidatorContract(
        validator_id=f"vent029_{kind}_fold_v1",
        source=SourceSpec(
            root=CODE_DIR,
            files=MODEL_VALIDATOR_FILES,
            settings={"validator": f"vent029_{kind}_fold_v1"},
            import_roots=("src",),
        ),
        validate=validate_model_file,
        settings=settings,
    )


def model_rules(kind: str, rc_onehot: bool) -> dict[str, Any]:
    validator = model_validator(kind, rc_onehot)
    return {model_file_name(kind, k): validator for k in range(N_FOLDS)}


def cv_contract(n_train: int, n_test: int, recipe: RecipeConfig) -> ArtifactContract:
    """CV run の成果物。学習した run は fold モデルも持つ（export がハッシュを照合して読み込む）。"""
    rules: dict[str, Any] = {
        "oof.npy": ArraySchema(shape=(n_train, STEPS), dtype="float64", finite="all"),
        "test_pred.npy": ArraySchema(shape=(n_test, STEPS), dtype="float64", finite="all"),
        "oof_raw.npy": ArraySchema(shape=(n_train, STEPS), dtype="float64", finite="all"),
        "test_raw.npy": ArraySchema(shape=(n_test, STEPS), dtype="float64", finite="all"),
        "fold_states.json": JsonSchema(required_keys=("folds", "postprocess"), root_type="object"),
    }
    if recipe.model_kind != "snap":
        rules.update(model_rules(recipe.model_kind, recipe.rc_onehot))
    return ArtifactContract(rules=rules, allow_extra=False)


def make_assess(dataset: Dataset, splits: Sequence[Split]) -> AssessOOF:
    return dense_oof(
        scored_target(dataset.pressure, dataset.train.u_out),
        splits,
        pooled_mae,
        expected_shape=dataset.pressure.shape,
        data_hash=dataset.data_hash,
        expected_dtype="float64",
    )


def record_invariants(
    recorder: CheckRecorder,
    data: Dataset,
    splits: Sequence[Split],
    hashes: dict[str, str],
    *,
    rc_onehot: bool,
    export: bool = False,
) -> None:
    """不変条件を、学習に使う分割・特徴量の入口そのものに対して検査する。

    export では、train_state_validation_independence に「全量の状態が test の入力に依存しない」
    検査（`check_export_state_test_independent`）を加える。
    """

    def train_state() -> dict[str, object]:
        result: dict[str, object] = {
            "cv": check_train_state_validation_independent(b, p, splits, rc_onehot)
        }
        if export:
            result["export"] = check_export_state_test_independent(data)
        return result

    b, p = data.train, data.pressure
    recorder.run(
        "split_breath_group_disjoint",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=lambda: verify_breath_group_split(b, list(splits)),
    )
    recorder.run(
        "feature_label_independence",
        kind="invariant",
        boundary="feature_build",
        subject_hashes=hashes,
        check=lambda: check_feature_label_independent(
            b, p, splits, test=data.test, rc_onehot=rc_onehot
        ),
    )
    recorder.run(
        "feature_breath_locality",
        kind="invariant",
        boundary="feature_build",
        subject_hashes=hashes,
        check=lambda: {
            "train": check_feature_breath_locality(b, rc_onehot=rc_onehot),
            "test": check_feature_breath_locality(data.test, rc_onehot=rc_onehot),
        },
    )
    recorder.run(
        "train_state_validation_independence",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=train_state,
    )


def record_raw_check(
    recorder: CheckRecorder,
    data: Dataset,
    oof_raw: np.ndarray,
    test_raw: np.ndarray,
    hashes: dict[str, str],
) -> None:
    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={
            **hashes,
            "oof_raw": array_sha256(oof_raw),
            "test_raw": array_sha256(test_raw),
        },
        check=lambda: {
            "oof": check_raw_predictions(oof_raw, data.train.u_out),
            "test": check_raw_predictions(test_raw, data.test.u_out),
        },
    )


# --- 学習 ---


def train_folds(
    data: Dataset,
    splits: Sequence[Split],
    recipe: RecipeConfig,
    common: CommonConfig,
    run_id: str,
) -> tuple[np.ndarray, np.ndarray, list[LgbFold | RnnFold], list[dict[str, object]]]:
    """fold ごとに prepare_fold の学習入力だけで学習し、検証 breath と test の生予測を返す。"""
    b, p = data.train, data.pressure
    x_test = build_features(data.test, recipe.rc_onehot)
    oof_raw = np.full(p.shape, np.nan)
    test_raw = np.zeros((len(data.test.breath_id), STEPS))
    models: list[LgbFold | RnnFold] = []
    states: list[dict[str, object]] = []
    for k, (tr, va) in enumerate(splits):
        t0 = time.perf_counter()
        inputs = prepare_fold(b, p, tr, recipe.rc_onehot)
        u_fit, u_stop = b.u_out[inputs.fit_idx], b.u_out[inputs.stop_idx]
        seed = common.seed + k
        model: LgbFold | RnnFold
        if recipe.model_kind == "lgb":
            model = fit_lgb(
                inputs.x_fit, inputs.y_fit, u_fit, inputs.x_stop, inputs.y_stop, u_stop,
                recipe, common, seed,
            )  # fmt: skip
        else:
            model = fit_rnn(
                inputs.x_fit, inputs.y_fit, u_fit, inputs.x_stop, inputs.y_stop, u_stop,
                inputs.standardizer, recipe, common, seed, log_prefix=f"[{run_id} f{k}]",
            )  # fmt: skip
        oof_raw[va] = model.predict(build_features(subset(b, va), recipe.rc_onehot))
        test_raw += model.predict(x_test) / len(splits)
        fold_mae = pooled_mae(scored_target(p[va], b.u_out[va]), oof_raw[va])
        states.append(
            {
                "fold": k,
                "mae": fold_mae,
                "train_state": inputs.state(),
                "model": describe_fold(model),
                "seconds": round(time.perf_counter() - t0, 1),
            }
        )
        models.append(model)
        print(f"[{run_id}] fold {k}: mae={fold_mae:.5f} ({states[-1]['seconds']}s)")
    return oof_raw, test_raw, models, states


def apply_postprocess(
    data: Dataset,
    splits: Sequence[Split],
    oof_raw: np.ndarray,
    test_raw: np.ndarray,
    postprocess: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """後処理（`postprocess_predictions`。export と同じ関数）。

    OOF は fold の学習 breath の格子、test は train 全 breath の格子を使う。test は fold 平均の
    生予測に 1 回だけ適用する。
    """
    if postprocess == "none":
        return oof_raw.copy(), test_raw.copy(), {"postprocess": "none"}
    b, p = data.train, data.pressure
    oof = np.full_like(oof_raw, np.nan)
    folds: list[dict[str, object]] = []
    for k, (tr, va) in enumerate(splits):
        grid = PressureGrid.fit(p[tr])
        raw = oof_raw[va]
        y = scored_target(p[va], b.u_out[va])
        oof[va], info = postprocess_predictions(raw, b.u_in[va], b.u_out[va], grid, postprocess)
        folds.append(
            {
                "fold": k,
                "grid": grid.to_dict(),
                **info,
                "mae_raw": pooled_mae(y, raw),
                "mae_clip_only": pooled_mae(y, grid.clip(raw)),
                "mae_round_only": pooled_mae(y, grid.round_only(raw)),
                "mae_snap": pooled_mae(y, grid.snap(raw)),
                "mae_final": pooled_mae(y, oof[va]),
            }
        )
    full_grid = PressureGrid.fit(p)
    test_pred, test_info = postprocess_predictions(
        test_raw, data.test.u_in, data.test.u_out, full_grid, postprocess
    )
    summary: dict[str, object] = {
        "postprocess": postprocess,
        "order": "fold 平均の生予測に 1 回だけ適用する（丸めてから平均しない）",
        "test_grid": full_grid.to_dict(),
        "test": test_info,
        "folds": folds,
    }
    return oof, test_pred, summary


# --- CV ---


def run_cv(
    recipe_name: str,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    dataset: Dataset | None = None,
) -> ExperimentRecord:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    recipe = bundle.recipes[recipe_name]
    run_id = format_run_id(recipe_name, attempt)
    data = load_dataset() if dataset is None else dataset
    splits = build_splits(data.train)
    roles = split_roles(len(data.pressure), splits)
    split_hash = array_sha256(roles)
    assess = make_assess(data, splits)
    store = RunStore(COMPETITION_DIR)

    parent = None
    inputs: dict[str, str] = {}
    dep_contracts: dict[str, ExecutionContract] = {}
    if recipe.model_kind == "snap":
        parent = resolve_parent(recipe, bundle, attempt, store)
        inputs = store.input_hashes(parent, *RAW_ARTIFACTS)
        parent_exec = build_source_spec(data, recipe_of(parent, bundle), bundle).execution
        assert parent_exec is not None
        dep_contracts[parent] = parent_exec
    source = build_source_spec(data, recipe, bundle, parent)
    feature_recipe = recipe if parent is None else recipe_of(parent, bundle)
    contract = cv_contract(len(data.pressure), len(data.test.breath_id), recipe)
    plan = bundle.to_selection_plan(attempt)

    t0 = time.perf_counter()
    with reserve_cv(
        store, run_id, source, inputs, plan, dependency_contracts=dep_contracts or None
    ) as (reservation, start):
        assert start.recorder is not None
        recorder = start.recorder
        hashes = {"data_hash": data.data_hash, "split_hash": split_hash}
        record_invariants(recorder, data, splits, hashes, rc_onehot=feature_recipe.rc_onehot)

        models: list[LgbFold | RnnFold] = []
        if parent is None:
            oof_raw, test_raw, models, fold_states = train_folds(
                data, splits, recipe, bundle.common, run_id
            )
        else:
            oof_raw = store.load_array(parent, "oof_raw.npy")
            test_raw = store.load_array(parent, "test_raw.npy")
            fold_states = [{"parent": parent}]
        record_raw_check(recorder, data, oof_raw, test_raw, hashes)
        oof, test_pred, post = apply_postprocess(
            data, splits, oof_raw, test_raw, recipe.postprocess
        )

        y_scored = scored_target(data.pressure, data.train.u_out)
        fold_scores = [pooled_mae(y_scored[va], oof[va]) for _, va in splits]
        oof_score = pooled_mae(y_scored, oof)
        record = ExperimentRecord(
            competition_id=COMPETITION_ID,
            run_id=run_id,
            metric=METRIC,
            greater_is_better=False,
            data_version=DATA_VERSION,
            data_hash=data.data_hash,
            split_version=bundle.split_version,
            split_hash=split_hash,
            seed=bundle.common.seed,
            hypothesis=recipe.description,
            changed_one_thing=recipe.changed_one_thing,
            model=recipe.model_kind if parent is None else f"snap({parent})",
            params={
                "recipe": recipe.to_dict(),
                "common": bundle.common.to_dict(),
                "plan": bundle.plan_file,
                "parent": parent,
                "mean_fold": float(np.mean(fold_scores)),
                "raw_pooled": pooled_mae(y_scored, oof_raw),
            },
            fold_scores=fold_scores,
            oof_score=oof_score,
            runtime_sec=round(time.perf_counter() - t0, 3),
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
        )

        def write(out_dir: Path) -> None:
            np.save(out_dir / "oof.npy", oof)
            np.save(out_dir / "test_pred.npy", test_pred)
            np.save(out_dir / "oof_raw.npy", oof_raw)
            np.save(out_dir / "test_raw.npy", test_raw)
            (out_dir / "fold_states.json").write_text(
                dumps({"folds": fold_states, "postprocess": post}), encoding="utf-8"
            )
            for k, model in enumerate(models):
                model.save(out_dir / model_file_name(recipe.model_kind, k))

        publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=contract,
        )

    verify_cv_run(
        store,
        run_id,
        assess=assess,
        artifact_contract=contract,
        require_level="semantic_reverified",
    )
    return store.record(run_id)


# --- 選定と export ---


def run_selection(
    receipt_path: Path, *, plan_file: str = DEFAULT_PLAN, attempt: str | None = None
) -> Selection:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset()
    assess = make_assess(data, build_splits(data.train))
    selection = select_runs(RunStore(COMPETITION_DIR), bundle.to_selection_plan(attempt), assess)
    write_selection(receipt_path, selection)
    return selection


def export_contract(data: Dataset, kind: str, rc_onehot: bool) -> ArtifactContract:
    rules: dict[str, Any] = {
        **model_rules(kind, rc_onehot),
        "export_meta.json": JsonSchema(
            required_keys=(
                "winner",
                "model_run",
                "model_files",
                "postprocess",
                "raw_parity_max_abs",
            ),
            allowed_keys=(
                "winner",
                "model_run",
                "model_files",
                "postprocess",
                "raw_parity_max_abs",
                "test_grid",
                "test_postprocess",
            ),
        ),
        "submission.csv": TableSchema(
            columns=SUBMISSION_COLUMNS,
            id_column="id",
            unique_id=True,
            expected_ids=[str(int(i)) for i in data.sample_ids],
            expected_rows=len(data.sample_ids),
            non_null_columns=SUBMISSION_COLUMNS,
            finite_numeric_columns=("pressure",),
        ),
    }
    roles: dict[str, ArtifactRole] = {name: "model" for name in model_rules(kind, rc_onehot)}
    roles.update({"export_meta.json": "model", "submission.csv": "submission"})
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def predict_test_raw(
    models: Sequence[LgbFold | RnnFold], data: Dataset, rc_onehot: bool
) -> np.ndarray:
    """fold モデルの test 生予測の平均（CV run の test_raw.npy と同じ規則）。"""
    x_test = build_features(data.test, rc_onehot)
    raw = np.zeros((len(data.test.breath_id), STEPS))
    for model in models:
        raw += model.predict(x_test) / len(models)
    return raw


def finalize_test(
    raw: np.ndarray, data: Dataset, postprocess: str
) -> tuple[np.ndarray, dict[str, object]]:
    """test の後処理（CV の `apply_postprocess` と同じ関数・同じ格子）。"""
    grid = PressureGrid.fit(data.pressure)
    return postprocess_predictions(raw, data.test.u_in, data.test.u_out, grid, postprocess)


def check_export_state_test_independent(data: Dataset) -> dict[str, object]:
    """train 全 breath の学習側の状態（特徴行列・標準化・格子）が test の入力に依存しないこと。

    export は CV の fold モデルを使うので、fold の状態は CV の検査で確かめてある。ここでは test の
    推論で使う train 由来の状態（丸めの格子）を、test を全項目壊した Dataset と比べる。
    """
    every = np.arange(len(data.train.breath_id))

    def state_of(ds: Dataset) -> dict[str, object]:
        return {
            **prepare_fold(ds.train, ds.pressure, every).state(),
            "test_grid": PressureGrid.fit(ds.pressure).to_dict(),
        }

    broken = replace(data, test=perturb_all_fields(data.test, np.arange(len(data.test.breath_id))))
    base = state_of(data)
    if state_of(broken) != base:
        raise ValueError("test の入力を変えると、全量の学習側の状態が変わります")
    return {"scope": "export", "state": base}


def run_export(
    export_id: str, receipt_path: Path, *, plan_file: str = DEFAULT_PLAN, attempt: str | None = None
) -> Path:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset()
    splits = build_splits(data.train)
    assess = make_assess(data, splits)
    store = RunStore(COMPETITION_DIR)
    plan = bundle.to_selection_plan(attempt)
    winner = str(json.loads(receipt_path.read_text(encoding="utf-8"))["winner"])
    recipe = recipe_of(winner, bundle)
    parent_raw = store.record(winner).params.get("parent")
    parent = None if parent_raw is None else str(parent_raw)
    model_run = parent or winner
    model_recipe = recipe_of(model_run, bundle)
    kind, rc_onehot = model_recipe.model_kind, model_recipe.rc_onehot
    source = build_source_spec(data, recipe, bundle, parent)
    contract = export_contract(data, kind, rc_onehot)
    names = [model_file_name(kind, k) for k in range(N_FOLDS)]
    cache: dict[str, np.ndarray] = {}

    def selected_test_pred() -> np.ndarray:
        """選定 run の公開済み test_pred.npy（RunStore がログのハッシュと照合して読む）。"""
        return store.load_array(winner, "test_pred.npy")

    def write(out_dir: Path, _winner: ExperimentRecord) -> None:
        models: list[LgbFold | RnnFold] = []
        hashes: dict[str, str] = {}
        for name in names:
            src = store.artifact_path(model_run, name)  # ログのハッシュと照合してから使う
            (out_dir / name).write_bytes(src.read_bytes())
            hashes[name] = store.record(model_run).artifacts[name]
            models.append(load_fold_model(kind, out_dir / name))
        raw = predict_test_raw(models, data, rc_onehot)
        cv_raw = store.load_array(model_run, "test_raw.npy")
        parity = float(np.abs(raw - cv_raw).max())
        if parity > 1e-6:
            raise ValueError(
                f"export の test 生予測が CV run と一致しません（最大差 {parity:.2e}）"
            )
        cache["raw"] = raw
        final, post_info = finalize_test(raw, data, recipe.postprocess)
        # 丸めは境界をまたぐと生予測の微小差を格子 1 つ分に広げるので、生予測の一致とは別に、
        # 選定 run の最終予測（test_pred.npy）とも直接照合する。証跡には check_outputs の
        # export_selected_prediction が、選定 run の test_pred.npy のハッシュと最大差を残す
        selected_gap = float(np.abs(final - selected_test_pred()).max())
        if selected_gap > 1e-9:
            raise ValueError(
                f"export の最終予測が選定 run {winner} の test_pred.npy と一致しません"
                f"（最大差 {selected_gap:.2e}）"
            )
        meta: dict[str, object] = {
            "winner": winner,
            "model_run": model_run,
            "model_files": hashes,
            "postprocess": recipe.postprocess,
            "raw_parity_max_abs": parity,
        }
        if recipe.postprocess != "none":
            meta["test_grid"] = PressureGrid.fit(data.pressure).to_dict()
            meta["test_postprocess"] = post_info
        (out_dir / "export_meta.json").write_text(dumps(meta), encoding="utf-8")
        write_submission(out_dir / "submission.csv", data.test, data.sample_ids, final)

    def validate_outputs(out_dir: Path) -> None:
        read_submission(out_dir / "submission.csv", data.test, data.sample_ids)

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        hashes = {"data_hash": data.data_hash}
        record_invariants(recorder, data, splits, hashes, rc_onehot=rc_onehot, export=True)
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={**hashes, "test_raw": array_sha256(cache["raw"])},
            check=lambda: check_raw_predictions(cache["raw"], data.test.u_out),
        )
        reloaded_models = [load_fold_model(kind, out_dir / n) for n in names]
        reloaded, _ = finalize_test(
            predict_test_raw(reloaded_models, data, rc_onehot), data, recipe.postprocess
        )
        sub_path = out_dir / "submission.csv"
        saved = read_submission(sub_path, data.test, data.sample_ids)
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=reloaded,
            right=saved,
            left_label="reloaded_fold_models",
            right_label="saved_submission",
            atol=1e-9,
            rtol=0.0,
            subject_paths={
                **{n: out_dir / n for n in names},
                "export_meta.json": out_dir / "export_meta.json",
                "submission.csv": sub_path,
            },
        )
        recorder.verify_parity(
            "export_selected_prediction",
            boundary="export_reload",
            left=selected_test_pred(),
            right=saved,
            left_label=f"selected_run_{winner}_test_pred",
            right_label="saved_submission",
            atol=1e-9,
            rtol=0.0,
            subject_hashes={"selected_test_pred": store.record(winner).artifacts["test_pred.npy"]},
            subject_paths={"submission.csv": sub_path},
        )

    out_dir = publish_export(
        store,
        export_id,
        plan=plan,
        receipt=receipt_path,
        assess=assess,
        source=source,
        write=write,
        required_outputs=(*names, "export_meta.json", "submission.csv"),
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
    """公開済み CV run の test 予測（fold 平均の後に後処理済み）から提出 CSV を作る。"""
    data = load_dataset()
    store = RunStore(COMPETITION_DIR)
    if store.record(run_id).data_hash != data.data_hash:
        raise ValueError(f"{run_id}: data_hash が一致しません")
    pred = store.load_array(run_id, "test_pred.npy")
    write_submission(out_path, data.test, data.sample_ids, pred)
    return read_submission(out_path, data.test, data.sample_ids)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#029 Quality Gate v3 実験入口")
    parser.add_argument("--recipe", nargs="+")
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--export", default=None)
    parser.add_argument("--receipt", default=None)
    parser.add_argument("--submission-from-cv", nargs=2, metavar=("RUN_ID", "OUT"))
    args = parser.parse_args(argv)

    if args.submission_from_cv:
        run_id, out = args.submission_from_cv
        pred = write_cv_submission(run_id, Path(out))
        print(f"WROTE {out}: breaths={len(pred)}")
        return 0
    if args.recipe:
        data = load_dataset()
        for name in args.recipe:
            rec = run_cv(name, plan_file=args.plan, attempt=args.attempt, dataset=data)
            print(
                f"PUBLISHED {rec.run_id}: pooled={rec.oof_score:.5f} "
                f"folds={[round(s, 5) for s in rec.fold_scores]}"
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
