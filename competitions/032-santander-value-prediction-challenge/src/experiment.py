"""#032 Santander Value Prediction の Quality Gate v3 実験入口。

- `--recipe E00 [E01 ...] [--attempt r2] [--plan selection.toml]`
- `--select --receipt outputs/selection-p4.json`（共通ゲートの選定と、このコンペの選定契約）
- `--export F00 --receipt <選定記録>`
- `--submission-from-cv <run_id> <出力 CSV>`

run_id は `<レシピ>[-<attempt>]`。学習境界・test の復元値・評価の規則は `selection.toml` と README の P2。
"""

from __future__ import annotations

import argparse
import json
import re
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from data import (
    Dataset,
    check_submission_ids,
    load_dataset,
    read_submission,
    write_submission,
)
from evaluation import check_selection_contract, evaluate_oof
from features import FeatureSpec
from invariants import (
    CheckedStates,
    build_structure,
    check_states_label_independent,
    check_structure_label_free,
    check_used_hashes,
    fit_boundaries,
    fit_on_rows,
    structure_hashes,
)
from metric import rmsle_log
from postprocess import check_raw_log, clip_log, replace_recovered, to_target_scale
from recovery import (
    P2_PINS,
    Recovery,
    RecoveryPins,
    canonical_recovery,
    check_pins,
    check_recovery,
    check_same,
)
from split import N_FOLDS, SPLIT_VERSION, build_inner, build_splits, check_inner, check_outer
from structure import Structure, on_cent_rows
from target_link import check_locations_agree
from training import (
    CVOutput,
    build_inputs,
    expected_input_hashes,
    load_model,
    model_file_name,
    predict,
    save_model,
    train_folds,
    validate_model_file,
)

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
    Boundary,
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

COMPETITION_ID = "032"
# CODE_DIR は検証器の関数の定義元。COMPETITION_DIR は計画・実験ログ・成果物の置き場（テストで差し替える）
CODE_DIR = Path(__file__).resolve().parents[1]
COMPETITION_DIR = CODE_DIR
DEFAULT_PLAN = "selection.toml"
DATA_VERSION = "santander-value-v1"
METRIC = "rmsle"
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
SOURCE_FILES = (
    "quality-gates.toml",
    *(
        f"src/{name}.py"
        for name in (
            "data",
            "evaluation",
            "experiment",
            "features",
            "fold_state",
            "invariants",
            "metric",
            "postprocess",
            "recovery",
            "split",
            "structure",
            "target_link",
            "training",
        )
    ),
)
RAW_ARTIFACTS = (
    "oof_raw.npy",
    "test_raw.npy",
    "oof_recovered.npy",
    "test_recovered.npy",
    "fold_states.json",
)


OPTIONAL_KEYS = frozenset({"series_stats", "augment_test"})


def dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False)


# --- 計画 ---


@dataclass(frozen=True)
class Recipe:
    name: str
    description: str
    changed_one_thing: str
    spec: FeatureSpec | None = None  # 学習するレシピだけが持つ
    parent: str | None = None  # 復元値の置換だけを行うレシピの、学習済みの親

    def to_dict(self) -> dict[str, Any]:
        """計画と学習契約に封印する形。P6 で足した項目は、使うレシピにだけ書く（P4 の封印と一致させる）。"""
        document = asdict(self)
        if self.spec is not None:
            document["spec"] = {
                k: v for k, v in document["spec"].items() if v or k not in OPTIONAL_KEYS
            }
        return document


@dataclass(frozen=True)
class PlanBundle:
    plan_file: str
    tolerance: float
    candidates: tuple[str, ...]
    common: dict[str, Any]
    recipes: dict[str, Recipe]

    def parents(self, attempt: str | None = None) -> dict[str, str]:
        """置換後の候補 → 置換前の候補（run_id）。"""
        return {
            format_run_id(c, attempt): format_run_id(parent, attempt)
            for c in self.candidates
            if (parent := self.recipes[c].parent) is not None
        }

    def to_selection_plan(self, attempt: str | None = None) -> SelectionPlan:
        return SelectionPlan(
            candidates=tuple(format_run_id(c, attempt) for c in self.candidates),
            tolerance=self.tolerance,
            score_basis="pooled",
            configuration={
                "plan_file": self.plan_file,
                "attempt": attempt,
                "split_version": SPLIT_VERSION,
                "metric": METRIC,
                "higher_is_better": False,
                "common": self.common,
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )


def _recipe(name: str, item: dict[str, Any]) -> Recipe:
    text = {"description", "changed_one_thing"}
    if "parent" in item:
        expected = text | {"parent", "postprocess"}
        if set(item) != expected or item["postprocess"] != "replace_recovered":
            raise ValueError(f"レシピ {name} の項目が {sorted(expected)} と違います")
        return Recipe(name, item["description"], item["changed_one_thing"], parent=item["parent"])
    if set(item) - OPTIONAL_KEYS != text | {"raw_columns", "row_stats", "time_features"}:
        raise ValueError(f"レシピ {name} の項目が違います: {sorted(item)}")
    spec = FeatureSpec(**{k: bool(v) for k, v in item.items() if k not in text})
    return Recipe(name, item["description"], item["changed_one_thing"], spec=spec)


def load_plan(plan_file: str = DEFAULT_PLAN) -> PlanBundle:
    raw = tomllib.loads((COMPETITION_DIR / plan_file).read_text(encoding="utf-8"))
    fixed = (raw["split_version"], raw["metric"], raw["score_basis"], raw["higher_is_better"])
    if fixed != (SPLIT_VERSION, METRIC, "pooled", False):
        raise ValueError(f"計画の分割・指標がコードと一致しません: {fixed}")
    recipes = {name: _recipe(name, item) for name, item in raw["recipes"].items()}
    if set(raw["candidates"]) != set(recipes):
        raise ValueError("候補とレシピがそろっていません")
    return PlanBundle(
        plan_file, float(raw["tolerance"]), tuple(raw["candidates"]), raw["common"], recipes
    )


def format_run_id(recipe: str, attempt: str | None = None) -> str:
    if attempt is None:
        return recipe
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"attempt は英数字と _ のみ: {attempt!r}")
    return f"{recipe}-{attempt}"


def build_source_spec(data: Dataset, recipe: Recipe, bundle: PlanBundle) -> SourceSpec:
    training: dict[str, object] = {
        "recipe": recipe.to_dict(),
        "common": bundle.common,
        "split_version": SPLIT_VERSION,
    }
    return SourceSpec(
        root=COMPETITION_DIR,
        files=tuple(sorted({*SOURCE_FILES, bundle.plan_file})),
        settings={"recipe": recipe.name, "plan": bundle.plan_file},
        import_roots=("src",),
        execution=ExecutionContract(data_hash=data.data_hash, training=training),
    )


# --- 共通の準備 ---


@dataclass(frozen=True)
class Context:
    """学習・検査・export で共通に使う、特徴量だけの構造と分割。"""

    data: Dataset
    x: np.ndarray
    structure: Structure
    splits: list[Split]
    inners: list[Split]
    pins: RecoveryPins  # P2 で確定した復元値のハッシュ

    @cached_property
    def recovery(self) -> Recovery:
        """正規の復元値。ラベル独立性を確かめた外側の状態から作り、P2 の値と照合する。"""
        outer = {
            name: rows
            for name, rows in fit_boundaries(self.splits, self.inners).items()
            if name.endswith("outer_train")
        }
        checked = check_states_label_independent(self.x, self.structure, self.data.y, outer)
        return self.recovery_from(checked)

    def recovery_from(self, checked: CheckedStates) -> Recovery:
        found = canonical_recovery(checked.states, self.splits, self.data.n_train)
        check_pins(found, self.pins)
        return found

    @property
    def chain(self) -> np.ndarray:
        return self.structure.chain[: self.data.n_train]

    @property
    def roles(self) -> np.ndarray:
        return split_roles(self.data.n_train, self.splits)

    @property
    def folds(self) -> np.ndarray:
        return (self.roles == 2).argmax(axis=0)

    @property
    def split_hash(self) -> str:
        return array_sha256(self.roles)

    def assess(self) -> AssessOOF:
        return dense_oof(
            self.data.y,
            self.splits,
            rmsle_log,
            expected_shape=(self.data.n_train,),
            data_hash=self.data.data_hash,
            expected_dtype="float64",
            value_range=(0.0, None),
        )

    def test_rates(self, test_recovered: np.ndarray) -> dict[str, float]:
        """感度分析に使う、test で復元できた割合。"""
        known = ~np.isnan(test_recovered)
        cent = on_cent_rows(self.data.test_x)
        return {
            "test_all": float(known.mean()),
            "test_within_2_decimals": float(known[cent].mean()),
        }


def build_context(data: Dataset, pins: RecoveryPins) -> Context:
    structure = build_structure(data)
    chain = structure.chain[: data.n_train]
    splits = build_splits(data.y, chain)
    inners = [build_inner(data.y[train], chain, train) for train, _ in splits]
    return Context(data, data.all_features(), structure, splits, inners, pins)


def load_context() -> Context:
    return build_context(load_dataset(), P2_PINS)


# --- 契約 ---


def model_rules(spec: FeatureSpec) -> dict[str, Any]:
    validator_id = "santander032_lgb_fold_v1"
    contract = ValidatorContract(
        validator_id=validator_id,
        source=SourceSpec(
            root=CODE_DIR,
            files=tuple(f for f in SOURCE_FILES if f.startswith("src/") and "experiment" not in f),
            settings={"validator": validator_id},
            import_roots=("src",),
        ),
        validate=validate_model_file,
        settings={"groups": list(spec.groups())},
    )
    return {model_file_name(k): contract for k in range(N_FOLDS)}


def cv_contract(data: Dataset, recipe: Recipe) -> ArtifactContract:
    def array(n: int, minimum: float | None = None, nan: bool = False) -> ArraySchema:
        finite = "allow_nan" if nan else "all"
        return ArraySchema(shape=(n,), dtype="float64", finite=finite, min_value=minimum)

    n, m = data.n_train, len(data.test_x)
    rules: dict[str, Any] = {
        "oof.npy": array(n, 0.0),
        "test_pred.npy": array(m, 0.0),
        "oof_raw.npy": array(n),
        "test_raw.npy": array(m),
        "oof_recovered.npy": array(n, 0.0, nan=True),
        "test_recovered.npy": array(m, 0.0, nan=True),
        "fold_states.json": JsonSchema(
            required_keys=("folds", "states", "state_hashes", "input_hashes")
        ),
        "evaluation.json": JsonSchema(
            required_keys=(
                "pooled",
                "recovered_rows",
                "unrecovered_rows",
                "unrecovered_rows_by_fold",
                "n_unrecovered",
                "weighted",
            )
        ),
    }
    if recipe.spec is not None:
        rules |= model_rules(recipe.spec)
    return ArtifactContract(rules=rules, allow_extra=False)


# --- 不変条件 ---


def record_pre_training(
    recorder: CheckRecorder, ctx: Context, subject: dict[str, str]
) -> CheckedStates:
    """学習に使う分割・構造・前処理そのものを調べ、検査した状態を返す。"""
    data = ctx.data
    found: list[CheckedStates] = []

    def states() -> dict[str, object]:
        boundaries = fit_boundaries(ctx.splits, ctx.inners)
        found.append(check_states_label_independent(ctx.x, ctx.structure, data.y, boundaries))
        return {k: v for k, v in found[0].hashes.items() if k.endswith("outer_train")}

    def inner_states() -> dict[str, object]:
        return {k: v for k, v in found[0].hashes.items() if k.endswith("inner_fit")}

    def agreement() -> dict[str, object]:
        outer = {k: found[0].states[f"fold{k}/outer_train"] for k in range(len(ctx.splits))}
        located = check_locations_agree({k: s.location for k, s in outer.items()}, N_FOLDS)
        values = {array_sha256(s.recovered[data.n_train :]) for s in outer.values()}
        if len(values) != 1:
            raise ValueError("fold によって test の復元値が違います")
        return {**located, "test_recovered_sha256": values.pop()}

    checks: tuple[tuple[str, Boundary, Callable[[], dict[str, object]]], ...] = (
        ("split_chain_group_disjoint", "prepare", lambda: check_outer(ctx.splits, ctx.chain)),
        (
            "structure_label_free",
            "prepare",
            lambda: check_structure_label_free(data, ctx.structure),
        ),
        (
            "inner_target_separation",
            "prepare",
            lambda: {
                f"fold{k}": check_inner(inner, outer, ctx.chain)
                for k, (inner, outer) in enumerate(zip(ctx.inners, ctx.splits, strict=True))
            },
        ),
        ("target_lag_train_only", "feature_build", states),
        ("inner_state_fit_only", "feature_build", inner_states),
        ("fold_location_agreement", "feature_build", agreement),
        (
            "submission_id_mapping",
            "prepare",
            lambda: check_submission_ids(data.test_ids, data.sample_ids),
        ),
    )
    for name, boundary, check in checks:
        recorder.run(name, kind="invariant", boundary=boundary, subject_hashes=subject, check=check)
    return found[0]


def record_trained_state(
    recorder: CheckRecorder,
    subject: dict[str, str],
    checked: CheckedStates,
    expected_inputs: Mapping[str, str],
    states: Mapping[str, str],
    inputs: Mapping[str, str],
    expected_recovery: Recovery,
    recovered: tuple[np.ndarray, np.ndarray],
) -> None:
    """学習に使った状態・特徴行列・学習ラベルと、後処理と評価に使う復元値（OOF、test）を照合する。"""
    recorder.run(
        "trained_state_matches_checked",
        kind="invariant",
        boundary="feature_build",
        subject_hashes=subject,
        check=lambda: {
            "states": check_used_hashes(checked.hashes, states),
            "inputs": check_used_hashes(expected_inputs, inputs),
            "recovery": check_recovery(expected_recovery, *recovered),
        },
    )


def record_raw_check(
    recorder: CheckRecorder, subject: dict[str, str], raw: Mapping[str, tuple[np.ndarray, int]]
) -> None:
    def check() -> dict[str, object]:
        for values, n_rows in raw.values():
            check_raw_log(values, n_rows)
        return {
            name: {
                "min": float(v.min()),
                "max": float(v.max()),
                "negative": int((v < 0).sum()),
            }
            for name, (v, _) in raw.items()
        }

    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={**subject, **{name: array_sha256(v) for name, (v, _) in raw.items()}},
        check=check,
    )


def finalize(raw: np.ndarray, recovered: np.ndarray, replace: bool) -> np.ndarray:
    """検査済みの生予測 → 非負化 →（置換するレシピだけ）復元値の置換。CV と export で同じ関数。"""
    clipped = clip_log(raw)
    return replace_recovered(clipped, recovered) if replace else clipped


# --- CV ---


def run_cv(
    recipe_name: str,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    context: Context | None = None,
) -> ExperimentRecord:
    bundle = load_plan(plan_file)
    recipe = bundle.recipes[recipe_name]
    learner = recipe if recipe.parent is None else bundle.recipes[recipe.parent]
    assert learner.spec is not None
    run_id = format_run_id(recipe_name, attempt)
    parent = None if recipe.parent is None else format_run_id(recipe.parent, attempt)
    ctx = load_context() if context is None else context
    data, assess = ctx.data, ctx.assess()
    store = RunStore(COMPETITION_DIR)
    source = build_source_spec(data, recipe, bundle)
    contract = cv_contract(data, recipe)
    inputs: dict[str, str] = {}
    dependencies: dict[str, ExecutionContract] = {}
    if parent is not None:
        inputs = store.input_hashes(parent, *RAW_ARTIFACTS)
        parent_execution = build_source_spec(data, learner, bundle).execution
        assert parent_execution is not None
        dependencies[parent] = parent_execution

    started = time.perf_counter()
    with reserve_cv(
        store,
        run_id,
        source,
        inputs,
        bundle.to_selection_plan(attempt),
        dependency_contracts=dependencies or None,
    ) as (reservation, start):
        assert start.recorder is not None
        recorder = start.recorder
        subject = {
            "data_hash": data.data_hash,
            "split_hash": ctx.split_hash,
            **{f"structure_{k}": v for k, v in structure_hashes(ctx.structure).items()},
        }
        checked = record_pre_training(recorder, ctx, subject)
        expected_inputs = expected_input_hashes(
            ctx.x, ctx.structure, checked, learner.spec, ctx.splits, ctx.inners
        )
        trained: CVOutput | None = None
        if parent is None:
            trained = train_folds(
                data,
                ctx.x,
                ctx.structure,
                ctx.splits,
                ctx.inners,
                learner.spec,
                bundle.common["lgb_params"],
                int(bundle.common["seed"]),
            )
            oof_raw, test_raw = trained.oof_raw, trained.test_raw
            oof_recovered, test_recovered = trained.oof_recovered, trained.test_recovered
            fold_states: dict[str, Any] = {
                "folds": trained.info,
                "states": {k: s.snapshot() for k, s in trained.states.items()},
                "state_hashes": {k: s.fingerprint() for k, s in trained.states.items()},
                "input_hashes": trained.input_hashes,
            }
        else:
            oof_raw, test_raw, oof_recovered, test_recovered = (
                store.load_array(parent, name) for name in RAW_ARTIFACTS[:4]
            )
            fold_states = json.loads(
                store.artifact_path(parent, "fold_states.json").read_text(encoding="utf-8")
            )
        record_trained_state(
            recorder,
            subject,
            checked,
            expected_inputs,
            fold_states["state_hashes"],
            fold_states["input_hashes"],
            ctx.recovery_from(checked),
            (oof_recovered, test_recovered),
        )
        record_raw_check(
            recorder,
            subject,
            {"oof_raw": (oof_raw, data.n_train), "test_raw": (test_raw, len(data.test_x))},
        )
        oof = finalize(oof_raw, oof_recovered, parent is not None)
        test_pred = finalize(test_raw, test_recovered, parent is not None)
        evaluation = evaluate_oof(
            data.y, oof, ~np.isnan(oof_recovered), ctx.folds, ctx.test_rates(test_recovered)
        )
        record = ExperimentRecord(
            competition_id=COMPETITION_ID,
            run_id=run_id,
            metric=METRIC,
            greater_is_better=False,
            data_version=DATA_VERSION,
            data_hash=data.data_hash,
            split_version=SPLIT_VERSION,
            split_hash=ctx.split_hash,
            seed=int(bundle.common["seed"]),
            hypothesis=recipe.description,
            changed_one_thing=recipe.changed_one_thing,
            model="lightgbm" if parent is None else f"replace_recovered({parent})",
            params={
                "recipe": recipe.to_dict(),
                "common": bundle.common,
                "plan": bundle.plan_file,
                "parent": parent,
                "evaluation": evaluation,
            },
            fold_scores=[rmsle_log(data.y[va], oof[va]) for _, va in ctx.splits],
            oof_score=rmsle_log(data.y, oof),
            runtime_sec=round(time.perf_counter() - started, 3),
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
        )

        def write(out_dir: Path) -> None:
            for name, array in (
                ("oof", oof),
                ("test_pred", test_pred),
                ("oof_raw", oof_raw),
                ("test_raw", test_raw),
                ("oof_recovered", oof_recovered),
                ("test_recovered", test_recovered),
            ):
                np.save(out_dir / f"{name}.npy", array)
            for name, document in (("fold_states", fold_states), ("evaluation", evaluation)):
                (out_dir / f"{name}.json").write_text(dumps(document), encoding="utf-8")
            for k, model in enumerate(trained.models if trained else []):
                save_model(model, out_dir / model_file_name(k))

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


# --- 選定 ---


def check_saved_recovery(store: RunStore, ctx: Context, run_id: str) -> dict[str, str]:
    """保存済みの復元値が、正規の値と一致することを確かめる。選定・export・分析で使う。"""
    return check_recovery(
        ctx.recovery,
        store.load_array(run_id, "oof_recovered.npy"),
        store.load_array(run_id, "test_recovered.npy"),
    )


def selection_contract(
    store: RunStore, ctx: Context, bundle: PlanBundle, attempt: str | None, winner: str
) -> dict[str, object]:
    """保存済み OOF から、このコンペの選定契約を確かめる（`evaluation.check_selection_contract`）。"""
    candidates = [format_run_id(c, attempt) for c in bundle.candidates]
    for c in candidates:
        check_saved_recovery(store, ctx, c)
    return check_selection_contract(
        ctx.data.y,
        {c: store.load_array(c, "oof.npy") for c in candidates},
        ctx.recovery.known,
        candidates,
        bundle.parents(attempt),
        bundle.tolerance,
        winner,
    )


def run_selection(
    receipt: Path,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    context: Context | None = None,
) -> tuple[Selection, dict[str, object]]:
    bundle = load_plan(plan_file)
    ctx = load_context() if context is None else context
    store = RunStore(COMPETITION_DIR)
    selection = select_runs(store, bundle.to_selection_plan(attempt), ctx.assess())
    contract = selection_contract(store, ctx, bundle, attempt, selection.winner)
    write_selection(receipt, selection)
    return selection, contract


# --- export ---


def export_contract(data: Dataset, spec: FeatureSpec) -> ArtifactContract:
    models = model_rules(spec)
    rules: dict[str, Any] = {
        **models,
        "export_meta.json": JsonSchema(
            required_keys=("winner", "model_run", "replace_recovered", "raw_max_abs_diff")
        ),
        "submission.csv": TableSchema(
            columns=("ID", "target"),
            id_column="ID",
            unique_id=True,
            expected_ids=[str(i) for i in data.test_ids],
            expected_rows=len(data.test_ids),
            non_null_columns=("ID", "target"),
            finite_numeric_columns=("target",),
        ),
    }
    roles: dict[str, ArtifactRole] = dict.fromkeys(models, "model")
    roles |= {"export_meta.json": "model", "submission.csv": "submission"}
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def predict_test(ctx: Context, model_dir: Path, spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray]:
    """保存した fold モデルと、学習行から作り直した状態で、test の生予測と復元値を作る。"""
    n = ctx.data.n_train
    raw = np.zeros(len(ctx.data.test_x))
    for k, (train_idx, _) in enumerate(ctx.splits):
        state = fit_on_rows(ctx.x, ctx.structure, ctx.data.y, train_idx)
        rows = {"test": np.arange(n, len(ctx.x))}
        x_test = build_inputs(ctx.x, ctx.structure, ctx.data.y, state, spec, rows).others["test"]
        raw += predict(load_model(model_dir / model_file_name(k)), x_test) / N_FOLDS
        check_same(ctx.recovery.test, state.recovered[n:], f"fold{k} の test ")
    return raw, ctx.recovery.test


def run_export(
    export_id: str,
    receipt: Path,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    context: Context | None = None,
) -> Path:
    bundle = load_plan(plan_file)
    ctx = load_context() if context is None else context
    data, assess = ctx.data, ctx.assess()
    store = RunStore(COMPETITION_DIR)
    winner = str(json.loads(receipt.read_text(encoding="utf-8"))["winner"])
    selection_contract(store, ctx, bundle, attempt, winner)
    recipe = bundle.recipes[winner.split("-", 1)[0]]
    replace = recipe.parent is not None
    learner = recipe if recipe.parent is None else bundle.recipes[recipe.parent]
    assert learner.spec is not None
    spec = learner.spec
    model_run = format_run_id(learner.name, attempt)
    names = [model_file_name(k) for k in range(N_FOLDS)]
    source = build_source_spec(data, recipe, bundle)
    contract = export_contract(data, spec)
    subject = {"data_hash": data.data_hash, "split_hash": ctx.split_hash}
    raw_cache: list[np.ndarray] = []

    def write(out_dir: Path, _winner: ExperimentRecord) -> None:
        for name in names:
            (out_dir / name).write_bytes(store.artifact_path(model_run, name).read_bytes())
        raw, recovered = predict_test(ctx, out_dir, spec)
        raw_cache.append(raw)
        gap = float(np.abs(raw - store.load_array(model_run, "test_raw.npy")).max())
        final = finalize(raw, recovered, replace)
        final_gap = float(np.abs(final - store.load_array(winner, "test_pred.npy")).max())
        if max(gap, final_gap) > 1e-9:
            raise ValueError(f"export の予測が選定 run と一致しません: {gap}, {final_gap}")
        meta = {
            "winner": winner,
            "model_run": model_run,
            "replace_recovered": replace,
            "raw_max_abs_diff": gap,
        }
        (out_dir / "export_meta.json").write_text(dumps(meta), encoding="utf-8")
        write_submission(out_dir / "submission.csv", data.test_ids, to_target_scale(final))

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        checked = record_pre_training(recorder, ctx, subject)
        saved = json.loads(
            store.artifact_path(model_run, "fold_states.json").read_text(encoding="utf-8")
        )
        expected = expected_input_hashes(
            ctx.x, ctx.structure, checked, spec, ctx.splits, ctx.inners
        )
        record_trained_state(
            recorder,
            subject,
            checked,
            expected,
            saved["state_hashes"],
            saved["input_hashes"],
            ctx.recovery_from(checked),
            (
                store.load_array(model_run, "oof_recovered.npy"),
                store.load_array(model_run, "test_recovered.npy"),
            ),
        )
        record_raw_check(recorder, subject, {"test_raw": (raw_cache[0], len(data.test_x))})
        submission = out_dir / "submission.csv"
        target = read_submission(submission, data.test_ids)
        raw, recovered = predict_test(ctx, out_dir, spec)
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=np.log1p(to_target_scale(finalize(raw, recovered, replace))),
            right=np.log1p(target),
            left_label="reloaded_fold_models",
            right_label="saved_submission",
            atol=1e-9,
            rtol=0.0,
            subject_paths={n: out_dir / n for n in (*names, "export_meta.json", "submission.csv")},
        )
        recorder.verify_parity(
            "export_selected_prediction",
            boundary="export_reload",
            left=store.load_array(winner, "test_pred.npy"),
            right=np.log1p(target),
            left_label=f"selected_run_{winner}_test_pred",
            right_label="saved_submission",
            atol=1e-9,
            rtol=0.0,
            subject_hashes={"selected_test_pred": store.record(winner).artifacts["test_pred.npy"]},
            subject_paths={"submission.csv": submission},
        )

    def validate_outputs(out_dir: Path) -> None:
        read_submission(out_dir / "submission.csv", data.sample_ids)

    out_dir = publish_export(
        store,
        export_id,
        plan=bundle.to_selection_plan(attempt),
        receipt=receipt,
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="#032 Quality Gate v3 実験入口")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recipe", nargs="+")
    mode.add_argument("--select", action="store_true")
    mode.add_argument("--export")
    mode.add_argument("--submission-from-cv", nargs=2, metavar=("RUN_ID", "OUT"))
    parser.add_argument("--attempt")
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    if (args.select or args.export) and args.receipt is None:
        parser.error("--select / --export には --receipt が必要です")
    data = load_dataset()
    if args.submission_from_cv:
        run_id, out = args.submission_from_cv
        pred = RunStore(COMPETITION_DIR).load_array(run_id, "test_pred.npy")
        write_submission(Path(out), data.test_ids, to_target_scale(pred))
        print(f"WROTE {out}: {len(read_submission(Path(out), data.test_ids))} 行")
        return
    ctx = build_context(data, P2_PINS)
    common: dict[str, Any] = {"plan_file": args.plan, "attempt": args.attempt, "context": ctx}
    if args.recipe:
        for name in args.recipe:
            record = run_cv(name, **common)
            print(f"PUBLISHED {record.run_id}", flush=True)
            print(dumps(record.params["evaluation"]), flush=True)
    elif args.select:
        selection, contract = run_selection(args.receipt, **common)
        print(dumps({"scores": selection.scores, "contract": contract}))
    else:
        print(run_export(args.export, args.receipt, **common))


if __name__ == "__main__":
    main()
