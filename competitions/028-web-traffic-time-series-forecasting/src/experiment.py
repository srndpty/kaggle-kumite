"""#028 Web Traffic の Quality Gate v3 実験入口。

- `--recipe <E00..> [--attempt r2] [--plan selection.toml]`
- `--select --receipt outputs/selection-p4.json [--plan ...]`
- `--export <F00> --receipt <選定記録> [--plan ...]`
- `--submission-from-cv <run_id> <出力 CSV>`（P3 の初回 Late 用。公開済み run の test 予測から作る）

CV の契約:
- 主指標は 5 起点の検証窓の pooled SMAPE（正解が NaN でない全セルを等しく重み付け）
- OOF は (期間ブロック × 記事, 62) の行順配列。先頭のブロックは「最初の起点の入力期間」で、
  検証しない（全 NaN）。ブロック k+1 が起点 k の検証窓。起点 k の学習行は、それより前のブロック
- 各起点の予測は、その起点の入力の末尾以前の値だけから作る（`split.forecast_origin`）
- test の予測は、入力の末尾 2017-09-10 で同じ規則を 1 回実行したもの（fold の平均ではない）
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
from typing import Any

import numpy as np
from data import (
    HORIZON_DAYS,
    SUBMISSION_COLUMNS,
    Series,
    SubmissionKey,
    data_hash,
    load_test_key,
    load_train,
    read_submission,
    write_submission,
)
from metric import pooled_smape, smape
from models import (
    MODEL_SUFFIX,
    STAT_KINDS,
    CommonConfig,
    GbdtFitted,
    MlpFitted,
    RecipeConfig,
    check_used_inputs,
    dumps,
    load_fitted,
    make_factory,
    model_file_name,
    observe_inputs,
    validate_model_file,
)
from postprocess import KINDS, apply_postprocess, combine_raw
from split import (
    RAW_UPPER_BOUND,
    SPLIT_VERSION,
    Origin,
    block_splits,
    build_inner,
    build_origins,
    check_future_independence,
    check_raw_prediction,
    forecast_origin,
    forecast_test_origin,
    history_view,
    observe_forecast,
    stacked_target,
    target_view,
    verify_inner,
    verify_origins,
)

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    ValidatorContract,
)
from kumite.crossfit import split_roles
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

COMPETITION_ID = "028"
CODE_DIR = Path(__file__).resolve().parents[1]
COMPETITION_DIR = CODE_DIR
DEFAULT_PLAN = "selection.toml"
DATA_VERSION = "web-traffic-stage2-v1"
METRIC = "smape"
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
SOURCE_FILES = (
    "quality-gates.toml",
    "src/data.py",
    "src/experiment.py",
    "src/features.py",
    "src/metric.py",
    "src/mlp.py",
    "src/models.py",
    "src/postprocess.py",
    "src/split.py",
)
RAW_ARTIFACTS = ("oof_raw.npy", "test_raw.npy")


@dataclass(frozen=True)
class Dataset:
    series: Series
    key: SubmissionKey
    data_hash: str


def load_dataset() -> Dataset:
    series = load_train()
    return Dataset(series, load_test_key(series.pages), data_hash())


# --- 計画 ---


@dataclass(frozen=True)
class PlanBundle:
    plan_file: str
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
                "split_version": SPLIT_VERSION,
                "metric": METRIC,
                "higher_is_better": False,
                "common": self.common.to_dict(),
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )


def load_plan(comp_dir: Path, plan_file: str = DEFAULT_PLAN) -> PlanBundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    if raw["split_version"] != SPLIT_VERSION or raw["metric"] != METRIC:
        raise ValueError("計画の split_version / metric がコードと一致しません")
    if raw["score_basis"] != "pooled" or bool(raw["higher_is_better"]):
        raise ValueError("このコンペの選定は pooled SMAPE（小さいほど良い）に固定しています")
    # 未知のキー（綴りの誤りなど）は dataclass の生成が TypeError で止める
    recipes = {str(k): RecipeConfig(name=str(k), **v) for k, v in raw["recipes"].items()}
    for r in recipes.values():
        if r.postprocess not in KINDS or (r.model_kind == "post") != bool(r.parent):
            raise ValueError(f"レシピ {r.name} の後処理か親の指定が不正です")
        parents = [recipes[p] for p in r.parents]
        kinds = {p.model_kind for p in parents}
        if (r.blend_with and not r.parent) or "post" in kinds or len(kinds) != len(parents):
            raise ValueError(f"レシピ {r.name} の親は、種類の違うモデルのレシピに限ります")
    candidates = tuple(str(x) for x in raw["candidates"])
    if set(candidates) != set(recipes):
        raise ValueError("計画の候補とレシピが一致しません")
    return PlanBundle(
        plan_file, float(raw["tolerance"]), candidates, CommonConfig(**raw["common"]), recipes
    )


def format_run_id(recipe: str, attempt: str | None = None) -> str:
    if attempt is None:
        return recipe
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"attempt は英数字と _ のみ: {attempt!r}")
    return f"{recipe}-{attempt}"


def recipe_of(run_id: str, bundle: PlanBundle) -> RecipeConfig:
    return bundle.recipes[run_id.split("-", 1)[0]]


def model_recipes_of(recipe: RecipeConfig, bundle: PlanBundle) -> tuple[RecipeConfig, ...]:
    """生予測を作るレシピ（後処理・平均だけのレシピなら親）。"""
    return tuple(bundle.recipes[p] for p in recipe.parents) or (recipe,)


def build_source_spec(data: Dataset, recipe: RecipeConfig, bundle: PlanBundle) -> SourceSpec:
    return SourceSpec(
        root=COMPETITION_DIR,
        files=tuple(sorted({*SOURCE_FILES, bundle.plan_file})),
        settings={"recipe": recipe.name, "plan": bundle.plan_file},
        import_roots=("src",),
        execution=ExecutionContract(
            data_hash=data.data_hash,
            training={
                "recipe": recipe.to_dict(),
                "common": bundle.common.to_dict(),
                "split_version": SPLIT_VERSION,
            },
        ),
    )


# --- OOF の行配置と採点 ---


def make_assess(data: Dataset) -> AssessOOF:
    origins = build_origins()
    y = stacked_target(data.series, origins)
    return dense_oof(
        y,
        block_splits(len(data.series.pages), len(origins)),
        pooled_smape,
        expected_shape=y.shape,
        data_hash=data.data_hash,
        expected_dtype="float32",
        value_range=(0.0, None),
    )


# --- 成果物の契約 ---


def model_validator(recipe: RecipeConfig, common: CommonConfig) -> ValidatorContract:
    settings: dict[str, Any] = {"kind": recipe.model_kind, "year_ago": recipe.year_ago}
    if recipe.model_kind == "mlp":
        settings.update({k: common.mlp_params[k] for k in ("n_seeds", "hidden", "dropout")})
    return ValidatorContract(
        validator_id="web028_model_v3",
        source=SourceSpec(
            root=CODE_DIR,
            files=(
                "src/data.py",
                "src/features.py",
                "src/mlp.py",
                "src/models.py",
                "src/split.py",
            ),
            settings={"validator": "web028_model_v3"},
            import_roots=("src",),
        ),
        validate=validate_model_file,
        settings=settings,
    )


def cv_contract(n_pages: int, recipe: RecipeConfig, common: CommonConfig) -> ArtifactContract:
    n_rows = n_pages * (len(build_origins()) + 1)
    oof = ArraySchema(shape=(n_rows, HORIZON_DAYS), dtype="float32", finite="allow_nan")
    test = ArraySchema(shape=(n_pages, HORIZON_DAYS), dtype="float32", finite="all")
    rules: dict[str, Any] = {
        "oof.npy": oof,
        "oof_raw.npy": oof,
        "test_pred.npy": test,
        "test_raw.npy": test,
        "states.json": JsonSchema(required_keys=("origins", "postprocess"), root_type="object"),
    }
    if recipe.model_kind in MODEL_SUFFIX:
        for o in (*build_origins(), forecast_test_origin()):
            rules[model_file_name(recipe.model_kind, o.name)] = model_validator(recipe, common)
    return ArtifactContract(rules=rules, allow_extra=False)


# --- 不変条件 ---


def check_zero_convention() -> dict[str, object]:
    cases = {(0.0, 0.0): 0.0, (0.0, 1.0): 200.0, (1.0, 0.0): 200.0, (10.0, 20.0): 200 / 3}
    for (a, f), want in cases.items():
        if abs(smape(np.array([a]), np.array([f])) - want) > 1e-9:
            raise ValueError(f"SMAPE({a}, {f}) が {want} になりません")
    if pooled_smape(np.array([np.nan, 1.0]), np.array([5.0, 1.0])) != 0.0:
        raise ValueError("正解が NaN のセルを採点しています")
    return {"cases": len(cases), "nan_target_excluded": True}


def check_key_mapping(data: Dataset) -> dict[str, object]:
    key = data.key
    origin = forecast_test_origin()
    if key.ids.shape != (len(data.series.pages), HORIZON_DAYS):
        raise ValueError("key の形が記事 × 予測日と一致しません")
    if not key.days.equals(origin.valid_days()):
        raise ValueError("key の予測日が test の起点と一致しません")
    if not np.array_equal(key.ids.reshape(-1)[key.order], key.sample_ids):
        raise ValueError("key の並べ替えが sample の Id と一致しません")
    return {"rows": len(key.sample_ids)}


def observer(recipes: Sequence[RecipeConfig], common: CommonConfig):
    """未来独立性検査で、Series から作り直して観測するもの。複数なら名前にレシピ名を付ける。

    観測したハッシュは、後で `observed_for` でレシピごとに取り出して実行時のハッシュと照合する。
    """

    def observe_one(series: Series, origin: Origin, recipe: RecipeConfig) -> dict[str, str]:
        if recipe.model_kind in STAT_KINDS:
            return observe_forecast(series, origin, make_factory(recipe, common))
        return observe_inputs(history_view(series, origin), origin.valid_days(), recipe, common)

    def observe(series: Series, origin: Origin) -> dict[str, str]:
        if len(recipes) == 1:
            return observe_one(series, origin, recipes[0])
        return {
            f"{r.name}_{k}": v for r in recipes for k, v in observe_one(series, origin, r).items()
        }

    return observe


def observed_for(
    observed: Mapping[str, Mapping[str, str]], recipe: RecipeConfig, recipes: Sequence[RecipeConfig]
) -> dict[str, dict[str, str]]:
    """`observer(recipes, ...)` の観測から、1 つのレシピの分を元の名前で取り出す。"""
    prefix = "" if len(recipes) == 1 else f"{recipe.name}_"
    return {
        o: {k.removeprefix(prefix): v for k, v in names.items() if k.startswith(prefix)}
        for o, names in observed.items()
    }


def record_invariants(
    recorder: CheckRecorder,
    data: Dataset,
    recipes: Sequence[RecipeConfig],
    common: CommonConfig,
    hashes: Mapping[str, str],
) -> dict[str, dict[str, str]]:
    """不変条件を検査し、起点ごとに観測した学習入力のハッシュを返す（学習時に照合する）。"""
    origins = build_origins()
    observed: dict[str, dict[str, str]] = {}

    def future() -> dict[str, object]:
        out: list[dict[str, object]] = []
        for o in origins:
            result = check_future_independence(data.series, o, observer(recipes, common))
            observed[o.name] = result["observed"]  # type: ignore[assignment]
            out.append(result)
        return {"origins": out}

    recorder.run(
        "split_time_order_with_gap",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=lambda: verify_origins(origins, data.series.days[-1]),
    )
    recorder.run(
        "inner_target_separation",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=lambda: {
            o.name: verify_inner(build_inner(o.input_last), o.input_last)
            for o in (*origins, forecast_test_origin())
        },
    )
    recorder.run(
        "feature_future_independence",
        kind="invariant",
        boundary="feature_build",
        subject_hashes=hashes,
        check=future,
    )
    recorder.run(
        "metric_zero_convention",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=check_zero_convention,
    )
    recorder.run(
        "submission_key_mapping",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=lambda: check_key_mapping(data),
    )
    return observed


def record_raw_check(
    recorder: CheckRecorder,
    arrays: Mapping[str, np.ndarray],
    hashes: Mapping[str, str],
) -> None:
    """後処理（負値の切り捨て・丸め）の前の境界で、生予測の有限性と範囲を検査する。"""

    def check() -> dict[str, object]:
        out: dict[str, object] = {"upper_bound": RAW_UPPER_BOUND}
        for name, a in arrays.items():
            check_raw_prediction(a, (len(a), HORIZON_DAYS), name)
            out[name] = {
                "min": float(a.min()),
                "max": float(a.max()),
                "negative": int((a < 0).sum()),
            }
        return out

    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={**hashes, **{k: array_sha256(v) for k, v in arrays.items()}},
        check=check,
    )


# --- CV ---


@dataclass
class RawResult:
    oof: np.ndarray  # (期間ブロック × 記事, 62) float32
    test: np.ndarray  # (記事, 62) float32
    models: dict[str, GbdtFitted | MlpFitted]
    states: dict[str, object]


def forecast_all(
    data: Dataset,
    recipe: RecipeConfig,
    common: CommonConfig,
    observed: Mapping[str, Mapping[str, str]],
    run_id: str,
) -> RawResult:
    """全起点と test の生予測。学習・予測の入力が、不変条件の検査で観測したものと同じことを確かめる。

    test の起点には入力の末尾より後の値が存在せず、壊して比べる検査ができない。ハッシュの記録だけ残す。
    """
    factory = make_factory(recipe, common)
    n = len(data.series.pages)
    blocks = [np.full((n, HORIZON_DAYS), np.nan, dtype=np.float32)]
    models: dict[str, GbdtFitted | MlpFitted] = {}
    states: dict[str, object] = {}
    test = np.empty(0)
    for origin in (*build_origins(), forecast_test_origin()):
        t0 = time.perf_counter()
        pred, fitted = forecast_origin(data.series, origin, factory)
        used = {**fitted.fingerprint(), "prediction": array_sha256(pred)}
        if origin.name != "test":
            check_used_inputs(recipe.model_kind, origin.name, observed, used)
        state: dict[str, object] = {"fingerprint": used}
        if isinstance(fitted, GbdtFitted | MlpFitted):
            models[origin.name] = fitted
            state["model"] = fitted.info
        if origin.name == "test":
            test = pred.astype(np.float32)
        else:
            blocks.append(pred.astype(np.float32))
            score = pooled_smape(target_view(data.series, origin), np.maximum(pred, 0.0))
            state["smape_clipped"] = score
            print(f"[{run_id}] {origin.name}: {score:.4f}", flush=True)
        state["seconds"] = round(time.perf_counter() - t0, 1)
        states[origin.name] = state
    return RawResult(np.concatenate(blocks), test, models, states)


def check_parent_inputs(
    store: RunStore,
    parent: str,
    recipe: RecipeConfig,
    observed: Mapping[str, Mapping[str, str]],
) -> None:
    """親 run が記録した実行時のハッシュを、この run の検査で観測したものと照合する。"""
    path = store.artifact_path(parent, "states.json")  # ログのハッシュと照合してから読む
    states = json.loads(path.read_text(encoding="utf-8"))["origins"]
    for o in build_origins():
        check_used_inputs(recipe.model_kind, o.name, observed, states[o.name]["fingerprint"])


def run_cv(
    recipe_name: str,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    dataset: Dataset | None = None,
) -> ExperimentRecord:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    recipe = bundle.recipes[recipe_name]
    model_recipes = model_recipes_of(recipe, bundle)
    run_id = format_run_id(recipe_name, attempt)
    data = load_dataset() if dataset is None else dataset
    origins = build_origins()
    n = len(data.series.pages)
    splits = block_splits(n, len(origins))
    split_hash = array_sha256(split_roles(n * (len(origins) + 1), splits))
    assess = make_assess(data)
    store = RunStore(COMPETITION_DIR)

    parents = [format_run_id(p, attempt) for p in recipe.parents]
    inputs: dict[str, str] = {}
    dependencies: dict[str, ExecutionContract] = {}
    for parent, parent_recipe in zip(parents, model_recipes, strict=False):
        inputs.update(store.input_hashes(parent, *RAW_ARTIFACTS))
        execution = build_source_spec(data, parent_recipe, bundle).execution
        assert execution is not None
        dependencies[parent] = execution
    source = build_source_spec(data, recipe, bundle)
    contract = cv_contract(n, recipe, bundle.common)

    t0 = time.perf_counter()
    with reserve_cv(
        store,
        run_id,
        source,
        inputs,
        bundle.to_selection_plan(attempt),
        dependency_contracts=dependencies or None,
    ) as (reservation, start):
        assert start.recorder is not None
        hashes = {"data_hash": data.data_hash, "split_hash": split_hash}
        observed = record_invariants(start.recorder, data, model_recipes, bundle.common, hashes)
        if not parents:
            raw = forecast_all(data, recipe, bundle.common, observed, run_id)
        else:
            for parent, parent_recipe in zip(parents, model_recipes, strict=True):
                checked = observed_for(observed, parent_recipe, model_recipes)
                check_parent_inputs(store, parent, parent_recipe, checked)
            raw = RawResult(
                combine_raw([store.load_array(p, "oof_raw.npy") for p in parents]),
                combine_raw([store.load_array(p, "test_raw.npy") for p in parents]),
                {},
                {"parents": parents},
            )
        record_raw_check(start.recorder, {"oof_raw": raw.oof[n:], "test_raw": raw.test}, hashes)
        oof = apply_postprocess(raw.oof, recipe.postprocess)
        test_pred = apply_postprocess(raw.test, recipe.postprocess)
        y = stacked_target(data.series, origins)
        fold_scores = [pooled_smape(y[va], oof[va]) for _, va in splits]
        record = ExperimentRecord(
            competition_id=COMPETITION_ID,
            run_id=run_id,
            metric=METRIC,
            greater_is_better=False,
            data_version=DATA_VERSION,
            data_hash=data.data_hash,
            split_version=SPLIT_VERSION,
            split_hash=split_hash,
            seed=bundle.common.seed,
            hypothesis=recipe.description,
            changed_one_thing=recipe.changed_one_thing,
            model=f"post({'+'.join(parents)})" if parents else recipe.model_kind,
            params={
                "recipe": recipe.to_dict(),
                "common": bundle.common.to_dict(),
                "plan": bundle.plan_file,
                "parents": parents,
                "mean_fold": float(np.mean(fold_scores)),
            },
            fold_scores=fold_scores,
            oof_score=pooled_smape(y[n:], oof[n:]),
            runtime_sec=round(time.perf_counter() - t0, 3),
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
        )

        def write(out_dir: Path) -> None:
            np.save(out_dir / "oof.npy", oof)
            np.save(out_dir / "oof_raw.npy", raw.oof)
            np.save(out_dir / "test_pred.npy", test_pred)
            np.save(out_dir / "test_raw.npy", raw.test)
            (out_dir / "states.json").write_text(
                dumps({"origins": raw.states, "postprocess": recipe.postprocess}),
                encoding="utf-8",
                newline="\n",
            )
            for name, fitted in raw.models.items():
                fitted.save(out_dir / model_file_name(recipe.model_kind, name))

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
    receipt_path: Path,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    dataset: Dataset | None = None,
) -> Selection:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset() if dataset is None else dataset
    selection = select_runs(
        RunStore(COMPETITION_DIR), bundle.to_selection_plan(attempt), make_assess(data)
    )
    write_selection(receipt_path, selection)
    return selection


def export_contract(
    data: Dataset, recipes: Sequence[RecipeConfig], common: CommonConfig
) -> ArtifactContract:
    rules: dict[str, Any] = {
        "export_meta.json": JsonSchema(
            required_keys=("winner", "model_runs", "postprocess", "raw_parity_max_abs"),
            root_type="object",
        ),
        "submission.csv": TableSchema(
            columns=SUBMISSION_COLUMNS,
            id_column="Id",
            unique_id=True,
            expected_ids=[str(i) for i in data.key.sample_ids],
            expected_rows=len(data.key.sample_ids),
            non_null_columns=SUBMISSION_COLUMNS,
            finite_numeric_columns=("Visits",),
            numeric_bounds={"Visits": (0.0, None)},
        ),
    }
    roles: dict[str, ArtifactRole] = {"submission.csv": "submission"}
    for recipe in recipes:
        if recipe.model_kind in MODEL_SUFFIX:
            name = model_file_name(recipe.model_kind, "test")
            rules[name] = model_validator(recipe, common)
            roles[name] = "model"
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def run_export(
    export_id: str,
    receipt_path: Path,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    dataset: Dataset | None = None,
) -> Path:
    """選定 run の test モデルを読み込んで予測し直し、保存済みの test 予測と照合して提出を作る。"""
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset() if dataset is None else dataset
    store = RunStore(COMPETITION_DIR)
    winner = str(json.loads(receipt_path.read_text(encoding="utf-8"))["winner"])
    recipe = recipe_of(winner, bundle)
    model_recipes = model_recipes_of(recipe, bundle)
    model_runs = {format_run_id(r.name, attempt): r for r in model_recipes}
    contract = export_contract(data, model_recipes, bundle.common)
    origin = forecast_test_origin()
    model_names = {
        run: model_file_name(r.model_kind, "test")
        for run, r in model_runs.items()
        if r.model_kind in MODEL_SUFFIX
    }

    def predict_raw(model_dir: Path) -> np.ndarray:
        """保存したモデル（統計量のレシピは履歴から計算し直す）で test の生予測を作る。"""
        history = history_view(data.series, origin)
        raws: list[np.ndarray] = []
        for run, r in model_runs.items():
            if run in model_names:
                fitted = load_fitted(model_dir / model_names[run], history, r)
            else:
                fitted = make_factory(r, bundle.common)(history)
            raws.append(fitted.predict(origin.valid_days()).astype(np.float32))
        return combine_raw(raws)

    cache: dict[str, np.ndarray] = {}

    def write(out_dir: Path, _winner: ExperimentRecord) -> None:
        for run, name in model_names.items():
            src = store.artifact_path(run, name)  # ログのハッシュと照合してから使う
            (out_dir / name).write_bytes(src.read_bytes())
        raw = predict_raw(out_dir)
        saved_raw = store.load_array(winner, "test_raw.npy")
        gap = float(np.max(np.abs(raw - saved_raw) / np.maximum(np.abs(saved_raw), 1.0)))
        if gap > 1e-6:
            raise ValueError(f"export の生予測が CV run と一致しません（最大の相対差 {gap:.2e}）")
        cache["raw"] = raw
        final = apply_postprocess(raw, recipe.postprocess)
        if not np.array_equal(final, store.load_array(winner, "test_pred.npy")):
            raise ValueError(f"export の最終予測が選定 run {winner} の test_pred.npy と違います")
        meta = {
            "winner": winner,
            "model_runs": list(model_runs),
            "postprocess": recipe.postprocess,
            "raw_parity_max_abs": gap,
        }
        (out_dir / "export_meta.json").write_text(dumps(meta), encoding="utf-8", newline="\n")
        write_submission(out_dir / "submission.csv", data.key, final)

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        hashes = {"data_hash": data.data_hash}
        record_invariants(recorder, data, model_recipes, bundle.common, hashes)
        record_raw_check(recorder, {"test_raw": cache["raw"]}, hashes)
        path = out_dir / "submission.csv"
        saved = read_submission(path, data.key)
        models = {name: out_dir / name for name in model_names.values()}
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=apply_postprocess(predict_raw(out_dir), recipe.postprocess).astype(np.float64),
            right=saved,
            left_label="reloaded_model",
            right_label="saved_submission",
            atol=0.0,
            rtol=0.0,
            subject_paths={**models, "submission.csv": path},
        )
        recorder.verify_parity(
            "export_selected_prediction",
            boundary="export_reload",
            left=store.load_array(winner, "test_pred.npy").astype(np.float64),
            right=saved,
            left_label=f"selected_run_{winner}_test_pred",
            right_label="saved_submission",
            atol=0.0,
            rtol=0.0,
            subject_hashes={"selected_test_pred": store.record(winner).artifacts["test_pred.npy"]},
            subject_paths={"submission.csv": path},
        )

    def validate_outputs(out_dir: Path) -> None:
        read_submission(out_dir / "submission.csv", data.key)

    out_dir = publish_export(
        store,
        export_id,
        plan=bundle.to_selection_plan(attempt),
        receipt=receipt_path,
        assess=make_assess(data),
        source=build_source_spec(data, recipe, bundle),
        write=write,
        required_outputs=(
            *model_names.values(),
            "export_meta.json",
            "submission.csv",
        ),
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


def write_cv_submission(run_id: str, out_path: Path) -> None:
    """公開済み CV run の test 予測から提出 CSV を作り、読み直して一致を確かめる。"""
    data = load_dataset()
    store = RunStore(COMPETITION_DIR)
    if store.record(run_id).data_hash != data.data_hash:
        raise ValueError(f"{run_id}: data_hash が一致しません")
    pred = store.load_array(run_id, "test_pred.npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(out_path, data.key, pred)
    if not np.array_equal(read_submission(out_path, data.key), pred.astype(np.float64)):
        raise ValueError("書いた提出 CSV が test_pred.npy と一致しません")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#028 Quality Gate v3 実験入口")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--recipe", nargs="+")
    group.add_argument("--select", action="store_true")
    group.add_argument("--export", metavar="EXPORT_ID")
    group.add_argument("--submission-from-cv", nargs=2, metavar=("RUN_ID", "OUT"))
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    if (args.select or args.export) and args.receipt is None:
        parser.error("--select / --export には --receipt が必要です")

    if args.submission_from_cv:
        run_id, out = args.submission_from_cv
        write_cv_submission(run_id, Path(out))
        print(f"WROTE {out}")
    elif args.recipe:
        data = load_dataset()
        for name in args.recipe:
            rec = run_cv(name, plan_file=args.plan, attempt=args.attempt, dataset=data)
            print(
                f"PUBLISHED {rec.run_id}: pooled={rec.oof_score:.5f} "
                f"folds={[round(s, 4) for s in rec.fold_scores]} sec={rec.runtime_sec:.0f}",
                flush=True,
            )
    elif args.select:
        sel = run_selection(args.receipt, plan_file=args.plan, attempt=args.attempt)
        print(f"SELECTED winner={sel.winner} scores={sel.scores}")
    else:
        out = run_export(args.export, args.receipt, plan_file=args.plan, attempt=args.attempt)
        print(f"PUBLISHED EXPORT {args.export}: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
