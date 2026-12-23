"""#039 Quick, Draw! の Quality Gate v3 実験入口。

- `--recipe E00 [E01 ...] [--attempt r2] [--plan selection.toml]`
- `--select --receipt outputs/selection-p4.json`
- `--export F00 --receipt <選定記録>`
- `--submission-from-cv <run_id> <出力 CSV>`（P3 の初回 Late 用）

レシピ名と run_id を分ける。run_id は `<レシピ>[-<attempt>]`。

評価の契約:
- 主指標は、3 組の外側検証を合わせた全行の MAP@3（pooled）。未認識の絵も含める
- checkpoint は内側 holdout の MAP@3 で選ぶ。外側の検証行は採点だけに使う
- test の確率は 3 組のモデルの平均。上位 3 候補への変換は平均の後に 1 回だけ行う
- 学習と export は、計画が指す監査記録（`audit_p2.py`）とコード・設定・分割・学習入力が一致するときだけ動く
- export で保存モデルから推論し直した上位 3 候補は、提出 CSV と順序まで完全に一致しなければならない
"""

from __future__ import annotations

import argparse
import json
import re
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from data import (
    SUBMISSION_COLUMNS,
    Dataset,
    load_dataset,
    read_submission,
    record_cache_check,
    write_submission,
)
from metric import average, check_probabilities, map3, row_ap3, top_classes
from models import (
    CommonConfig,
    RecipeConfig,
    fit,
    load_model,
    predict,
    save_model,
    validate_model_file,
)
from pipeline import (
    check_fold_inputs,
    check_input_label_independent,
    check_render_row_local,
    check_train_state_validation_independent,
    fingerprint,
    prepare_fold,
)
from split import SPLIT_VERSION, Repeat, build_repeats, verify_drawing_groups_disjoint

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    ValidatorContract,
    canonical_sha256,
)
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256, peak_memory_mb
from kumite.quality_gates import (
    AssessOOF,
    ExecutionContract,
    Selection,
    SelectionPlan,
    SourceSpec,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_export,
    write_selection,
)
from kumite.runs import RunStore

COMPETITION_ID = "039"
# CODE_DIR は検証器などの関数の定義元。COMPETITION_DIR は計画・データ・成果物の置き場とソースの根。
# 本番では同じディレクトリ（テストでは COMPETITION_DIR だけを一時ディレクトリに差し替える）。
CODE_DIR = Path(__file__).resolve().parents[1]
COMPETITION_DIR = CODE_DIR
DEFAULT_PLAN = "selection.toml"
DATA_VERSION = "simplified-strokes-v1"
METRIC = "map@3"
CHECK_ROWS = 2048  # 入力の検査に使う枚数
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
SOURCE_FILES = (
    "quality-gates.toml",
    "source_files.json",
    "src/audit_p2.py",
    "src/data.py",
    "src/experiment.py",
    "src/metric.py",
    "src/models.py",
    "src/pipeline.py",
    "src/render.py",
    "src/split.py",
)
PROB_ARTIFACTS = ("oof_prob.npy", "test_prob.npy")
Audited = dict[str, dict[str, object]]  # レシピ → 組 → 監査した学習入力の指紋


# --- 計画 ---


@dataclass(frozen=True)
class PlanBundle:
    plan_file: str
    audit_file: str
    tolerance: float
    candidates: tuple[str, ...]
    valid_per_class: int
    inner_per_class: int
    common: CommonConfig
    recipes: dict[str, RecipeConfig]

    def split_config(self) -> dict[str, object]:
        return {
            "version": SPLIT_VERSION,
            "valid_per_class": self.valid_per_class,
            "inner_per_class": self.inner_per_class,
        }

    def to_selection_plan(self, attempt: str | None = None) -> SelectionPlan:
        return SelectionPlan(
            candidates=tuple(format_run_id(c, attempt) for c in self.candidates),
            tolerance=self.tolerance,
            score_basis="pooled",
            configuration={
                "plan_file": self.plan_file,
                "attempt": attempt,
                "split": self.split_config(),
                "metric": METRIC,
                "higher_is_better": True,
                "common": self.common.to_dict(),
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )


def load_plan(comp_dir: Path, plan_file: str = DEFAULT_PLAN) -> PlanBundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    if raw["split"]["version"] != SPLIT_VERSION or raw["metric"] != METRIC:
        raise ValueError("計画の split / metric がコードと一致しません")
    if raw["score_basis"] != "pooled" or raw["higher_is_better"] is not True:
        raise ValueError("このコンペの選定は pooled の MAP@3（大きいほど良い）に固定しています")
    recipes: dict[str, RecipeConfig] = {}
    for name, item in raw["recipes"].items():
        fields: dict[str, Any] = {**item, "parents": tuple(item.get("parents", ()))}
        recipes[name] = RecipeConfig(name=name, **fields)
    candidates = tuple(str(x) for x in raw["candidates"])
    for name in candidates:
        for parent in recipes[name].parents:
            if recipes[parent].parents:
                raise ValueError(f"{name}: blend を blend の親にはできません")
    return PlanBundle(
        plan_file=plan_file,
        audit_file=str(raw["audit"]),
        tolerance=float(raw["tolerance"]),
        candidates=candidates,
        valid_per_class=int(raw["split"]["valid_per_class"]),
        inner_per_class=int(raw["split"]["inner_per_class"]),
        common=CommonConfig(**raw["common"]),
        recipes=recipes,
    )


def format_run_id(recipe: str, attempt: str | None = None) -> str:
    if attempt is None:
        return recipe
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"attempt は英数字と _ のみ: {attempt!r}")
    return f"{recipe}-{attempt}"


def recipe_of(run_id: str, bundle: PlanBundle) -> RecipeConfig:
    return bundle.recipes[run_id.split("-", 1)[0]]


# --- 評価の対象 ---


@dataclass(frozen=True)
class Evaluation:
    """採点の正本。OOF の行は、組 0・1・2 の外側検証を順につないだもの。"""

    data: Dataset
    repeats: list[Repeat]
    rows: np.ndarray
    label: np.ndarray
    bounds: tuple[tuple[int, int], ...]
    split_hash: str

    def scores(self, prob: np.ndarray) -> tuple[list[float], float]:
        return [map3(self.label[a:b], prob[a:b]) for a, b in self.bounds], map3(self.label, prob)


def make_evaluation(data: Dataset, bundle: PlanBundle) -> Evaluation:
    repeats = build_repeats(
        data.label,
        data.digest,
        data.key_id,
        data.test_digest,
        len(data.classes),
        valid_per_class=bundle.valid_per_class,
        inner_per_class=bundle.inner_per_class,
    )
    rows = np.concatenate([r.valid for r in repeats])
    ends = np.cumsum([len(r.valid) for r in repeats]).tolist()
    parts = {
        f"{name}{k}": array_sha256(getattr(r, name))
        for k, r in enumerate(repeats)
        for name in ("pool", "inner", "valid")
    }
    return Evaluation(
        data=data,
        repeats=repeats,
        rows=rows,
        label=data.label[rows],
        bounds=tuple(zip([0, *ends[:-1]], ends, strict=True)),
        split_hash=canonical_sha256(parts),
    )


def make_assess(ev: Evaluation) -> AssessOOF:
    """保存済みの OOF を、正本の行・ラベル・分割と照合してから採点する。

    学習プール全行を含む密な OOF は大きすぎるので、外側検証の行だけを行番号つきで保存している。
    """

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if record.data_hash != ev.data.data_hash or record.split_hash != ev.split_hash:
            raise ValueError("データか分割のハッシュが記録と一致しません")
        rows = np.load(artifact("oof_rows.npy"), allow_pickle=False)
        if rows.dtype != np.int64 or not np.array_equal(rows, ev.rows):
            raise ValueError("OOF の行番号が外側検証の行と一致しません")
        prob = np.load(artifact("oof_prob.npy"), allow_pickle=False)
        check_probabilities(prob, len(ev.rows), len(ev.data.classes))
        return ev.scores(prob)

    return assess


def build_source_spec(ev: Evaluation, recipe: RecipeConfig, bundle: PlanBundle) -> SourceSpec:
    training: dict[str, object] = {
        "recipe": recipe.to_dict(),
        "common": bundle.common.to_dict(),
        "split": bundle.split_config(),
        "split_hash": ev.split_hash,
    }
    return SourceSpec(
        root=COMPETITION_DIR,
        files=tuple(sorted({*SOURCE_FILES, bundle.plan_file, bundle.audit_file})),
        settings={"recipe": recipe.name, "plan": bundle.plan_file},
        import_roots=("src",),
        execution=ExecutionContract(data_hash=ev.data.data_hash, training=training),
    )


# --- 監査記録との照合 ---


def audit_subject(ev: Evaluation, bundle: PlanBundle) -> dict[str, object]:
    """監査の対象（コード・計画・設定・データ・分割）。監査時に記録し、実行時に作り直して照合する。"""
    return {
        "source_files": {
            name: file_sha256(COMPETITION_DIR / name)
            for name in sorted({*SOURCE_FILES, bundle.plan_file})
        },
        "configuration": bundle.to_selection_plan().configuration,
        "data_hash": ev.data.data_hash,
        "split_hash": ev.split_hash,
    }


def read_audit(ev: Evaluation, bundle: PlanBundle) -> Audited:
    """監査記録を読み、今のコード・計画・データ・分割と一致することを確かめて、学習入力の指紋を返す。"""
    path = COMPETITION_DIR / bundle.audit_file
    if not path.is_file():
        raise FileNotFoundError(f"監査記録がありません（先に src/audit_p2.py を実行）: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    for key, value in audit_subject(ev, bundle).items():
        if doc[key] != json.loads(json.dumps(value)):
            raise ValueError(f"{bundle.audit_file}: 監査した {key} と、今の {key} が一致しません")
    return {
        name: item["train_state_validation_independence"] for name, item in doc["recipes"].items()
    }


def check_audited(audited: Audited, recipe: str, repeat: str, actual: dict[str, str]) -> None:
    if audited[recipe][repeat] != actual:
        raise ValueError(f"{recipe} {repeat}: 学習入力が、監査した指紋と一致しません")


# --- 成果物の契約 ---


def model_name(recipe: str, repeat: int) -> str:
    return f"model_{recipe}_{repeat}.npz"


def model_rules(recipes: Sequence[RecipeConfig], n_repeats: int, n_classes: int) -> dict[str, Any]:
    rules: dict[str, Any] = {}
    for recipe in recipes:
        validator_id = f"quickdraw039_{recipe.model_kind}_v1"
        rule = ValidatorContract(
            validator_id=validator_id,
            source=SourceSpec(
                root=CODE_DIR,
                files=("src/data.py", "src/metric.py", "src/models.py", "src/render.py"),
                settings={"validator": validator_id},
                import_roots=("src",),
            ),
            validate=validate_model_file,
            settings={"model_kind": recipe.model_kind, "n_classes": n_classes},
        )
        rules.update({model_name(recipe.name, k): rule for k in range(n_repeats)})
    return rules


def prob_schema(n_rows: int, n_classes: int) -> ArraySchema:
    return ArraySchema(shape=(n_rows, n_classes), dtype="float32", min_value=0.0, max_value=1.0)


def cv_contract(ev: Evaluation, recipe: RecipeConfig) -> ArtifactContract:
    n_classes = len(ev.data.classes)
    trained = () if recipe.parents else (recipe,)
    return ArtifactContract(
        rules={
            "oof_rows.npy": ArraySchema(shape=(len(ev.rows),), dtype="int64", min_value=0),
            "oof_prob.npy": prob_schema(len(ev.rows), n_classes),
            "test_prob.npy": prob_schema(len(ev.data.test), n_classes),
            "states.json": JsonSchema(required_keys=("repeats",), root_type="object"),
            **model_rules(trained, len(ev.repeats), n_classes),
        },
        allow_extra=False,
    )


def export_contract(
    ev: Evaluation, components: Sequence[RecipeConfig], key_ids: np.ndarray
) -> ArtifactContract:
    models = model_rules(components, len(ev.repeats), len(ev.data.classes))
    roles: dict[str, ArtifactRole] = {name: "model" for name in models}
    roles["submission.csv"] = "submission"
    return ArtifactContract(
        rules={
            **models,
            "test_prob.npy": prob_schema(len(ev.data.test), len(ev.data.classes)),
            "submission.csv": TableSchema(
                columns=SUBMISSION_COLUMNS,
                id_column="key_id",
                unique_id=True,
                expected_ids=[str(k) for k in key_ids.tolist()],
                expected_rows=len(key_ids),
                non_null_columns=SUBMISSION_COLUMNS,
            ),
        },
        roles=roles,
        allow_extra=False,
    )


# --- 検査 ---


def check_samples(ev: Evaluation) -> tuple[np.ndarray, np.ndarray]:
    """入力の検査に使う（外側検証の行, test の行）。"""
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(ev.rows, min(CHECK_ROWS, len(ev.rows)), replace=False))
    return sample, np.arange(min(CHECK_ROWS, len(ev.data.test)))


def record_invariants(
    recorder: CheckRecorder,
    ev: Evaluation,
    recipes: Sequence[RecipeConfig],
    common: CommonConfig,
    audited: Audited,
) -> None:
    """不変条件を、学習・推論が使う関数と分割そのものに対して検査する。"""
    data = ev.data
    hashes = {"data_hash": data.data_hash, "split_hash": ev.split_hash}
    sample, test_sample = check_samples(ev)

    def train_state() -> dict[str, object]:
        states = {
            r.name: check_train_state_validation_independent(data, ev.repeats, r) for r in recipes
        }
        for name, state in states.items():
            if state != audited[name]:
                raise ValueError(f"{name}: 学習入力が、監査した指紋と一致しません")
        return dict(states)

    recorder.run(
        "split_drawing_group_disjoint",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=lambda: verify_drawing_groups_disjoint(ev.repeats, data.digest, data.test_digest),
    )
    recorder.run(
        "input_label_independence",
        kind="invariant",
        boundary="feature_build",
        subject_hashes=hashes,
        check=lambda: {
            r.name: check_input_label_independent(data, sample, r, common) for r in recipes
        },
    )
    recorder.run(
        "render_row_locality",
        kind="invariant",
        boundary="feature_build",
        subject_hashes=hashes,
        check=lambda: {
            r.name: {
                "train": check_render_row_local(data.train, sample, r, common),
                "test": check_render_row_local(data.test, test_sample, r, common),
            }
            for r in recipes
        },
    )
    recorder.run(
        "train_state_validation_independence",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=train_state,
    )


def record_probability_check(recorder: CheckRecorder, data: Dataset, **probs: np.ndarray) -> None:
    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={
            "data_hash": data.data_hash,
            **{name: array_sha256(p) for name, p in probs.items()},
        },
        check=lambda: {
            name: check_probabilities(p, len(p), len(data.classes)) for name, p in probs.items()
        },
    )


# --- CV ---


def frequency_weighted_map3(ev: Evaluation, prob: np.ndarray) -> float:
    """train のクラス件数で重み付けした MAP@3（参考）。検証はクラス均等なので、偏りへの感度を見る。"""
    n_classes = len(ev.data.classes)
    weight = np.bincount(ev.data.label, minlength=n_classes)[ev.label]
    return float(np.average(row_ap3(ev.label, top_classes(prob)), weights=weight))


def train_repeats(
    ev: Evaluation,
    recipe: RecipeConfig,
    common: CommonConfig,
    run_id: str,
    model_dir: Path,
    audited: Audited,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    """組ごとに学習し、外側検証と test の確率を返す。モデルは model_dir に書く。"""
    data = ev.data
    n_classes = len(data.classes)
    oof: list[np.ndarray] = []
    test: list[np.ndarray] = []
    states: list[dict[str, object]] = []
    every = np.arange(len(data.test))
    for k, repeat in enumerate(ev.repeats):
        t0 = time.perf_counter()
        inputs = prepare_fold(data, repeat, recipe)
        # 不変条件の検査とは別に作り直した入力なので、実際に渡すものをここで照合する
        check_fold_inputs(data, repeat, recipe, inputs)
        used = fingerprint(inputs)
        check_audited(audited, recipe.name, f"repeat{k}", used)
        model, info = fit(
            inputs, data.train, recipe, common, n_classes, common.seed + k, f"[{run_id} r{k}]"
        )
        oof.append(predict(model, data.train, repeat.valid, recipe, common))
        test.append(predict(model, data.test, every, recipe, common))
        save_model(model_dir / model_name(recipe.name, k), model)
        seconds = round(time.perf_counter() - t0, 1)
        score = map3(data.label[repeat.valid], oof[-1])
        raw = {
            name: {"sha256": array_sha256(p), **check_probabilities(p, len(p), n_classes)}
            for name, p in (("valid", oof[-1]), ("test", test[-1]))
        }
        states.append(
            {
                "repeat": k,
                "map3": score,
                "seconds": seconds,
                **info,
                "inputs": used,
                "raw_prediction": raw,
            }
        )
        print(f"[{run_id}] 組 {k}: map3={score:.5f}（{seconds}s）", flush=True)
    return np.concatenate(oof), average(test), states


def run_cv(
    recipe_name: str,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    data: Dataset | None = None,
) -> ExperimentRecord:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    recipe = bundle.recipes[recipe_name]
    run_id = format_run_id(recipe_name, attempt)
    data = data or load_dataset(COMPETITION_DIR)
    ev = make_evaluation(data, bundle)
    audited = read_audit(ev, bundle)
    store = RunStore(COMPETITION_DIR)
    source = build_source_spec(ev, recipe, bundle)
    contract = cv_contract(ev, recipe)
    assess = make_assess(ev)

    parents = {format_run_id(p, attempt): bundle.recipes[p] for p in recipe.parents}
    inputs: dict[str, str] = {}
    dependency_contracts: dict[str, ExecutionContract] = {}
    for parent, parent_recipe in parents.items():
        inputs.update(store.input_hashes(parent, *PROB_ARTIFACTS))
        execution = build_source_spec(ev, parent_recipe, bundle).execution
        assert execution is not None
        dependency_contracts[parent] = execution

    t0 = time.perf_counter()
    with reserve_cv(
        store,
        run_id,
        source,
        inputs,
        bundle.to_selection_plan(attempt),
        dependency_contracts=dependency_contracts or None,
    ) as (reservation, start):
        recorder = start.recorder
        assert recorder is not None
        record_cache_check(data, recorder)
        record_invariants(
            recorder, ev, tuple(parents.values()) or (recipe,), bundle.common, audited
        )

        # モデルは公開時に一時ディレクトリへ移す。学習中は予約と同じ寿命の作業フォルダに置く
        work = COMPETITION_DIR / "outputs" / "work" / run_id
        work.mkdir(parents=True, exist_ok=False)
        try:
            if parents:
                oof = average([store.load_array(p, "oof_prob.npy") for p in parents])
                test = average([store.load_array(p, "test_prob.npy") for p in parents])
                states: list[dict[str, object]] = [{"parents": sorted(parents)}]
            else:
                oof, test, states = train_repeats(ev, recipe, bundle.common, run_id, work, audited)
            record_probability_check(recorder, data, oof=oof, test=test)
            fold_scores, pooled = ev.scores(oof)
            recognized = data.recognized[ev.rows]
            record = ExperimentRecord(
                competition_id=COMPETITION_ID,
                run_id=run_id,
                metric=METRIC,
                greater_is_better=True,
                data_version=DATA_VERSION,
                data_hash=data.data_hash,
                split_version=SPLIT_VERSION,
                split_hash=ev.split_hash,
                seed=bundle.common.seed,
                hypothesis=recipe.description,
                changed_one_thing=recipe.changed_one_thing,
                model=recipe.model_kind,
                params={
                    "recipe": recipe.to_dict(),
                    "common": bundle.common.to_dict(),
                    "plan": bundle.plan_file,
                    "map3_recognized": map3(ev.label[recognized], oof[recognized]),
                    "map3_unrecognized": map3(ev.label[~recognized], oof[~recognized]),
                    "map3_train_frequency": frequency_weighted_map3(ev, oof),
                },
                fold_scores=fold_scores,
                oof_score=pooled,
                runtime_sec=round(time.perf_counter() - t0, 3),
                peak_memory_mb=peak_memory_mb(),
                code_version=code_version(REPO_ROOT),
                inputs=inputs,
            )

            def write(out_dir: Path) -> None:
                np.save(out_dir / "oof_rows.npy", ev.rows)
                np.save(out_dir / "oof_prob.npy", oof)
                np.save(out_dir / "test_prob.npy", test)
                (out_dir / "states.json").write_text(
                    json.dumps({"repeats": states}, ensure_ascii=False, indent=1), encoding="utf-8"
                )
                for path in work.iterdir():
                    (out_dir / path.name).write_bytes(path.read_bytes())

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
        finally:
            for path in work.iterdir():
                path.unlink()
            work.rmdir()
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
    receipt: Path, *, plan_file: str = DEFAULT_PLAN, attempt: str | None = None
) -> Selection:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    ev = make_evaluation(load_dataset(COMPETITION_DIR), bundle)
    selection = select_runs(
        RunStore(COMPETITION_DIR), bundle.to_selection_plan(attempt), make_assess(ev)
    )
    write_selection(receipt, selection)
    return selection


def predict_test(
    model_dir: Path, ev: Evaluation, components: Sequence[RecipeConfig], common: CommonConfig
) -> np.ndarray:
    """保存済みモデルから test の確率を作る（組の平均 → レシピの平均。CV と同じ順序）。"""
    every = np.arange(len(ev.data.test))
    n_classes = len(ev.data.classes)
    return average(
        [
            average(
                [
                    predict(
                        load_model(model_dir / model_name(r.name, k), r, n_classes),
                        ev.data.test,
                        every,
                        r,
                        common,
                    )
                    for k in range(len(ev.repeats))
                ]
            )
            for r in components
        ]
    )


def run_export(
    export_id: str, receipt: Path, *, plan_file: str = DEFAULT_PLAN, attempt: str | None = None
) -> Path:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset(COMPETITION_DIR)
    ev = make_evaluation(data, bundle)
    audited = read_audit(ev, bundle)
    store = RunStore(COMPETITION_DIR)
    winner = str(json.loads(receipt.read_text(encoding="utf-8"))["winner"])
    recipe = recipe_of(winner, bundle)
    components = tuple(bundle.recipes[p] for p in recipe.parents) or (recipe,)
    contract = export_contract(ev, components, data.test_key_id)
    names = [model_name(r.name, k) for r in components for k in range(len(ev.repeats))]

    def write(out_dir: Path, _winner: ExperimentRecord) -> None:
        for r in components:
            run_id = format_run_id(r.name, attempt)
            for k in range(len(ev.repeats)):
                name = model_name(r.name, k)
                (out_dir / name).write_bytes(store.artifact_path(run_id, name).read_bytes())
        prob = store.load_array(winner, "test_prob.npy")  # ログのハッシュと照合して読む
        np.save(out_dir / "test_prob.npy", prob)
        write_submission(
            out_dir / "submission.csv", data.test_key_id, top_classes(prob), data.classes
        )

    def validate_outputs(out_dir: Path) -> None:
        saved = read_submission(out_dir / "submission.csv", data.test_key_id, data.classes)
        if not np.array_equal(saved, top_classes(np.load(out_dir / "test_prob.npy"))):
            raise ValueError("提出 CSV の候補が、保存した確率の上位 3 件と一致しません")

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        record_cache_check(data, recorder)
        record_invariants(recorder, ev, components, bundle.common, audited)
        saved = np.load(out_dir / "test_prob.npy")
        record_probability_check(recorder, data, test=saved)
        again = predict_test(out_dir, ev, components, bundle.common)
        subjects = {n: out_dir / n for n in (*names, "test_prob.npy", "submission.csv")}
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=again,
            right=saved,
            left_label="reloaded_models",
            right_label="saved_test_prob",
            atol=1e-3,  # GPU の bfloat16 推論の揺れを許す
            rtol=0.0,
            subject_paths=subjects,
        )
        # 確率が許容差に収まっても、僅差の順位は入れ替わりうる。提出するのは順位なので完全一致を求める
        recorder.verify_parity(
            "export_top3_order",
            boundary="export_reload",
            left=top_classes(again),
            right=read_submission(out_dir / "submission.csv", data.test_key_id, data.classes),
            left_label="reloaded_models_top3",
            right_label="submission_top3",
            subject_paths=subjects,
        )

    out_dir = publish_export(
        store,
        export_id,
        plan=bundle.to_selection_plan(attempt),
        receipt=receipt,
        assess=make_assess(ev),
        source=build_source_spec(ev, recipe, bundle),
        write=write,
        required_outputs=(*names, "test_prob.npy", "submission.csv"),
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


def write_cv_submission(run_id: str, path: Path) -> None:
    """公開済み CV run の test 確率から提出 CSV を作る。"""
    data = load_dataset(COMPETITION_DIR)
    store = RunStore(COMPETITION_DIR)
    if store.record(run_id).data_hash != data.data_hash:
        raise ValueError(f"{run_id}: data_hash が一致しません")
    prob = store.load_array(run_id, "test_prob.npy")
    check_probabilities(prob, len(data.test), len(data.classes))
    top = top_classes(prob)
    write_submission(path, data.test_key_id, top, data.classes)
    if not np.array_equal(read_submission(path, data.test_key_id, data.classes), top):
        raise ValueError("書き出した提出 CSV が元の候補と一致しません")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#039 Quality Gate v3 実験入口")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--recipe", nargs="+")
    action.add_argument("--select", action="store_true")
    action.add_argument("--export", metavar="EXPORT_ID")
    action.add_argument("--submission-from-cv", nargs=2, metavar=("RUN_ID", "OUT"))
    parser.add_argument("--attempt")
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    if (args.select or args.export) and args.receipt is None:
        parser.error("--select と --export には --receipt が必要です")

    if args.submission_from_cv:
        run_id, out = args.submission_from_cv
        write_cv_submission(run_id, Path(out))
        print(f"WROTE {out}")
    elif args.recipe:
        data = load_dataset(COMPETITION_DIR)
        for name in args.recipe:
            rec = run_cv(name, plan_file=args.plan, attempt=args.attempt, data=data)
            folds = [round(s, 5) for s in rec.fold_scores]
            print(f"PUBLISHED {rec.run_id}: pooled={rec.oof_score:.5f} 組={folds}", flush=True)
    elif args.select:
        selection = run_selection(args.receipt, plan_file=args.plan, attempt=args.attempt)
        print(f"SELECTED winner={selection.winner} scores={selection.scores}")
    else:
        out_dir = run_export(args.export, args.receipt, plan_file=args.plan, attempt=args.attempt)
        print(f"PUBLISHED EXPORT {args.export}: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
