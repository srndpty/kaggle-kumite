"""#038 Humpback の Quality Gate v3 実験入口。

- `--recipe E00 [E01 ...] [--attempt r2] [--plan selection.toml]`
- `--select --receipt outputs/selection-p4.json`
- `--export F00 --receipt <選定記録>`
- `--submission-from-cv RUN_ID`（P3 の初回 Late 用。`outputs/submissions/<RUN_ID>.csv` に書く）

レシピ名と run_id を分ける。run_id は `<レシピ>[-<attempt>]`。

評価の契約:
- 主指標は、5 fold の外側クエリを合わせた全行の MAP@5（pooled）
- モデルは固定の更新回数で学習した最後の重み。内側クエリは new_whale の閾値だけに使う
- 保存した内側クエリの順位から閾値を計算し直し、記録と一致しなければ採点しない
- 内側・外側・テストのクエリは、その fold の学習に使った既知個体の画像だけをギャラリーにして採点する
- テストは fold ごとの「点数 − 閾値」の平均を個体の点数にし、0 の位置に new_whale を入れる
- 学習と export は、計画が指す監査記録（`audit.py`）とコード・設定・分割・学習入力が一致するときだけ動く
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
    TOP_K,
    Dataset,
    load_dataset,
    read_submission,
    record_cache_check,
    write_submission,
)
from models import (
    WEIGHTS_DIR,
    CommonConfig,
    Embedder,
    RecipeConfig,
    build_pretrained,
    embed,
    fit,
    load_model,
    save_model,
    validate_model_file,
    weights_asset,
)
from pipeline import (
    FoldPrediction,
    check_fold_inputs,
    check_query_row_local,
    check_train_state_validation_independent,
    fingerprint,
    prepare_fold,
    rank_fold,
)
from split import (
    SPLIT_VERSION,
    Fold,
    build_folds,
    check_gallery,
    photo_groups,
    similar_pairs,
    verify_folds,
)

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    ValidatorContract,
    canonical_sha256,
    verify_pinned_asset,
)
from kumite.experiments import ExperimentRecord
from kumite.open_set import fit_unknown_threshold, insert_unknown, single_truth_ap, top_ids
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

COMPETITION_ID = "038"
# CODE_DIR は検証器の定義元。COMPETITION_DIR は計画・データ・成果物の置き場（テストではこちらだけ差し替える）。
CODE_DIR = Path(__file__).resolve().parents[1]
COMPETITION_DIR = CODE_DIR
DEFAULT_PLAN = "selection.toml"
DATA_VERSION = "official-256x512-v1"
METRIC = "map@5"
CHECK_ROWS = 64
MARGIN_LIMIT = 2.001
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
SOURCE_FILES = (
    "quality-gates.toml",
    "source_files.json",
    "src/audit.py",
    "src/data.py",
    "src/experiment.py",
    "src/models.py",
    "src/pipeline.py",
    "src/split.py",
)
# 閾値の挿入や指標を変えると結果が変わる共通コード。監査記録と実行契約に固定する
SHARED_FILES = ("src/kumite/open_set.py",)
RANK_ARTIFACTS = ("oof_ids.npy", "oof_scores.npy", "inner_ids.npy", "inner_scores.npy")
Audited = dict[str, dict[str, dict[str, str]]]


# --- 計画 ---


@dataclass(frozen=True)
class PlanBundle:
    plan_file: str
    audit_file: str
    tolerance: float
    candidates: tuple[str, ...]
    split: dict[str, Any]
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
                "split": self.split,
                "metric": METRIC,
                "higher_is_better": True,
                "common": self.common.to_dict(),
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )

    def trained(self, recipe: RecipeConfig) -> RecipeConfig:
        """モデルを学習したレシピ（親があれば親）。"""
        return self.recipes[recipe.parent] if recipe.parent else recipe


def load_plan(comp_dir: Path, plan_file: str = DEFAULT_PLAN) -> PlanBundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    if raw["split"]["version"] != SPLIT_VERSION or raw["metric"] != METRIC:
        raise ValueError("計画の split / metric がコードと一致しません")
    if raw["score_basis"] != "pooled" or raw["higher_is_better"] is not True:
        raise ValueError("このコンペの選定は pooled の MAP@5（大きいほど良い）に固定しています")
    recipes = {name: RecipeConfig(name=name, **item) for name, item in raw["recipes"].items()}
    candidates = tuple(str(x) for x in raw["candidates"])
    if set(candidates) != set(recipes):
        raise ValueError("candidates とレシピの一覧が一致しません")
    for recipe in recipes.values():
        if recipe.parent:
            parent = recipes[recipe.parent]
            if parent.parent or parent.loss != recipe.loss:
                raise ValueError(f"{recipe.name}: 親は、同じ損失で学習したレシピに限ります")
    return PlanBundle(
        plan_file=plan_file,
        audit_file=str(raw["audit"]),
        tolerance=float(raw["tolerance"]),
        candidates=candidates,
        split=dict(raw["split"]),
        common=CommonConfig(**raw["common"]),
        recipes=recipes,
    )


def format_run_id(recipe: str, attempt: str | None = None) -> str:
    if attempt is None:
        return recipe
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"attempt は英数字と _ のみ: {attempt!r}")
    return f"{recipe}-{attempt}"


# --- 評価の対象 ---


@dataclass(frozen=True)
class Evaluation:
    """採点の正本。OOF の行は、fold 0〜4 の外側クエリを順につないだもの（内側も同じ順）。"""

    data: Dataset
    group: np.ndarray
    folds: tuple[Fold, ...]
    split_hash: str

    @property
    def sha(self) -> np.ndarray:
        return self.data.sha[: len(self.data.label)]

    @property
    def query_rows(self) -> np.ndarray:
        return np.concatenate([f.query for f in self.folds])

    @property
    def inner_rows(self) -> np.ndarray:
        return np.concatenate([f.inner for f in self.folds])

    def query_bounds(self) -> list[tuple[int, int]]:
        return _bounds([len(f.query) for f in self.folds])

    def inner_bounds(self) -> list[tuple[int, int]]:
        return _bounds([len(f.inner) for f in self.folds])

    def ranked(
        self, ids: np.ndarray, scores: np.ndarray, thresholds: Sequence[float]
    ) -> np.ndarray:
        """外側クエリの候補に、その fold の閾値で new_whale を差し込む。"""
        return np.concatenate(
            [
                insert_unknown(ids[a:b], scores[a:b], t, self.data.n_ids)
                for (a, b), t in zip(self.query_bounds(), thresholds, strict=True)
            ]
        )

    def row_ap(
        self, ids: np.ndarray, scores: np.ndarray, thresholds: Sequence[float]
    ) -> np.ndarray:
        return single_truth_ap(
            self.data.label[self.query_rows], self.ranked(ids, scores, thresholds)
        )

    def fit_thresholds(self, ids: np.ndarray, scores: np.ndarray) -> list[float]:
        """内側クエリの順位だけから、fold ごとの閾値を決める。"""
        truth = self.data.label[self.inner_rows]
        return [
            fit_unknown_threshold(truth[a:b], ids[a:b], scores[a:b], self.data.n_ids)[0]
            for a, b in self.inner_bounds()
        ]


def _bounds(sizes: Sequence[int]) -> list[tuple[int, int]]:
    ends = np.cumsum(sizes).tolist()
    return list(zip([0, *ends[:-1]], ends, strict=True))


def make_evaluation(data: Dataset, bundle: PlanBundle) -> Evaluation:
    n = len(data.label)
    pairs, sha = similar_pairs(data.phash[:n], data.thumb[:n]), data.sha[:n]
    group = photo_groups(pairs, data.label, data.n_ids, sha)
    options = {k: v for k, v in bundle.split.items() if k != "version"}
    folds = build_folds(data.label, group, data.n_ids, sha, **options)
    parts = {
        f"{name}{k}": array_sha256(getattr(f, name))
        for k, f in enumerate(folds)
        for name in ("train", "inner", "query")
    }
    return Evaluation(data, group, folds, canonical_sha256(parts))


def check_ranking(
    ids: np.ndarray, scores: np.ndarray, n_rows: int, n_ids: int
) -> dict[str, object]:
    """new_whale を差し込む前の候補を検査する（順位にすると NaN や範囲外が見えなくなるため）。"""
    if ids.shape != (n_rows, TOP_K) or scores.shape != ids.shape:
        raise ValueError(f"候補の形が不正です（{ids.shape}, {scores.shape}）")
    if ids.dtype != np.int64 or scores.dtype != np.float32:
        raise ValueError("候補の dtype が不正です")
    if ids.min() < 0 or ids.max() >= n_ids:
        raise ValueError("候補に、個体ではない番号が入っています")
    if not np.isfinite(scores).all() or np.abs(scores).max() > 1 + 1e-4:
        raise ValueError("類似度が有限ではないか、-1〜1 の範囲外です")
    if (scores[:, 1:] > scores[:, :-1]).any():
        raise ValueError("類似度が降順ではありません")
    return {"rows": n_rows, "min": float(scores.min()), "max": float(scores.max())}


def make_assess(ev: Evaluation) -> AssessOOF:
    """保存した順位を正本の分割と照合し、閾値を内側から計算し直して採点する。"""

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if record.data_hash != ev.data.data_hash or record.split_hash != ev.split_hash:
            raise ValueError("データか分割のハッシュが記録と一致しません")

        def load(name: str) -> np.ndarray:
            return np.load(artifact(name), allow_pickle=False)

        for name, rows in (("oof_rows.npy", ev.query_rows), ("inner_rows.npy", ev.inner_rows)):
            if not np.array_equal(load(name), rows):
                raise ValueError(f"{name} が分割のクエリと一致しません")
        oof_ids, oof_scores, inner_ids, inner_scores = (load(n) for n in RANK_ARTIFACTS)
        check_ranking(oof_ids, oof_scores, len(ev.query_rows), ev.data.n_ids)
        check_ranking(inner_ids, inner_scores, len(ev.inner_rows), ev.data.n_ids)
        thresholds = ev.fit_thresholds(inner_ids, inner_scores)
        if thresholds != load("thresholds.npy").tolist():
            raise ValueError("保存した閾値が、内側クエリから計算し直した値と一致しません")
        ap = ev.row_ap(oof_ids, oof_scores, thresholds)
        return [float(ap[a:b].mean()) for a, b in ev.query_bounds()], float(ap.mean())

    return assess


# --- 監査記録との照合 ---


def shared_hashes() -> dict[str, str]:
    return {name: file_sha256(REPO_ROOT / name) for name in SHARED_FILES}


def build_source_spec(ev: Evaluation, recipe: RecipeConfig, bundle: PlanBundle) -> SourceSpec:
    training: dict[str, object] = {
        "recipe": recipe.to_dict(),
        "common": bundle.common.to_dict(),
        "split": bundle.split,
        "split_hash": ev.split_hash,
        "shared_files": shared_hashes(),
    }
    return SourceSpec(
        root=COMPETITION_DIR,
        files=tuple(sorted({*SOURCE_FILES, bundle.plan_file, bundle.audit_file})),
        settings={"recipe": recipe.name, "plan": bundle.plan_file},
        import_roots=("src",),
        execution=ExecutionContract(data_hash=ev.data.data_hash, training=training),
    )


def audit_subject(ev: Evaluation, bundle: PlanBundle) -> dict[str, object]:
    """監査の対象。監査時に記録し、実行時に作り直して照合する。"""
    return {
        "source_files": {
            name: file_sha256(COMPETITION_DIR / name)
            for name in sorted({*SOURCE_FILES, bundle.plan_file})
        },
        "shared_files": shared_hashes(),
        "configuration": bundle.to_selection_plan().configuration,
        "data_hash": ev.data.data_hash,
        "split_hash": ev.split_hash,
    }


def read_audit(ev: Evaluation, bundle: PlanBundle) -> Audited:
    path = COMPETITION_DIR / bundle.audit_file
    if not path.is_file():
        raise FileNotFoundError(f"監査記録がありません（先に src/audit.py を実行）: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    for key, value in audit_subject(ev, bundle).items():
        if doc[key] != json.loads(json.dumps(value)):
            raise ValueError(f"{bundle.audit_file}: 監査した {key} と、今の {key} が一致しません")
    return doc["training_inputs"]


# --- 成果物の契約 ---


def model_name(k: int) -> str:
    return f"model_{k}.npz"


def model_rules(recipe: RecipeConfig, common: CommonConfig, n_folds: int) -> dict[str, Any]:
    frozen = recipe.loss == "frozen"
    validator_id = f"humpback038_{'frozen' if frozen else 'trained'}_v1"
    rule = ValidatorContract(
        validator_id=validator_id,
        source=SourceSpec(
            root=CODE_DIR,
            files=("src/models.py",),
            settings={"validator": validator_id},
            import_roots=("src",),
        ),
        validate=validate_model_file,
        settings={
            "backbone": common.backbone,
            "embedding": common.embedding,
            "frozen": frozen,
        },
    )
    return {model_name(k): rule for k in range(n_folds)}


def rank_rules(ev: Evaluation) -> dict[str, Any]:
    rules: dict[str, Any] = {
        "thresholds.npy": ArraySchema(
            shape=(len(ev.folds),), dtype="float64", min_value=-1.001, max_value=1.001
        )
    }
    for part, n in (("oof", len(ev.query_rows)), ("inner", len(ev.inner_rows))):
        rules[f"{part}_rows.npy"] = ArraySchema(shape=(n,), dtype="int64", min_value=0)
        rules[f"{part}_ids.npy"] = ArraySchema(
            shape=(n, TOP_K), dtype="int64", min_value=0, max_value=ev.data.n_ids - 1
        )
        rules[f"{part}_scores.npy"] = ArraySchema(
            shape=(n, TOP_K), dtype="float32", min_value=-1.001, max_value=1.001
        )
    return rules


def margin_schema(ev: Evaluation) -> ArraySchema:
    shape = (len(ev.data.test_names), ev.data.n_ids)
    return ArraySchema(
        shape=shape, dtype="float32", min_value=-MARGIN_LIMIT, max_value=MARGIN_LIMIT
    )


def cv_contract(ev: Evaluation, recipe: RecipeConfig, common: CommonConfig) -> ArtifactContract:
    return ArtifactContract(
        rules={
            **rank_rules(ev),
            "test_margin.npy": margin_schema(ev),
            "states.json": JsonSchema(required_keys=("folds",), root_type="object"),
            **({} if recipe.parent else model_rules(recipe, common, len(ev.folds))),
        },
        allow_extra=False,
    )


def export_contract(ev: Evaluation, recipe: RecipeConfig, common: CommonConfig) -> ArtifactContract:
    models = model_rules(recipe, common, len(ev.folds))
    names = ev.data.test_names
    roles: dict[str, ArtifactRole] = {name: "model" for name in models}
    roles["submission.csv"] = "submission"
    return ArtifactContract(
        rules={
            **models,
            "thresholds.npy": rank_rules(ev)["thresholds.npy"],
            "test_margin.npy": margin_schema(ev),
            "submission.csv": TableSchema(
                columns=SUBMISSION_COLUMNS,
                id_column="Image",
                unique_id=True,
                expected_ids=list(names),
                expected_rows=len(names),
                non_null_columns=SUBMISSION_COLUMNS,
            ),
        },
        roles=roles,
        allow_extra=False,
    )


# --- 検査 ---


def record_static_checks(
    recorder: CheckRecorder,
    ev: Evaluation,
    recipe: RecipeConfig,
    common: CommonConfig,
    audited: Audited,
) -> None:
    """学習を始める前に確かめられる検査（キャッシュ・重み・分割・学習入力・ギャラリー）。"""
    data, label = ev.data, ev.data.label
    hashes = {"data_hash": data.data_hash, "split_hash": ev.split_hash}
    record_cache_check(data, recorder)
    asset = weights_asset(common)
    weights = verify_pinned_asset(COMPETITION_DIR / WEIGHTS_DIR, asset, recorder=recorder)
    recorder.run(
        "external_assets",
        kind="asset",
        boundary="prepare",
        subject_hashes=weights,
        check=lambda: {"revision": asset.revision},
    )
    recorder.run(
        "model_load",
        kind="invariant",
        boundary="model_load",
        subject_hashes=weights,
        check=lambda: build_pretrained(COMPETITION_DIR, recipe, common)[1],
    )
    recorder.run(
        "split_query_gallery_disjoint",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=lambda: verify_folds(ev.folds, label, ev.group, data.n_ids, ev.sha),
    )

    def train_state() -> dict[str, object]:
        state = check_train_state_validation_independent(label, ev.folds, recipe)
        if state != audited[recipe.name]:
            raise ValueError("学習入力が、監査した指紋と一致しません")
        return dict(state)

    recorder.run(
        "train_state_validation_independence",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=train_state,
    )
    recorder.run(
        "gallery_excludes_new_whale",
        kind="invariant",
        boundary="prepare",
        subject_hashes=hashes,
        check=lambda: {
            f"fold{k}": dict(check_gallery(label, f.gallery(label), data.n_ids))
            for k, f in enumerate(ev.folds)
        },
    )


def check_margin(margin: np.ndarray, ev: Evaluation) -> dict[str, object]:
    if margin.shape != (len(ev.data.test_names), ev.data.n_ids) or margin.dtype != np.float32:
        raise ValueError("テストの点数の形か dtype が不正です")
    if not np.isfinite(margin).all():
        raise ValueError("テストの点数に NaN または Inf があります")
    if np.abs(margin).max() > MARGIN_LIMIT:
        raise ValueError("テストの点数が範囲外です（類似度と閾値の差は -2〜2）")
    return {"rows": len(margin), "min": float(margin.min()), "max": float(margin.max())}


def final_ranking(margin: np.ndarray, n_ids: int) -> np.ndarray:
    """平均した「点数 − 閾値」から、提出する 5 件を決める。0 未満の候補より前に new_whale を置く。"""
    ids, scores = top_ids(margin, TOP_K)
    return insert_unknown(ids, scores, 0.0, n_ids)


def average_margin(parts: Sequence[np.ndarray], ev: Evaluation) -> np.ndarray:
    total = np.zeros(parts[0].shape, dtype=np.float64)
    for part in parts:  # 平均で異常値が打ち消し合わないよう、1 つずつ検査する
        check_margin(part, ev)
        total += part
    return (total / len(parts)).astype(np.float32)


# --- CV ---


def predict_fold(model: Embedder, ev: Evaluation, fold: Fold, aggregate: str) -> FoldPrediction:
    data = ev.data
    vectors = embed(model, data.train, np.arange(len(data.label)))
    test = embed(model, data.test, np.arange(len(data.test_names)))
    return rank_fold(vectors, test, data.label, fold, aggregate)


def breakdown(ev: Evaluation, ap: np.ndarray) -> dict[str, float]:
    """既知・未知別と、ギャラリーにある枚数別の MAP@5（参考。選定には使わない）。"""
    label = ev.data.label
    truth = label[ev.query_rows]
    sizes = np.concatenate(
        [
            np.bincount(label[f.gallery(label)], minlength=ev.data.n_ids + 1)[label[f.query]]
            for f in ev.folds
        ]
    )
    masks = {
        "known": truth < ev.data.n_ids,
        "unknown": truth == ev.data.n_ids,
        "gallery_1": sizes == 1,
        "gallery_2_4": (sizes >= 2) & (sizes <= 4),
        "gallery_5_plus": sizes >= 5,
    }
    return {f"map5_{k}": float(ap[m].mean()) for k, m in masks.items() if m.any()}


def run_cv(
    recipe_name: str,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
    data: Dataset | None = None,
) -> ExperimentRecord:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    recipe, common = bundle.recipes[recipe_name], bundle.common
    trained = bundle.trained(recipe)
    run_id = format_run_id(recipe_name, attempt)
    data = data or load_dataset(COMPETITION_DIR)
    ev = make_evaluation(data, bundle)
    audited = read_audit(ev, bundle)
    store = RunStore(COMPETITION_DIR)
    source = build_source_spec(ev, recipe, bundle)
    contract = cv_contract(ev, recipe, common)
    assess = make_assess(ev)
    names = [model_name(k) for k in range(len(ev.folds))]

    inputs: dict[str, str] = {}
    dependency_contracts: dict[str, ExecutionContract] = {}
    parent = format_run_id(recipe.parent, attempt) if recipe.parent else ""
    if parent:
        inputs = store.input_hashes(parent, *names)
        execution = build_source_spec(ev, trained, bundle).execution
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
        record_static_checks(recorder, ev, recipe, common, audited)
        work = COMPETITION_DIR / "outputs" / "work" / run_id
        work.mkdir(parents=True, exist_ok=False)
        try:
            parts: list[FoldPrediction] = []
            states: list[dict[str, object]] = []
            locality: dict[str, object] = {}
            for k, fold in enumerate(ev.folds):
                t1 = time.perf_counter()
                state: dict[str, object] = {"fold": k}
                if parent:
                    path = store.artifact_path(parent, names[k])
                    model = load_model(path, common.backbone, common.embedding, False)
                else:
                    if recipe.loss == "frozen":
                        fresh, _ = build_pretrained(COMPETITION_DIR, recipe, common)
                    else:
                        fold_inputs = prepare_fold(data.label, fold, recipe)
                        check_fold_inputs(data.label, fold, recipe, fold_inputs)
                        used = fingerprint(fold_inputs)
                        if used != audited[recipe.name][f"fold{k}"]:
                            raise ValueError(f"fold {k}: 学習入力が、監査した指紋と一致しません")
                        fresh, info = fit(
                            fold_inputs,
                            data.train,
                            COMPETITION_DIR,
                            recipe,
                            common,
                            data.n_ids,
                            common.seed + k,
                            f"[{run_id} f{k}]",
                        )
                        state |= {**info, "inputs": used}
                    save_model(work / names[k], fresh)
                    # 採点と export が同じ経路になるよう、保存した重みを読み直して使う
                    frozen = recipe.loss == "frozen"
                    model = load_model(work / names[k], common.backbone, common.embedding, frozen)
                locality[f"fold{k}"] = check_query_row_local(
                    model, data.train, fold.query[:CHECK_ROWS]
                )
                parts.append(predict_fold(model, ev, fold, recipe.aggregate))
                state |= {
                    "threshold": parts[-1].threshold,
                    "seconds": round(time.perf_counter() - t1, 1),
                }
                states.append(state)
                print(f"[{run_id}] fold {k}: {state['seconds']}s", flush=True)

            recorder.run(
                "query_row_locality",
                kind="invariant",
                boundary="feature_build",
                subject_hashes={"data_hash": data.data_hash},
                check=lambda: locality,
            )
            oof_ids = np.concatenate([p.query_ids for p in parts])
            oof_scores = np.concatenate([p.query_scores for p in parts])
            inner_ids = np.concatenate([p.inner_ids for p in parts])
            inner_scores = np.concatenate([p.inner_scores for p in parts])
            thresholds = [p.threshold for p in parts]
            margin = average_margin([p.test_margin for p in parts], ev)
            recorder.run(
                "pre_postprocess",
                kind="invariant",
                boundary="pre_postprocess",
                subject_hashes={
                    "data_hash": data.data_hash,
                    "oof": array_sha256(oof_scores),
                    "inner": array_sha256(inner_scores),
                    "test": array_sha256(margin),
                },
                check=lambda: {
                    "oof": check_ranking(oof_ids, oof_scores, len(ev.query_rows), data.n_ids),
                    "inner": check_ranking(inner_ids, inner_scores, len(ev.inner_rows), data.n_ids),
                    "test": check_margin(margin, ev),
                },
            )
            ap = ev.row_ap(oof_ids, oof_scores, thresholds)
            record = ExperimentRecord(
                competition_id=COMPETITION_ID,
                run_id=run_id,
                metric=METRIC,
                greater_is_better=True,
                data_version=DATA_VERSION,
                data_hash=data.data_hash,
                split_version=SPLIT_VERSION,
                split_hash=ev.split_hash,
                seed=common.seed,
                hypothesis=recipe.description,
                changed_one_thing=recipe.changed_one_thing,
                model=f"{common.backbone}-{recipe.loss}",
                params={
                    "recipe": recipe.to_dict(),
                    "common": common.to_dict(),
                    "plan": bundle.plan_file,
                    **breakdown(ev, ap),
                },
                fold_scores=[float(ap[a:b].mean()) for a, b in ev.query_bounds()],
                oof_score=float(ap.mean()),
                runtime_sec=round(time.perf_counter() - t0, 3),
                peak_memory_mb=peak_memory_mb(),
                code_version=code_version(REPO_ROOT),
                inputs=inputs,
            )

            def write(out_dir: Path) -> None:
                arrays = {
                    "oof_rows": ev.query_rows,
                    "oof_ids": oof_ids,
                    "oof_scores": oof_scores,
                    "inner_rows": ev.inner_rows,
                    "inner_ids": inner_ids,
                    "inner_scores": inner_scores,
                    "thresholds": np.array(thresholds, dtype=np.float64),
                    "test_margin": margin,
                }
                for name, values in arrays.items():
                    np.save(out_dir / f"{name}.npy", values)
                (out_dir / "states.json").write_text(
                    json.dumps({"folds": states}, ensure_ascii=False, indent=1), encoding="utf-8"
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
    model_dir: Path, ev: Evaluation, recipe: RecipeConfig, common: CommonConfig
) -> tuple[np.ndarray, np.ndarray]:
    """保存済みモデルから、テストの点数と閾値を作り直す（CV と同じ関数を通す）。"""
    parts = [
        predict_fold(
            load_model(
                model_dir / model_name(k),
                common.backbone,
                common.embedding,
                recipe.loss == "frozen",
            ),
            ev,
            fold,
            recipe.aggregate,
        )
        for k, fold in enumerate(ev.folds)
    ]
    return average_margin([p.test_margin for p in parts], ev), np.array(
        [p.threshold for p in parts], dtype=np.float64
    )


def run_export(
    export_id: str,
    receipt: Path,
    *,
    plan_file: str = DEFAULT_PLAN,
    attempt: str | None = None,
) -> Path:
    bundle = load_plan(COMPETITION_DIR, plan_file)
    common = bundle.common
    data = load_dataset(COMPETITION_DIR)
    ev = make_evaluation(data, bundle)
    audited = read_audit(ev, bundle)
    store = RunStore(COMPETITION_DIR)
    winner = str(json.loads(receipt.read_text(encoding="utf-8"))["winner"])
    recipe = bundle.recipes[winner.split("-", 1)[0]]
    models_from = format_run_id(bundle.trained(recipe).name, attempt)
    contract = export_contract(ev, recipe, common)
    names = [model_name(k) for k in range(len(ev.folds))]

    def write(out_dir: Path, _winner: ExperimentRecord) -> None:
        for name in names:
            (out_dir / name).write_bytes(store.artifact_path(models_from, name).read_bytes())
        margin = store.load_array(winner, "test_margin.npy")
        np.save(out_dir / "test_margin.npy", margin)
        np.save(out_dir / "thresholds.npy", store.load_array(winner, "thresholds.npy"))
        ranked = final_ranking(margin, data.n_ids)
        write_submission(out_dir / "submission.csv", data.test_names, ranked, data.ids)

    def validate_outputs(out_dir: Path) -> None:
        saved = read_submission(out_dir / "submission.csv", data.test_names, data.ids)
        margin = np.load(out_dir / "test_margin.npy")
        check_margin(margin, ev)
        if not np.array_equal(saved, final_ranking(margin, data.n_ids)):
            raise ValueError("提出 CSV の候補が、保存した点数の順位と一致しません")

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        record_static_checks(recorder, ev, recipe, common, audited)
        saved = np.load(out_dir / "test_margin.npy")
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": data.data_hash, "test": array_sha256(saved)},
            check=lambda: check_margin(saved, ev),
        )
        first = load_model(
            out_dir / names[0], common.backbone, common.embedding, recipe.loss == "frozen"
        )
        recorder.run(
            "query_row_locality",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": data.data_hash},
            check=lambda: check_query_row_local(
                first, data.test, np.arange(min(CHECK_ROWS, len(data.test)))
            ),
        )
        again, thresholds = predict_test(out_dir, ev, recipe, common)
        subjects = {
            n: out_dir / n for n in (*names, "test_margin.npy", "thresholds.npy", "submission.csv")
        }
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=again,
            right=saved,
            left_label="reloaded_models",
            right_label="saved_test_margin",
            atol=1e-4,
            rtol=0.0,
            subject_paths=subjects,
        )
        recorder.verify_parity(
            "export_thresholds",
            boundary="export_reload",
            left=thresholds,
            right=np.load(out_dir / "thresholds.npy"),
            left_label="reloaded_thresholds",
            right_label="saved_thresholds",
            atol=1e-4,
            rtol=0.0,
            subject_paths=subjects,
        )
        # 点数が許容差に収まっても、僅差の順位は入れ替わりうる。提出するのは順位なので完全一致を求める
        recorder.verify_parity(
            "export_top5_order",
            boundary="export_reload",
            left=final_ranking(again, data.n_ids),
            right=read_submission(out_dir / "submission.csv", data.test_names, data.ids),
            left_label="reloaded_models_top5",
            right_label="submission_top5",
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
        required_outputs=(*names, "test_margin.npy", "thresholds.npy", "submission.csv"),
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


def write_cv_submission(run_id: str, *, plan_file: str = DEFAULT_PLAN) -> Path:
    """公開済み CV run のテストの点数から提出 CSV を作る（P3 の初回 Late 用。選定は経ない）。

    CSV は `outputs/submissions/`、出所の記録は `analysis/` に置く。どちらも上書きしない。
    """
    bundle = load_plan(COMPETITION_DIR, plan_file)
    data = load_dataset(COMPETITION_DIR)
    ev = make_evaluation(data, bundle)
    store = RunStore(COMPETITION_DIR)
    recipe = bundle.recipes[run_id.split("-", 1)[0]]
    verify_cv_run(
        store,
        run_id,
        assess=make_assess(ev),
        artifact_contract=cv_contract(ev, recipe, bundle.common),
        require_level="semantic_reverified",
    )
    margin = store.load_array(run_id, "test_margin.npy")
    check_margin(margin, ev)
    ranked = final_ranking(margin, data.n_ids)
    path = COMPETITION_DIR / "outputs" / "submissions" / f"{run_id}.csv"
    receipt = COMPETITION_DIR / "analysis" / f"submission-{run_id}.json"
    if receipt.exists():
        raise FileExistsError(f"既に提出 CSV を作った run です: {receipt.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(path, data.test_names, ranked, data.ids)
    if not np.array_equal(read_submission(path, data.test_names, data.ids), ranked):
        raise ValueError("書き出した提出 CSV が元の候補と一致しません")
    doc = {
        "run_id": run_id,
        "plan": plan_file,
        "data_hash": data.data_hash,
        "split_hash": ev.split_hash,
        "test_margin_sha256": file_sha256(store.artifact_path(run_id, "test_margin.npy")),
        "submission": path.relative_to(COMPETITION_DIR).as_posix(),
        "submission_sha256": file_sha256(path),
    }
    with receipt.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#038 Quality Gate v3 実験入口")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--recipe", nargs="+")
    action.add_argument("--select", action="store_true")
    action.add_argument("--export", metavar="EXPORT_ID")
    action.add_argument("--submission-from-cv", metavar="RUN_ID")
    parser.add_argument("--attempt")
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    if (args.select or args.export) and args.receipt is None:
        parser.error("--select と --export には --receipt が必要です")

    if args.submission_from_cv:
        print(f"WROTE {write_cv_submission(args.submission_from_cv, plan_file=args.plan)}")
    elif args.recipe:
        data = load_dataset(COMPETITION_DIR)
        for name in args.recipe:
            rec = run_cv(name, plan_file=args.plan, attempt=args.attempt, data=data)
            folds = [round(s, 5) for s in rec.fold_scores]
            print(f"PUBLISHED {rec.run_id}: pooled={rec.oof_score:.5f} fold={folds}", flush=True)
    elif args.select:
        selection = run_selection(args.receipt, plan_file=args.plan, attempt=args.attempt)
        print(f"SELECTED winner={selection.winner} scores={selection.scores}")
    else:
        out_dir = run_export(args.export, args.receipt, plan_file=args.plan, attempt=args.attempt)
        print(f"PUBLISHED EXPORT {args.export}: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
