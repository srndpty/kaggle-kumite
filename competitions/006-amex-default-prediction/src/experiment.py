"""公式順位指標、顧客単位 CV、選定と再学習を Quality Gate v2 で実行する。"""

import argparse
import json
import time
import tomllib
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import TypedDict

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from prepare import CATS, ID, SEED, SIZES, SPLIT, preparation_versions

from kumite.crossfit import FoldOutput, cross_fit_splits, folds_to_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, checked_bytes, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    reserve_cv,
    select_runs,
    verify_parent_execution,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
OUTPUT = COMP / "outputs"
P4 = COMP / "selection.toml"
P6 = COMP / "selection-p6.toml"


class LightGBMParams(TypedDict):
    objective: str
    n_estimators: int
    learning_rate: float
    num_leaves: int
    min_child_samples: int
    random_state: int
    n_jobs: int
    deterministic: bool
    force_col_wise: bool
    verbosity: int


PARAMS: LightGBMParams = {
    "objective": "binary",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "random_state": SEED,
    "n_jobs": 12,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}
RECIPES = {
    "E00": (("last_",), 1),
    "E01": (("last_", "mean_"), 1),
    "E02": (("last_", "mean_", "delta_"), 1),
    "E03": (("last_", "mean_"), 20),
}


TRIAL_DETAILS = {
    "E00": ("最新の明細だけで延滞リスクの順位付けの基準を作る", "最終明細の数値・カテゴリ列を使用"),
    "E01": (
        "数値列の履歴平均が単月のばらつきを抑え、Gini を改善する",
        "E00 に数値列の履歴平均を追加",
    ),
    "E02": ("直近2明細の変化が上位4%の陽性捕捉を改善する", "E01 に直近2明細の数値差分を追加"),
    "E03": (
        "陰性の学習重みを評価重みと揃えると上位4%の陽性捕捉が改善する",
        "E01 の陰性学習重みを1から20に変更",
    ),
    "S00": ("親 run の保存 OOF は同じ選定指標を再現する", "P4 勝者の保存 OOF を再認証"),
    "S01": (
        "履歴の欠損頻度が観測値の平均を補い、順位を改善する",
        "P4 勝者に数値列ごとの履歴欠損率を追加",
    ),
}


def probabilities(p: np.ndarray, count: int) -> None:
    if p.shape != (count,) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probability vector")


def rank_stats(y: np.ndarray) -> tuple[float, float]:
    w = np.where(y == 0, 20, 1)
    positives = int(y.sum())
    weight = w.cumsum()
    lorenz = y.cumsum() / positives
    gini = np.sum((lorenz - (w / weight[-1]).cumsum()) * w)
    cutoff = int(0.04 * weight[-1])
    capture = y[weight <= cutoff].sum() / positives
    return float(gini), float(capture)


def components(y: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    probabilities(prediction, len(y))
    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("AMEX metric requires both binary classes")
    # pandas の降順 quicksort と入力行順を公式実装に合わせる。
    ordered = pd.Series(prediction).sort_values(ascending=False, kind="quicksort").index.to_numpy()
    gini, capture = rank_stats(y[ordered])
    ideal, _ = rank_stats(np.sort(y)[::-1])
    return gini / ideal, capture


def score(y: np.ndarray, prediction: np.ndarray) -> float:
    gini, capture = components(y, prediction)
    return 0.5 * (gini + capture)


@dataclass(frozen=True)
class Prepared:
    path: Path
    digest: str
    files: dict[str, str]

    def read(self, name: str) -> pl.DataFrame:
        return pl.read_parquet(BytesIO(checked_bytes(self.path / name, self.files[name])))


def prepared(path: Path, raw: Path) -> Prepared:
    snapshot = (path / "manifest.json").read_bytes()
    metadata = json.loads(snapshot)
    if (
        metadata["generator"] != file_sha256(Path(__file__).with_name("prepare.py"))
        or any(metadata.get(name) != version for name, version in preparation_versions().items())
        or metadata["split_version"] != SPLIT
    ):
        raise ValueError("Cache generator, runtime or split differs")
    if set(metadata["official"]) != set(SIZES):
        raise ValueError("Unexpected official input inventory")
    for name, digest in metadata["official"].items():
        if file_sha256(raw / name) != digest:
            raise ValueError(f"Official input changed: {name}")
    return Prepared(path, sha256(snapshot).hexdigest(), metadata["files"])


def aligned(rows: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    frame = rows.join(features, on=ID, how="inner", validate="1:1", maintain_order="left")
    if frame.height != rows.height or not frame[ID].equals(rows[ID]):
        raise ValueError("Feature IDs missing or out of requested order")
    return frame


@dataclass(frozen=True)
class Recipe:
    columns: list[str]
    negative_weight: int


def recipe(name: str, features: pl.DataFrame) -> Recipe:
    base, weight = RECIPES[name.removesuffix("+missing")]
    prefixes = (*base, "missing_") if name.endswith("+missing") else base
    return Recipe(
        [col for col in features.columns if col.startswith(prefixes) and col != "last_date"],
        weight,
    )


def plan_for(
    path: Path, features: pl.DataFrame
) -> tuple[SelectionPlan, dict[str, Recipe], str | None]:
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    candidates = tuple(payload["candidates"])
    variants = payload["variants"]
    recipes = {run: recipe(name, features) for run, name in variants.items()}
    parent = payload.get("parent")
    if set(candidates) != set(recipes):
        raise ValueError("Selection plan and variants differ")
    if parent and variants != {"S00": parent, "S01": f"{parent}+missing"}:
        raise ValueError("P6 candidates differ from the parent")
    config = {**payload, "split": SPLIT, "estimator": PARAMS}
    return SelectionPlan(candidates, 0.0005, config, "mean_fold"), recipes, parent


def contract(data: Prepared, model: Recipe) -> ExecutionContract:
    return ExecutionContract(
        data.digest,
        {
            "features": model.columns,
            "negative_weight": model.negative_weight,
            "estimator": PARAMS,
            "lightgbm": lgb.__version__,
            "category_dictionary": "sorted observed strings, unknown missing, fit separately per training set",
            "refit": "same configuration, all official labeled customers after isolated holdout",
        },
    )


def source(data: Prepared, model: Recipe, parent: str | None) -> SourceSpec:
    current = Path(__file__).resolve().parent.relative_to(REPO_ROOT).as_posix()
    common = (
        "__init__",
        "checks",
        "crossfit",
        "cv_run",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
    )
    return SourceSpec(
        REPO_ROOT,
        (
            "uv.lock",
            *(f"src/kumite/{name}.py" for name in common),
            f"{current}/experiment.py",
            f"{current}/prepare.py",
        ),
        {"parent": parent, "split": SPLIT},
        ("src", current),
        execution=contract(data, model),
    )


def fit_categories(frame: pl.DataFrame) -> dict[str, list[str]]:
    return {
        name: frame[name].drop_nulls().unique().sort().to_list()
        for cat in CATS
        if (name := f"last_{cat}") in frame
    }


def matrix(frame: pl.DataFrame, model: Recipe, dictionaries: dict[str, list[str]]) -> np.ndarray:
    return frame.select(
        [
            pl.col(name)
            .replace_strict(
                dictionaries[name],
                list(range(len(dictionaries[name]))),
                default=None,
                return_dtype=pl.Int32,
            )
            .cast(pl.Float32)
            if name in dictionaries
            else pl.col(name).cast(pl.Float32)
            for name in model.columns
        ]
    ).to_numpy()


def fit(frame: pl.DataFrame, model: Recipe) -> tuple[lgb.Booster, dict[str, list[str]]]:
    dictionaries = fit_categories(frame)
    labels = frame["target"].to_numpy()
    estimator = lgb.LGBMClassifier(**PARAMS)
    estimator.fit(
        matrix(frame, model, dictionaries),
        labels,
        sample_weight=np.where(labels == 0, model.negative_weight, 1),
        feature_name=model.columns,
        categorical_feature=list(dictionaries),
    )
    return estimator.booster_, dictionaries


def predict(
    frame: pl.DataFrame,
    model: Recipe,
    booster: lgb.Booster,
    dictionaries: dict[str, list[str]],
) -> np.ndarray:
    p = np.asarray(booster.predict(matrix(frame, model, dictionaries), num_threads=12))
    probabilities(p, frame.height)
    return p


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, object]:
    positives = int(y.sum())
    if positives in (0, len(y)):
        return {"rows": len(y), "positives": positives, "gini": None, "capture": None, "amex": None}
    g, d = components(y, p)
    return {"rows": len(y), "positives": positives, "gini": g, "capture": d, "amex": (g + d) / 2}


def holdout_metrics(frame: pl.DataFrame, p: np.ndarray) -> dict[str, object]:
    y = frame["target"].to_numpy()
    length = frame["history_length"].to_numpy()
    audit: dict[str, object] = {"all": metrics(y, p)}
    for key, selected in (
        ("1–3", length <= 3),
        ("4–8", (length >= 4) & (length <= 8)),
        ("9+", length >= 9),
    ):
        audit[key] = metrics(y[selected], p[selected])
    return audit


def holdout_evidence(frame: pl.DataFrame, p: np.ndarray, selection: str) -> dict[str, object]:
    probabilities(p, frame.height)
    return {
        "rows": sha256("\n".join(frame[ID]).encode()).hexdigest(),
        "labels": array_sha256(frame["target"].to_numpy()),
        "selection": selection,
        "scores": holdout_metrics(frame, p),
    }


def verify_holdout(directory: Path, frame: pl.DataFrame, receipt: Path, receipt_hash: str) -> None:
    if file_sha256(receipt) != receipt_hash:
        raise ValueError("Selection receipt changed")
    evidence = json.loads((directory / "holdout.json").read_bytes())
    predictions = np.load(directory / "holdout.npy", allow_pickle=False)
    if evidence != holdout_evidence(frame, predictions, receipt_hash):
        raise ValueError("Holdout evidence differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--stage", choices=("p4", "p6"), default="p4")
    parser.add_argument("--run")
    args = parser.parse_args()
    if args.action != "select" and not args.run:
        parser.error("--run is required")
    if args.action == "export" and (args.stage != "p6" or args.run != "F00"):
        parser.error("The isolated holdout is reserved for final P6 export F00")

    data = prepared(OUTPUT / "prepared", args.raw)
    train = data.read("train.parquet")
    development_ids = data.read("split.parquet")
    development = aligned(development_ids, train)
    y = development["target"].to_numpy()
    splits = folds_to_splits(development["fold"].to_numpy())
    assess = dense_oof(y, splits, score, expected_shape=y.shape, data_hash=data.digest)
    path, receipt = (
        (P4, OUTPUT / "selection.json")
        if args.stage == "p4"
        else (P6, OUTPUT / "selection-p6.json")
    )
    plan, recipes, parent = plan_for(path, train)
    store = RunStore(COMP)
    if parent:
        first, first_recipes, _ = plan_for(P4, train)
        p4 = verify_selection(store, first, OUTPUT / "selection.json", assess)
        if p4.winner != parent:
            raise ValueError("P6 parent differs from P4 winner")
        verify_parent_execution(store, parent, contract(data, first_recipes[parent]))

    if args.action == "select":
        write_selection(receipt, select_runs(store, plan, assess))
        return

    if args.action == "cv":
        model = recipes[args.run]
        spec = source(data, model, parent)
        inputs = store.input_hashes(parent, "oof.npy") if parent else {}
        started = time.perf_counter()
        with reserve_cv(store, args.run, spec, inputs, plan) as (reservation, evidence):
            fixed = (
                np.load(
                    BytesIO(
                        checked_bytes(
                            store.artifact_path(parent, "oof.npy"), inputs[f"{parent}/oof.npy"]
                        )
                    ),
                    allow_pickle=False,
                )
                if parent and args.run == "S00"
                else None
            )

            def fold(train_rows: np.ndarray, valid_rows: np.ndarray) -> FoldOutput:
                if fixed is None:
                    booster, dictionaries = fit(development[train_rows], model)
                    p = predict(development[valid_rows], model, booster, dictionaries)
                else:
                    p = fixed[valid_rows]
                return FoldOutput(p, np.empty(0), metrics(y[valid_rows], p))

            result = cross_fit_splits(len(y), splits, fold)
            evaluation = Evaluation(
                "006",
                "amex",
                True,
                score,
                data.digest,
                SPLIT,
                array_sha256(split_roles(len(y), splits)),
                SEED,
            )
            publish_cv_run(
                store,
                reservation,
                evaluation,
                Trial(
                    *TRIAL_DETAILS[args.run],
                    "LightGBM",
                    "official",
                    params={
                        "features": len(model.columns),
                        "negative_weight": model.negative_weight,
                    },
                    inputs=inputs,
                ),
                y,
                splits,
                result,
                time.perf_counter() - started,
                lambda _: None,
                save_query=False,
                gate=(spec, evidence, y.shape),
            )
        return

    chosen = verify_selection(store, plan, receipt, assess)
    model = recipes[chosen.winner]
    holdout_ids = data.read("holdout.parquet")
    if holdout_ids.join(development_ids.select(ID), on=ID, how="semi").height:
        raise ValueError("Holdout customers overlap development")
    holdout = aligned(holdout_ids, train)
    full = aligned(pl.concat([development_ids, holdout_ids]).sort(ID), train)
    if full.height != train.height:
        raise ValueError("Full refit does not cover every training customer")
    test = aligned(data.read("sample.parquet"), data.read("test.parquet"))
    receipt_hash = file_sha256(receipt)

    def write(directory: Path, _winner: object) -> None:
        booster, dictionaries = fit(development, model)
        p = predict(holdout, model, booster, dictionaries)
        np.save(directory / "holdout.npy", p)
        (directory / "holdout.json").write_text(
            json.dumps(holdout_evidence(holdout, p, receipt_hash)), encoding="utf-8"
        )
        final, categories = fit(full, model)
        final.save_model(str(directory / "model.txt"))
        (directory / "categories.json").write_text(json.dumps(categories), encoding="utf-8")
        test.select(ID).with_columns(
            pl.Series("prediction", predict(test, model, final, categories))
        ).write_csv(directory / "submission.csv")

    def validate(directory: Path) -> None:
        verify_holdout(directory, holdout, receipt, receipt_hash)
        submission = pl.read_csv(
            directory / "submission.csv", schema_overrides={ID: pl.String, "prediction": pl.Float64}
        )
        if submission.columns != [ID, "prediction"] or not submission[ID].equals(test[ID]):
            raise ValueError("Submission IDs differ from official order")
        booster = lgb.Booster(model_file=str(directory / "model.txt"))
        dictionaries = json.loads((directory / "categories.json").read_bytes())
        actual = submission["prediction"].to_numpy()
        probabilities(actual, test.height)
        np.testing.assert_allclose(
            actual, predict(test, model, booster, dictionaries), rtol=0, atol=1e-15
        )

    publish_export(
        store,
        args.run,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=source(data, model, parent),
        write=write,
        validate_outputs=validate,
        required_outputs=(
            "model.txt",
            "categories.json",
            "holdout.npy",
            "holdout.json",
            "submission.csv",
        ),
    )


if __name__ == "__main__":
    main()
