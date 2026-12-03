"""固定時系列 CV、選定、全量再学習と提出を Quality Gate v2 で実行する。"""

import argparse
import json
import time
import tomllib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TypedDict

import lightgbm as lgb
import numpy as np
import polars as pl
from prepare import BASE, CAP, DAY, SEED
from sklearn.metrics import roc_auc_score

from kumite.crossfit import FoldOutput, Split, cross_fit_splits, split_roles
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
VERSION = "click-time-v1"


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
    "n_estimators": 300,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 100,
    "random_state": SEED,
    "n_jobs": 12,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}
EXTRAS = {
    "E00": [],
    "E01": ["ip_count"],
    "E02": ["ip_count", "gap"],
    "E03": ["ip_count", "ip_app_count"],
}
COLUMNS = [*BASE, "ip_count", "gap", "ip_app_count", "ip_hour"]


def probabilities(values: np.ndarray, size: int) -> None:
    if (
        values.shape != (size,)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("Invalid probability vector")


def score(y: np.ndarray, pred: np.ndarray) -> float:
    probabilities(pred, len(y))
    return float(roc_auc_score(y, pred))


@dataclass(frozen=True)
class Prepared:
    path: Path
    digest: str
    files: dict[str, str]
    features: pl.DataFrame

    def read(self, name: str) -> pl.DataFrame:
        return pl.read_parquet(BytesIO(checked_bytes(self.path / name, self.files[name])))

    def join(self, rows: pl.DataFrame) -> pl.DataFrame:
        features = rows.join(
            self.features, on="row", how="inner", validate="1:1", maintain_order="left"
        )
        if features.height != rows.height:
            raise ValueError("Missing cached feature row")
        validate_features(features)
        return features


def validate_features(frame: pl.DataFrame) -> None:
    required = [name for name in COLUMNS if name != "gap"]
    if any(frame.select(required).null_count().row(0)):
        raise ValueError("Missing required feature values")
    if frame.select(
        (
            ~pl.all_horizontal(pl.col(COLUMNS).is_finite().fill_null(True))
            | (pl.col("ip_count") < 0)
            | (pl.col("ip_hour") < 0)
            | (pl.col("ip_app_count") < 0)
            | (pl.col("ip_hour") > pl.col("ip_count"))
            | (pl.col("ip_app_count") > pl.col("ip_count"))
            | ((pl.col("ip_count") == 0) != pl.col("gap").is_null())
            | (pl.col("gap") <= 0).fill_null(False)
        ).any()
    ).item():
        raise ValueError("Invalid click-history features")


def read_prepared(path: Path, raw: Path) -> Prepared:
    manifest = (path / "manifest.json").read_bytes()
    from hashlib import sha256

    data = json.loads(manifest)
    if data["generator"] != file_sha256(Path(__file__).with_name("prepare.py")):
        raise ValueError("Feature generator differs from sealed cache")
    if data["polars"] != pl.__version__:
        raise ValueError("Polars version differs from sealed cache")
    for name, digest in data["official"].items():
        if file_sha256(raw / name) != digest:
            raise ValueError(f"Official input differs: {name}")
    files = data["files"]
    feature_files = sorted(name for name in files if name.startswith("features-"))
    features = pl.concat(
        [
            pl.read_parquet(BytesIO(checked_bytes(path / name, files[name])))
            for name in feature_files
        ]
    )
    return Prepared(path, sha256(manifest).hexdigest(), files, features)


@dataclass(frozen=True)
class CV:
    y: np.ndarray
    splits: list[Split]
    rows: np.ndarray
    train: list[pl.DataFrame]
    valid: list[pl.DataFrame]


def cv_data(data: Prepared) -> CV:
    train = [data.join(data.read(f"fit-{k}.parquet")) for k in range(2)]
    valid = [data.join(data.read(f"valid-{k}.parquet")) for k in range(2)]
    universe = np.unique(np.concatenate([frame["row"].to_numpy() for frame in (*train, *valid)]))
    splits = [
        (
            np.searchsorted(universe, a["row"].to_numpy()),
            np.searchsorted(universe, b["row"].to_numpy()),
        )
        for a, b in zip(train, valid, strict=True)
    ]
    labels = np.zeros(len(universe), dtype=np.uint8)
    for (_, idx), frame in zip(splits, valid, strict=True):
        labels[idx] = frame["official"].to_numpy()
    return CV(labels, splits, universe, train, valid)


def plan_for(path: Path) -> tuple[SelectionPlan, dict[str, list[str]], str | None]:
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    parent = payload.get("parent")
    columns = {
        run: [
            *BASE,
            *EXTRAS[recipe.removesuffix("+hour")],
            *(["ip_hour"] if recipe.endswith("+hour") else []),
        ]
        for run, recipe in payload["variants"].items()
    }
    configuration = {
        **payload,
        "features": columns,
        "estimator": PARAMS,
        "horizon_seconds": DAY,
        "negative_cap": CAP,
        "split": VERSION,
    }
    plan = SelectionPlan(tuple(payload["candidates"]), 0.0005, configuration, "mean_fold")
    if set(plan.candidates) != set(columns):
        raise ValueError("Selection plan and variants differ")
    if parent and (
        columns.get("S00") != [*BASE, *EXTRAS[parent]]
        or columns.get("S01") != [*columns["S00"], "ip_hour"]
    ):
        raise ValueError("P6 recipe differs from preregistered parent experiment")
    return plan, columns, parent


def contract(data: Prepared, columns: list[str]) -> ExecutionContract:
    return ExecutionContract(
        data.digest,
        {
            "columns": columns,
            "categorical": BASE[:4],
            "estimator": PARAMS,
            "lightgbm": lgb.__version__,
            "strict_history": True,
            "label_horizon_seconds": DAY,
            "negative_cap": CAP,
            "final_fit": "fit-test.parquet, click <= first test click minus horizon",
        },
    )


def source(data: Prepared, columns: list[str], parent: str | None) -> SourceSpec:
    current = Path(__file__).resolve().parent.relative_to(REPO_ROOT).as_posix()
    shared = (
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
            *(f"src/kumite/{name}.py" for name in shared),
            f"{current}/experiment.py",
            f"{current}/prepare.py",
        ),
        {"parent": parent, "split": VERSION},
        ("src", current),
        execution=contract(data, columns),
    )


def matrix(frame: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return frame.select(columns).cast(pl.Float32).to_numpy()


def fit(frame: pl.DataFrame, columns: list[str]) -> lgb.Booster:
    estimator = lgb.LGBMClassifier(**PARAMS)
    estimator.fit(
        matrix(frame, columns),
        frame["target"].to_numpy(),
        sample_weight=frame["weight"].to_numpy(),
        feature_name=columns,
        categorical_feature=BASE[:4],
    )
    return estimator.booster_


def predict(model: lgb.Booster, frame: pl.DataFrame, columns: list[str]) -> np.ndarray:
    values = np.asarray(model.predict(matrix(frame, columns), num_threads=12))
    probabilities(values, frame.height)
    return values


def audit(frame: pl.DataFrame, values: np.ndarray) -> dict[str, object]:
    y = frame["official"].to_numpy()
    return {
        "rows": frame.height,
        "positives": int(y.sum()),
        "after_24h": frame.filter((pl.col("official") == 1) & (pl.col("target") == 0)).height,
        "unseen_ip_rate": frame.select((pl.col("ip_count") == 0).mean()).item(),
        "unseen_ip_app_rate": frame.select((pl.col("ip_app_count") == 0).mean()).item(),
        "auc": score(y, values),
    }


def holdout_receipt(
    frame: pl.DataFrame, values: np.ndarray, selection_digest: str
) -> dict[str, object]:
    return {
        **audit(frame, values),
        "rows_sha256": array_sha256(frame["row"].to_numpy()),
        "labels_sha256": array_sha256(frame["official"].to_numpy()),
        "selection_sha256": selection_digest,
    }


def verify_holdout(path: Path, frame: pl.DataFrame, selection_digest: str) -> None:
    recorded = json.loads((path / "holdout.json").read_bytes())
    actual = holdout_receipt(
        frame, np.load(path / "holdout.npy", allow_pickle=False), selection_digest
    )
    if recorded != actual:
        raise ValueError("Saved holdout evidence differs from verified evaluation")


def submission(data: Prepared, model: lgb.Booster, columns: list[str]) -> pl.DataFrame:
    rows = data.join(data.read("test-ids.parquet"))
    predictions = rows.select("click_id").with_columns(
        pl.Series("is_attributed", predict(model, rows, columns))
    )
    sample = data.read("sample.parquet")
    result = sample.join(predictions, on="click_id", validate="1:1", maintain_order="left")
    if result.height != sample.height or result.height != predictions.height:
        raise ValueError("Test and sample IDs differ")
    probabilities(result["is_attributed"].to_numpy(), sample.height)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--stage", choices=("p4", "p6"), default="p4")
    parser.add_argument("--run")
    args = parser.parse_args()
    if args.action != "select" and not args.run:
        parser.error("--run is required")
    if args.action == "export" and args.run != "F00":
        parser.error("The isolated holdout is reserved for export F00")
    path, receipt = (
        (P4, OUTPUT / "selection.json")
        if args.stage == "p4"
        else (P6, OUTPUT / "selection-p6.json")
    )
    plan, recipes, parent = plan_for(path)
    data = read_prepared(OUTPUT / "prepared", args.raw)
    cv = cv_data(data)
    assess = dense_oof(cv.y, cv.splits, score, expected_shape=cv.y.shape, data_hash=data.digest)
    store = RunStore(COMP)
    if parent:
        p4, columns, _ = plan_for(P4)
        previous = verify_selection(store, p4, OUTPUT / "selection.json", assess)
        if previous.winner != parent:
            raise ValueError("P6 parent differs from P4 winner")
        verify_parent_execution(store, parent, contract(data, columns[parent]))

    if args.action == "select":
        write_selection(receipt, select_runs(store, plan, assess))
        return
    if args.action == "cv":
        columns = recipes[args.run]
        spec = source(data, columns, parent)
        inputs = store.input_hashes(parent, "oof.npy") if parent else {}
        started = time.perf_counter()
        with reserve_cv(store, args.run, spec, inputs, plan) as (reservation, evidence):
            control = (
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
            by_first_validation_row = {
                int(idx[0]): (tr, va)
                for (_, idx), tr, va in zip(cv.splits, cv.train, cv.valid, strict=True)
            }

            def fold(train_idx: np.ndarray, valid_idx: np.ndarray) -> FoldOutput:
                train, valid = by_first_validation_row[int(valid_idx[0])]
                if not (
                    np.array_equal(cv.rows[train_idx], train["row"].to_numpy())
                    and np.array_equal(cv.rows[valid_idx], valid["row"].to_numpy())
                ):
                    raise ValueError("Fold input row order differs from split")
                values = (
                    control[valid_idx]
                    if control is not None
                    else predict(fit(train, columns), valid, columns)
                )
                return FoldOutput(values, np.empty(0), audit(valid, values))

            result = cross_fit_splits(len(cv.y), cv.splits, fold)
            evaluation = Evaluation(
                "009",
                "roc_auc",
                True,
                score,
                data.digest,
                VERSION,
                array_sha256(split_roles(len(cv.y), cv.splits)),
                SEED,
            )
            publish_cv_run(
                store,
                reservation,
                evaluation,
                Trial(
                    args.run,
                    ", ".join(columns),
                    "LightGBM",
                    "official",
                    params={"columns": columns},
                    inputs=inputs,
                ),
                cv.y,
                cv.splits,
                result,
                time.perf_counter() - started,
                lambda _: None,
                save_query=False,
                gate=(spec, evidence, cv.y.shape),
            )
        return

    selected = verify_selection(store, plan, receipt, assess)
    columns = recipes[selected.winner]
    selection_digest = file_sha256(receipt)

    def write(path: Path, _winner: object) -> None:
        holdout = data.join(data.read("valid-2.parquet"))
        model = fit(data.join(data.read("fit-2.parquet")), columns)
        values = predict(model, holdout, columns)
        (path / "holdout.json").write_text(
            json.dumps(holdout_receipt(holdout, values, selection_digest)), encoding="utf-8"
        )
        np.save(path / "holdout.npy", values)
        final = fit(data.join(data.read("fit-test.parquet")), columns)
        final.save_model(str(path / "model.txt"))
        submission(data, final, columns).write_csv(path / "submission.csv")

    def validate(path: Path) -> None:
        if file_sha256(receipt) != selection_digest:
            raise ValueError("Selection receipt changed during export")
        verify_holdout(path, data.join(data.read("valid-2.parquet")), selection_digest)
        actual = pl.read_csv(path / "submission.csv", schema_overrides={"click_id": pl.UInt32})
        if actual.columns != ["click_id", "is_attributed"]:
            raise ValueError("Submission columns differ")
        replay = submission(data, lgb.Booster(model_file=str(path / "model.txt")), columns)
        if not actual["click_id"].equals(replay["click_id"]):
            raise ValueError("Submission IDs differ from the official order")
        probabilities(actual["is_attributed"].to_numpy(), replay.height)
        np.testing.assert_allclose(
            actual["is_attributed"].to_numpy(),
            replay["is_attributed"].to_numpy(),
            rtol=0,
            atol=1e-15,
        )

    publish_export(
        store,
        args.run,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=source(data, columns, parent),
        write=write,
        validate_outputs=validate,
        required_outputs=("holdout.json", "holdout.npy", "model.txt", "submission.csv"),
    )


if __name__ == "__main__":
    main()
