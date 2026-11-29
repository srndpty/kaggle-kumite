"""16日窓の CV、選定、全量再学習と提出。"""

import argparse
import json
from collections.abc import Callable
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import lightgbm as lgb
import numpy as np
import polars as pl
from features import BASE, BLOCKS, CATEGORIES, KEY, TEST, VALID, training_starts
from prepare import COMP, Snapshot, verify_cache

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import code_version
from kumite.quality_gates import (
    SelectionPlan,
    SourceSpec,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

SETTINGS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "seed": 42,
    "num_threads": 8,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}
ROUNDS = 300
SPLIT = "rolling-16d-v1"
FINAL_BLOCKS = {**BLOCKS, "E04": ("recent_change",)}
HYPOTHESES = {
    "E00": "直近販売量と商品・店舗・暦を使う",
    "E02": "過去の販促頻度が系列間の差を捉える",
    "E03": "同店・同ファミリーの販売量が疎な履歴を補う",
    "E04": "直近７日とその前21日の平均差で足元の販売水準の変化を捉える",
}


def trial_of(run_id: str) -> str:
    trial = run_id.partition("-")[0]
    if trial not in FINAL_BLOCKS:
        raise ValueError(f"未知の構成: {run_id}")
    return trial


def spec(plan_path: Path, trial: str) -> SourceSpec:
    local = (
        Path(__file__),
        Path(__file__).with_name("features.py"),
        Path(__file__).with_name("prepare.py"),
        COMP / "quality-gates.toml",
        plan_path,
    )
    shared = (
        "__init__",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
        "crossfit",
        "cv_run",
    )
    return SourceSpec(
        REPO_ROOT,
        (
            *(p.relative_to(REPO_ROOT).as_posix() for p in local),
            *(f"src/kumite/{name}.py" for name in shared),
            "pyproject.toml",
            "uv.lock",
        ),
        {"parameters": SETTINGS, "rounds": ROUNDS, "trial": trial, "split": SPLIT},
        import_roots=("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
    )


def points(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return (np.log1p(np.maximum(actual.astype(np.float64), 0)) - np.log1p(pred)) ** 2


def nwrmsle(actual: np.ndarray, pred: np.ndarray, weight: np.ndarray) -> float:
    return float(np.sqrt(np.average(points(actual, pred), weights=weight)))


def check_scores(scores: np.ndarray, rows: int) -> None:
    if scores.shape != (rows,) or not (np.isfinite(scores) & (scores >= 0)).all():
        raise ValueError("販売量予測の形状または値が不正です")


def add_recent_change(frame: pl.DataFrame) -> pl.DataFrame:
    previous = (28 * pl.col("mean28") - 7 * pl.col("mean7")) / 21
    return frame.with_columns((pl.col("mean7") - previous).alias("recent_change"))


def fit_predict(cache: Path, trial: str, origin: date, query: pl.DataFrame) -> np.ndarray:
    columns = (*BASE, *FINAL_BLOCKS[trial])
    cached = [column for column in columns if column != "recent_change"]
    train = pl.concat(
        [
            pl.read_parquet(cache / f"{start}.parquet", columns=[*cached, "unit_sales", "weight"])
            for start in training_starts(origin)
        ]
    )
    if trial == "E04":
        train, query = add_recent_change(train), add_recent_change(query)
    categorical = [column for column in columns if column in CATEGORIES]
    query = query.with_columns(
        pl.when(pl.col(column).is_in(train[column].unique().implode()))
        .then(pl.col(column))
        .alias(column)
        for column in categorical
    )
    dataset = lgb.Dataset(
        train.select(*columns).to_numpy().astype(np.float32),
        label=train["unit_sales"].log1p().to_numpy(),
        weight=train["weight"].to_numpy(),
        feature_name=list(columns),
        categorical_feature=categorical,
    )
    booster = lgb.train(SETTINGS, dataset, num_boost_round=ROUNDS)
    scores = np.maximum(np.expm1(np.asarray(booster.predict(query.select(*columns).to_numpy()))), 0)
    check_scores(scores, query.height)
    return scores


def score(frame: pl.DataFrame, pred: np.ndarray) -> float:
    check_scores(pred, frame.height)
    return nwrmsle(frame["unit_sales"].to_numpy(), pred, frame["weight"].to_numpy())


def oof_scores(frames: tuple[pl.DataFrame, ...], oof: pl.DataFrame) -> tuple[list[float], float]:
    if oof.columns != ["window", *KEY, "prediction"]:
        raise ValueError("OOF 列が一致しません")
    offset = 0
    fold_scores: list[float] = []
    for origin, frame in zip(VALID, frames, strict=True):
        part = oof.slice(offset, frame.height)
        if (
            part["window"].null_count()
            or not (part["window"] == origin).all()
            or not part.select(*KEY).equals(frame.select(*KEY))
        ):
            raise ValueError(f"OOF キーが一致しません: {origin}")
        fold_scores.append(score(frame, part["prediction"].to_numpy()))
        offset += frame.height
    if offset != oof.height:
        raise ValueError("OOF 行数が一致しません")
    return fold_scores, score(pl.concat(frames), oof["prediction"].to_numpy())


def validation_frames(snapshot: Snapshot) -> tuple[pl.DataFrame, ...]:
    return tuple(pl.read_parquet(snapshot.path / f"{day}.parquet") for day in VALID)


def split_identity(snapshot: Snapshot) -> str:
    return sha256(":".join(snapshot.hashes[str(day)] for day in VALID).encode()).hexdigest()


def assessor(snapshot: Snapshot, frames: tuple[pl.DataFrame, ...], *, historical: bool = False):
    split_hash = split_identity(snapshot)

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        trial = record.run_id.partition("-")[0] if historical else trial_of(record.run_id)
        if (record.data_hash, record.split_version, record.split_hash) != (
            snapshot.identity,
            SPLIT,
            split_hash,
        ) or record.params["trial"] != trial:
            raise ValueError("OOF の入力、分割または構成が一致しません")
        return oof_scores(frames, pl.read_parquet(artifact("oof.parquet")))

    return assess


def validate_submission(output: Path, sample: pl.Series) -> None:
    result = pl.read_csv(output / "submission.csv")
    if result.columns != ["id", "unit_sales"] or not result["id"].equals(sample):
        raise ValueError("提出列または ID の順序が一致しません")
    check_scores(result["unit_sales"].to_numpy(), len(sample))
    with ZipFile(output / "submission.zip") as archive:
        if (
            archive.namelist() != ["submission.csv"]
            or archive.read("submission.csv") != (output / "submission.csv").read_bytes()
        ):
            raise ValueError("提出 ZIP の内容が一致しません")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-ids", nargs="+")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--export-id")
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    raw = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    plan = SelectionPlan(tuple(raw["candidates"]), float(raw["tolerance"]))
    for candidate in plan.candidates:
        trial_of(candidate)
    snapshot = verify_cache()
    frames = validation_frames(snapshot)
    store = RunStore(COMP)
    assess = assessor(snapshot, frames)

    if args.action == "cv":
        for run_id in args.run_ids or plan.candidates:
            if run_id not in plan.candidates:
                raise ValueError(f"計画外の候補: {run_id}")
            trial = trial_of(run_id)
            source = spec(plan_path, trial)
            with reserve_cv(store, run_id, source, {}, plan) as (reservation, evidence):
                start = perf_counter()
                parts = []
                for day, frame in zip(VALID, frames, strict=True):
                    pred = fit_predict(snapshot.path, trial, day, frame)
                    print(run_id, day, score(frame, pred), flush=True)
                    parts.append(
                        frame.select(
                            pl.lit(day).alias("window"), *KEY, pl.Series("prediction", pred)
                        )
                    )
                oof = pl.concat(parts)
                fold_scores, overall = oof_scores(frames, oof)
                if verify_cache(snapshot.path) != snapshot:
                    raise ValueError("学習中にキャッシュが変更されました")
                record = ExperimentRecord(
                    competition_id="020",
                    run_id=run_id,
                    metric="NWRMSLE",
                    greater_is_better=False,
                    data_version="favorita-v1",
                    data_hash=snapshot.identity,
                    split_version=SPLIT,
                    split_hash=split_identity(snapshot),
                    seed=42,
                    hypothesis=HYPOTHESES[trial],
                    changed_one_thing=trial,
                    model="LightGBM",
                    params={"trial": trial, "rounds": ROUNDS, **SETTINGS},
                    fold_scores=fold_scores,
                    oof_score=overall,
                    runtime_sec=perf_counter() - start,
                    code_version=code_version(REPO_ROOT),
                )

                def write_oof(path: Path, predictions: pl.DataFrame = oof) -> None:
                    predictions.write_parquet(path / "oof.parquet")

                publish_gated_cv(
                    store,
                    reservation,
                    record,
                    write_oof,
                    source=source,
                    before_training=evidence,
                    assess=assess,
                )
        return
    if not args.receipt:
        parser.error("--receipt が必要です")
    if args.action == "select":
        selection = select_runs(store, plan, assess)
        write_selection(args.receipt, selection)
        print(selection)
        return
    if not args.export_id:
        parser.error("--export-id が必要です")
    selection = verify_selection(store, plan, args.receipt, assess)
    trial = trial_of(selection.winner)
    query = pl.read_parquet(snapshot.path / f"{TEST}.parquet")
    sample = pl.read_parquet(snapshot.path / "sample_submission.parquet")["id"]

    def write(output: Path, _record: ExperimentRecord) -> None:
        pred = fit_predict(snapshot.path, trial, TEST, query)
        csv_path = output / "submission.csv"
        query.select("id", pl.Series("unit_sales", pred)).write_csv(csv_path)
        with ZipFile(output / "submission.zip", "w", compression=ZIP_DEFLATED) as archive:
            archive.write(csv_path, "submission.csv")
        (output / "input-provenance.json").write_text(
            json.dumps({"manifest": snapshot.identity, "cache": snapshot.hashes}, sort_keys=True),
            encoding="utf-8",
        )

    def validate(output: Path) -> None:
        validate_submission(output, sample)
        if verify_cache(snapshot.path) != snapshot:
            raise ValueError("推論中にキャッシュが変更されました")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=spec(plan_path, trial),
            write=write,
            validate_outputs=validate,
            required_outputs=("submission.csv", "submission.zip", "input-provenance.json"),
        )
    )


if __name__ == "__main__":
    main()
