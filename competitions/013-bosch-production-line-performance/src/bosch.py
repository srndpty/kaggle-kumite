"""Bosch #013 の前処理・時系列 CV・ゲート付き提出生成。"""

import argparse
import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from bosch_data import CACHE_VERSION, align_ids, prepare, read_table, verify_cache
from bosch_eval import (
    SPLIT_VERSION,
    best_threshold,
    mcc,
    period_diagnostics,
    time_splits,
    validate_probability,
)

from kumite.crossfit import FoldOutput, Split, cross_fit_splits, split_roles
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256, peak_memory_mb
from kumite.quality_gates import (
    Artifact,
    AssessOOF,
    Scores,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.relative_to(REPO_ROOT).as_posix()
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CACHE = OUT / "features-v2"
EXPORT_ID = "F00-v2"
STORE = RunStore(ROOT)
SEED = 13
ROUNDS = 100
PARAMS: dict[str, object] = {
    "objective": "binary",
    "learning_rate": 0.075,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "max_bin": 63,
    "feature_fraction": 0.65,
    "bin_construct_sample_cnt": 100_000,
    "verbosity": -1,
    "num_threads": 12,
    "force_col_wise": True,
    "deterministic": True,
    "seed": SEED,
}
# E04 は数値表の内訳を使う候補で、追加の入力表がない。
PLAN = SelectionPlan(tuple(f"{run}-v2" for run in ("E00", "E04", "E01", "E02", "E03")))
FEATURES = {
    "E00": ("数値センサー", None, ()),
    "E01": ("工程内・部品内の所要時間と工程の開始間隔", "date", ("duration", "max_station_gap")),
    "E02": ("工程の観測有無と通過工程数", "date", ("visited_",)),
    "E03": ("カテゴリ測定の有無と観測数", "categorical", ("category_",)),
}
SHARED = (
    "__init__",
    "crossfit",
    "experiments",
    "paths",
    "provenance",
    "quality_gates",
    "runs",
    "source_audit",
)


@dataclass(frozen=True)
class Evaluation:
    ids: np.ndarray
    y: np.ndarray
    outer: list[Split]
    inner: list[list[Split]]
    start: np.ndarray
    end: np.ndarray
    data_hash: str
    split_hash: str

    def assessor(self) -> AssessOOF:
        score = dense_oof(
            self.y, self.outer, mcc, expected_shape=self.y.shape, data_hash=self.data_hash
        )
        outer_roles = split_roles(len(self.y), self.outer)
        inner_roles = np.stack([split_roles(len(self.y), splits) for splits in self.inner])

        def assess(artifact: Artifact, record: ExperimentRecord) -> Scores:
            def load(name: str) -> np.ndarray:
                return np.load(artifact(name), allow_pickle=False)

            if (
                not np.array_equal(load("ids.npy"), self.ids)
                or not np.array_equal(load("split.npy"), outer_roles)
                or not np.array_equal(load("inner_splits.npy"), inner_roles)
            ):
                raise ValueError("保存された ID または分割が評価時と一致しません")
            raw = load("probabilities.npy")
            hard = load("oof.npy")
            calibration = load("inner_probabilities.npy")
            present = (outer_roles == 2).any(axis=0)
            if (
                raw.shape != self.y.shape
                or hard.shape != self.y.shape
                or calibration.shape != (len(self.outer), len(self.y))
                or not np.isnan(raw[~present]).all()
            ):
                raise ValueError("保存 OOF の形状または未検証行が不正です")
            validate_probability(raw[present])
            diagnostics = json.loads(artifact("diagnostics.json").read_text(encoding="utf-8"))
            for fold, (_, valid) in enumerate(self.outer):
                mask = (inner_roles[fold] == 2).any(axis=0)
                if not np.isnan(calibration[fold, ~mask]).all():
                    raise ValueError("内側の未検証行に予測が保存されています")
                threshold = best_threshold(self.y[mask], calibration[fold, mask])
                if threshold != diagnostics["thresholds"][fold] or not np.array_equal(
                    hard[valid], raw[valid] >= threshold
                ):
                    raise ValueError("保存 OOF の二値判定が内側 OOF の閾値と一致しません")
            return score(artifact, record)

        return assess


Feature = tuple[str, str | None, tuple[str, ...]]


def variant(run_id: str) -> Feature:
    run_id = run_id.removesuffix("-v2")
    if run_id in FEATURES:
        return FEATURES[run_id]
    if run_id != "E04":
        raise ValueError(f"未定義の実験: {run_id}")
    recipe = importlib.import_module("bosch_p6")
    return str(recipe.DESCRIPTION), str(recipe.TABLE), tuple(recipe.PREFIXES)


def source(run_id: str, contract: dict[str, object]) -> SourceSpec:
    files = [f"{BASE}/src/{name}.py" for name in ("bosch", "bosch_data", "bosch_eval")]
    if run_id.removesuffix("-v2") == "E04":
        files.append(f"{BASE}/src/bosch_p6.py")
    return SourceSpec(
        REPO_ROOT,
        (*files, *(f"src/kumite/{name}.py" for name in SHARED), "uv.lock", "pyproject.toml"),
        {**contract, "split": SPLIT_VERSION},
        (f"{BASE}/src", "src"),
    )


def evaluation() -> Evaluation:
    data_hash = verify_cache(CACHE)
    numeric = read_table(CACHE, "train", "numeric", ["Id", "Response"])
    ids, y = numeric["Id"].to_numpy(), numeric["Response"].to_numpy()
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Response は両クラスを含む二値ラベルが必要です")
    dated = read_table(CACHE, "train", "date", ["Id", "start", "end"])
    order = align_ids(ids, dated["Id"].to_numpy())
    start, end = (dated[name].to_numpy()[order] for name in ("start", "end"))
    outer = time_splits(start, end, y, np.arange(len(y)))
    inner = [time_splits(start, end, y, train) for train, _ in outer]
    roles = split_roles(len(y), outer)
    return Evaluation(ids, y, outer, inner, start, end, data_hash, array_sha256(roles))


def matrix(split: str, feature: Feature) -> tuple[np.ndarray, np.ndarray, list[str]]:
    numeric = read_table(CACHE, split, "numeric")
    ids = numeric["Id"].to_numpy()
    values = numeric.select([col for col in numeric.columns if col not in ("Id", "Response")])
    _, table, prefixes = feature
    if table is not None:
        extra = read_table(CACHE, split, table) if table != "numeric" else numeric
        order = align_ids(ids, extra["Id"].to_numpy())
        names = [name for name in extra.columns if name.startswith(prefixes)]
        if not names:
            raise ValueError(f"追加する特徴がありません: {feature}")
        extra = extra.select(names)[order]
        if table == "numeric":
            # 同じ工程内の記録から、部品ごとの観測数を作る。
            count = np.isfinite(extra.to_numpy()).sum(axis=1).astype(np.float32)
            values = values.with_columns(pl.Series("station_numeric_count", count))
        else:
            values = values.hstack(extra)
    return ids, values.to_numpy(order="c"), values.columns


def training_contract(ev: Evaluation, feature: Feature, columns: list[str]) -> dict[str, object]:
    description, table, prefixes = feature
    return {
        "model": PARAMS.copy(),
        "rounds": ROUNDS,
        "feature": [description, table, list(prefixes)],
        "columns": columns,
        "cache_id": ev.data_hash,
        "lightgbm": lgb.__version__,
    }


def verify_training_cache(ev: Evaluation) -> None:
    if verify_cache(CACHE) != ev.data_hash:
        raise ValueError("学習に使用した特徴キャッシュが変化しました")


def model(x: np.ndarray, y: np.ndarray, contract: Mapping[str, Any]) -> lgb.Booster:
    return lgb.train(
        contract["model"],
        lgb.Dataset(x, label=y, feature_name=contract["columns"]),
        num_boost_round=contract["rounds"],
    )


def probability(booster: lgb.Booster, x: np.ndarray, contract: Mapping[str, Any]) -> np.ndarray:
    prob = np.asarray(booster.predict(x, num_threads=contract["model"]["num_threads"]))
    validate_probability(prob)
    if prob.shape != (len(x),):
        raise ValueError("予測と入力の件数が一致しません")
    return prob


def inner_threshold(
    y: np.ndarray,
    splits: list[Split],
    predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[float, np.ndarray]:
    def fit(train: np.ndarray, valid: np.ndarray) -> FoldOutput:
        return FoldOutput(predict(train, valid), np.empty(0))

    oof = cross_fit_splits(len(y), splits, fit).oof
    valid = np.isfinite(oof)
    return best_threshold(y[valid], oof[valid]), oof


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def audit(ev: Evaluation) -> None:
    missing = ~np.isfinite(ev.start)
    test = read_table(CACHE, "test", "date", ["start"])["start"].to_numpy()

    def dist(times: np.ndarray) -> dict[str, object]:
        seen = np.isfinite(times)
        return {
            "rows": len(times),
            "missing": int((~seen).sum()),
            "start_quantiles": np.quantile(times[seen], [0, 0.25, 0.5, 0.75, 1]).tolist(),
        }

    periods = []
    for train, valid in ev.outer:
        boundary = float(ev.start[valid].min())
        periods.append(
            {
                "train": len(train),
                "valid": len(valid),
                "valid_positive": int(ev.y[valid].sum()),
                "valid_positive_rate": float(ev.y[valid].mean()),
                "first_valid_start": boundary,
                "last_train_end": float(ev.end[train].max()),
                "purged": int(((ev.start < boundary) & (ev.end >= boundary)).sum()),
            }
        )
    summary = {
        "train": dist(ev.start),
        "test": dist(test),
        "train_positive": int(ev.y.sum()),
        "train_missing_positive": int(ev.y[missing].sum()),
        "periods": periods,
    }
    write_json(OUT / "audit.json", summary)
    print(json.dumps(summary, indent=2))


def run_cv(run_id: str, ev: Evaluation) -> None:
    started = perf_counter()
    verify_training_cache(ev)
    feature = variant(run_id)
    ids, x, columns = matrix("train", feature)
    contract = training_contract(ev, feature, columns)
    spec = source(run_id, contract)
    with reserve_cv(STORE, run_id, spec, {}, PLAN) as (reservation, before):
        verify_training_cache(ev)
        if not np.array_equal(ev.ids, ids):
            raise ValueError("特徴行と評価行の順序が違います")

        def predict(train: np.ndarray, valid: np.ndarray) -> np.ndarray:
            return probability(model(x[train], ev.y[train], contract), x[valid], contract)

        oof = np.full(len(ev.y), np.nan)
        raw = np.full_like(oof, np.nan)
        thresholds = []
        inner_oof = []
        diagnostics = []
        fold_scores = []
        for fold, ((train, valid), inner) in enumerate(zip(ev.outer, ev.inner, strict=True)):
            threshold, calibration = inner_threshold(ev.y, inner, predict)
            inner_oof.append(calibration)
            raw[valid] = predict(train, valid)
            hard = (raw[valid] >= threshold).astype(np.int8)
            oof[valid] = hard
            thresholds.append(threshold)
            diagnostics.append(period_diagnostics(ev.y[valid], hard))
            fold_scores.append(mcc(ev.y[valid], hard))
            print(
                f"{run_id} fold {fold}: MCC={fold_scores[-1]:.6f} threshold={threshold:.8f}",
                flush=True,
            )
        evaluated = np.isfinite(oof)
        record = ExperimentRecord(
            competition_id=ROOT.name,
            run_id=run_id,
            metric="MCC",
            greater_is_better=True,
            data_version=CACHE_VERSION,
            data_hash=ev.data_hash,
            split_version=SPLIT_VERSION,
            split_hash=ev.split_hash,
            seed=SEED,
            hypothesis=variant(run_id)[0],
            changed_one_thing=variant(run_id)[0],
            model="LightGBM",
            params=contract,
            fold_scores=fold_scores,
            oof_score=mcc(ev.y[evaluated], oof[evaluated]),
            runtime_sec=perf_counter() - started,
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(REPO_ROOT),
        )

        def write(path: Path) -> None:
            np.save(path / "oof.npy", oof)
            np.save(path / "probabilities.npy", raw)
            np.save(path / "inner_probabilities.npy", np.stack(inner_oof))
            np.save(path / "ids.npy", ev.ids)
            np.save(path / "split.npy", split_roles(len(ev.y), ev.outer))
            np.save(
                path / "inner_splits.npy",
                np.stack([split_roles(len(ev.y), splits) for splits in ev.inner]),
            )
            write_json(
                path / "diagnostics.json", {"thresholds": thresholds, "periods": diagnostics}
            )

        assess = ev.assessor()

        def assess_for_publication(artifact: Artifact, record: ExperimentRecord) -> Scores:
            scores = assess(artifact, record)
            verify_training_cache(ev)
            return scores

        result = publish_gated_cv(
            STORE,
            reservation,
            record,
            write,
            source=spec,
            before_training=before,
            assess=assess_for_publication,
        )
        print(f"{result}: OOF MCC={record.oof_score:.6f}", flush=True)


def validate_submission(path: Path, expected: np.ndarray) -> None:
    submission = pd.read_csv(path)
    if (
        list(submission.columns) != ["Id", "Response"]
        or not np.array_equal(submission["Id"].to_numpy(), expected)
        or not submission["Response"].isin([0, 1]).all()
    ):
        raise ValueError("提出 CSV の列・ID・順序・二値ラベルを確認してください")


def export(ev: Evaluation) -> None:
    assessor = ev.assessor()
    receipt = OUT / "selection-v2.json"
    selected = select_runs(STORE, PLAN, assessor)
    winner_record = STORE.record(selected.winner)
    verify_training_cache(ev)
    feature = variant(selected.winner)
    train_ids, x, columns = matrix("train", feature)
    contract = training_contract(ev, feature, columns)
    if winner_record.params != contract:
        raise ValueError("最終学習の契約が選定 run と一致しません")
    sample_path = DATA / "sample_submission.csv"
    sample_hash = file_sha256(sample_path)
    expected = pd.read_csv(sample_path, usecols=["Id"])["Id"].to_numpy()

    def write(path: Path, winner: ExperimentRecord) -> None:
        verify_training_cache(ev)
        raw = np.load(STORE.artifact_path(winner.run_id, "probabilities.npy"), allow_pickle=False)
        valid = (split_roles(len(ev.y), ev.outer) == 2).any(axis=0)
        if raw.shape != ev.y.shape or not np.isnan(raw[~valid]).all():
            raise ValueError("閾値調整に使う OOF 確率の形状が不正です")
        threshold = best_threshold(ev.y[valid], raw[valid])
        if not np.array_equal(train_ids, ev.ids):
            raise ValueError("最終学習の特徴行とラベル行が一致しません")
        booster = model(x, ev.y, winner.params)
        booster.save_model(path / "model.txt")
        test_ids, test, test_columns = matrix("test", feature)
        if test_columns != columns:
            raise ValueError("test の特徴列名・順序が学習時と一致しません")
        if np.intersect1d(train_ids, test_ids).size:
            raise ValueError("train と test の ID が重複しています")
        order = align_ids(expected, test_ids)
        prob = probability(booster, test, winner.params)[order]
        pd.DataFrame({"Id": expected, "Response": (prob >= threshold).astype(np.int8)}).to_csv(
            path / "submission.csv", index=False
        )
        write_json(
            path / "threshold.json",
            {
                "threshold": threshold,
                "predicted_positive": int((prob >= threshold).sum()),
                "sample_sha256": sample_hash,
            },
        )

    def validate(path: Path) -> None:
        if file_sha256(sample_path) != sample_hash:
            raise ValueError("export 中に公式サンプルが変化しました")
        validate_submission(path / "submission.csv", expected)
        verify_training_cache(ev)

    result = publish_export(
        STORE,
        EXPORT_ID,
        plan=PLAN,
        receipt=receipt,
        assess=assessor,
        source=source(selected.winner, contract),
        write=write,
        required_outputs=("submission.csv", "model.txt", "threshold.json"),
        validate_outputs=validate,
    )
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "audit", "cv", "select", "export"))
    parser.add_argument("run_id", nargs="?", choices=PLAN.candidates)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(DATA, CACHE)
        return
    if (args.command == "cv") != (args.run_id is not None):
        parser.error("cv に実験 ID が必要です")
    ev = evaluation()
    if args.command == "audit":
        audit(ev)
    elif args.command == "cv":
        run_cv(args.run_id, ev)
    elif args.command == "select":
        selected = select_runs(STORE, PLAN, ev.assessor())
        verify_training_cache(ev)
        write_selection(OUT / "selection-v2.json", selected)
        print(selected.winner, selected.scores)
    else:
        export(ev)


if __name__ == "__main__":
    main()
