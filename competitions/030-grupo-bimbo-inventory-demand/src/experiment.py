"""#030 の CV と全量再学習。行番号はモデル行列に渡さない。"""

import argparse
import gc
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from design import (
    KEYS,
    ORIGINS,
    ROOT,
    TARGET,
    TEST_ORIGIN,
    WEEK,
    make_splits,
    read_rows,
    split_hash,
)
from features import ExtraFeature, HistoryTrace, features, training_block
from protocol import PLAN, assess_oof, rmsle, source_spec, verify_inputs

from kumite.checks import validate_regression
from kumite.contracts import ArraySchema, ArtifactContract, CheckRecorder
from kumite.experiments import ExperimentRecord
from kumite.provenance import code_version, file_sha256, peak_memory_mb
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
)
from kumite.runs import RunStore

STORE = RunStore(ROOT)
SLUG = ROOT.name[4:]
DATA = file_sha256(ROOT / "weekly-audit.json")
ROW = "_row"


def cv_contract(n: int) -> ArtifactContract:
    return ArtifactContract(
        rules={"oof.npy": ArraySchema((n,), "float64", finite="allow_nan", min_value=0.0)}
    )


def effective(plan: SelectionPlan, recipe: str, seed: int) -> dict[str, Any]:
    cfg: dict[str, Any] = dict(plan.configuration or {})
    names = cfg["features"][recipe]
    return {
        "recipe": recipe,
        "seed": seed,
        "params": {**cfg["parameters"], "seed": seed},
        "rounds": cfg["rounds"],
        "columns": [*KEYS, "horizon", *names],
        "dtype": cfg["dtype"],
        "categorical": cfg["categorical"],
    }


def source(cfg: dict[str, Any], extra: tuple[str, ...] = ()) -> SourceSpec:
    base = source_spec()
    files = (
        *base.files,
        *(f"competitions/{ROOT.name}/{name}" for name in ("src/experiment.py", *extra)),
    )
    return replace(base, files=files, execution=ExecutionContract(DATA, cfg))


def peak_mb() -> float:
    return peak_memory_mb()


def load() -> tuple[pl.DataFrame, pl.DataFrame]:
    rows, test = read_rows(), read_rows(True)
    verify_inputs(rows, test)
    return rows.with_row_index(ROW), test.with_row_index(ROW)


def check_rows(
    query: pl.DataFrame, x: pl.DataFrame, origin: int, expected: np.ndarray
) -> np.ndarray:
    idx = query[ROW].to_numpy()
    if (
        not np.array_equal(idx, expected)
        or not query.select(KEYS).equals(x.select(KEYS))
        or not np.array_equal(query[WEEK].to_numpy() - origin, x["horizon"].to_numpy())
    ):
        raise ValueError("予測行または距離の取り違え")
    return idx


def check_trace(
    blocks: list[HistoryTrace], origins: tuple[int, ...], *, inner: bool, uses_history: bool
) -> dict[str, object]:
    """外側起点ごとの期待範囲と順番を検査する。末尾の内側起点だけは1週分。"""
    expected = [
        (cut, min(cut + 2, outer) if inner else outer + 2)
        for outer in origins
        for cut in (range(3, outer) if inner else (outer,))
    ]
    if not expected or len(blocks) != len(expected):
        raise ValueError("履歴ブロック数が不一致")
    for block, (cut, end) in zip(blocks, expected, strict=True):
        block.validate()
        if block.origin != cut or (block.query_min_week, block.query_max_week) != (cut + 1, end):
            raise ValueError("履歴の起点または予測週が不一致")
        if (block.history_rows > 0) != uses_history:
            raise ValueError("履歴の使用有無が不一致")
    return {"blocks": [asdict(t) for t in blocks]}


def predict(
    rows: pl.DataFrame,
    test: pl.DataFrame,
    cfg: dict[str, Any],
    rec: CheckRecorder,
    *,
    export: bool = False,
    extra: ExtraFeature | None = None,
) -> np.ndarray:
    weeks = rows[WEEK].to_numpy()
    origins = (TEST_ORIGIN,) if export else ORIGINS
    result = np.full(len(test) if export else len(rows), np.nan)
    inner: list[HistoryTrace] = []
    outer: list[HistoryTrace] = []
    columns = cfg["columns"]
    flags = {"pair": "last_demand" in columns, "product": "product_mean_log" in columns}
    uses_history = any(flags.values()) or extra is not None
    indexed = []
    for origin in origins:
        print("起点", origin, "開始", flush=True)
        past = rows.filter(pl.col(WEEK) <= origin)
        counts = np.bincount(past[WEEK].to_numpy().astype(np.int64))
        n = sum(int(counts[k]) * min(2, k - 3) for k in range(4, origin + 1))
        matrix = np.empty((n, len(columns)), dtype=cfg["dtype"], order="F")
        labels = np.empty(n, dtype=np.float64)
        pos = 0
        fold_blocks: list[HistoryTrace] = []
        for cut in range(3, origin):
            block = past.filter(pl.col(WEEK) <= min(origin, cut + 2))
            x, y, trace = training_block(block, origin, cut, **flags, extra=extra)
            fold_blocks.append(trace)
            end = pos + len(y)
            for j, name in enumerate(columns):
                matrix[pos:end, j] = x[name].to_numpy()
            labels[pos:end] = np.log1p(y.to_numpy().astype(np.float64))
            pos = end
            del x, y, block
        check_trace(fold_blocks, (origin,), inner=True, uses_history=uses_history)
        inner.extend(fold_blocks)
        if pos != n:
            raise ValueError("学習例数が不一致")
        print("学習", n, "行", round(peak_mb()), "MiB", flush=True)
        ds = lgb.Dataset(
            matrix,
            label=labels,
            feature_name=columns,
            categorical_feature=cfg["categorical"],
            free_raw_data=True,
            params=cfg["params"],
        )
        ds.construct()
        del matrix, labels
        model = lgb.train(cfg["params"], ds, num_boost_round=cfg["rounds"])
        del ds
        query = test if export else rows.filter(pl.col(WEEK).is_between(origin + 1, origin + 2))
        expected = (
            np.arange(len(test))
            if export
            else np.flatnonzero((weeks > origin) & (weeks <= origin + 2))
        )
        x, trace = features(past, query, origin, **flags, extra=extra)
        outer.append(trace)
        idx = check_rows(query, x, origin, expected)
        indexed.append(len(idx))
        raw = np.asarray(
            model.predict(x.select(columns).to_numpy(), num_threads=cfg["params"]["num_threads"])
        )
        validate_regression(raw, len(idx))
        result[idx] = raw
        del raw, x, past, query, model
        gc.collect()
        print("起点", origin, "完了", round(peak_mb()), "MiB", flush=True)
    valid = np.ones(len(test), dtype=bool) if export else weeks >= 6
    values = result[valid]

    def coverage() -> dict[str, object]:
        if sum(indexed) != valid.sum() or not np.isnan(result[~valid]).all():
            raise ValueError("予測範囲が不正")
        return {"counts": indexed}

    def raw_check() -> None:
        validate_regression(values, int(valid.sum()))

    def transform() -> None:
        restored = np.expm1(values)
        validate_regression(restored, len(values))
        result[valid] = np.maximum(restored, 0)
        validate_regression(result[valid], len(values), lower=0)

    for name, check in (
        (
            "inner_history_precedes_origin",
            lambda: check_trace(inner, origins, inner=True, uses_history=uses_history),
        ),
        (
            "frozen_two_week_origin",
            lambda: check_trace(outer, origins, inner=False, uses_history=uses_history),
        ),
        ("prediction_row_identity", coverage),
        ("raw_log_prediction_finite", raw_check),
        ("pre_postprocess", transform),
    ):
        rec.run(
            name,
            kind="invariant",
            boundary="pre_postprocess"
            if name in ("raw_log_prediction_finite", "pre_postprocess")
            else "feature_build",
            check=check,
            subject_hashes={"data": DATA},
        )
    return result


def run(
    recipe: str,
    attempt: str = "",
    *,
    plan: SelectionPlan = PLAN,
    seed: int = 42,
    extra: ExtraFeature | None = None,
    files: tuple[str, ...] = (),
) -> None:
    start = time.perf_counter()
    run_id = recipe + ("-" + attempt if attempt else "")
    if attempt:
        plan = replace(plan, candidates=tuple(r + "-" + attempt for r in plan.candidates))
    cfg = effective(plan, recipe, seed)
    spec = source(cfg, files)
    with reserve_cv(STORE, run_id, spec, {}, plan) as (reservation, before):
        assert before.recorder is not None
        rows, test = load()
        weeks = rows[WEEK].to_numpy()
        y = rows[TARGET].to_numpy()
        oof = predict(rows, test, cfg, before.recorder, extra=extra)
        valid = weeks >= 6
        score = rmsle(y[valid], oof[valid])
        folds = [rmsle(y[i], oof[i]) for _, i in make_splits(weeks)]
        print("CV", run_id, score, folds, flush=True)
        if recipe == "E00" and not attempt:
            print("全量学習の成立確認。選定・提出には使用しない", flush=True)
            pred = predict(rows, test, cfg, CheckRecorder(), export=True)
            validate_regression(pred, len(test), lower=0)

        def write(path: Path) -> None:
            np.save(path / "oof.npy", oof)

        record = ExperimentRecord(
            competition_id=SLUG,
            run_id=run_id,
            metric="RMSLE",
            greater_is_better=False,
            data_version="bimbo-v1",
            data_hash=DATA,
            split_version="weekly-v1",
            split_hash=split_hash(weeks),
            seed=seed,
            hypothesis={
                "E00": "基準",
                "E01": "既知ペアの直近需要",
                "E02": "初出ペアの既知商品平均",
                "E03": "商品とペアの相補性",
            }.get(recipe, "上位解法の独立検証"),
            changed_one_thing=str(cfg["columns"][6:]),
            model="LightGBM",
            params=cfg,
            fold_scores=folds,
            oof_score=score,
            runtime_sec=time.perf_counter() - start,
            peak_memory_mb=peak_mb(),
            code_version=code_version(ROOT.parents[1]),
        )
        publish_gated_cv(
            STORE,
            reservation,
            record,
            write,
            source=spec,
            before_training=before,
            assess=assess_oof(y, weeks, DATA),
            artifact_contract=cv_contract(len(rows)),
        )
        print("公開", run_id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, choices=PLAN.candidates)
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    run(args.recipe, args.attempt)
