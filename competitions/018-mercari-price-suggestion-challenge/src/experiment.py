"""事前計画から CV を予約し、監査済み OOF を公開する。"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from bridge import compare
from design import (
    AUDIT,
    CONFIG,
    FIELDS,
    PLAN,
    ROOT,
    assess_oof,
    make_folds,
    read_rows,
    rmsle,
    source_spec,
    split_hash,
    title_groups,
    to_price,
    validate_folds,
    verify_train,
)
from diagnostics import build
from portable import COLUMNS, documents, fit, hashed, raw_predict, unit
from scipy.sparse import csr_matrix

from kumite.checks import validate_regression
from kumite.contracts import ArraySchema, ArtifactContract, CheckRecorder, JsonSchema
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
DATA_HASH = file_sha256(AUDIT)
BASE = CONFIG["baseline_only"]
BASE_PLAN = SelectionPlan(tuple(BASE["candidates"]), BASE["tolerance"], PLAN.configuration)
PARAM = CONFIG["configuration"]
RECIPES = PARAM["features"]["recipes"]
CV_FILES = (
    "src/portable.py",
    "src/bridge.py",
    "src/experiment.py",
    "src/diagnostics.py",
    "budget.md",
)
Builder = Callable[[pd.DataFrame, np.ndarray, dict[str, Any]], tuple[csr_matrix, dict[str, Any]]]


def effective(recipe: str) -> dict[str, Any]:
    name = BASE["recipe"] if recipe == "B00" else recipe
    return {"recipe": name, "hash": RECIPES[name], "model": PARAM["model"], "seed": PARAM["seed"]}


def source(cfg: dict[str, Any], extra: tuple[str, ...] = ()) -> SourceSpec:
    spec = source_spec()
    paths = tuple(f"competitions/{ROOT.name}/{p}" for p in (*CV_FILES, *extra))
    return replace(spec, files=spec.files + paths, execution=ExecutionContract(DATA_HASH, cfg))


def contract(n: int) -> ArtifactContract:
    return ArtifactContract(
        rules={
            "oof.npy": ArraySchema((n,), "float64", min_value=0.0),
            "diagnostics.json": JsonSchema(required_keys=("iterations", "vocabulary", "rows")),
        }
    )


def load() -> tuple[pd.DataFrame, np.ndarray]:
    rows = read_rows("train.tsv")
    return rows, make_folds(title_groups(rows))


def fold_predict(
    x: csr_matrix, y: np.ndarray, tr: np.ndarray, va: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, int]:
    model = fit(x, y, tr, cfg)
    return raw_predict(model, x[va]), int(np.asarray(model.n_iter_).item())


def independence(
    x: csr_matrix, y: np.ndarray, tr: np.ndarray, va: np.ndarray, cfg: dict[str, Any]
) -> dict[str, object]:
    # 同じ学習入口を独立に2回通す。検証価格だけを置換する。
    idx = np.concatenate([tr[:1024], va[:256]])
    a = np.arange(min(1024, len(tr)))
    b = np.arange(len(a), len(idx))
    sub = x[idx]
    labels = y[idx].copy()
    ref, _ = fold_predict(sub, labels, a, b, cfg)
    labels[b] += 10000
    alt, _ = fold_predict(sub, labels, a, b, cfg)
    np.testing.assert_array_equal(ref, alt)
    return {"train": len(a), "perturbed": len(b)}


def inspect_inputs(
    rec: CheckRecorder, rows: pd.DataFrame, folds: np.ndarray, cfg: dict[str, Any]
) -> None:
    compare(rec, cfg)
    rec.run(
        "raw_row_identity_and_order",
        kind="invariant",
        boundary="feature_build",
        subject_hashes={"data": DATA_HASH},
        check=lambda: verify_train(rows, folds, json.loads(AUDIT.read_text(encoding="utf-8"))),
    )

    def disjoint() -> dict[str, object]:
        validate_folds(title_groups(rows), folds)
        return {"rows": len(rows)}

    rec.run(
        "normalized_title_disjoint",
        kind="invariant",
        boundary="feature_build",
        subject_hashes={"data": DATA_HASH},
        check=disjoint,
    )


def inspect_matrix(
    rec: CheckRecorder, x: csr_matrix, rows: pd.DataFrame, cfg: dict[str, Any]
) -> None:
    def verify() -> dict[str, object]:
        if (
            PARAM["features"]["fields"] != COLUMNS
            or set(COLUMNS) != set(FIELDS)
            or cfg["hash"] != RECIPES[cfg["recipe"]]
            or cast(tuple[int, int], x.shape) != (len(rows), cfg["hash"][0])
            or x.dtype != np.float32
            or not np.isfinite(x.data).all()
        ):
            raise ValueError("特徴契約不一致")
        if "extension" not in cfg:
            ref = unit(hashed(documents(rows.iloc[:256]), cfg))
            if (x[:256] != ref).nnz:
                raise ValueError("特徴行の対応が不一致")
        return {"nnz": int(x.nnz), "hash": cfg["hash"]}

    rec.run(
        "hash_recipe_and_field_identity",
        kind="invariant",
        boundary="feature_build",
        subject_hashes={"data": DATA_HASH},
        check=verify,
    )


def transform(rec: CheckRecorder, raw: np.ndarray, n: int) -> np.ndarray:
    rec.run(
        "raw_log_prediction_finite",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={"data": DATA_HASH},
        check=lambda: validate_regression(raw, n),
    )
    out = np.empty(n)

    def convert() -> None:
        out[:] = to_price(raw)
        validate_regression(out, n, lower=0)

    rec.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={"data": DATA_HASH},
        check=convert,
    )
    return out


def run(
    recipe: str,
    attempt: str = "",
    *,
    other: SelectionPlan | None = None,
    extra: tuple[str, ...] = (),
    extension: str = "",
    builder: Builder = build,
) -> None:
    start = time.perf_counter()
    plan = other or (BASE_PLAN if recipe == "B00" else PLAN)
    cfg = effective(recipe if not extension else "E00")
    if extension:
        cfg["extension"] = extension
    if attempt:
        plan = replace(plan, candidates=tuple(k + "-" + attempt for k in plan.candidates))
    run_id = recipe + ("-" + attempt if attempt else "")
    spec = source(cfg, extra)
    with reserve_cv(STORE, run_id, spec, {}, plan) as (reservation, before):
        rec = before.recorder
        assert rec is not None
        print(run_id, "予約済み", flush=True)
        rows, folds = load()
        assess = assess_oof(rows, folds)
        inspect_inputs(rec, rows, folds, cfg)
        groups = title_groups(rows)
        splits = validate_folds(groups, folds)
        y = rows.price.to_numpy(dtype=np.float64)
        x, stats = builder(rows[FIELDS], folds, cfg)
        inspect_matrix(rec, x, rows, cfg)
        print("特徴", x.shape, x.nnz, peak_memory_mb(), flush=True)

        def perturb() -> dict[str, object]:
            return {str(i): independence(x, y, tr, va, cfg) for i, (tr, va) in enumerate(splits)}

        rec.run(
            "outer_validation_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data": DATA_HASH},
            check=perturb,
        )
        raw = np.full(len(rows), np.nan)
        iterations: list[int] = []
        for tr, va in splits:
            raw[va], steps = fold_predict(x, y, tr, va, cfg)
            iterations.append(steps)
            print(run_id, len(iterations), steps, round(time.perf_counter() - start), flush=True)
        stats["iterations"] = iterations
        oof = transform(rec, raw, len(rows))

        def write(path: Path) -> None:
            np.save(path / "oof.npy", oof)
            (path / "diagnostics.json").write_text(
                json.dumps(stats, allow_nan=False), encoding="utf-8"
            )

        record = ExperimentRecord(
            competition_id=ROOT.name[4:],
            run_id=run_id,
            metric="RMSLE",
            greater_is_better=False,
            data_version="mercari-v1",
            data_hash=DATA_HASH,
            split_version=PARAM["split_version"],
            split_hash=split_hash(groups, folds),
            seed=cfg["seed"],
            hypothesis=extension
            or {
                "E00": "小次元・符号なし基準",
                "E01": "小次元で符号付与",
                "E02": "符号なしで次元拡大",
                "E03": "大次元で符号付与",
            }[cfg["recipe"]],
            changed_one_thing=extension or str(cfg["hash"]),
            model="Ridge",
            params=cfg,
            fold_scores=[rmsle(y[v], oof[v]) for _, v in splits],
            oof_score=rmsle(y, oof),
            runtime_sec=time.perf_counter() - start,
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(ROOT.parents[1]),
        )
        publish_gated_cv(
            STORE,
            reservation,
            record,
            write,
            source=spec,
            before_training=before,
            assess=assess,
            artifact_contract=contract(len(rows)),
        )
        print(run_id, "公開", record.oof_score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, choices=(*PLAN.candidates, "B00"))
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    run(args.recipe, args.attempt)
