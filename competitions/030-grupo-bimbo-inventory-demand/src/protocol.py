"""P2 の事前計画、入力照合と公式指標。"""

import json

import numpy as np
import polars as pl
from design import ROOT, WEEK, make_splits, split_hash, verify_identity

from kumite.checks import validate_regression
from kumite.provenance import file_sha256
from kumite.quality_gates import AssessOOF, SelectionPlan, SourceSpec, dense_oof


def load_plan(name: str = "selection-plan.json") -> SelectionPlan:
    raw = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return SelectionPlan(tuple(raw["candidates"]), raw["tolerance"], raw["configuration"])


PLAN = load_plan()


def source_spec() -> SourceSpec:
    files = (
        "quality-gates.toml",
        "selection-plan.json",
        "weekly-audit.json",
        "src/design.py",
        "src/features.py",
        "src/protocol.py",
        "src/eda.py",
    )
    shared = (
        "__init__",
        "checks",
        "contracts",
        "crossfit",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
    )
    return SourceSpec(
        ROOT.parents[1],
        (
            "uv.lock",
            *(f"src/kumite/{module}.py" for module in shared),
            *(f"competitions/{ROOT.name}/{p}" for p in files),
        ),
        dict(PLAN.configuration or {}),
        import_roots=("src", f"competitions/{ROOT.name}/src"),
    )


def verify_inputs(rows: pl.DataFrame, test: pl.DataFrame) -> None:
    observed = json.loads((ROOT / "weekly-audit.json").read_text(encoding="utf-8"))
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        if file_sha256(ROOT / "data" / name) != observed["inputs"][name]:
            raise ValueError(f"入力が変化: {name}")
    verify_identity(rows, observed["train_identity"])
    verify_identity(test, observed["test_identity"])
    if split_hash(rows[WEEK].to_numpy()) != observed["split_sha256"]:
        raise ValueError("分割が変化")


def rmsle(y: np.ndarray, pred: np.ndarray) -> float:
    for values in (y, pred):
        validate_regression(values, len(y), lower=0)
    return float(
        np.sqrt(
            np.mean(np.square(np.log1p(y.astype(np.float64)) - np.log1p(pred.astype(np.float64))))
        )
    )


def assess_oof(y: np.ndarray, weeks: np.ndarray, data_hash: str) -> AssessOOF:
    return dense_oof(
        y,
        make_splits(weeks),
        rmsle,
        expected_shape=(len(weeks),),
        data_hash=data_hash,
        value_range=(0, None),
    )
