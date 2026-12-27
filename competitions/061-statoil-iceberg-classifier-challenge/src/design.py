"""学習内の重複群・ラベル・入射角の欠損で分割する。テストは分割に使わない。"""

import json

import numpy as np
from groups import Pair, components, pairs
from inputs import ROOT, Images, file_hashes, validate_probability

from kumite.crossfit import Split, folds_to_splits, split_roles
from kumite.group_folds import multilabel_group_folds
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import AssessOOF, SelectionPlan, SourceSpec, dense_oof

AUDIT = ROOT / "input-audit.json"
CONFIG = json.loads((ROOT / "selection-plan.json").read_text(encoding="utf-8"))
CFG = CONFIG["configuration"]
PLAN = SelectionPlan(
    tuple(CONFIG["candidates"]), CONFIG["tolerance"], CFG, score_basis=CONFIG["score_basis"]
)
K = int(CFG["n_folds"])


def make_folds(train: Images, edges: set[Pair]) -> np.ndarray:
    y = train.labels
    if y is None or not np.isin(y, [0, 1]).all():
        raise ValueError("二値ラベルが必要")
    groups = components(len(y), edges)
    strata = 2 * y + np.isnan(train.angles).astype(np.int64)
    flags = strata[:, None] == np.arange(4)
    folds = multilabel_group_folds(
        [str(i) for i in groups], flags, n_folds=K, seed=CFG["split_seed"]
    )
    checked_splits(train, edges, folds)
    return folds


def checked_splits(train: Images, edges: set[Pair], folds: np.ndarray) -> list[Split]:
    y = train.labels
    if y is None or folds.shape != (len(y),) or set(np.unique(folds)) != set(range(K)):
        raise ValueError("fold の形状または範囲が不正")
    if any(folds[i] != folds[j] for i, j in edges):
        raise ValueError("同一画像群が fold を横断")
    splits = folds_to_splits(folds)
    for tr, va in splits:
        for idx in (tr, va):
            if set(np.unique(y[idx])) != {0, 1} or not np.isfinite(train.angles[idx]).any():
                raise ValueError("クラスまたは観測角度の不足")
    return splits


def split_hash(train: Images, edges: set[Pair], folds: np.ndarray) -> str:
    roles = split_roles(len(train.ids), checked_splits(train, edges, folds))
    if not np.all((roles == 2).sum(axis=0) == 1):
        raise ValueError("OOF の欠落・重複")
    return array_sha256(roles)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("二値ラベル不正")
    validate_probability(p, len(y))
    eps = CFG["epsilon"]
    q = np.clip(p.astype(np.float64), eps, 1 - eps)
    return float(-np.where(y == 1, np.log(q), np.log1p(-q)).mean())


def verify_inputs(train: Images, test: Images, folds: np.ndarray) -> list[Split]:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if file_hashes() != audit["files"]:
        raise ValueError("原本の変化")
    if (
        train.identity() != audit["train"]["identity"]
        or test.identity() != audit["test"]["identity"]
    ):
        raise ValueError("原順・画像・角度・ラベルの変化")
    exact, near = pairs(train.bands)
    edges = exact | near
    if (
        sorted(map(list, exact)) != audit["train_exact"]
        or sorted(map(list, near)) != audit["train_near"]
        or not np.array_equal(make_folds(train, edges), folds)
        or split_hash(train, edges, folds) != audit["split_sha256"]
    ):
        raise ValueError("画像対または分割の変化")
    return checked_splits(train, edges, folds)


def assess_oof(train: Images, test: Images, folds: np.ndarray) -> AssessOOF:
    splits = verify_inputs(train, test, folds)
    assert train.labels is not None
    return dense_oof(
        train.labels,
        splits,
        log_loss,
        expected_shape=(len(train.ids),),
        data_hash=file_sha256(AUDIT),
        value_range=(0, 1),
    )


def source_spec() -> SourceSpec:
    prefix = f"competitions/{ROOT.name}"
    shared = (
        "__init__",
        "checks",
        "contracts",
        "crossfit",
        "experiments",
        "group_folds",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
    )
    local = (
        "quality-gates.toml",
        "selection-plan.json",
        AUDIT.name,
        "src/inputs.py",
        "src/groups.py",
        "src/design.py",
        "src/eda.py",
        "src/features.py",
    )
    return SourceSpec(
        ROOT.parents[1],
        (
            "uv.lock",
            *(f"src/kumite/{m}.py" for m in shared),
            *(f"{prefix}/{name}" for name in local),
        ),
        CFG,
        import_roots=("src", f"{prefix}/src"),
    )
