"""商品名グループによる外側分割と提出価格の契約。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from kumite.checks import validate_regression
from kumite.crossfit import Split, folds_to_splits, split_roles
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import AssessOOF, SelectionPlan, SourceSpec, dense_oof

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AUDIT = ROOT / "input-audit.json"
CONFIG = json.loads((ROOT / "selection-plan.json").read_text(encoding="utf-8"))
PLAN = SelectionPlan(tuple(CONFIG["candidates"]), CONFIG["tolerance"], CONFIG["configuration"])
N_FOLDS = int(CONFIG["configuration"]["n_splits"])
FIELDS = [
    "name",
    "item_condition_id",
    "category_name",
    "brand_name",
    "shipping",
    "item_description",
]
TRAIN = ["train_id", *FIELDS[:4], "price", *FIELDS[4:]]
TEST = ["test_id", *FIELDS]
SAMPLES = {
    "test.tsv": "sample_submission.csv",
    "test_stg2.tsv.zip": "sample_submission_stg2.csv.zip",
}
INPUTS = (
    "train.tsv",
    "train.tsv.7z",
    "test.tsv.7z",
    "sample_submission.csv.7z",
    *SAMPLES,
    *SAMPLES.values(),
)


def read_rows(filename: str) -> pd.DataFrame:
    rows = pd.read_csv(DATA / filename, sep="\t", keep_default_na=False)
    cols = TRAIN if filename == "train.tsv" else TEST
    if list(rows) != cols or rows.empty:
        raise ValueError("TSV の列または件数が不正")
    ids = rows[cols[0]]
    if not pd.api.types.is_integer_dtype(ids) or not ids.is_unique or ids.isna().any():
        raise ValueError("行 ID が不正")
    if cols == TRAIN:
        validate_regression(rows["price"].to_numpy(dtype=np.float64), len(rows), lower=0)
    return rows


def check_sample(ids: np.ndarray, sample: pd.DataFrame) -> None:
    if list(sample) != ["test_id", "price"] or not np.array_equal(
        ids, sample["test_id"].to_numpy()
    ):
        raise ValueError("提出列または test_id の順序が不一致")


def title_groups(rows: pd.DataFrame) -> np.ndarray:
    titles = (
        rows["name"]
        .str.normalize("NFKC")
        .str.casefold()
        .str.replace(r"[\W_]+", " ", regex=True)
        .str.strip()
    )
    if titles.isna().any():
        raise ValueError("商品名が欠損")
    return pd.factorize(titles, sort=True)[0].astype(np.int64)


def validate_folds(groups: np.ndarray, folds: np.ndarray) -> list[Split]:
    if groups.shape != folds.shape or set(np.unique(folds)) != set(range(N_FOLDS)):
        raise ValueError("fold の範囲が不正")
    order = np.argsort(groups)
    if np.any((np.diff(groups[order]) == 0) & (np.diff(folds[order]) != 0)):
        raise ValueError("同じ商品名が複数の fold に存在")
    return folds_to_splits(folds)


def make_folds(groups: np.ndarray) -> np.ndarray:
    folds = np.full(len(groups), -1, dtype=np.int8)
    for k, (_, valid) in enumerate(GroupKFold(N_FOLDS).split(groups, groups=groups)):
        folds[valid] = k
    validate_folds(groups, folds)
    return folds


def identity(rows: pd.DataFrame) -> str:
    return array_sha256(pd.util.hash_pandas_object(rows, index=False, categorize=False).to_numpy())


def split_hash(groups: np.ndarray, folds: np.ndarray) -> str:
    return array_sha256(split_roles(len(groups), validate_folds(groups, folds)))


def verify_train(rows: pd.DataFrame, folds: np.ndarray, audit: dict[str, object]) -> None:
    if list(rows) != TRAIN:
        raise ValueError("学習列名または列順が不一致")
    for key in TRAIN:
        dtype = rows[key].dtype
        if key in ("train_id", "shipping", "item_condition_id"):
            ok = dtype == np.dtype("int64")
        elif key == "price":
            ok = dtype == np.dtype("float64")
        else:
            ok = pd.api.types.is_string_dtype(dtype)
        if not ok:
            raise ValueError(f"学習列の型が不一致: {key}")
    groups = title_groups(rows)
    if identity(rows) != audit["train_identity"] or array_sha256(groups) != audit["groups_sha256"]:
        raise ValueError("学習行の値または原順が変化")
    if split_hash(groups, folds) != audit["split_sha256"]:
        raise ValueError("分割が変化")


def verify_files() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if set(audit["files"]) != set(INPUTS):
        raise ValueError("監査対象の原本一覧が不一致")
    for filename, expected in audit["files"].items():
        if file_sha256(DATA / filename) != expected:
            raise ValueError(f"原本が変化: {filename}")


def to_price(raw: np.ndarray) -> np.ndarray:
    validate_regression(raw, len(raw))
    with np.errstate(over="raise"):
        price = np.expm1(raw.astype(np.float64))
    validate_regression(price, len(raw))
    return np.maximum(price, 0.0)


def rmsle(y: np.ndarray, pred: np.ndarray) -> float:
    for values in (y, pred):
        validate_regression(values, len(y), lower=0)
    diff = np.log1p(y.astype(np.float64)) - np.log1p(pred.astype(np.float64))
    return float(np.sqrt(np.mean(diff**2)))


def assess_oof(rows: pd.DataFrame, folds: np.ndarray) -> AssessOOF:
    verify_files()
    verify_train(rows, folds, json.loads(AUDIT.read_text(encoding="utf-8")))
    return dense_oof(
        rows["price"].to_numpy(dtype=np.float64),
        folds_to_splits(folds),
        rmsle,
        expected_shape=(len(rows),),
        data_hash=file_sha256(AUDIT),
        value_range=(0, None),
    )


def source_spec() -> SourceSpec:
    prefix = f"competitions/{ROOT.name}"
    local = ("quality-gates.toml", "selection-plan.json", AUDIT.name, "src/design.py", "src/eda.py")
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
            *(f"src/kumite/{m}.py" for m in shared),
            *(f"{prefix}/{name}" for name in local),
        ),
        CONFIG["configuration"],
        import_roots=("src", f"{prefix}/src"),
    )
