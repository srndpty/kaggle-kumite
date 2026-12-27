"""ローカルと Kaggle が共用する変換・回帰・Stage 2 推論。"""

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

COLUMNS = [
    "name",
    "item_description",
    "category_name",
    "brand_name",
    "item_condition_id",
    "shipping",
]
WORDS = re.compile(r"\w+")
STAGE = "test_stg2.tsv.zip"
SAMPLE = "sample_submission_stg2.csv.zip"
SIZE = 3460725
CHUNK = 50000


def tokens(row: tuple[Any, ...]) -> list[str]:
    result = []
    for i, (name, value) in enumerate(zip(COLUMNS, row, strict=True)):
        s = unicodedata.normalize("NFKC", str(value)).casefold()
        values = sorted(set(WORDS.findall(s))) if i < 2 else ([s] if s else [])
        result.extend([name + "=" + v for v in values] or [name + ":empty"])
    return result


def documents(frame: pd.DataFrame) -> Iterator[list[str]]:
    for row in frame[COLUMNS].itertuples(index=False, name=None):
        yield tokens(row)


def hashed(docs: Iterable[list[str]], cfg: dict[str, Any]) -> csr_matrix:
    width, signed = cfg["hash"]
    options: dict[str, Any] = {"dtype": np.float32}
    result = FeatureHasher(
        n_features=width, alternate_sign=signed, input_type="string", **options
    ).transform(docs)
    result.sort_indices()
    return csr_matrix(result)


def unit(x: csr_matrix) -> csr_matrix:
    if not np.isfinite(x.data).all():
        raise ValueError("非有限特徴量")
    return csr_matrix(normalize(x, norm="l2", copy=False))


def fit(x: csr_matrix, y: np.ndarray, train: np.ndarray, cfg: dict[str, Any]) -> Ridge:
    args = dict(cfg["model"])
    if args.pop("name") != "Ridge":
        raise ValueError("未知のモデル")
    with threadpool_limits(limits=1):
        return Ridge(**args).fit(x[train], np.log1p(y[train]))


def raw_predict(model: Ridge, x: csr_matrix) -> np.ndarray:
    values = np.asarray(model.predict(x), dtype=np.float64)
    if values.shape != (len(x.indptr) - 1,) or not np.isfinite(values).all():
        raise ValueError("生予測が不正")
    return values


def prices(raw: np.ndarray) -> np.ndarray:
    if not np.isfinite(raw).all():
        raise ValueError("非有限予測")
    with np.errstate(over="raise"):
        return np.maximum(np.expm1(raw.astype(np.float64)), 0.0)


def checksum(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage_ids(root: Path, files: dict[str, str]) -> np.ndarray:
    for name in (STAGE, SAMPLE):
        if checksum(root / name) != files[name]:
            raise ValueError("Stage 2 原本不一致")
    sample = pd.read_csv(root / SAMPLE)
    if list(sample) != ["test_id", "price"] or len(sample) != SIZE or not sample.test_id.is_unique:
        raise ValueError("Stage 2 提出見本不正")
    return sample.test_id.to_numpy(dtype=np.int64)


def check_ids(actual: np.ndarray, expected: np.ndarray) -> None:
    if actual.dtype != np.int64 or not np.array_equal(actual, expected):
        raise ValueError("Stage 2 ID 順序不一致")


def infer(root: Path, ids: np.ndarray, model: Ridge, cfg: dict[str, Any]) -> np.ndarray:
    out = np.empty(SIZE)
    pos = 0
    for rows in pd.read_csv(root / STAGE, sep="\t", keep_default_na=False, chunksize=CHUNK):
        end = pos + len(rows)
        check_ids(rows.test_id.to_numpy(), ids[pos:end])
        out[pos:end] = raw_predict(model, unit(hashed(documents(rows), cfg)))
        pos = end
    if pos != SIZE:
        raise ValueError("Stage 2 件数不一致")
    return out


def fixture(cfg: dict[str, Any]) -> dict[str, object]:
    """合成した固定標本。ハッシュ衝突と Unicode、空欄、提出順を含む。"""
    frame = pd.DataFrame(
        [[f"Ｘ-{i} バッグ", "blue A a " + str(i % 3), "A/B", "", 1, i % 2] for i in range(128)],
        columns=COLUMNS,
    )
    frame.loc[0, "item_description"] = " ".join(str(k) for k in range(3000))
    docs = list(documents(frame))
    x = hashed(docs, cfg)
    digest = hashlib.sha256(json.dumps(docs).encode()).hexdigest()
    raw = x.data.copy()
    x = unit(x)
    weights = (np.arange(cfg["hash"][0]) % 31) / 1000
    log = np.asarray(x @ weights) + 2
    return {
        "tokens": digest,
        "indices": x.indices.tolist(),
        "indptr": x.indptr.tolist(),
        "signed": raw.tolist(),
        "unit": x.data.tolist(),
        "prediction": prices(log).tolist(),
        "order": np.arange(127, -1, -1).tolist(),
    }


def notebook(cfg: dict[str, Any], files: dict[str, str]) -> None:
    import sys

    if sys.platform != "linux":
        raise RuntimeError("Kaggle Linux 専用")
    import resource
    import subprocess
    import time

    start = time.monotonic()
    (root,) = (p.parent for p in Path("/kaggle/input").rglob(STAGE))
    ids = stage_ids(root, files)
    archive = root / "train.tsv.7z"
    if checksum(archive) != files[archive.name]:
        raise ValueError("train archive")
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        subprocess.run(["7z", "x", "-y", f"-o{tmp}", str(archive)], check=True)
        train = Path(tmp) / "train.tsv"
        if checksum(train) != files["train.tsv"]:
            raise ValueError("train TSV")
        rows = pd.read_csv(train, sep="\t", keep_default_na=False)
    x = unit(hashed(documents(rows), cfg))
    model = fit(x, rows.price.to_numpy(), np.arange(len(rows)), cfg)
    del x, rows
    raw = infer(root, ids, model, cfg)
    pd.DataFrame({"test_id": ids, "price": prices(raw)}).to_csv("submission.csv", index=False)
    print(
        "Stage2",
        len(ids),
        "iterations",
        model.n_iter_,
        "seconds",
        time.monotonic() - start,
        "peak_KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
