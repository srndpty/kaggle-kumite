"""公式 CSV のチャンク変換と部品 ID の照合。"""

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import pandas as pd
import polars as pl

from kumite.provenance import file_sha256

TABLES = ("numeric", "date", "categorical")
CACHE_VERSION = "bosch-cache-v2"
TABLE_NAMES = tuple(f"{split}_{table}" for split in ("train", "test") for table in TABLES)
CHUNK_ROWS = 20_000
STATION = re.compile(r"^(L\d+_S\d+)_")


def station_groups(columns: pd.Index) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, field in enumerate(columns):
        match = STATION.match(str(field))
        if match is None:
            raise ValueError(f"工程を識別できない列です: {field}")
        groups.setdefault(match[1], []).append(idx)
    return groups


def date_features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    features: dict[str, np.ndarray] = {}
    stations = station_groups(frame.columns)
    times = frame.to_numpy(dtype=np.float32)
    starts = np.empty((len(frame), len(stations)), dtype=np.float32)
    ends = np.empty_like(starts)
    for idx, (station, cols) in enumerate(stations.items()):
        block = times[:, cols]
        starts[:, idx] = np.min(block, axis=1, where=np.isfinite(block), initial=np.inf)
        ends[:, idx] = np.max(block, axis=1, where=np.isfinite(block), initial=-np.inf)
        features[f"visited_{station}"] = np.isfinite(starts[:, idx]).astype(np.float32)
    first, last = starts.min(axis=1), ends.max(axis=1)
    seen = np.isfinite(first)
    first[~seen] = np.nan
    last[~seen] = np.nan
    features.update(
        start=first,
        end=last,
        duration=last - first,
        visited_count=np.isfinite(starts).sum(axis=1).astype(np.float32),
    )
    # 観測開始順に並べ、連続した工程の開始時刻の間隔を測る。
    ordered = np.sort(np.where(np.isfinite(starts), starts, np.nan), axis=1)
    gaps = np.diff(ordered, axis=1)
    max_gap = np.max(gaps, axis=1, where=np.isfinite(gaps), initial=-np.inf)
    max_gap[~np.isfinite(max_gap)] = np.nan
    features["max_station_gap"] = max_gap
    for idx, station in enumerate(stations):
        valid = np.isfinite(starts[:, idx])
        duration = np.full(len(frame), np.nan, dtype=np.float32)
        np.subtract(ends[:, idx], starts[:, idx], out=duration, where=valid)
        features[f"duration_{station}"] = duration
    return features


def categorical_features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    present = frame.notna().to_numpy()
    features = {"category_count": present.sum(axis=1).astype(np.float32)}
    for station, cols in station_groups(frame.columns).items():
        block = present[:, cols]
        features[f"category_seen_{station}"] = block.any(axis=1).astype(np.float32)
        features[f"category_count_{station}"] = block.sum(axis=1).astype(np.float32)
    return features


def convert_table(path: Path, table: str, target: Path) -> None:
    columns = pd.read_csv(path, nrows=0).columns
    dtype: dict[str, str] = {
        str(col): "string" if table == "categorical" else "float32" for col in columns
    }
    dtype["Id"] = "int64"
    if "Response" in columns:
        dtype["Response"] = "int8"
    transform: Callable[[pd.DataFrame], dict[str, np.ndarray]] | None = {
        "date": date_features,
        "categorical": categorical_features,
        "numeric": None,
    }[table]
    target.mkdir()
    for idx, frame in enumerate(pd.read_csv(path, dtype=dtype, chunksize=CHUNK_ROWS)):
        if transform is None:
            features = {str(col): frame[col].to_numpy() for col in frame}
        else:
            ids = frame.pop("Id").to_numpy()
            features = {"Id": ids, **transform(frame)}
        pl.DataFrame(features).write_parquet(target / f"{idx:04}.parquet")
    print(f"変換完了: {path.name}", flush=True)


def align_ids(expected: np.ndarray, observed: np.ndarray) -> np.ndarray:
    reference, index = pd.Index(expected), pd.Index(observed)
    if not reference.is_unique or not index.is_unique or len(reference) != len(index):
        raise ValueError("Id に重複または件数の差があります")
    positions = index.get_indexer(reference)
    if (positions < 0).any():
        raise ValueError("Id 集合が一致しません")
    return positions


def read_table(
    cache: Path, split: str, table: str, columns: list[str] | None = None
) -> pl.DataFrame:
    return pl.read_parquet(
        cache / f"{split}_{table}" / "*.parquet", columns=columns, memory_map=False
    )


def cache_manifest(cache: Path) -> dict[str, str]:
    return {
        path.relative_to(cache).as_posix(): file_sha256(path)
        for path in sorted(cache.glob("*/*.parquet"))
    }


def preprocessing() -> dict[str, object]:
    return {
        "bosch_data.py": file_sha256(Path(__file__)),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "polars": pl.__version__,
        "chunk_rows": CHUNK_ROWS,
    }


def verify_cache(cache: Path) -> str:
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CACHE_VERSION:
        raise ValueError("特徴キャッシュは新規作業コピーで prepare し直してください")
    if manifest.get("preprocessing") != preprocessing():
        raise ValueError("前処理のコードまたは環境がキャッシュ生成時と異なります")
    if set(manifest["csv"]) != {f"{name}.csv" for name in TABLE_NAMES}:
        raise ValueError("元 CSV の一覧が不正です")
    if manifest["parquet"] != cache_manifest(cache):
        raise ValueError("特徴キャッシュが変換時のハッシュと一致しません")
    for table in TABLES:
        train, test = (
            pl.read_parquet_schema(cache / f"{split}_{table}" / "0000.parquet")
            for split in ("train", "test")
        )
        if table == "numeric" and train.pop("Response", None) != pl.Int8:
            raise ValueError("train_numeric に Int8 の Response が必要です")
        if list(train.items()) != list(test.items()):
            raise ValueError(f"{table}: train と test の列・型・順序が一致しません")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def prepare(data: Path, cache: Path) -> None:
    if cache.exists():
        raise FileExistsError(cache)
    cache.parent.mkdir(exist_ok=True, parents=True)
    settings = preprocessing()
    hashes = {f"{name}.csv": file_sha256(data / f"{name}.csv") for name in TABLE_NAMES}
    # 変換が途中で失敗しても正式なキャッシュには公開しない。
    with TemporaryDirectory(dir=cache.parent) as temp:
        target = Path(temp) / "cache"
        target.mkdir()
        for name in TABLE_NAMES:
            path = data / f"{name}.csv"
            convert_table(path, name.split("_", 1)[1], target / name)
        for split in ("train", "test"):
            base = read_table(target, split, "numeric", ["Id"])["Id"].to_numpy()
            for table in ("date", "categorical"):
                ids = read_table(target, split, table, ["Id"])["Id"].to_numpy()
                align_ids(base, ids)
        if any(file_sha256(data / name) != digest for name, digest in hashes.items()):
            raise ValueError("変換中に元 CSV が変化しました")
        if preprocessing() != settings:
            raise ValueError("変換中に前処理の設定が変化しました")
        manifest = {
            "schema_version": CACHE_VERSION,
            "csv": hashes,
            "parquet": cache_manifest(target),
            "preprocessing": settings,
        }
        (target / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        # Windows のファイル監視が書き込み直後にハンドルを保持することがある。
        for attempt in range(5):
            try:
                target.rename(cache)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                sleep(0.25)
