"""公式 CSV と特徴量 Parquet の指紋を記録する。"""

import hashlib
import json
from pathlib import Path

import polars as pl
from features import CUTOFFS, ID, RAW, TABLES, TARGET, make_snapshot, read_cohort, scan_transactions

from kumite.provenance import file_sha256, files_sha256

COMP = Path(__file__).resolve().parents[1]
DATA = COMP / "data"
CACHE = COMP / "outputs" / "snapshots"
SNAPSHOTS = ("feb", "mar", "apr")


def source_hash() -> str:
    return files_sha256(DATA / name for name in TABLES)


def feature_hash() -> str:
    return files_sha256([Path(__file__), Path(__file__).with_name("features.py")])


def history_for(name: str, old: pl.LazyFrame, updated: pl.LazyFrame) -> pl.LazyFrame:
    if name != "apr":
        return old
    return pl.concat([old, updated.join(old, on=list(RAW), how="anti", maintain_order="left")])


def prepare() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    digest = source_hash()
    feature_digest = feature_hash()
    old, updated = [scan_transactions(DATA / name) for name in TABLES[3:]]
    cohorts = [read_cohort(DATA / name, labeled=i < 2) for i, name in enumerate(TABLES[:3])]
    hashes = {}
    for i, (name, cohort, cutoff) in enumerate(zip(SNAPSHOTS, cohorts, CUTOFFS, strict=True)):
        frame = make_snapshot(cohort, history_for(name, old, updated), cutoff)
        output = CACHE / f"{name}.parquet"
        staged = output.with_suffix(".tmp")
        frame.write_parquet(staged)
        staged.replace(output)
        hashes[name] = file_sha256(output)
        print(
            json.dumps(
                {
                    "snapshot": name,
                    "rows": frame.height,
                    "rate": frame[TARGET].mean() if i < 2 else None,
                    "no_history": frame["total_count"].null_count(),
                    "same_day_extra": frame["_same_day_extra"].sum(),
                    "cancel_rows": frame["_cancel_rows"].sum(),
                    "overlap_previous": frame.join(
                        cohorts[i - 1].select(ID), on=ID, how="semi"
                    ).height
                    if i
                    else None,
                }
            ),
            flush=True,
        )
    if source_hash() != digest or feature_hash() != feature_digest:
        raise ValueError("特徴量生成中に入力が変更されました")
    manifest = CACHE / "manifest.tmp"
    manifest.write_text(
        json.dumps({"inputs": digest, "features": feature_digest, "parquet": hashes}),
        encoding="utf-8",
    )
    manifest.replace(CACHE / "manifest.json")


def load_snapshots(*names: str) -> tuple[list[pl.DataFrame], str]:
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    digest = source_hash()
    if manifest["inputs"] != digest or manifest["features"] != feature_hash():
        raise ValueError(
            "公式 CSV または特徴量ソースが変更されました。prepare を再実行してください"
        )
    frames = []
    for name in names:
        path = CACHE / f"{name}.parquet"
        if file_sha256(path) != manifest["parquet"][name]:
            raise ValueError(f"保存特徴量が不一致です: {name}")
        frames.append(pl.read_parquet(path))
    identity = {
        "inputs": digest,
        "features": manifest["features"],
        "parquet": {name: manifest["parquet"][name] for name in names},
    }
    return frames, hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    prepare()
