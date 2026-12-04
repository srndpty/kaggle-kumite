"""公式 ZIP からユーザー分割とコンテナ時点の特徴量を固定する。"""

import argparse
import json
import platform
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numba
import numpy as np
import polars as pl
from replay import COLUMNS, INPUTS, offline

from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
OUTPUT = COMP / "outputs"
SEED = 42
CAP = 5_000_000
SPLIT = "user-replay-v1"
SCHEMA = {
    "row_id": pl.UInt32,
    "timestamp": pl.Int64,
    "user_id": pl.UInt32,
    "content_id": pl.UInt16,
    "content_type_id": pl.UInt8,
    "task_container_id": pl.UInt16,
    "answered_correctly": pl.Int8,
    "prior_question_elapsed_time": pl.Float32,
    "prior_question_had_explanation": pl.Boolean,
}


def hash_ids(values: np.ndarray, salt: int) -> np.ndarray:
    values = values.astype(np.uint64) + np.uint64(salt + 0x9E3779B97F4A7C15)
    values = (values ^ (values >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> 27)) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> 31)


def role_of(users: np.ndarray) -> np.ndarray:
    return np.where(
        hash_ids(users, SEED) % 5 == 0, -1, (hash_ids(users, SEED + 1) % 3).astype(np.int8)
    ).astype(np.int8)


def events_of(frame: pl.DataFrame) -> np.ndarray:
    return frame.select(INPUTS).cast(pl.Float64).to_numpy(order="c")


def runtime() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "polars": pl.__version__,
        "numba": numba.__version__,
    }


def question_metadata(meta: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ids = meta["question_id"].to_numpy()
    parts = meta["part"].to_numpy()
    if (
        not len(ids)
        or ids.dtype.kind not in "iu"
        or (ids < 0).any()
        or (ids > np.iinfo(np.uint16).max).any()
        or len(np.unique(ids)) != len(ids)
        or not np.isin(parts, np.arange(1, 8)).all()
    ):
        raise ValueError("Invalid question_id or part")
    lookup = np.full(int(ids.max()) + 1, -1, dtype=np.int8)
    tags = np.zeros_like(lookup)
    lookup[ids] = parts
    tags[ids] = meta["tags"].str.split(" ").list.len().fill_null(0).to_numpy()
    return lookup, tags


def prepare(archive: Path, output: Path) -> None:
    if archive.stat().st_size > 8_000_000_000 or output.exists():
        raise ValueError("Archive exceeds budget or output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=output.parent) as folder:
        if sum(x.file_size for x in z.infolist()) > 8_000_000_000:
            raise ValueError("Archive inventory exceeds budget")
        required = (
            "train.csv",
            "questions.csv",
            "lectures.csv",
            "example_test.csv",
            "example_sample_submission.csv",
        )
        if any(z.namelist().count(name) != 1 for name in required):
            raise ValueError("Official archive inventory differs")
        tmp = Path(folder)
        stage = tmp / "prepared"
        stage.mkdir()
        for name in required[1:]:
            (stage / name).write_bytes(z.read(name))
        with z.open("train.csv") as inp, (tmp / "train.csv").open("wb") as out:
            shutil.copyfileobj(inp, out, length=8 * 1024 * 1024)
        parts, tags = question_metadata(pl.read_csv(stage / "questions.csv"))
        np.savez(stage / "questions.npz", parts=parts, tags=tags)
        frame = pl.read_csv(tmp / "train.csv", schema_overrides=SCHEMA, columns=list(SCHEMA))
        (tmp / "train.csv").unlink()
        if not np.array_equal(frame["row_id"].to_numpy(), np.arange(frame.height, dtype=np.uint32)):
            raise ValueError("Official row order differs")
        frame = frame.with_columns(pl.Series("role", role_of(frame["user_id"].to_numpy())))
        summaries = {}
        initial_arrays = {}
        for role in (-1, 0, 1, 2):
            group = frame.filter(pl.col("role") == role).sort("user_id", "row_id")
            users = group["user_id"].to_numpy()
            timestamps = group["timestamp"].to_numpy()
            if ((users[1:] == users[:-1]) & (timestamps[1:] < timestamps[:-1])).any() or (
                timestamps < 0
            ).any():
                raise ValueError("User timestamps are not monotonic")
            types = group["content_type_id"].to_numpy()
            mask = types == 0
            labels = group["answered_correctly"].to_numpy()
            questions = group["content_id"].to_numpy()[mask]
            if (
                (types > 1).any()
                or not np.isin(labels[mask], [0, 1]).all()
                or (labels[~mask] != -1).any()
                or (questions >= len(parts)).any()
                or (parts[questions] < 0).any()
            ):
                raise ValueError("Invalid training event")
            values, state, rings = offline(
                events_of(group), users, group["task_container_id"].to_numpy(), labels, parts, tags
            )
            initial_arrays[f"state_{role}"] = state
            initial_arrays[f"rings_{role}"] = rings
            final_event = np.r_[users[:-1] != users[1:], True]
            initial_arrays[f"container_{role}"] = group["task_container_id"].to_numpy()[final_event]
            result = (
                pl.DataFrame(values[mask], schema=COLUMNS)
                .with_columns(
                    pl.Series("row_id", group["row_id"].to_numpy()[mask]),
                    pl.Series("y", labels[mask]),
                )
                .sort("row_id")
            )
            positives = int(result["y"].sum() or 0)
            if not 0 < positives < result.height:
                raise ValueError("Split lacks a class")
            result.write_parquet(stage / f"role-{role}.parquet")
            summaries[str(role)] = {
                "users": len(state),
                "events": len(users),
                "questions": result.height,
                "positives": positives,
                "history_quantiles": np.quantile(
                    state[:, 1] + state[:, 2], [0.1, 0.5, 0.9]
                ).tolist(),
            }
            print(role, summaries[str(role)], flush=True)
        np.savez_compressed(stage / "initial.npz", **initial_arrays)
        files = {p.name: file_sha256(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(
            json.dumps(
                {
                    "archive": file_sha256(archive),
                    "files": files,
                    "split": SPLIT,
                    "prepare": file_sha256(Path(__file__)),
                    "replay": file_sha256(Path(__file__).with_name("replay.py")),
                    "roles": summaries,
                    "runtime": runtime(),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT / "prepared")
    args = parser.parse_args()
    prepare(args.archive, args.output)
