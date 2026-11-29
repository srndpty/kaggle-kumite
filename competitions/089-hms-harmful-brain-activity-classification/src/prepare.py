"""患者分割と、公式データからの再生成を検査できるキャッシュ。"""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold
from spectrogram import FRAMES, TEST_OFFSET, VOTES, crop, representatives, targets

from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
RAW = COMP / "data" / "raw"
CACHE = COMP / "data" / "prepared"
SPLIT = "patient-group-v1"
SEED = 42


def groups(
    rows: pl.DataFrame, digests: list[str], raw_digests: list[str] | None = None
) -> np.ndarray:
    parents: dict[int, int] = {}
    owners: dict[tuple[str, str], int] = {}

    def root(patient: int) -> int:
        while patient in parents:
            patient = parents[patient]
        return patient

    for (patient, spec), digest, raw_digest in zip(
        rows.select("patient_id", "spectrogram_id").iter_rows(),
        digests,
        raw_digests if raw_digests is not None else digests,
        strict=True,
    ):
        for key in (("id", str(spec)), ("content", digest), ("file", raw_digest)):
            first = owners.setdefault(key, patient)
            a, b = root(patient), root(first)
            if a != b:
                parents[max(a, b)] = min(a, b)
    return np.array([root(patient) for patient in rows["patient_id"]])


def fingerprints(rows: pl.DataFrame) -> dict[str, str]:
    paths = [RAW / name for name in ("train.csv", "test.csv", "sample_submission.csv")]
    paths.extend(
        RAW / "train_spectrograms" / f"{i}.parquet" for i in sorted(rows["spectrogram_id"].unique())
    )
    test = pl.read_csv(RAW / "test.csv")
    paths.extend(
        RAW / "test_spectrograms" / f"{i}.parquet" for i in sorted(test["spectrogram_id"].unique())
    )
    return {
        **{p.relative_to(RAW).as_posix(): file_sha256(p) for p in paths},
        **{
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("prepare.py", "spectrogram.py")
        },
    }


def read_training() -> tuple[pl.DataFrame, str]:
    payload = (RAW / "train.csv").read_bytes()
    return representatives(pl.read_csv(BytesIO(payload))), sha256(payload).hexdigest()


def require_inputs(rows: pl.DataFrame, expected: dict[str, str]) -> None:
    if fingerprints(rows) != expected:
        raise ValueError("前処理中に入力が変わりました")


def build(directory: Path, rows: pl.DataFrame, before: dict[str, str]) -> None:
    frames = np.lib.format.open_memmap(
        directory / "frames.npy",
        mode="w+",
        dtype=np.float32,
        shape=(rows.height, 4, 100, FRAMES),
    )
    digests: list[str] = []
    missing = 0
    short = 0
    earlier = equal = later = 0
    for n, (spec, offset) in enumerate(
        rows.select("spectrogram_id", "spectrogram_label_offset_seconds").iter_rows()
    ):
        source = pl.read_parquet(RAW / "train_spectrograms" / f"{spec}.parquet")
        x = crop(source, offset)
        first = float(source["time"].to_numpy()[0])
        earlier += int(first < offset)
        equal += int(first == offset)
        later += int(first > offset)
        frames[n] = x
        digests.append(sha256(x.tobytes()).hexdigest())
        missing += int(np.isnan(x).sum())
        short += int(np.isnan(x).all(axis=(0, 1)).any())
    frame_size = frames.size
    frames.flush()
    del frames
    votes, totals = targets(rows.select(*VOTES).to_numpy())
    raw_digests = [before[f"train_spectrograms/{i}.parquet"] for i in rows["spectrogram_id"]]
    connected = groups(rows, digests, raw_digests)
    labels = votes.argmax(axis=1)
    folds = np.full(rows.height, -1, dtype=np.int8)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for index, (_, valid) in enumerate(splitter.split(labels, labels, connected)):
        folds[valid] = index
    if set(folds.tolist()) != {0, 1, 2}:
        raise ValueError("３ fold すべてに評価行が必要です")
    rows = rows.with_columns(
        pl.Series("fold", folds),
        pl.Series("input_hash", digests),
        pl.Series("group", connected),
        pl.Series("file_hash", raw_digests),
    )
    for name in ("patient_id", "spectrogram_id", "input_hash", "file_hash", "group"):
        if rows.group_by(name).agg(pl.col("fold").n_unique()).filter(pl.col("fold") != 1).height:
            raise ValueError(f"分割が重複しています: {name}")
    rows.write_parquet(directory / "rows.parquet")
    test_windows = []
    for spec in pl.read_csv(RAW / "test.csv")["spectrogram_id"].unique().sort():
        source = pl.read_parquet(RAW / "test_spectrograms" / f"{spec}.parquet")
        crop(source, TEST_OFFSET)
        times = source["time"].to_numpy().astype(np.float64)
        test_windows.append(
            {
                "spectrogram_id": spec,
                "rows": len(times),
                "first_seconds": float(times[0]),
                "last_seconds": float(times[-1]),
                "steps_seconds": np.unique(np.diff(times)).tolist(),
            }
        )
    require_inputs(rows, before)
    manifest = {
        "inputs": before,
        "outputs": {name: file_sha256(directory / name) for name in ("frames.npy", "rows.parquet")},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    eda = {
        "eegs": rows.height,
        "patients": rows["patient_id"].n_unique(),
        "spectrograms": rows["spectrogram_id"].n_unique(),
        "duplicate_crops": rows.height - len(set(digests)),
        "missing_fraction": missing / frame_size,
        "windows_with_blank_frame": short,
        "vote_totals": rows.select(*VOTES).sum().row(0),
        "unanimous": int((votes.max(axis=1) == 1).sum()),
        "votes_per_window": [float(v) for v in np.quantile(totals, (0, 0.5, 1))],
        "train_first_vs_offset": {"earlier": earlier, "equal": equal, "later": later},
        "train_outside": 0,
        "public_test_windows": test_windows,
        "connected_groups": rows["group"].n_unique(),
        "multi_patient_groups": rows.group_by("group")
        .agg(pl.col("patient_id").n_unique())
        .filter(pl.col("patient_id") > 1)
        .height,
    }
    (directory / "eda.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")


def current() -> tuple[Path, str, pl.DataFrame]:
    token = (CACHE / "current").read_text(encoding="ascii").strip()
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("キャッシュ世代が不正です")
    path = CACHE / token
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    for name in ("frames.npy", "rows.parquet"):
        if file_sha256(path / name) != manifest["outputs"][name]:
            raise ValueError(f"キャッシュが変更されました: {name}")
    rows = pl.read_parquet(path / "rows.parquet")
    if fingerprints(rows) != manifest["inputs"]:
        raise ValueError("入力または前処理が変更されました")
    return path, sha256(raw).hexdigest(), rows


def main() -> None:
    rows, train_hash = read_training()
    before = fingerprints(rows)
    if before["train.csv"] != train_hash:
        raise ValueError("読み込み後に train.csv が変わりました")
    CACHE.mkdir(parents=True, exist_ok=True)
    generation = uuid4().hex
    with TemporaryDirectory(dir=CACHE) as name:
        staging = Path(name)
        payload = staging / "payload"
        payload.mkdir()
        build(payload, rows, before)
        payload.rename(CACHE / generation)
        pointer = staging / "current"
        pointer.write_text(generation + "\n", encoding="ascii")
        pointer.replace(CACHE / "current")


if __name__ == "__main__":
    main()
