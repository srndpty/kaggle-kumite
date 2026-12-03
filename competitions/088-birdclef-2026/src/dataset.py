"""公式注釈、音声指紋と録音グループ。"""

import csv
import re
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import soundfile as sf
from librosa import resample
from numpy.typing import NDArray

from kumite.group_folds import multilabel_group_folds
from kumite.provenance import checked_bytes, file_sha256

RATE = 32_000
WINDOW = RATE * 5
SEED = 42
SOUNDSCAPE = re.compile(r"BC2026_(?:Train|Test)_\d+_(S\d+)_(\d{8})_\d{6}\.ogg")
TABLES = ("sample_submission.csv", "taxonomy.csv", "train.csv", "train_soundscapes_labels.csv")


def rows(payload: bytes) -> Iterator[dict[str, str]]:
    yield from csv.DictReader(StringIO(payload.decode("utf-8-sig"), newline=""))


def site_day(filename: str) -> str:
    match = SOUNDSCAPE.fullmatch(filename)
    if match is None:
        raise ValueError(f"Unexpected soundscape filename: {filename}")
    return "/".join(match.groups())


def seconds(value: str) -> int:
    h, m, s = map(int, value.split(":"))
    if h < 0 or not (0 <= m < 60 and 0 <= s < 60):
        raise ValueError(f"Invalid time: {value}")
    return h * 3600 + m * 60 + s


def audio(payload: bytes) -> NDArray[np.float32]:
    samples, rate = sf.read(BytesIO(payload), dtype="float32", always_2d=True)
    wave = samples.mean(axis=1, dtype=np.float32)
    if rate != RATE:
        wave = np.asarray(resample(wave, orig_sr=rate, target_sr=RATE), dtype=np.float32)
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Invalid audio waveform")
    return wave


def crop(wave: NDArray[np.float32], start: int) -> NDArray[np.float32]:
    if start < 0 or start >= len(wave):
        raise ValueError("Window starts outside the audio")
    window = wave[start : start + WINDOW]
    return np.pad(window, (0, WINDOW - len(window)))


@dataclass(frozen=True)
class Window:
    path: Path
    start: int
    end: int
    labels: frozenset[str]

    @property
    def row_id(self) -> str:
        return f"{self.path.stem}_{self.end}"


def grouped(paths: list[Path], digests: dict[Path, str]) -> dict[Path, str]:
    parent = {path: path for path in paths}
    by_key: dict[tuple[str, str], Path] = {}

    def root(path: Path) -> Path:
        while parent[path] != path:
            path = parent[path]
        return path

    for path in paths:
        for key in (("site-day", site_day(path.name)), ("audio", digests[path])):
            previous = by_key.setdefault(key, path)
            parent[root(path)] = root(previous)
    return {path: root(path).name for path in paths}


class Dataset:
    def __init__(self, root: Path, *, class_count: int = 234):
        self.root = root
        raw = {name: (root / name).read_bytes() for name in TABLES}
        self.table_hashes = {name: sha256(payload).hexdigest() for name, payload in raw.items()}
        sample = csv.reader(StringIO(raw["sample_submission.csv"].decode("utf-8-sig")))
        header = next(sample)
        self.species = header[1:]
        self.taxa = {row["primary_label"]: row["class_name"] for row in rows(raw["taxonomy.csv"])}
        if (
            header[0] != "row_id"
            or len(set(self.species)) != class_count
            or len(self.species) != class_count
            or set(self.species) != self.taxa.keys()
        ):
            raise ValueError("Submission columns and taxonomy differ")
        train = list(rows(raw["train.csv"]))
        self.focal = [root / "train_audio" / row["filename"] for row in train]
        if (
            len(set(self.focal)) != len(self.focal)
            or not self.focal
            or any(
                not path.resolve().is_relative_to((root / "train_audio").resolve())
                for path in self.focal
            )
        ):
            raise ValueError("Invalid focal paths")
        self.focal_labels = [row["primary_label"] for row in train]
        columns = {code: i for i, code in enumerate(self.species)}
        self.focal_targets = np.eye(class_count, dtype=np.float32)[
            [columns[code] for code in self.focal_labels]
        ]
        self.windows = [
            Window(
                root / "train_soundscapes" / row["filename"],
                seconds(row["start"]),
                seconds(row["end"]),
                frozenset(filter(None, row["primary_label"].split(";"))),
            )
            for row in rows(raw["train_soundscapes_labels.csv"])
        ]
        self.windows = list(dict.fromkeys(self.windows))
        self.ids = [window.row_id for window in self.windows]
        if not self.windows or len(set(self.ids)) != len(self.ids):
            raise ValueError("Annotation windows missing or duplicated")
        for w in self.windows:
            site_day(w.path.name)
            if (
                w.path.parent != root / "train_soundscapes"
                or w.end - w.start != 5
                or not 0 <= w.start < w.end <= 60
            ):
                raise ValueError("Invalid annotation window")
        self.targets = np.zeros((len(self.windows), class_count), dtype=np.bool_)
        for i, window in enumerate(self.windows):
            for label in window.labels:
                self.targets[i, columns[label]] = True
        paths = list(dict.fromkeys(w.path for w in self.windows))
        self.audio_hashes = {path: file_sha256(path) for path in self.focal + paths}
        if {self.audio_hashes[p] for p in self.focal} & {self.audio_hashes[p] for p in paths}:
            raise ValueError("Focal and evaluation audio overlap")
        endpoints: dict[Path, int] = {}
        for window in self.windows:
            endpoints[window.path] = max(endpoints.get(window.path, 0), window.end * RATE)
        decoded_digests = {}
        for path, endpoint in endpoints.items():
            wave = self.read(path)
            if endpoint > len(wave):
                raise ValueError(f"Annotation extends past audio: {path}")
            decoded_digests[path] = sha256(wave.tobytes()).hexdigest()
        self.groups = grouped(paths, decoded_digests)
        self.folds = multilabel_group_folds(
            [self.groups[w.path] for w in self.windows], self.targets, n_folds=3, seed=SEED
        )
        entries = {
            **self.table_hashes,
            **{p.relative_to(root).as_posix(): h for p, h in self.audio_hashes.items()},
        }
        self.manifest = dict(sorted(entries.items()))
        self.data_hash = sha256(repr(self.manifest).encode()).hexdigest()

    def read(self, path: Path) -> NDArray[np.float32]:
        return audio(checked_bytes(path, self.audio_hashes[path]))

    def verify_tables(self) -> None:
        for name, digest in self.table_hashes.items():
            checked_bytes(self.root / name, digest)
