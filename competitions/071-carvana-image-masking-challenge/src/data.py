"""公式 ZIP の照合、車両分割、学習用画像キャッシュ。"""

import csv
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from kumite.provenance import file_sha256, files_sha256

COMP = Path(__file__).resolve().parents[1]
DATA = COMP / "data"
CACHE = COMP / "outputs/cache"
NATIVE = (1280, 1918)
SIZES = ((384, 576), (512, 768))
SEED = 42
FIELDS = ("img", "rle_mask")
TRAIN_FILES = ("train.zip", "train_masks.zip", "train_masks.csv.zip")


def intervals(encoded: str, pixels: int) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.asarray(encoded.split(), dtype=np.int64)
    if len(tokens) % 2:
        raise ValueError("RLE の区間指定が不完全です")
    starts, lengths = tokens[::2] - 1, tokens[1::2]
    if np.any((starts < 0) | (starts >= pixels) | (lengths < 1) | (lengths > pixels - starts)):
        raise ValueError("RLE の画素範囲が不正です")
    ends = starts + lengths
    if np.any(ends[:-1] > starts[1:]):
        raise ValueError("RLE の区間が重複しています")
    return starts, ends


def decode(
    encoded: str, shape: tuple[int, int] = NATIVE, *, order: Literal["C", "F"] = "C"
) -> np.ndarray:
    starts, ends = intervals(encoded, shape[0] * shape[1])
    mask = np.zeros(shape[0] * shape[1], dtype=bool)
    for start, end in zip(starts, ends, strict=True):
        mask[start:end] = True
    return mask.reshape(shape, order=order)


def encode(mask: np.ndarray) -> str:
    edges = np.flatnonzero(np.diff(mask.ravel(), prepend=False, append=False))
    edges[1::2] -= edges[::2]
    edges[::2] += 1
    return " ".join(edges.astype(str))


def dice(truth: str, prediction: str, pixels: int = NATIVE[0] * NATIVE[1]) -> float:
    a, b = intervals(truth, pixels)
    c, d = intervals(prediction, pixels)
    total = (b - a).sum() + (d - c).sum()
    if not total:
        return 1.0
    # Evaluate the cumulative foreground length of prediction at each true endpoint.
    integrated = np.r_[0, np.cumsum(d - c)]

    def area_at(x: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(d, x, side="right")
        return integrated[idx] + np.maximum(0, x - np.r_[c, pixels][idx])

    return float(2 * (area_at(b) - area_at(a)).sum() / total)


def rows(stream: io.TextIOBase) -> dict[str, str]:
    reader = csv.DictReader(stream)
    if reader.fieldnames != list(FIELDS):
        raise ValueError("CSV の列順が不正です")
    values = {}
    for row in reader:
        name = row["img"]
        if not name or name in values or row["rle_mask"] is None or None in row:
            raise ValueError("CSV に不正または重複した画像 ID があります")
        values[name] = row["rle_mask"]
    if not values:
        raise ValueError("CSV に画像がありません")
    return values


def labels() -> dict[str, str]:
    with (
        ZipFile(DATA / "train_masks.csv.zip") as archive,
        io.TextIOWrapper(archive.open("train_masks.csv"), encoding="utf-8-sig") as stream,
    ):
        return rows(stream)


def write_masks(path: Path, values: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(values.items())


def vehicle(name: str) -> str:
    return Path(name).stem.rsplit("_", 1)[0]


def group_folds(ids: list[str], digests: list[str]) -> tuple[np.ndarray, np.ndarray]:
    _, cars = np.unique([vehicle(name) for name in ids], return_inverse=True)
    first = {}
    edges = [(car, first.setdefault(key, car)) for car, key in zip(cars, digests, strict=True)]
    left, right = np.asarray(edges).T
    size = int(cars.max()) + 1
    _, components = connected_components(
        csr_matrix((np.ones(len(edges)), (left, right)), shape=(size, size)), directed=False
    )
    groups = components[cars]
    counts = np.bincount(groups)
    if len(counts) < 3:
        raise ValueError("車両を３分割できません")
    order = np.lexsort((np.random.default_rng(SEED).permutation(len(counts)), -counts))
    totals = np.zeros(3, dtype=int)
    mapping = np.empty(len(counts), dtype=int)
    for group in order:
        fold = int(totals.argmin())
        mapping[group] = fold
        totals[fold] += counts[group]
    return mapping[groups], groups


def members(archive: ZipFile, suffix: str) -> dict[str, str]:
    files = [name for name in archive.namelist() if name.endswith(suffix)]
    result = {Path(name).name: name for name in files}
    if len(result) != len(files):
        raise ValueError("ZIP に同名の画像があります")
    return result


def cache_path(root: Path, index: int, kind: str) -> Path:
    return root / f"{index}-{kind}.npy"


def cache_files(root: Path) -> tuple[Path, ...]:
    return tuple(cache_path(root, i, kind) for i in range(len(SIZES)) for kind in ("rgb", "mask"))


def preprocessing() -> dict[str, object]:
    return {
        "version": 1,
        "source": file_sha256(Path(__file__)),
        "sizes": [list(shape) for shape in SIZES],
        "rgb": "Pillow bilinear",
        "mask": "Pillow nearest, >127",
        "pillow": Image.__version__,
    }


def train_hash() -> str:
    return files_sha256(DATA / name for name in TRAIN_FILES)


def prepare() -> None:
    digest = train_hash()
    config = preprocessing()
    truth = labels()
    ids = sorted(truth)
    views: dict[str, set[int]] = {}
    for name in ids:
        views.setdefault(vehicle(name), set()).add(int(Path(name).stem.rsplit("_", 1)[1]))
    if any(angles != set(range(1, 17)) for angles in views.values()) or len(ids) != 16 * len(views):
        raise ValueError("車両の16方向が揃っていません")
    CACHE.mkdir(parents=True, exist_ok=True)
    generation = uuid4().hex
    directory = CACHE / generation
    directory.mkdir()
    arrays = [
        (
            np.lib.format.open_memmap(
                cache_path(directory, i, "rgb"),
                mode="w+",
                dtype=np.uint8,
                shape=(len(ids), *shape, 3),
            ),
            np.lib.format.open_memmap(
                cache_path(directory, i, "mask"),
                mode="w+",
                dtype=np.uint8,
                shape=(len(ids), *shape),
            ),
        )
        for i, shape in enumerate(SIZES)
    ]
    with ZipFile(DATA / "train.zip") as images, ZipFile(DATA / "train_masks.zip") as masks:
        image_names, mask_names = members(images, ".jpg"), members(masks, "_mask.gif")
        if set(ids) != set(image_names) or {Path(name).stem + "_mask.gif" for name in ids} != set(
            mask_names
        ):
            raise ValueError("画像 ID と教師マスクの対応が不正です")

        def inspect(item: tuple[int, str]) -> tuple[str, float, bool]:
            i, name = item
            image = Image.open(io.BytesIO(images.read(image_names[name]))).convert("RGB")
            expected = Path(name).stem + "_mask.gif"
            mask = Image.open(io.BytesIO(masks.read(mask_names[expected]))).convert("L")
            binary = np.asarray(mask) > 127
            if (
                binary.shape != NATIVE
                or image.size != NATIVE[::-1]
                or not np.array_equal(binary, decode(truth[name]))
            ):
                raise ValueError(f"画像、GIF、公式 RLE の画素が不一致です: {name}")
            for shape, (rgb, target) in zip(SIZES, arrays, strict=True):
                rgb[i] = image.resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
                target[i] = (
                    np.asarray(mask.resize((shape[1], shape[0]), Image.Resampling.NEAREST)) > 127
                )
            return (
                hashlib.sha256(image.tobytes()).hexdigest(),
                float(binary.mean()),
                bool(np.array_equal(binary, decode(truth[name], order="F"))),
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            checks = list(pool.map(inspect, enumerate(ids)))
    for x, y in arrays:
        x.flush()
        y.flush()
    hashes, fractions, column_matches = zip(*checks, strict=True)
    folds, groups = group_folds(ids, list(hashes))
    if train_hash() != digest or preprocessing() != config:
        raise ValueError("キャッシュの作成中に学習 ZIP が変わりました")
    paths = cache_files(directory)
    manifest = {
        "inputs": digest,
        "preprocessing": config,
        "generation": generation,
        "image_hashes": list(hashes),
        "cache": files_sha256(paths),
        "ids": ids,
        "folds": folds.tolist(),
        "groups": groups.tolist(),
        "vehicles": len(views),
        "duplicate_images": sum(n - 1 for n in Counter(hashes).values()),
        "column_matches": sum(column_matches),
        "empty": sum(f == 0 for f in fractions),
        "mean_foreground_by_angle": [
            float(
                np.mean(
                    [
                        f
                        for name, f in zip(ids, fractions, strict=True)
                        if int(Path(name).stem.rsplit("_", 1)[1]) == angle
                    ]
                )
            )
            for angle in range(1, 17)
        ],
    }
    staged = directory / "manifest.json"
    staged.write_text(json.dumps(manifest), encoding="utf-8")
    staged.replace(CACHE / "manifest.json")
    print(
        {k: v for k, v in manifest.items() if k not in {"ids", "groups", "folds", "image_hashes"}}
    )
    print("folds", np.bincount(folds).tolist())


if __name__ == "__main__":
    prepare()
