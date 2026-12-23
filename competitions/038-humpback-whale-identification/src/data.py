"""#038 Humpback の原本の照合、縮小画像キャッシュ、提出 CSV。

実行（リポジトリの根で）: `uv run python competitions/038-humpback-whale-identification/src/data.py`
- 初回は、原本の一覧（名前・サイズ・SHA-256）を `data/image_hashes.csv` に書き、そのハッシュと件数を
  `source_files.json`（Git 管理）に固定する。2 回目以降は照合だけを行う
- 続けて、全画像を 256×512 に縮めたキャッシュを作る（縦横比は保たない）
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import PIL
import scipy
from PIL import Image
from scipy.fft import dctn

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    PinnedAsset,
    canonical_sha256,
)
from kumite.open_set import EMPTY
from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import SourceSpec

COMPETITION_DIR = Path(__file__).resolve().parents[1]
MANIFEST = "source_files.json"
HASHES = "image_hashes.csv"
TRAIN_CSV, SAMPLE_CSV = "train.csv", "sample_submission.csv"
SUBMISSION_COLUMNS = ("Image", "Id")
NEW_WHALE = "new_whale"
TOP_K = 5
HEIGHT, WIDTH = 256, 512
THUMB = (32, 64)  # 近似重複の確認に使う白黒の縮小画像（高さ, 幅）
WORKERS = 16
CACHE_DIR = Path("outputs") / "cache" / "images"
ASSET = "humpback-official"


@dataclass(frozen=True)
class Dataset:
    """画像は (枚数, 256, 512, 3) の uint8。label は個体番号で、new_whale は n_ids。"""

    train: np.ndarray
    test: np.ndarray
    train_names: tuple[str, ...]
    test_names: tuple[str, ...]
    label: np.ndarray
    ids: tuple[str, ...]
    sha: np.ndarray  # 原本の SHA-256（学習、テストの順）
    phash: np.ndarray  # 同じ順の uint64
    thumb: np.ndarray
    size: np.ndarray  # 原本の (幅, 高さ)
    gray: np.ndarray
    data_hash: str
    root: Path
    cache_files: Path

    @property
    def n_ids(self) -> int:
        return len(self.ids)


# --- 原本 ---


def _rows(raw: bytes, columns: Sequence[str], name: str) -> list[list[str]]:
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    if not rows or rows[0] != list(columns) or any(len(r) != len(columns) for r in rows):
        raise ValueError(f"{name}: 列が不正です")
    return rows[1:]


def write_manifest(root: Path) -> None:
    """原本の全画像のハッシュ一覧を作り、固定する。固定済みなら一致を確かめる。"""
    data = root / "data"
    paths = [p for part in ("train", "test") for p in sorted((data / part).glob("*.jpg"))]
    with ThreadPoolExecutor(WORKERS) as pool:
        digests = list(pool.map(file_sha256, paths))
    lines = ["name,bytes,sha256"] + [
        f"{p.relative_to(data).as_posix()},{p.stat().st_size},{d}"
        for p, d in zip(paths, digests, strict=True)
    ]
    raw = ("\n".join(lines) + "\n").encode()
    doc = {
        "files": {
            HASHES: hashlib.sha256(raw).hexdigest(),
            SAMPLE_CSV: file_sha256(data / SAMPLE_CSV),
            TRAIN_CSV: file_sha256(data / TRAIN_CSV),
        },
        "images": {
            part: {
                "count": sum(p.parent.name == part for p in paths),
                "bytes": sum(p.stat().st_size for p in paths if p.parent.name == part),
            }
            for part in ("train", "test")
        },
    }
    text = json.dumps(doc, indent=1) + "\n"
    target = root / MANIFEST
    if target.exists() and target.read_text(encoding="utf-8") != text:
        raise ValueError("原本が、固定した一覧と一致しません")
    (data / HASHES).write_bytes(raw)
    target.write_text(text, encoding="utf-8", newline="\n")


def load_files(root: Path) -> dict[str, str]:
    doc = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in doc["files"].items()}


@dataclass(frozen=True)
class Tables:
    train_names: tuple[str, ...]
    train_ids: tuple[str, ...]
    test_names: tuple[str, ...]
    sha: dict[str, str]  # "train/xxx.jpg" → SHA-256


def load_tables(root: Path, files: dict[str, str]) -> Tables:
    """ハッシュを照合した CSV と画像一覧。行の順は CSV のとおり。"""
    data = root / "data"

    def rows(name: str, columns: Sequence[str]) -> list[list[str]]:
        return _rows(checked_bytes(data / name, files[name]), columns, name)

    train = rows(TRAIN_CSV, SUBMISSION_COLUMNS)
    test = [r[0] for r in rows(SAMPLE_CSV, SUBMISSION_COLUMNS)]
    sha = {r[0]: r[2] for r in rows(HASHES, ("name", "bytes", "sha256"))}
    names = [r[0] for r in train]
    expected = [f"train/{n}" for n in names] + [f"test/{n}" for n in test]
    if len(set(expected)) != len(expected) or set(expected) != set(sha):
        raise ValueError("CSV の画像名と、画像ファイルの一覧が一致しません")
    return Tables(tuple(names), tuple(r[1] for r in train), tuple(test), sha)


# --- 縮小キャッシュ ---


def perceptual_hash(image: Image.Image) -> int:
    """白黒 32×32 の DCT の低周波 8×8 を、中央値との大小で 64 ビットにする。"""
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.BOX), np.float64)
    low = np.asarray(dctn(pixels, norm="ortho"))[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def convert(raw: bytes) -> tuple[np.ndarray, int, np.ndarray, tuple[int, int], bool]:
    """1 枚から（縮小画像, 知覚ハッシュ, 白黒の小画像, 元の大きさ, 白黒か）を作る。"""
    with Image.open(io.BytesIO(raw)) as source:
        size = source.size
        rgb = source.convert("RGB")
    small = np.asarray(rgb.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC), np.uint8)
    thumb = np.asarray(
        rgb.convert("L").resize((THUMB[1], THUMB[0]), Image.Resampling.BOX), np.uint8
    )
    spread = small.max(axis=2).astype(np.int16) - small.min(axis=2)
    return small, perceptual_hash(rgb), thumb, size, bool(spread.mean() < 2)


def build_cache(root: Path, tables: Tables, out_dir: Path) -> None:
    names = [f"train/{n}" for n in tables.train_names] + [f"test/{n}" for n in tables.test_names]
    n_train, n = len(tables.train_names), len(names)
    arrays = {
        part: np.lib.format.open_memmap(
            out_dir / f"{part}_images.npy", "w+", np.uint8, (count, HEIGHT, WIDTH, 3)
        )
        for part, count in (("train", n_train), ("test", n - n_train))
    }
    phash, gray = np.empty(n, np.uint64), np.empty(n, np.bool_)
    thumb, size = np.empty((n, *THUMB), np.uint8), np.empty((n, 2), np.int32)

    def work(i: int) -> None:
        raw = checked_bytes(root / "data" / names[i], tables.sha[names[i]])
        small, phash[i], thumb[i], size[i], gray[i] = convert(raw)
        part, row = ("train", i) if i < n_train else ("test", i - n_train)
        arrays[part][row] = small

    with ThreadPoolExecutor(WORKERS) as pool:
        for _ in pool.map(work, range(n)):
            pass
    for array in arrays.values():
        array.flush()
    arrays.clear()
    for name, values in (("phash", phash), ("gray", gray), ("thumb", thumb), ("size", size)):
        np.save(out_dir / f"{name}.npy", values)


_IMAGE = ArraySchema(shape=(None, HEIGHT, WIDTH, 3), dtype="uint8")
CACHE_CONTRACT = ArtifactContract(
    rules={
        "train_images.npy": _IMAGE,
        "test_images.npy": _IMAGE,
        "phash.npy": ArraySchema(shape=(None,), dtype="uint64"),
        "gray.npy": ArraySchema(shape=(None,), dtype="bool"),
        "thumb.npy": ArraySchema(shape=(None, *THUMB), dtype="uint8"),
        "size.npy": ArraySchema(shape=(None, 2), dtype="int32", min_value=1),
    },
    allow_extra=False,
)


def _open_cache(root: Path, *, build: bool, recorder: CheckRecorder | None) -> tuple[Path, str]:
    files = load_files(root)
    contract = DerivedAssetContract(
        name="humpback-images",
        schema_version=1,
        input_hashes={"source_files": canonical_sha256(files)},
        upstream_assets=(
            PinnedAsset(
                name=ASSET,
                source_url="https://www.kaggle.com/competitions/humpback-whale-identification/data",
                revision="files dated 2021-02-08 (fetched 2026-12-23)",
                files=files,
                hash_origin="local_observed",
            ),
        ),
        generator=SourceSpec(
            root, ("src/data.py",), {"size": [HEIGHT, WIDTH]}, import_roots=("src",)
        ),
        runtime={
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "scipy": scipy.__version__,
        },
        output_contract=CACHE_CONTRACT,
    )
    roots = {ASSET: root / "data"}
    store = DerivedAssetStore()
    if build:
        directory, receipt = store.get_or_compute(
            root / CACHE_DIR,
            contract,
            upstream_roots=roots,
            compute=lambda out: build_cache(root, load_tables(root, files), out),
            recorder=recorder,
        )
    else:
        directory, receipt = store.verify_cached(
            root / CACHE_DIR, contract, upstream_roots=roots, recorder=recorder
        )
    return directory, str(receipt["manifest_sha256"])


def load_dataset(root: Path = COMPETITION_DIR, *, build: bool = False) -> Dataset:
    """照合済みのキャッシュを開く。生成するのは build=True のときだけ。"""
    files = load_files(root)
    directory, _ = _open_cache(root, build=build, recorder=None)
    tables = load_tables(root, files)
    ids = tuple(sorted(set(tables.train_ids) - {NEW_WHALE}))
    index = {name: i for i, name in enumerate(ids)} | {NEW_WHALE: len(ids)}
    names = [f"train/{n}" for n in tables.train_names] + [f"test/{n}" for n in tables.test_names]
    data = Dataset(
        train=np.load(directory / "train_images.npy", mmap_mode="r"),
        test=np.load(directory / "test_images.npy", mmap_mode="r"),
        train_names=tables.train_names,
        test_names=tables.test_names,
        label=np.array([index[i] for i in tables.train_ids], dtype=np.int64),
        ids=ids,
        sha=np.array([tables.sha[n] for n in names]),
        phash=np.load(directory / "phash.npy"),
        thumb=np.load(directory / "thumb.npy"),
        size=np.load(directory / "size.npy"),
        gray=np.load(directory / "gray.npy"),
        data_hash=canonical_sha256(files),
        root=root,
        cache_files=directory,
    )
    n = len(names)
    if len(data.train) != len(data.label) or len(data.test) != len(data.test_names):
        raise ValueError("画像と行の数が一致しません")
    if any(len(a) != n for a in (data.phash, data.thumb, data.size, data.gray)):
        raise ValueError("付帯情報と画像の数が一致しません")
    return data


def record_cache_check(data: Dataset, recorder: CheckRecorder) -> None:
    """学習に使うキャッシュ世代を照合し直し、run の検査記録に結び付ける。"""
    directory, manifest = _open_cache(data.root, build=False, recorder=recorder)

    def check() -> dict[str, object]:
        if directory != data.cache_files:
            raise ValueError("読み込み後にキャッシュの世代が変わりました")
        return {"generation": directory.parent.name}

    recorder.run(
        "derived_cache",
        kind="asset",
        boundary="prepare",
        subject_hashes={"manifest": manifest},
        check=check,
    )


# --- 提出 ---


def write_submission(
    path: Path, names: Sequence[str], ranked: np.ndarray, ids: Sequence[str]
) -> None:
    """既にあるファイルは上書きしない。"""
    if ranked.shape != (len(names), TOP_K):
        raise ValueError(f"候補の形が不正です: {ranked.shape}")
    words = [*ids, NEW_WHALE]
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SUBMISSION_COLUMNS)
        for name, row in zip(names, ranked.tolist(), strict=True):
            writer.writerow((name, " ".join(words[j] for j in row if j != EMPTY)))


def read_submission(path: Path, names: Sequence[str], ids: Sequence[str]) -> np.ndarray:
    """提出 CSV を検査しながら番号に戻す（画像名の並び・5 件・重複なし・既知の ID）。"""
    index = {w: i for i, w in enumerate([*ids, NEW_WHALE])}
    rows = _rows(path.read_bytes(), SUBMISSION_COLUMNS, path.name)
    if [r[0] for r in rows] != list(names):
        raise ValueError("提出 CSV の画像名が sample_submission と一致しません")
    ranked = np.empty((len(rows), TOP_K), dtype=np.int64)
    for i, (name, text) in enumerate(rows):
        words = text.split(" ")
        if len(words) != TOP_K or len(set(words)) != TOP_K or not set(words) <= index.keys():
            raise ValueError(f"{name} の候補が不正です: {text!r}")
        ranked[i] = [index[w] for w in words]
    return ranked


def main() -> None:
    write_manifest(COMPETITION_DIR)
    data = load_dataset(build=True)
    print(f"学習 {len(data.label)} 枚・{data.n_ids} 個体、テスト {len(data.test_names)} 枚")


if __name__ == "__main__":
    main()
