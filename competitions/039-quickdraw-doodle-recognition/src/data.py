"""#039 Quick, Draw! のデータ読み込み・派生キャッシュ・提出ファイル。

原本（simplified の CSV）は 1 行が 1 枚の絵で、`drawing` 列は `[[[x...],[y...]], ...]` の JSON。
これを点列（x, y, 線の終わりの印）に変換して `DerivedAssetStore` に置く。キャッシュは、原本 342 件の
SHA-256（`source_files.json`）と変換コードに結び付き、使うたびに照合される。

提出の `key_id` は sample_submission.csv を正本とし、test_simplified.csv と同じ並びであることを確かめる。
クラス名の空白は、提出では `_` に置き換える（公式 Evaluation の指定）。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numba
import numpy as np
import polars as pl

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    PinnedAsset,
    canonical_sha256,
)
from kumite.provenance import checked_bytes
from kumite.quality_gates import SourceSpec

COMPETITION_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = "train_simplified"
TEST_FILE = "test_simplified.csv"
SAMPLE_FILE = "sample_submission.csv"
MANIFEST = "source_files.json"
TRAIN_COLUMNS = ("countrycode", "drawing", "key_id", "recognized", "timestamp", "word")
TEST_COLUMNS = ("key_id", "countrycode", "drawing")
SUBMISSION_COLUMNS = ("key_id", "word")
TOP_K = 3
PARSE_WORKERS = 12

_META = {
    "label": "int16",
    "recognized": "bool",
    "country": "int16",
    "timestamp": "int64",
    "key_id": "int64",
    "digest": "uint64",
}
_TEST_META = {"country": "int16", "key_id": "int64", "digest": "uint64"}


@dataclass(frozen=True)
class Drawings:
    """長さの違う点列を 1 本につないだもの。絵 i の点は points[offsets[i]:offsets[i + 1]]。"""

    points: np.ndarray  # (P, 3) uint8。x, y, 線の最後の点なら 1
    offsets: np.ndarray  # (n + 1,) int64

    def __len__(self) -> int:
        return len(self.offsets) - 1


@dataclass(frozen=True)
class Dataset:
    train: Drawings
    label: np.ndarray  # int16。classes の番号
    recognized: np.ndarray  # bool
    country: np.ndarray  # int16。countries の番号（-1 は欠損）
    timestamp: np.ndarray  # int64。UNIX 秒
    key_id: np.ndarray  # int64
    digest: np.ndarray  # uint64。点列の内容ハッシュ（同じ絵の検出に使う）
    test: Drawings
    test_country: np.ndarray
    test_key_id: np.ndarray
    test_digest: np.ndarray
    classes: tuple[str, ...]
    countries: tuple[str, ...]
    data_hash: str
    root: Path
    cache_files: Path  # 照合済みのキャッシュ世代


# --- ストロークの解析 ---


@numba.njit(cache=True)
def _parse(buf: np.ndarray, n_rows: int, points: np.ndarray, offsets: np.ndarray) -> int:
    """改行区切りの drawing JSON を点列へ変換する。戻り値は点の数。形式違反は負の値（-行番号-1）。"""
    depth = 0
    row = 0
    n = 0  # 書き終えた点の数
    axis = -1  # 0: x の並び、1: y の並び
    start = 0  # 今の線の最初の点
    count = 0  # 今の並びで読んだ数
    value = -1
    offsets[0] = 0
    for ch in buf:
        if 48 <= ch <= 57:
            if depth != 3:
                return -row - 1
            value = (0 if value < 0 else value * 10) + (ch - 48)
            if value > 255:
                return -row - 1
        elif ch == 91:  # [
            depth += 1
            if depth > 3 or value >= 0:
                return -row - 1
            if depth == 2:
                axis = -1
                start = n
            elif depth == 3:
                axis += 1
                count = 0
                if axis > 1:
                    return -row - 1
        elif ch == 44 or ch == 93:  # , ]
            if depth == 3:
                if value < 0:
                    return -row - 1
                if axis == 1 and start + count >= n:
                    return -row - 1
                points[start + count, axis] = value
                if axis == 0:
                    points[start + count, 2] = 0
                    n += 1
                count += 1
                value = -1
            if ch == 93:
                if depth == 3 and axis == 1 and start + count != n:
                    return -row - 1
                if depth == 2:
                    if axis != 1 or n == start:
                        return -row - 1
                    points[n - 1, 2] = 1
                depth -= 1
                if depth < 0:
                    return -row - 1
        elif ch == 10:  # 改行
            if depth != 0 or row >= n_rows or n == offsets[row]:
                return -row - 1
            row += 1
            offsets[row] = n
        elif ch != 32:
            return -row - 1
    if row != n_rows or depth != 0:
        return -row - 1
    return n


def parse_drawings(texts: Sequence[str]) -> Drawings:
    raw = ("\n".join(texts) + "\n").encode("ascii") if len(texts) else b""
    buf = np.frombuffer(raw, dtype=np.uint8)
    # 1 点は少なくとも「x の数字」と「y の数字」の 2 文字を使う
    points = np.zeros((len(raw) // 2 + 1, 3), dtype=np.uint8)
    offsets = np.zeros(len(texts) + 1, dtype=np.int64)
    n = _parse(buf, len(texts), points, offsets)
    if n < 0:
        raise ValueError(f"drawing の形式が不正です（{-n - 1} 行目）")
    return Drawings(points[:n].copy(), offsets)


def content_digest(drawings: Drawings) -> np.ndarray:
    """点列の内容だけから作る 64bit ハッシュ。同じ絵なら、クラスや key_id が違っても同じ値になる。"""
    view = memoryview(np.ascontiguousarray(drawings.points)).cast("B")
    bounds = (drawings.offsets * 3).tolist()
    raw = b"".join(hashlib.blake2b(view[a:b], digest_size=8).digest() for a, b in pairwise(bounds))
    return np.frombuffer(raw, dtype="<u8").astype(np.uint64)


def take(drawings: Drawings, rows: np.ndarray) -> Drawings:
    """指定した行だけの Drawings（行の順に詰め直す）。"""
    lengths = drawings.offsets[rows + 1] - drawings.offsets[rows]
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    parts = [
        np.asarray(drawings.points[drawings.offsets[r] : drawings.offsets[r + 1]]) for r in rows
    ]
    return Drawings(np.concatenate(parts), offsets)


# --- 原本の CSV ---


def _read_csv(raw: bytes, columns: tuple[str, ...], label: str) -> pl.DataFrame:
    frame = pl.read_csv(raw, infer_schema=False)
    if tuple(frame.columns) != columns:
        raise ValueError(f"{label} の列が想定と違います: {frame.columns}")
    required = [c for c in columns if c != "countrycode"]
    if any(frame.select(required).null_count().row(0)):
        raise ValueError(f"{label} に欠損があります")
    return frame


def _parse_class(task: tuple[Path, str, str, Path]) -> list[str]:
    """1 クラス分の CSV を解析し、一時ディレクトリへ書く。戻り値は出てきた国コード。"""
    path, digest, word, out = task
    frame = _read_csv(checked_bytes(path, digest), TRAIN_COLUMNS, path.name)
    if frame["word"].unique().to_list() != [word]:
        raise ValueError(f"{path.name} に別のクラスの行があります")
    flags = frame["recognized"]
    if not flags.is_in(["True", "False"]).all():
        raise ValueError(f"{path.name} の recognized が真偽値ではありません")
    drawings = parse_drawings(frame["drawing"].to_list())
    codes = sorted(set(frame["countrycode"].drop_nulls().to_list()))
    index = {c: i for i, c in enumerate(codes)}
    stamp = frame["timestamp"].str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S")
    np.savez(
        out,
        points=drawings.points,
        offsets=drawings.offsets,
        recognized=(flags == "True").to_numpy(),
        country=np.array(
            [-1 if c is None else index[c] for c in frame["countrycode"].to_list()], np.int16
        ),
        timestamp=stamp.dt.epoch("s").to_numpy(),
        key_id=frame["key_id"].cast(pl.Int64).to_numpy(),
        digest=content_digest(drawings),
    )
    return codes


def load_manifest(root: Path) -> dict[str, str]:
    """原本の相対パスと SHA-256。"""
    doc = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    return {str(name): str(item["sha256"]) for name, item in doc["files"].items()}


def class_names(files: dict[str, str]) -> tuple[str, ...]:
    return tuple(sorted(Path(n).stem for n in files if n.startswith(f"{TRAIN_DIR}/")))


def build_cache(root: Path, files: dict[str, str], out_dir: Path) -> None:
    """原本を解析して、つないだ配列を out_dir へ書く（`DerivedAssetStore` の compute）。"""
    data_dir = root / "data"
    classes = class_names(files)
    test = _read_csv(checked_bytes(data_dir / TEST_FILE, files[TEST_FILE]), TEST_COLUMNS, TEST_FILE)
    with tempfile.TemporaryDirectory(prefix="quickdraw-", dir=out_dir.parent) as tmp_name:
        tmp = Path(tmp_name)
        tasks = [
            (data_dir / TRAIN_DIR / f"{w}.csv", files[f"{TRAIN_DIR}/{w}.csv"], w, tmp / f"{i}.npz")
            for i, w in enumerate(classes)
        ]
        with ProcessPoolExecutor(min(PARSE_WORKERS, len(tasks))) as pool:
            codes = list(pool.map(_parse_class, tasks))
        countries = sorted(
            {c for part in codes for c in part} | set(test["countrycode"].drop_nulls())
        )
        index = {c: i for i, c in enumerate(countries)}

        sizes: list[tuple[int, int]] = []
        for task in tasks:
            with np.load(task[3]) as part:
                offsets = part["offsets"]
                sizes.append((len(offsets) - 1, int(offsets[-1])))
        n_rows, n_points = (sum(s[k] for s in sizes) for k in (0, 1))
        points = np.lib.format.open_memmap(
            out_dir / "train_points.npy", "w+", np.uint8, (n_points, 3)
        )
        meta = {k: np.empty(n_rows, dtype=d) for k, d in _META.items()}
        offsets_all = np.zeros(n_rows + 1, dtype=np.int64)
        row = point = 0
        for i, (task, (rows, count)) in enumerate(zip(tasks, sizes, strict=True)):
            with np.load(task[3]) as part:
                points[point : point + count] = part["points"]
                offsets_all[row + 1 : row + rows + 1] = part["offsets"][1:] + point
                # 末尾の -1 は欠損（country = -1）の行き先
                remap = np.array([index[c] for c in codes[i]] + [-1], dtype=np.int16)
                meta["label"][row : row + rows] = i
                meta["country"][row : row + rows] = remap[part["country"]]
                for name in ("recognized", "timestamp", "key_id", "digest"):
                    meta[name][row : row + rows] = part[name]
            row, point = row + rows, point + count
        points.flush()
        del points
    np.save(out_dir / "train_offsets.npy", offsets_all)
    for name, values in meta.items():
        np.save(out_dir / f"train_{name}.npy", values)

    drawings = parse_drawings(test["drawing"].to_list())
    np.save(out_dir / "test_points.npy", drawings.points)
    np.save(out_dir / "test_offsets.npy", drawings.offsets)
    np.save(
        out_dir / "test_country.npy",
        np.array([-1 if c is None else index[c] for c in test["countrycode"].to_list()], np.int16),
    )
    np.save(out_dir / "test_key_id.npy", test["key_id"].cast(pl.Int64).to_numpy())
    np.save(out_dir / "test_digest.npy", content_digest(drawings))
    (out_dir / "vocab.json").write_text(
        json.dumps({"classes": classes, "countries": countries}, ensure_ascii=False),
        encoding="utf-8",
    )


CACHE_CONTRACT = ArtifactContract(
    rules={
        "train_points.npy": ArraySchema(shape=(None, 3), dtype="uint8"),
        "train_offsets.npy": ArraySchema(shape=(None,), dtype="int64", min_value=0),
        "test_points.npy": ArraySchema(shape=(None, 3), dtype="uint8"),
        "test_offsets.npy": ArraySchema(shape=(None,), dtype="int64", min_value=0),
        **{f"train_{k}.npy": ArraySchema(shape=(None,), dtype=d) for k, d in _META.items()},
        **{f"test_{k}.npy": ArraySchema(shape=(None,), dtype=d) for k, d in _TEST_META.items()},
        "vocab.json": JsonSchema(required_keys=("classes", "countries"), root_type="object"),
    },
    allow_extra=False,
)


def source_asset(files: dict[str, str]) -> PinnedAsset:
    return PinnedAsset(
        name="quickdraw-simplified",
        source_url="https://www.kaggle.com/competitions/quickdraw-doodle-recognition/data",
        revision="files dated 2019-12-15..16 (fetched 2026-12-22)",
        files=files,
        hash_origin="local_observed",
    )


def cache_contract(root: Path, files: dict[str, str]) -> DerivedAssetContract:
    return DerivedAssetContract(
        name="quickdraw-strokes",
        schema_version=1,
        input_hashes={"source_files": canonical_sha256(files)},
        upstream_assets=(source_asset(files),),
        generator=SourceSpec(
            root, ("src/data.py",), {"digest": "blake2b-64"}, import_roots=("src",)
        ),
        runtime={"numpy": np.__version__, "polars": pl.__version__, "numba": numba.__version__},
        output_contract=CACHE_CONTRACT,
    )


CACHE_DIR = Path("outputs") / "cache" / "strokes"


def _open_cache(root: Path, *, build: bool, recorder: CheckRecorder | None) -> tuple[Path, str]:
    files = load_manifest(root)
    contract = cache_contract(root, files)
    roots = {"quickdraw-simplified": root / "data"}
    store = DerivedAssetStore()
    if build:
        directory, receipt = store.get_or_compute(
            root / CACHE_DIR,
            contract,
            upstream_roots=roots,
            compute=lambda out: build_cache(root, files, out),
            recorder=recorder,
        )
    else:
        directory, receipt = store.verify_cached(
            root / CACHE_DIR, contract, upstream_roots=roots, recorder=recorder
        )
    return directory, str(receipt["manifest_sha256"])


def record_cache_check(data: Dataset, recorder: CheckRecorder) -> None:
    """読み込み済みのデータが開いているキャッシュ世代を照合し直し、run の検査記録に結び付ける。"""
    directory, manifest = _open_cache(data.root, build=False, recorder=recorder)

    def check() -> dict[str, object]:
        if directory != data.cache_files:
            raise ValueError("読み込み後にキャッシュの世代が変わりました")
        check_dataset(data)
        rows = np.random.default_rng(0).choice(len(data.label), min(5000, len(data.label)), False)
        if (content_digest(take(data.train, rows)) != data.digest[rows]).any():
            raise ValueError("メモリ上の点列と内容ハッシュが一致しません")
        return {"generation": directory.parent.name, "sampled_rows": len(rows)}

    recorder.run(
        "derived_cache",
        kind="asset",
        boundary="prepare",
        subject_hashes={"manifest": manifest},
        check=check,
    )


def load_dataset(root: Path = COMPETITION_DIR, *, build: bool = False) -> Dataset:
    """照合済みのキャッシュを開く。生成するのは build=True を指定したときだけ。"""
    files = load_manifest(root)
    directory, _ = _open_cache(root, build=build, recorder=None)
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))

    def array(name: str) -> np.ndarray:
        return np.load(directory / f"{name}.npy")

    data = Dataset(
        train=Drawings(
            np.load(directory / "train_points.npy", mmap_mode="r"), array("train_offsets")
        ),
        **{name: array(f"train_{name}") for name in _META},
        test=Drawings(array("test_points"), array("test_offsets")),
        **{f"test_{name}": array(f"test_{name}") for name in _TEST_META},
        classes=tuple(vocab["classes"]),
        countries=tuple(vocab["countries"]),
        data_hash=canonical_sha256(files),
        root=root,
        cache_files=directory,
    )
    check_dataset(data)
    if (sample_key_ids(root, files) != data.test_key_id).any():
        raise ValueError("sample_submission の key_id が test と一致しません")
    return data


def check_dataset(data: Dataset) -> None:
    for drawings, n in ((data.train, len(data.label)), (data.test, len(data.test_key_id))):
        lengths = np.diff(drawings.offsets)
        if len(drawings) != n or drawings.offsets[-1] != len(drawings.points):
            raise ValueError("点列と行の数が一致しません")
        if (lengths < 1).any():
            raise ValueError("点が 1 つもない絵があります")
    if (np.bincount(data.label, minlength=len(data.classes)) == 0).any():
        raise ValueError("行のないクラスがあります")
    if len(np.unique(data.test_key_id)) != len(data.test_key_id):
        raise ValueError("test の key_id が重複しています")


# --- 提出 ---


def sample_key_ids(root: Path, files: dict[str, str]) -> np.ndarray:
    frame = _read_csv(
        checked_bytes(root / "data" / SAMPLE_FILE, files[SAMPLE_FILE]),
        SUBMISSION_COLUMNS,
        SAMPLE_FILE,
    )
    return frame["key_id"].cast(pl.Int64).to_numpy()


def submission_words(classes: Sequence[str]) -> list[str]:
    words = [c.replace(" ", "_") for c in classes]
    if len(set(words)) != len(words):
        raise ValueError("空白を _ に変えるとクラス名が重複します")
    return words


def write_submission(
    path: Path, key_ids: np.ndarray, top: np.ndarray, classes: Sequence[str]
) -> None:
    if top.shape != (len(key_ids), TOP_K):
        raise ValueError(f"上位候補の形が不正です: {top.shape}")
    words = submission_words(classes)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SUBMISSION_COLUMNS)
        writer.writerows(
            (key, " ".join(words[j] for j in row))
            for key, row in zip(key_ids.tolist(), top.tolist(), strict=True)
        )


def read_submission(path: Path, key_ids: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    """提出 CSV を検査しながらクラス番号に戻す（列・key_id の並び・3 候補・重複なし・既知のクラス）。"""
    index = {w: i for i, w in enumerate(submission_words(classes))}
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    if not rows or tuple(rows[0]) != SUBMISSION_COLUMNS or any(len(r) != 2 for r in rows):
        raise ValueError("提出 CSV の列が不正です")
    if [r[0] for r in rows[1:]] != [str(k) for k in key_ids.tolist()]:
        raise ValueError("提出 CSV の key_id が sample_submission と一致しません")
    top = np.empty((len(rows) - 1, TOP_K), dtype=np.int64)
    for i, (key, text) in enumerate(rows[1:]):
        words = text.split(" ")
        if len(words) != TOP_K or len(set(words)) != TOP_K or not set(words) <= index.keys():
            raise ValueError(f"key_id {key} の候補が不正です: {text!r}")
        top[i] = [index[w] for w in words]
    return top
