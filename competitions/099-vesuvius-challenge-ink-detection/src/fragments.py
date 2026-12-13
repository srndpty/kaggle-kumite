"""断片ごとの原本契約と、照合済み画像の読み込み。"""

import hashlib
import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SPLIT_VERSION = "fragment-v1"
CV_FOLDS = (("1", "2"), ("2", "1"))
HOLDOUT = "3"
SLICE_COUNT = 65
MANIFEST = Path(__file__).resolve().parents[1] / "source-sha256.json"
SLICE_NAMES = frozenset(f"surface_volume/{index:02d}.tif" for index in range(SLICE_COUNT))
CV_FILES = SLICE_NAMES | {"mask.png", "inklabels.png"}


def _file_identity(path: Path) -> tuple[int, int]:
    details = path.lstat()
    if path.resolve() != path or not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
        raise ValueError(f"原本の配置または同一ファイル参照が不正です: {path}")
    return details.st_dev, details.st_ino


@dataclass(frozen=True)
class VerifiedFragment:
    path: Path
    _hashes: dict[str, str]

    @property
    def fragment_id(self) -> str:
        return self.path.name

    def _image(self, name: str) -> np.ndarray:
        path = self.path / name
        _file_identity(path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self._hashes[name]:
                raise ValueError(f"原本 SHA-256 が一致しません: {path}")
            stream.seek(0)
            with Image.open(stream) as image:
                return np.asarray(image)

    def _mask(self, name: str) -> np.ndarray:
        mask = self._image(name)
        if mask.ndim != 2 or not np.isin(mask, (0, 1, 255)).all():
            raise ValueError(f"二値マスクが不正です: {self.path / name}")
        return mask != 0

    def read_valid(self) -> np.ndarray:
        valid = self._mask("mask.png")
        if not valid.any():
            raise ValueError(f"有効領域が空です: {self.path}")
        return valid

    def read_labels(self, shape: tuple[int, int]) -> np.ndarray:
        labels = self._mask("inklabels.png")
        if labels.shape != shape:
            raise ValueError(f"教師マスクの形状が不正です: {self.path}")
        return labels

    def read_slice(self, index: int, shape: tuple[int, int]) -> np.ndarray:
        if not 0 <= index < SLICE_COUNT:
            raise ValueError(f"深さが範囲外です: {index}")
        array = self._image(f"surface_volume/{index:02d}.tif")
        if array.shape != shape or array.dtype.kind != "u" or array.dtype.itemsize != 2:
            raise ValueError(f"スライスの形状または dtype が不正です: {self.path}/{index}")
        return array.astype(np.uint16, copy=False)


def cv_sources(
    root: Path, fold: int, *, manifest: Path = MANIFEST
) -> tuple[VerifiedFragment, VerifiedFragment]:
    """断片1・2だけを事前検査し、EDA と学習で共有する読み込み口を返す。"""
    if fold not in (0, 1):
        raise ValueError(f"未知の fold: {fold}")
    root = root.absolute()
    document: dict[str, dict[str, str]] = json.loads(manifest.read_text(encoding="utf-8"))
    first, second = CV_FOLDS[fold]
    fragments = (
        VerifiedFragment(root / first, document[first]),
        VerifiedFragment(root / second, document[second]),
    )
    expected: dict[Path, str] = {}
    identities: set[tuple[int, int]] = set()
    for fragment in fragments:
        hashes = document[fragment.fragment_id]
        if hashes.keys() != CV_FILES or not all(
            re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()
        ):
            raise ValueError(f"原本 manifest が不正です: {fragment.fragment_id}")
        volume = fragment.path / "surface_volume"
        if volume.resolve() != volume or not volume.is_dir():
            raise ValueError(f"スライスの配置が不正です: {volume}")
        if set(volume.glob("*.tif")) != {fragment.path / name for name in SLICE_NAMES}:
            raise ValueError(f"スライス一覧が不正です: {volume}")
        for name, digest in sorted(hashes.items()):
            path = fragment.path / name
            identity = _file_identity(path)
            if identity in identities:
                raise ValueError(f"同一ファイル参照が重複しています: {path}")
            identities.add(identity)
            expected[path] = digest

    observed: dict[str, Path] = {}
    mismatches: list[Path] = []
    for path, expected_digest in expected.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in observed:
            raise ValueError(f"原本の内容が重複しています: {observed[digest]} / {path}")
        observed[digest] = path
        if digest != expected_digest:
            mismatches.append(path)
    if mismatches:
        raise ValueError(f"原本 SHA-256 が一致しません: {mismatches[0]}")
    return fragments
