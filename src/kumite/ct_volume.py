"""3D CT DICOM 系列を、決定論的に K スライスの uint8 画像へ落とすための共通処理。

ローカル学習・Kaggle 前処理 Notebook・Kaggle 推論 Notebook の 3 経路で同じ結果が出ることが
前提なので、並び順・サンプリング・ウィンドウ適用はすべて決定論的に定める。

#065 は同じ内容を `competitions/065-.../src/ct_prep.py` に持っている。そちらを呼び出しに
書き換えるとファイルのハッシュが変わり、公開済み解析 manifest の `code_files` に記録された
値と食い違って再監査契約が崩れるため、移行していない。新しいコンペはこちらを使う。
同値であることは `tests/test_ct_volume.py` が #065 の実装と突き合わせて確かめる。

**DICOM LPS 座標系では `ImagePositionPatient[2]` が大きいほど頭側**なので、
頭側から尾側へ並べるには `-z` の昇順にする。同一 Z はファイル番号の昇順で決める。
"""

import io
import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from kumite.image_prep import ImagePrepSpec

_GRAY_RESAMPLING = {
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
    "bilinear": Image.Resampling.BILINEAR,
}

SliceOrderRelation = Literal["forward", "reversed", "non_monotone"]
SLICE_ORDER_RELATIONS: tuple[SliceOrderRelation, ...] = ("forward", "reversed", "non_monotone")


def sample_slice_indices(total_slices: int, num_slices: int) -> list[int]:
    """総スライス数から等間隔 `num_slices` 枚の 0-based インデックスを返す。"""
    if total_slices <= 0:
        raise ValueError(f"total_slices は正の整数が必要です: {total_slices}")
    if num_slices <= 0:
        raise ValueError(f"num_slices は正の整数が必要です: {num_slices}")
    if num_slices == 1:
        return [total_slices // 2]
    positions = np.linspace(0.0, float(total_slices - 1), num_slices, dtype=np.float64)
    return [int(x) for x in np.rint(positions).astype(np.int64).tolist()]


def parse_dicom_file_number(path: Path) -> int:
    """DICOM ファイル名（例: `123.dcm`）から整数スライス番号を取り出す。"""
    try:
        return int(path.stem)
    except ValueError as exc:
        raise ValueError(f"DICOM ファイル名が整数ではありません: {path.name!r}") from exc


def validate_cranial_caudal_z(z_positions: list[object], *, context: str) -> list[float]:
    """Z 座標列が全件有限な数値かつ頭側 → 尾側（非増加）であることを検証する。"""
    zs: list[float] = []
    for i, z in enumerate(z_positions):
        if isinstance(z, bool) or not isinstance(z, (int, float)):
            raise ValueError(f"Z 座標が数値ではありません ({context}, index={i}): {z!r}")
        z_f = float(z)
        if not math.isfinite(z_f):
            raise ValueError(f"Z 座標が非有限です ({context}, index={i}): {z_f!r}")
        zs.append(z_f)
    for i in range(len(zs) - 1):
        if zs[i] < zs[i + 1]:
            raise ValueError(
                f"Z 座標が頭側->尾側(非増加)ではありません ({context}, index={i}): "
                f"{zs[i]!r} < {zs[i + 1]!r}"
            )
    return zs


def file_order_relation(file_numbers_cranial_to_caudal: list[int]) -> SliceOrderRelation:
    """頭側 → 尾側に並べたファイル番号列と、ファイル番号順との関係を返す。"""
    fn = file_numbers_cranial_to_caudal
    if all(fn[i] < fn[i + 1] for i in range(len(fn) - 1)):
        return "forward"
    if all(fn[i] > fn[i + 1] for i in range(len(fn) - 1)):
        return "reversed"
    return "non_monotone"


def count_duplicate_z(z_cranial_to_caudal: list[float]) -> int:
    """整列済みの Z 座標列で、直前と同一 Z の断面数を数える。"""
    return sum(
        1
        for i in range(len(z_cranial_to_caudal) - 1)
        if z_cranial_to_caudal[i] == z_cranial_to_caudal[i + 1]
    )


def sort_series_slices(
    series_dir: Path, read_z: Callable[[Path], float]
) -> list[tuple[Path, int, float]]:
    """系列内の全 `.dcm` を `(path, file_number, z)` として頭側 → 尾側に厳密整列する。

    Z 座標の読み出しは `read_z` に任せる（`src/` は型が厳格で pydicom を直接扱えないため、
    DICOM の読み込みは各コンペの `src/ct_prep.py` が担う）。
    1 枚でも Z が欠損・非有限なら `read_z` 側で拒否する。
    """
    dcm_paths = list(series_dir.glob("*.dcm"))
    if not dcm_paths:
        raise FileNotFoundError(f"DICOM ファイルが見つかりません: {series_dir}")
    headers = [(path, parse_dicom_file_number(path), read_z(path)) for path in dcm_paths]
    headers.sort(key=lambda header: (-header[2], header[1]))
    return headers


def apply_ct_window_to_u8(
    pixels: np.ndarray,
    *,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    window_center: float,
    window_width: float,
    photometric_interpretation: str = "MONOCHROME2",
) -> np.ndarray:
    """2D CT 画素配列を HU 変換・ウィンドウ正規化して uint8 2D 配列を返す。

    ウィンドウは呼び出し側が必ず指定する（部位によって違うため既定値を置かない）。
    """
    arr = np.asarray(pixels, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"2D CT 画素配列が必要です: shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("CT 画素配列に NaN/Inf が含まれます")
    if not (math.isfinite(rescale_slope) and math.isfinite(rescale_intercept)):
        raise ValueError(
            f"RescaleSlope/Intercept が非有限です: "
            f"slope={rescale_slope}, intercept={rescale_intercept}"
        )
    if not (math.isfinite(window_center) and math.isfinite(window_width) and window_width > 0.0):
        raise ValueError(f"ウィンドウ設定が不正です: center={window_center}, width={window_width}")

    hu = arr * float(rescale_slope) + float(rescale_intercept)
    if not np.isfinite(hu).all():
        raise ValueError("HU 変換後の配列に NaN/Inf が含まれます")

    lo = float(window_center) - float(window_width) / 2.0
    hi = float(window_center) + float(window_width) / 2.0
    norm = np.clip((hu - lo) / (hi - lo), 0.0, 1.0)
    if photometric_interpretation.strip().upper() == "MONOCHROME1":
        norm = 1.0 - norm
    return np.clip(np.rint(norm * 255.0), 0.0, 255.0).astype(np.uint8)


def resize_gray_u8(gray_u8: np.ndarray, spec: ImagePrepSpec) -> Image.Image:
    """2D uint8 グレースケール画像を `ImagePrepSpec` に従ってリサイズする。

    `kumite.image_prep.resize_image` は RGB へ変換するので、CT のような単チャンネルは
    こちらを使う（3 倍のバイト数と、RGB 変換を挟むことによる差分を避ける）。
    """
    if gray_u8.dtype != np.uint8 or gray_u8.ndim != 2:
        raise ValueError(
            f"uint8 の 2D 配列が必要です: dtype={gray_u8.dtype}, shape={gray_u8.shape}"
        )
    image = Image.fromarray(gray_u8, mode="L")
    width, height = image.size
    if spec.mode == "square":
        new_size = (spec.size, spec.size)
    elif width <= height:
        new_size = (spec.size, max(1, round(height * spec.size / width)))
    else:
        new_size = (max(1, round(width * spec.size / height)), spec.size)
    if image.size == new_size:
        return image.copy()
    return image.resize(new_size, resample=_GRAY_RESAMPLING[spec.interpolation])


def encode_gray_jpeg(gray_u8: np.ndarray, spec: ImagePrepSpec) -> bytes:
    """2D uint8 グレースケール画像を、仕様どおりにリサイズして JPEG バイト列へ落とす。"""
    buffer = io.BytesIO()
    resize_gray_u8(gray_u8, spec).save(
        buffer,
        format="JPEG",
        quality=spec.jpeg_quality,
        subsampling=spec.subsampling,
        optimize=False,
    )
    return buffer.getvalue()
