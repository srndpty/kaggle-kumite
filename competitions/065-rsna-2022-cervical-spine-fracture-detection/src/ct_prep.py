"""#065 ローカル学習・Kaggle 前処理・Kaggle 推論で共有する決定論的 3D CT DICOM 前処理。"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydicom import dcmread

from kumite.image_prep import ImagePrepSpec

CT_PREP_SPEC_VERSION = 3


@dataclass(frozen=True)
class CtPrepSpec:
    """3D CT DICOM 症例から決定論的 K スライス縮小 JPEG 群への変換仕様。"""

    num_slices: int = 64
    window_center: float = 500.0
    window_width: float = 2000.0
    image: ImagePrepSpec = field(
        default_factory=lambda: ImagePrepSpec(
            size=256, mode="square", interpolation="lanczos", jpeg_quality=90, subsampling=2
        )
    )

    def __post_init__(self) -> None:
        if self.num_slices <= 0:
            raise ValueError(f"num_slices は正の整数が必要です: {self.num_slices}")
        if not math.isfinite(self.window_center):
            raise ValueError(f"window_center は有限値が必要です: {self.window_center!r}")
        if not math.isfinite(self.window_width) or self.window_width <= 0.0:
            raise ValueError(f"window_width は正の有限値が必要です: {self.window_width!r}")

    def cache_id(self) -> str:
        """全仕様項目（スライス数・ウィンドウ・解像度・品質・版）を反映した決定論的キャッシュ ID。"""
        payload = {"version": CT_PREP_SPEC_VERSION, **self.to_dict()}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:10]
        return f"rsna065_k{self.num_slices}_s{self.image.size}_{digest}"

    def to_dict(self) -> dict[str, object]:
        return {
            "num_slices": self.num_slices,
            "window_center": self.window_center,
            "window_width": self.window_width,
            "image": self.image.to_dict(),
        }


def sample_slice_indices(total_slices: int, num_slices: int) -> list[int]:
    """総スライス数 `total_slices` から等間隔 `num_slices` 枚の 0-based インデックスを返す。"""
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


SliceOrderRelation = Literal["forward", "reversed", "non_monotone"]
SLICE_ORDER_RELATIONS: tuple[SliceOrderRelation, ...] = ("forward", "reversed", "non_monotone")


def read_slice_z(path: Path) -> float:
    """DICOM ヘッダのみから `ImagePositionPatient[2]` を有限 float で取得する（欠損・非有限は拒否）。"""
    ds = dcmread(str(path), stop_before_pixels=True)
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp is None or len(ipp) < 3:
        raise ValueError(f"ImagePositionPatient が欠損しています: {path}")
    z_val = float(ipp[2])
    if not math.isfinite(z_val):
        raise ValueError(f"ImagePositionPatient[2] が非有限です: {path} ({z_val!r})")
    return z_val


def validate_cranial_caudal_z(z_positions: list[object], *, context: str) -> list[float]:
    """Z 座標列が全件有限な数値（bool・None 不可）かつ頭側->尾側（非増加）であることを検証する。"""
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
    """頭側->尾側に並べたファイル番号列とファイル番号順の関係（正順・逆順・非単調）を返す。"""
    fn = file_numbers_cranial_to_caudal
    if all(fn[i] < fn[i + 1] for i in range(len(fn) - 1)):
        return "forward"
    if all(fn[i] > fn[i + 1] for i in range(len(fn) - 1)):
        return "reversed"
    return "non_monotone"


def count_duplicate_z(z_cranial_to_caudal: list[float]) -> int:
    """頭側->尾側に整列済みの Z 座標列で、直前と同一 Z の断面数を数える。"""
    return sum(
        1
        for i in range(len(z_cranial_to_caudal) - 1)
        if z_cranial_to_caudal[i] == z_cranial_to_caudal[i + 1]
    )


def sort_study_slices(study_dir: Path) -> list[tuple[Path, int, float]]:
    """症例内の全 `.dcm` のヘッダを読み、`(path, file_number, z)` を頭側 (C1) -> 尾側 (C7) に厳密整列する。

    DICOM LPS 座標系では `ImagePositionPatient[2]` が大きいほど頭側のため `-z` 昇順で並べ、
    同一 Z はファイル番号昇順で決定論的に並べる。1 枚でも Z が欠損・非有限なら拒否する。
    """
    dcm_paths = list(study_dir.glob("*.dcm"))
    if not dcm_paths:
        raise FileNotFoundError(f"DICOM ファイルが見つかりません: {study_dir}")
    headers = [(p, parse_dicom_file_number(p), read_slice_z(p)) for p in dcm_paths]
    headers.sort(key=lambda h: (-h[2], h[1]))
    return headers


def apply_ct_window_to_u8(
    pixels: np.ndarray,
    *,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    window_center: float = 500.0,
    window_width: float = 2000.0,
    photometric_interpretation: str = "MONOCHROME2",
) -> np.ndarray:
    """2D CT 画素配列を HU 変換・骨ウィンドウ正規化し uint8 2D 配列を返す。"""
    arr = np.asarray(pixels, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"2D CT 画素配列が必要です: shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("CT 画素配列に NaN/Inf が含まれます")
    if not (math.isfinite(rescale_slope) and math.isfinite(rescale_intercept)):
        raise ValueError(
            f"RescaleSlope/Intercept が非有限です: slope={rescale_slope}, intercept={rescale_intercept}"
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
    """2D uint8 グレースケール画像を `ImagePrepSpec` に従ってリサイズする。"""
    resampling = {
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
        "bilinear": Image.Resampling.BILINEAR,
    }[spec.interpolation]
    img = Image.fromarray(gray_u8, mode="L")
    w, h = img.size
    if spec.mode == "square":
        new_size = (spec.size, spec.size)
    elif w <= h:
        new_size = (spec.size, max(1, round(h * spec.size / w)))
    else:
        new_size = (max(1, round(w * spec.size / h)), spec.size)
    if img.size == new_size:
        return img.copy()
    return img.resize(new_size, resample=resampling)


def decode_ct_dicom_to_jpeg(path: Path, spec: CtPrepSpec) -> bytes:
    """単一 CT DICOM スライスを骨ウィンドウ適用・リサイズしグレースケール JPEG バイト列へ変換する。"""
    ds = dcmread(str(path))
    pixels = ds.pixel_array
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    photo = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    gray = apply_ct_window_to_u8(
        pixels,
        rescale_slope=slope,
        rescale_intercept=intercept,
        window_center=spec.window_center,
        window_width=spec.window_width,
        photometric_interpretation=photo,
    )
    resized = resize_gray_u8(gray, spec.image)
    buf = io.BytesIO()
    resized.save(
        buf,
        format="JPEG",
        quality=spec.image.jpeg_quality,
        subsampling=spec.image.subsampling,
        optimize=False,
    )
    return buf.getvalue()


def extract_study_slices(study_dir: Path, spec: CtPrepSpec) -> tuple[list[bytes], dict[str, Any]]:
    """1 症例ディレクトリから等間隔 `spec.num_slices` 枚の JPEG バイト列とメタ情報を抽出する。

    抽出前に全スライスのヘッダを読み、全系列を Z 座標で頭側->尾側へ整列・検証してから
    等間隔抽出する（抽出されない断面の順序異常も抽出結果へ反映される）。
    `meta.json` には全系列の整列済みファイル番号と Z 座標を残し、ローカルで全系列を再検証できるようにする。
    """
    headers = sort_study_slices(study_dir)
    file_numbers = [h[1] for h in headers]
    if len(set(file_numbers)) != len(file_numbers):
        raise ValueError(f"DICOM ファイル番号が重複しています: {study_dir}")
    z_positions = validate_cranial_caudal_z(
        [h[2] for h in headers], context=f"{study_dir.name}: sorted"
    )
    indices = sample_slice_indices(len(headers), spec.num_slices)
    decoded = {pos: decode_ct_dicom_to_jpeg(headers[pos][0], spec) for pos in sorted(set(indices))}
    meta: dict[str, Any] = {
        "total_slices": len(headers),
        "file_order_relation": file_order_relation(file_numbers),
        "duplicate_z_count": count_duplicate_z(z_positions),
        "sorted_file_numbers": file_numbers,
        "sorted_z_positions": z_positions,
        "sampled_positions": indices,
    }
    return [decoded[pos] for pos in indices], meta
