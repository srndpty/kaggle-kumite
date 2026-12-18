"""#064 ローカル学習・Kaggle 前処理・Kaggle 推論で共有する決定論的 DICOM 前処理。"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from pydicom import dcmread
from pydicom.pixels.processing import apply_voi_lut

from kumite.image_prep import ImagePrepSpec, resize_image

PREP_SPEC_VERSION = 1


@dataclass(frozen=True)
class DicomPrepSpec:
    """DICOM から 8bit RGB 縮小 JPEG への変換仕様。

    既知の制約: `image.mode == "square"` は原画のアスペクト比を保持せず正方形へ変形する。
    """

    image: ImagePrepSpec = field(
        default_factory=lambda: ImagePrepSpec(
            size=512, mode="square", interpolation="lanczos", jpeg_quality=90
        )
    )
    use_voi_lut: bool = True
    crop_breast_roi: bool = False
    roi_threshold_frac: float = 0.05
    roi_margin_frac: float = 0.02

    def __post_init__(self) -> None:
        if not math.isfinite(self.roi_threshold_frac) or not (0.0 < self.roi_threshold_frac <= 1.0):
            raise ValueError(
                f"roi_threshold_frac は有限の (0, 1] が必要です: {self.roi_threshold_frac!r}"
            )
        if not math.isfinite(self.roi_margin_frac) or not (0.0 <= self.roi_margin_frac <= 0.5):
            raise ValueError(
                f"roi_margin_frac は有限の [0, 0.5] が必要です: {self.roi_margin_frac!r}"
            )

    def cache_id(self) -> str:
        """全仕様項目（interpolation・subsampling・ROI・版）を反映した決定論的キャッシュ ID。"""
        payload = {"version": PREP_SPEC_VERSION, **self.to_dict()}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:10]
        roi_tag = "roi" if self.crop_breast_roi else "full"
        return f"rsna064_{self.image.size}_{roi_tag}_{digest}"

    def to_dict(self) -> dict[str, object]:
        return {
            "image": self.image.to_dict(),
            "use_voi_lut": self.use_voi_lut,
            "crop_breast_roi": self.crop_breast_roi,
            "roi_threshold_frac": self.roi_threshold_frac,
            "roi_margin_frac": self.roi_margin_frac,
        }


def normalize_mammogram_array(
    pixels: np.ndarray,
    *,
    photometric_interpretation: str = "MONOCHROME2",
) -> np.ndarray:
    """2D 画素配列を有限性検査・MONOCHROME1 反転・[0, 255] uint8 正規化する。"""
    arr = np.asarray(pixels, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"2D マンモグラフィ配列が必要です: shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("DICOM 画素配列に NaN/Inf が含まれます")

    lo = float(arr.min())
    hi = float(arr.max())
    arr = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr, dtype=np.float32)

    if photometric_interpretation.strip().upper() == "MONOCHROME1":
        arr = 1.0 - arr

    return np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def crop_breast_region(
    gray_u8: np.ndarray,
    *,
    threshold_frac: float = 0.05,
    margin_frac: float = 0.02,
) -> np.ndarray:
    """暗い背景余白を除去する単純・決定論的な ROI クロップ。"""
    if gray_u8.ndim != 2:
        raise ValueError(f"2D uint8 画像が必要です: shape={gray_u8.shape}")
    threshold = max(1, round(255.0 * threshold_frac))
    mask = gray_u8 >= threshold
    if not mask.any():
        return gray_u8
    ys, xs = np.nonzero(mask)
    h, w = gray_u8.shape
    pad_y = round(h * margin_frac)
    pad_x = round(w * margin_frac)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(h, int(ys.max()) + 1 + pad_y)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(w, int(xs.max()) + 1 + pad_x)
    if (y1 - y0) < 16 or (x1 - x0) < 16:
        return gray_u8
    return gray_u8[y0:y1, x0:x1]


def decode_dicom_to_u8(path: Path, *, use_voi_lut: bool = True) -> np.ndarray:
    """DICOM ファイルを読み込み uint8 2D 配列（MONOCHROME2 相当）へ変換する。"""
    ds = dcmread(str(path))
    pixels = ds.pixel_array
    if use_voi_lut:
        try:
            pixels = apply_voi_lut(pixels, ds)
        except Exception:
            # VOI LUT が無いまたは不正な場合は生 pixel_array に落とさず明示的に確認するため再送出
            raise
    photo = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    return normalize_mammogram_array(pixels, photometric_interpretation=photo)


def dicom_to_jpeg_bytes(path: Path, spec: DicomPrepSpec) -> bytes:
    """DICOM を決定論的にリサイズし JPEG バイト列へ変換する。"""
    gray = decode_dicom_to_u8(path, use_voi_lut=spec.use_voi_lut)
    if spec.crop_breast_roi:
        gray = crop_breast_region(
            gray,
            threshold_frac=spec.roi_threshold_frac,
            margin_frac=spec.roi_margin_frac,
        )
    rgb = Image.fromarray(gray, mode="L").convert("RGB")
    resized = resize_image(rgb, spec.image)
    buf = io.BytesIO()
    resized.save(
        buf,
        format="JPEG",
        quality=spec.image.jpeg_quality,
        subsampling=spec.image.subsampling,
        optimize=False,
    )
    return buf.getvalue()
