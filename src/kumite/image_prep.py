"""ローカル学習と Kaggle 推論 Notebook で共有する決定論的画像前処理。"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageOps

ResizeMode = Literal["short_side", "square"]
InterpolationMode = Literal["bicubic", "lanczos", "bilinear"]

_RESAMPLING: dict[InterpolationMode, Image.Resampling] = {
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
    "bilinear": Image.Resampling.BILINEAR,
}


@dataclass(frozen=True)
class ImagePrepSpec:
    """決定論的リサイズと JPEG エンコードの仕様。"""

    size: int = 256
    mode: ResizeMode = "short_side"
    interpolation: InterpolationMode = "lanczos"
    jpeg_quality: int = 90
    subsampling: int = 2

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"size は正の整数が必要です: {self.size}")
        if self.mode not in ("short_side", "square"):
            raise ValueError(f"未対応の mode です: {self.mode!r}")
        if self.interpolation not in _RESAMPLING:
            raise ValueError(f"未対応の interpolation です: {self.interpolation!r}")
        if not (1 <= self.jpeg_quality <= 95):
            raise ValueError(f"jpeg_quality は 1..95 が必要です: {self.jpeg_quality}")
        if self.subsampling not in (0, 1, 2):
            raise ValueError(f"subsampling は 0, 1, 2 のいずれかが必要です: {self.subsampling}")

    def to_dict(self) -> dict[str, object]:
        return {
            "size": self.size,
            "mode": self.mode,
            "interpolation": self.interpolation,
            "jpeg_quality": self.jpeg_quality,
            "subsampling": self.subsampling,
        }


def decode_rgb_bytes(raw: bytes) -> Image.Image:
    """EXIF 向きを補正して RGB の PIL Image を返す。空・破損バイトは拒否する。"""
    if not raw:
        raise ValueError("空の画像バイト列です")
    with Image.open(io.BytesIO(raw)) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        if rgb.width <= 0 or rgb.height <= 0:
            raise ValueError(f"画像サイズが不正です: {rgb.size}")
        return rgb


def target_dimensions(width: int, height: int, spec: ImagePrepSpec) -> tuple[int, int]:
    """`(width, height)` からリサイズ後の `(new_width, new_height)` を返す。"""
    if width <= 0 or height <= 0:
        raise ValueError(f"画像サイズが不正です: {(width, height)}")
    if spec.mode == "square":
        return spec.size, spec.size
    if width <= height:
        return spec.size, max(1, round(height * spec.size / width))
    return max(1, round(width * spec.size / height)), spec.size


def resize_image(image: Image.Image, spec: ImagePrepSpec) -> Image.Image:
    """RGB 画像を仕様に従ってリサイズする。"""
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    new_size = target_dimensions(rgb.width, rgb.height, spec)
    if rgb.size == new_size:
        return rgb.copy()
    return rgb.resize(new_size, resample=_RESAMPLING[spec.interpolation])


def resize_image_bytes(raw: bytes, spec: ImagePrepSpec) -> bytes:
    """画像バイト列を決定論的にリサイズし、JPEG バイト列へ変換する。"""
    resized = resize_image(decode_rgb_bytes(raw), spec)
    buffer = io.BytesIO()
    resized.save(
        buffer,
        format="JPEG",
        quality=spec.jpeg_quality,
        subsampling=spec.subsampling,
        optimize=False,
    )
    return buffer.getvalue()
