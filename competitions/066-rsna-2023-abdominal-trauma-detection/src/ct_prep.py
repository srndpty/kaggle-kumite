"""#066 の CT 前処理仕様。ローカル学習・Kaggle 前処理・Kaggle 推論で共有する。

#065 との違いは 2 点。

1. **ウィンドウが腹部軟部組織**（center 50 / width 400）。#065 は頸椎なので骨ウィンドウ
   （center 500 / width 2000）だった。実質臓器の損傷・出血は軟部組織の濃度差で見るので、
   骨ウィンドウでは実質のコントラストが潰れる。
2. **単位が系列**。#066 は患者の 49.7%（1,564 人）が 2 系列持つので、症例単位ではなく
   系列単位で縮小し、患者単位の予測は後段で集約する。

決定論的な並び順・サンプリング・ウィンドウ適用は `kumite.ct_volume` を使う。
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydicom import dcmread

from kumite.ct_volume import (
    apply_ct_window_to_u8,
    count_duplicate_z,
    encode_gray_jpeg,
    file_order_relation,
    sample_slice_indices,
    sort_series_slices,
)
from kumite.image_prep import ImagePrepSpec

CT_PREP_SPEC_VERSION = 1

# 腹部軟部組織ウィンドウ。実質臓器の損傷・活動性出血はこの範囲の濃度差で見る。
ABDOMEN_WINDOW_CENTER = 50.0
ABDOMEN_WINDOW_WIDTH = 400.0


@dataclass(frozen=True)
class CtPrepSpec:
    """CT 系列から決定論的に K スライスの縮小 JPEG を作る仕様。"""

    num_slices: int = 48
    window_center: float = ABDOMEN_WINDOW_CENTER
    window_width: float = ABDOMEN_WINDOW_WIDTH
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
        """全仕様項目を反映した決定論的キャッシュ ID。仕様が変われば別キャッシュになる。"""
        payload = {"version": CT_PREP_SPEC_VERSION, **self.to_dict()}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:10]
        return f"rsna066_k{self.num_slices}_s{self.image.size}_{digest}"

    def to_dict(self) -> dict[str, object]:
        return {
            "num_slices": self.num_slices,
            "window_center": self.window_center,
            "window_width": self.window_width,
            "image": self.image.to_dict(),
        }


def read_slice_z(path: Path) -> float:
    """ヘッダだけから `ImagePositionPatient[2]` を有限 float で取得する（欠損・非有限は拒否）。"""
    dataset = dcmread(str(path), stop_before_pixels=True)
    ipp = getattr(dataset, "ImagePositionPatient", None)
    if ipp is None or len(ipp) < 3:
        raise ValueError(f"ImagePositionPatient が欠損しています: {path}")
    z_val = float(ipp[2])
    if not math.isfinite(z_val):
        raise ValueError(f"ImagePositionPatient[2] が非有限です: {path} ({z_val!r})")
    return z_val


def prepare_series(series_dir: Path, spec: CtPrepSpec) -> tuple[list[bytes], dict[str, Any]]:
    """1 系列を、K 枚の JPEG とメタデータに変換する。

    メタデータには、並び順の検査に必要な実測値（Z 座標・ファイル番号の関係・重複 Z）を残す。
    推論経路でも同じ値を出して突き合わせられるようにするため。
    """
    headers = sort_series_slices(series_dir, read_slice_z)
    z_positions = [z for _, _, z in headers]
    file_numbers = [number for _, number, _ in headers]

    indices = sample_slice_indices(len(headers), spec.num_slices)
    jpegs: list[bytes] = []
    for index in indices:
        path, _, _ = headers[index]
        dataset = dcmread(str(path))
        pixels = dataset.pixel_array
        windowed = apply_ct_window_to_u8(
            pixels,
            rescale_slope=float(getattr(dataset, "RescaleSlope", 1.0)),
            rescale_intercept=float(getattr(dataset, "RescaleIntercept", 0.0)),
            window_center=spec.window_center,
            window_width=spec.window_width,
            photometric_interpretation=str(
                getattr(dataset, "PhotometricInterpretation", "MONOCHROME2")
            ),
        )
        jpegs.append(encode_gray_jpeg(windowed, spec.image))

    meta: dict[str, Any] = {
        "spec_version": CT_PREP_SPEC_VERSION,
        "cache_id": spec.cache_id(),
        "total_slices": len(headers),
        "sampled_indices": indices,
        "z_first": z_positions[0],
        "z_last": z_positions[-1],
        "z_span": z_positions[0] - z_positions[-1],
        "duplicate_z": count_duplicate_z(z_positions),
        "file_order_relation": file_order_relation(file_numbers),
        "file_number_first": file_numbers[0],
        "file_number_last": file_numbers[-1],
    }
    return jpegs, meta
