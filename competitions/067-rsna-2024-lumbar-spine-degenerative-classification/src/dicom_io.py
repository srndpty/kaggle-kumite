"""DICOM シリーズの読み込み、スライス順の固定、画素の正規化、患者座標系との変換。

学習用キャッシュと Kaggle 推論で同じ関数を使う。

スライス順の規則: Sagittal は ImagePositionPatient の x（患者の右→左）、Axial は z（尾側→頭側）の昇順。
同じ位置は InstanceNumber の昇順。Axial T2 は 1 シリーズに向きの異なる複数スタックを含むので、
向き・位置・画素間隔はスライスごとに保持する。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
import torch
import torch.nn.functional as F

SIZE = 384
KINDS = ("Sagittal T2/STIR", "Sagittal T1", "Axial T2")
# geometry 配列の列: instance, ipp(3), row_dir(3), col_dir(3), row_spacing, col_spacing, rows, cols
GEOMETRY_COLUMNS = 14


@dataclass(frozen=True)
class Series:
    pixels: np.ndarray  # (n, SIZE, SIZE) uint8
    geometry: np.ndarray  # (n, GEOMETRY_COLUMNS) float64


def header_row(dataset: pydicom.Dataset) -> np.ndarray:
    spacing = [float(v) for v in dataset.PixelSpacing]
    return np.array(
        [
            float(dataset.InstanceNumber),
            *[float(v) for v in dataset.ImagePositionPatient],
            *[float(v) for v in dataset.ImageOrientationPatient],
            spacing[0],
            spacing[1],
            float(dataset.Rows),
            float(dataset.Columns),
        ]
    )


def slice_order(kind: str, geometry: np.ndarray) -> np.ndarray:
    axis = 3 if kind == "Axial T2" else 1
    return np.lexsort((geometry[:, 0], geometry[:, axis]))


def _resize(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(image.astype(np.float32))[None, None]
    return F.interpolate(tensor, size=(SIZE, SIZE), mode="bilinear", antialias=True)[0, 0]


def read_series(directory: Path, kind: str) -> Series:
    files = sorted(directory.glob("*.dcm"))
    if not files:
        raise ValueError(f"DICOM がありません: {directory}")
    datasets = [pydicom.dcmread(path) for path in files]
    geometry = np.stack([header_row(dataset) for dataset in datasets])
    if len(set(geometry[:, 0].tolist())) != len(files):
        raise ValueError(f"InstanceNumber が重複しています: {directory}")
    order = slice_order(kind, geometry)
    resized = torch.stack([_resize(datasets[i].pixel_array) for i in order])
    low, high = torch.quantile(
        resized.flatten()[:: max(1, resized.numel() // 2_000_000)], torch.tensor([0.01, 0.99])
    )
    scaled = ((resized - low) / max(float(high - low), 1e-6)).clamp(0, 1) * 255
    return Series(scaled.round().to(torch.uint8).numpy(), geometry[order])


def to_world(geometry: np.ndarray, index: int, x: float, y: float) -> np.ndarray:
    """スライス `index` の元画素座標 (x=列, y=行) を患者座標 (mm) に変換する。"""
    row = geometry[index]
    position, row_dir, col_dir = row[1:4], row[4:7], row[7:10]
    row_spacing, col_spacing = row[10], row[11]
    return position + x * col_spacing * row_dir + y * row_spacing * col_dir


def project(geometry: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """各スライス平面への (符号なし距離 mm, 元画素の x, y)。"""
    position, row_dir, col_dir = geometry[:, 1:4], geometry[:, 4:7], geometry[:, 7:10]
    offset = point[None, :] - position
    normal = np.cross(row_dir, col_dir)
    distance = np.abs((offset * normal).sum(axis=1))
    x = (offset * row_dir).sum(axis=1) / geometry[:, 11]
    y = (offset * col_dir).sum(axis=1) / geometry[:, 10]
    return distance, x, y


def to_cache_xy(geometry: np.ndarray, index: int, x: float, y: float) -> tuple[float, float]:
    """元画素座標を SIZE×SIZE に縮尺した座標へ（画素中心の対応は線形近似）。"""
    rows, cols = geometry[index, 12], geometry[index, 13]
    return x * SIZE / cols, y * SIZE / rows


def from_cache_xy(geometry: np.ndarray, index: int, x: float, y: float) -> tuple[float, float]:
    rows, cols = geometry[index, 12], geometry[index, 13]
    return x * cols / SIZE, y * rows / SIZE
