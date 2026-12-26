"""縮小済みシャードから系列を読み出す Dataset。

患者の 49.7% が 2 系列を持つので、**学習の単位は系列、予測の単位は患者**になる。
系列から患者へ集約するのは `src/experiment.py`（推論側）で、ここでは系列を 1 件として返す。

ラベルは患者単位にしか無いので、同じ患者の全系列へ同じラベルを付ける。
これは「どちらの系列にも損傷が写っている」という仮定ではなく、
**系列ごとの予測を患者単位で集約してから採点する**という設計の一部である。
"""

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from targets import target_columns
from torch.utils.data import Dataset

from kumite.kaggle_assets import shard_index

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class SeriesRef:
    """1 系列を指す参照。tar 内の位置は索引から引く。"""

    patient_id: str
    series_id: str
    fold: int


def build_series_refs(
    labels: pd.DataFrame, series: pd.DataFrame, fold_ids: np.ndarray
) -> list[SeriesRef]:
    """患者の fold を、その患者の全系列へ配る。"""
    fold_by_patient = {
        str(pid): int(fold)
        for pid, fold in zip(labels["patient_id"].to_numpy(), fold_ids, strict=True)
    }
    refs: list[SeriesRef] = []
    patient_column = series["patient_id"].to_numpy()
    series_column = series["series_id"].to_numpy()
    for patient_value, series_value in zip(patient_column, series_column, strict=True):
        patient = str(patient_value)
        if patient not in fold_by_patient:
            raise ValueError(f"系列の患者が患者表にありません: {patient}")
        refs.append(
            SeriesRef(
                patient_id=patient,
                series_id=str(series_value),
                fold=fold_by_patient[patient],
            )
        )
    if not refs:
        raise ValueError("系列が 1 件もありません")
    return refs


class TarSeriesReader:
    """tar シャードから、系列の K スライスを読み出す。

    tar は学習中ずっと開いたままにする（1 スライスごとに開き直すと桁違いに遅い）。
    worker ごとに別のハンドルを持つ必要があるので、最初のアクセス時に開く。
    """

    def __init__(self, files_dir: Path, num_shards: int) -> None:
        self.files_dir = files_dir
        self.num_shards = num_shards
        self._handles: dict[int, tarfile.TarFile] = {}

    def shard_of(self, series_id: str) -> int:
        """系列 ID からシャード番号を決める。前処理側と同じ `kumite.kaggle_assets` の規則を使う。"""
        return shard_index(series_id, self.num_shards)

    def _handle(self, shard: int) -> tarfile.TarFile:
        if shard not in self._handles:
            path = self.files_dir / f"shard_{shard:03d}.tar"
            if not path.is_file():
                raise FileNotFoundError(f"シャードがありません: {path}")
            # 学習中は開いたままにする（1 スライスごとに開き直すと桁違いに遅い）。
            # 閉じるのは close()。with は使えない。
            self._handles[shard] = tarfile.open(path, mode="r")  # noqa: SIM115
        return self._handles[shard]

    def read_member(self, series_id: str, name: str) -> bytes:
        handle = self._handle(self.shard_of(series_id))
        member = handle.extractfile(f"{series_id}/{name}")
        if member is None:
            raise FileNotFoundError(f"シャードに {series_id}/{name} がありません")
        return member.read()

    def read_meta(self, series_id: str) -> dict[str, Any]:
        raw = json.loads(self.read_member(series_id, "meta.json"))
        if not isinstance(raw, dict):
            raise ValueError(f"meta.json が辞書ではありません: {series_id}")
        return {str(key): value for key, value in raw.items()}

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


def decode_slices(raw_jpegs: list[bytes], size: int) -> np.ndarray:
    """JPEG 群を (slices, H, W) の uint8 配列にする。"""
    frames = []
    for raw in raw_jpegs:
        image = Image.open(io.BytesIO(raw))
        if image.mode != "L":
            image = image.convert("L")
        array = np.asarray(image, dtype=np.uint8)
        if array.shape != (size, size):
            raise ValueError(f"スライスの形状が仕様と違います: {array.shape} != {(size, size)}")
        frames.append(array)
    return np.stack(frames, axis=0)


def to_model_input(slices_u8: np.ndarray) -> torch.Tensor:
    """(slices, H, W) uint8 → (slices, 3, H, W) float32 を ImageNet 統計で正規化する。

    グレースケールを 3 チャンネルへ複製する（ImageNet 事前学習の重みをそのまま使うため）。
    """
    if slices_u8.ndim != 3 or slices_u8.dtype != np.uint8:
        raise ValueError(f"(slices, H, W) uint8 が必要です: {slices_u8.shape} {slices_u8.dtype}")
    tensor = torch.from_numpy(slices_u8).float().div_(255.0)
    tensor = tensor.unsqueeze(1).repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (tensor - mean) / std


class SeriesDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    """1 件 = 1 系列。`(images, targets, index)` を返す。"""

    def __init__(
        self,
        refs: list[SeriesRef],
        labels: pd.DataFrame,
        reader: TarSeriesReader,
        *,
        num_slices: int,
        image_size: int,
    ) -> None:
        self.refs = refs
        self.reader = reader
        self.num_slices = num_slices
        self.image_size = image_size
        self.targets_by_patient = {
            str(pid): row
            for pid, row in zip(
                labels["patient_id"].to_numpy(),
                labels[list(target_columns())].to_numpy(dtype=np.float32),
                strict=True,
            )
        }

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        ref = self.refs[index]
        raw = [
            self.reader.read_member(ref.series_id, f"{i:03d}.jpg") for i in range(self.num_slices)
        ]
        slices = decode_slices(raw, self.image_size)
        images = to_model_input(slices)
        targets = torch.from_numpy(self.targets_by_patient[ref.patient_id].copy())
        return images, targets, index
