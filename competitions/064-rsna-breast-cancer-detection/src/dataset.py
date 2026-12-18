"""#064 検証済み tar シャードからランダムアクセスする PyTorch Dataset。"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(*, is_train: bool) -> transforms.Compose:
    """512px（または指定サイズ）縮小済み RGB 画像向けの決定論的変換。"""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.92, 1.08)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_tar_offset_index(
    files_dir: Path, num_shards: int
) -> tuple[list[Path], dict[str, tuple[int, int, int]]]:
    """全シャードの tar ヘッダを 1 回走査し `key -> (shard_idx, offset_data, size)` を構築する。"""
    shard_paths = [files_dir / f"shard_{i:03d}.tar" for i in range(num_shards)]
    index: dict[str, tuple[int, int, int]] = {}
    for s_idx, path in enumerate(shard_paths):
        with tarfile.open(path, mode="r") as tf:
            for member in tf:
                if not member.isreg():
                    raise ValueError(f"通常ファイル以外のメンバーが検出されました: {member.name!r}")
                index[member.name] = (s_idx, int(member.offset_data), int(member.size))
    return shard_paths, index


class ShardImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """検証済み `files_dir` の tar シャードから `seek/read` で画像を読む Dataset。"""

    def __init__(
        self,
        df: pd.DataFrame,
        shard_paths: list[Path],
        offset_index: dict[str, tuple[int, int, int]],
        *,
        is_train: bool,
        has_label: bool = True,
    ) -> None:
        self.keys = [
            f"{pid}_{iid}.jpg"
            for pid, iid in zip(df["patient_id"].tolist(), df["image_id"].tolist(), strict=True)
        ]
        missing = [k for k in self.keys if k not in offset_index]
        if missing:
            raise KeyError(
                f"シャード索引に画像キーが存在しません: {len(missing)} 件 (例: {missing[:3]})"
            )
        self.locs = [offset_index[k] for k in self.keys]
        self.shard_paths = shard_paths
        self.transform = build_transforms(is_train=is_train)
        self.has_label = has_label
        self.labels = (
            df["cancer"].to_numpy(dtype=np.float32)
            if has_label
            else np.zeros(len(df), dtype=np.float32)
        )
        self._handles: dict[int, BinaryIO] = {}

    def _get_handle(self, shard_idx: int) -> BinaryIO:
        handle = self._handles.get(shard_idx)
        if handle is None:
            handle = self.shard_paths[shard_idx].open("rb")
            self._handles[shard_idx] = handle
        return handle

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        shard_idx, offset, size = self.locs[idx]
        handle = self._get_handle(shard_idx)
        handle.seek(offset)
        raw = handle.read(size)
        if len(raw) != size:
            raise OSError(f"シャード読み出しサイズ不一致: key={self.keys[idx]}")
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            tensor = cast(torch.Tensor, self.transform(rgb))
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)
