"""#065 検証済み tar シャードから症例スライス列を読み込む PyTorch Dataset。"""

from __future__ import annotations

import io
import random
import tarfile
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
import pandas as pd
import torch
from ct_prep import sample_slice_indices
from inputs import TARGET_COLUMNS
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

InputMode = Literal["2d", "2.5d"]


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


def stack_slices_to_3ch(
    gray_volume: np.ndarray,
    *,
    seq_len: int,
    input_mode: InputMode,
) -> np.ndarray:
    """グレースケール体積 `(K, H, W)` から `(seq_len, 3, H, W)` float32 [0, 1] を生成する。

    - `input_mode == "2d"`: 各選択スライス `t` を `(s_t, s_t, s_t)` に 3ch 複製。
    - `input_mode == "2.5d"`: 各選択スライス `t` に対し、疎サンプリング済みキャッシュ（全 64 枚、
      元 DICOM 中央値 314 枚に対して約 5 枚間隔）上の隣接 3 スライス
      `(s_{max(0, t-1)}, s_t, s_{min(K-1, t+1)})` を 3ch に積む。元 DICOM の物理連続 3 断面ではなく、
      疎サンプリングされた近傍断面から空間的文脈を補う条件である。
    """
    if gray_volume.ndim != 3 or gray_volume.shape[0] <= 0:
        raise ValueError(f"3D グレースケール配列 (K, H, W) が必要です: {gray_volume.shape}")
    if input_mode not in ("2d", "2.5d"):
        raise ValueError(f"未対応の input_mode です: {input_mode!r}")

    total_k, h, w = gray_volume.shape
    centers = sample_slice_indices(total_k, seq_len)
    out = np.empty((seq_len, 3, h, w), dtype=np.float32)
    scale = np.float32(1.0 / 255.0)
    for i, c in enumerate(centers):
        if input_mode == "2d":
            sl = gray_volume[c].astype(np.float32) * scale
            out[i, 0] = sl
            out[i, 1] = sl
            out[i, 2] = sl
        else:
            prev_i = max(0, c - 1)
            next_i = min(total_k - 1, c + 1)
            out[i, 0] = gray_volume[prev_i].astype(np.float32) * scale
            out[i, 1] = gray_volume[c].astype(np.float32) * scale
            out[i, 2] = gray_volume[next_i].astype(np.float32) * scale
    return out


def apply_study_consistent_augmentation(tensor: torch.Tensor) -> torch.Tensor:
    """症例内の全スライス `(S, 3, H, W)` に同一の空間データ拡張を適用する。"""
    if random.random() < 0.5:
        tensor = torch.flip(tensor, dims=[3])  # 左右反転（全スライス共通）
    angle = random.uniform(-10.0, 10.0)
    max_shift = max(1, round(tensor.shape[-1] * 0.05))
    tx = random.randint(-max_shift, max_shift)
    ty = random.randint(-max_shift, max_shift)
    scale = random.uniform(0.92, 1.08)
    # (S, 3, H, W) に対してバッチ次元ごとに同一アフィン変換を一括適用
    return TF.affine(
        tensor,
        angle=angle,
        translate=[tx, ty],
        scale=scale,
        shear=[0.0, 0.0],
        interpolation=TF.InterpolationMode.BILINEAR,
        fill=[0.0],
    )


class StudySliceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """検証済み tar シャードから症例ごとのスライス列 `(S, 3, H, W)` と 8 ラベルを返す Dataset。"""

    def __init__(
        self,
        df: pd.DataFrame,
        shard_paths: list[Path],
        offset_index: dict[str, tuple[int, int, int]],
        *,
        cached_num_slices: int = 64,
        seq_len: int = 32,
        input_mode: InputMode = "2d",
        is_train: bool,
        has_label: bool = True,
    ) -> None:
        self.study_ids = df["StudyInstanceUID"].astype(str).tolist()
        self.cached_num_slices = cached_num_slices
        self.seq_len = seq_len
        self.input_mode = input_mode
        self.is_train = is_train
        self.has_label = has_label
        self.shard_paths = shard_paths

        # 必要なスライス番号のみ最小読み出し（2d なら seq_len 枚、2.5d なら近傍含む一意集合）
        centers = sample_slice_indices(cached_num_slices, seq_len)
        needed: set[int] = set()
        for c in centers:
            if input_mode == "2d":
                needed.add(c)
            else:
                needed.add(max(0, c - 1))
                needed.add(c)
                needed.add(min(cached_num_slices - 1, c + 1))
        self._needed_indices = sorted(needed)
        self._centers = centers

        self._study_locs: list[dict[int, tuple[int, int, int]]] = []
        for sid in self.study_ids:
            locs: dict[int, tuple[int, int, int]] = {}
            for idx in self._needed_indices:
                key = f"{sid}/{idx:03d}.jpg"
                if key not in offset_index:
                    raise KeyError(f"シャード索引にスライスが存在しません: {key!r}")
                locs[idx] = offset_index[key]
            self._study_locs.append(locs)

        self.labels = (
            df[list(TARGET_COLUMNS)].to_numpy(dtype=np.float32)
            if has_label
            else np.zeros((len(df), len(TARGET_COLUMNS)), dtype=np.float32)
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
        return len(self.study_ids)

    def _read_slice_u8(self, loc: tuple[int, int, int], key_label: str) -> np.ndarray:
        shard_idx, offset, size = loc
        handle = self._get_handle(shard_idx)
        handle.seek(offset)
        raw = handle.read(size)
        if len(raw) != size:
            raise OSError(f"シャード読み出しサイズ不一致: {key_label}")
        with Image.open(io.BytesIO(raw)) as img:
            gray = img.convert("L")
            return np.asarray(gray, dtype=np.uint8)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        locs = self._study_locs[idx]
        sid = self.study_ids[idx]
        decoded: dict[int, np.ndarray] = {
            s_idx: self._read_slice_u8(locs[s_idx], f"{sid}/{s_idx:03d}.jpg")
            for s_idx in self._needed_indices
        }
        sample_arr = next(iter(decoded.values()))
        h, w = sample_arr.shape
        out = np.empty((self.seq_len, 3, h, w), dtype=np.float32)
        scale = np.float32(1.0 / 255.0)
        for i, c in enumerate(self._centers):
            if self.input_mode == "2d":
                sl = decoded[c].astype(np.float32) * scale
                out[i, 0] = sl
                out[i, 1] = sl
                out[i, 2] = sl
            else:
                p_i = max(0, c - 1)
                n_i = min(self.cached_num_slices - 1, c + 1)
                out[i, 0] = decoded[p_i].astype(np.float32) * scale
                out[i, 1] = decoded[c].astype(np.float32) * scale
                out[i, 2] = decoded[n_i].astype(np.float32) * scale

        tensor = torch.from_numpy(out)
        if self.is_train:
            tensor = apply_study_consistent_augmentation(tensor)
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        target = torch.from_numpy(self.labels[idx].copy())
        return tensor, target
