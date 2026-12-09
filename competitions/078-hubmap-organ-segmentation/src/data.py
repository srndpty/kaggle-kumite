"""#078 HuBMAP + HPA の正本検証・DerivedAssetStore キャッシュ契約・Dataset・提出入出力。"""

from __future__ import annotations

import json
import platform
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from metric import decode_mask_rle, encode_mask_rle
from PIL import Image
from split import DatasetSplit, build_donor_group_splits
from torch.utils.data import Dataset

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    TableSchema,
    canonical_sha256,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

Image.MAX_IMAGE_PIXELS = None

COMPETITION_DIR = Path(__file__).resolve().parents[1]
RAW_CSV_FILES: tuple[str, ...] = ("train.csv", "test.csv", "sample_submission.csv")
EVAL_SIZE_DEFAULT = 512
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class CacheConfig:
    """DerivedAssetStore に封入する派生キャッシュ生成設定。"""

    name: str = "hubmap_cache_512_v1"
    image_size: int = 512
    eval_size: int = EVAL_SIZE_DEFAULT

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "image_size": self.image_size,
            "eval_size": self.eval_size,
        }


@dataclass(frozen=True)
class HubmapDatasetBundle:
    """検証済み正本と派生キャッシュから読み込んだデータ一式。"""

    raw_hashes: dict[str, str]
    data_hash: str
    cache_files_dir: Path
    cache_receipt: dict[str, object]
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    split: DatasetSplit
    train_images: np.ndarray  # (N_all, S, S, 3) uint8
    train_masks: np.ndarray  # (N_all, S, S) uint8 {0, 1}
    eval_masks: np.ndarray  # (N_all, E, E) uint8 {0, 1}
    test_images: np.ndarray  # (N_test, S, S, 3) uint8
    image_size: int
    eval_size: int


def compute_raw_input_hashes(data_dir: Path) -> dict[str, str]:
    """公式 CSV と全学習・テスト TIFF 画像の SHA-256 マニフェストを計算する。"""
    hashes: dict[str, str] = {}
    for filename in RAW_CSV_FILES:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"必須データファイルが見つかりません: {path}")
        hashes[filename] = file_sha256(path)

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    for img_id in train_df["id"].tolist():
        rel = f"train_images/{int(img_id)}.tiff"
        path = data_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"学習画像が見つかりません: {path}")
        hashes[rel] = file_sha256(path)

    for img_id in test_df["id"].tolist():
        rel = f"test_images/{int(img_id)}.tiff"
        path = data_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"テスト画像が見つかりません: {path}")
        hashes[rel] = file_sha256(path)

    return hashes


def compute_data_hash(raw_hashes: dict[str, str]) -> str:
    """正本入力マニフェスト全体の決定的な SHA-256 を返す。"""
    return canonical_sha256(dict(sorted(raw_hashes.items())))


def _resize_rgb_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        resized = rgb.resize((size, size), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.uint8)
    if arr.shape != (size, size, 3):
        raise ValueError(f"リサイズ後の画像形状が不正です: {arr.shape}")
    return arr


def _resize_binary_mask(mask: np.ndarray, size: int) -> np.ndarray:
    pil = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    resized = pil.resize((size, size), resample=Image.Resampling.BILINEAR)
    arr = (np.asarray(resized, dtype=np.uint8) >= 128).astype(np.uint8)
    if arr.shape != (size, size):
        raise ValueError(f"リサイズ後のマスク形状が不正です: {arr.shape}")
    return arr


def build_cache_contract(
    comp_dir: Path,
    raw_hashes: dict[str, str],
    config: CacheConfig,
    *,
    n_train: int,
    n_test: int,
) -> DerivedAssetContract:
    """DerivedAssetStore に渡す生成契約と出力スキーマ契約を構築する。"""
    s = int(config.image_size)
    e = int(config.eval_size)
    data_hash = compute_data_hash(raw_hashes)
    generator = SourceSpec(
        root=comp_dir,
        files=("src/data.py", "src/metric.py", "src/split.py"),
        settings={
            "cache_config": config.to_dict(),
            "data_hash": data_hash,
            "n_train": n_train,
            "n_test": n_test,
        },
        import_roots=("src",),
    )
    output_contract = ArtifactContract(
        rules={
            "train_images.npy": ArraySchema(
                shape=(n_train, s, s, 3), dtype="uint8", min_value=0, max_value=255
            ),
            "train_masks.npy": ArraySchema(
                shape=(n_train, s, s), dtype="uint8", min_value=0, max_value=1
            ),
            "eval_masks.npy": ArraySchema(
                shape=(n_train, e, e), dtype="uint8", min_value=0, max_value=1
            ),
            "test_images.npy": ArraySchema(
                shape=(n_test, s, s, 3), dtype="uint8", min_value=0, max_value=255
            ),
            "meta.json": JsonSchema(
                required_keys=(
                    "data_hash",
                    "image_size",
                    "eval_size",
                    "n_train",
                    "n_test",
                    "train_ids",
                    "test_ids",
                )
            ),
        },
        allow_extra=False,
    )
    runtime = {
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    return DerivedAssetContract(
        name=config.name,
        schema_version=1,
        input_hashes=raw_hashes,
        upstream_assets=(),
        generator=generator,
        runtime=runtime,
        output_contract=output_contract,
    )


def load_or_build_dataset(
    comp_dir: Path,
    config: CacheConfig,
    *,
    n_folds: int = 5,
    seed: int = 42,
    split_version: str = "donor-group-holdout20-cv5-v1",
    recorder: CheckRecorder | None = None,
) -> HubmapDatasetBundle:
    """正本ハッシュを検証し、DerivedAssetStore 経由でキャッシュを生成・再利用して読み込む。"""
    data_dir = comp_dir / "data"
    raw_hashes = compute_raw_input_hashes(data_dir)
    data_hash = compute_data_hash(raw_hashes)

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    n_train = len(train_df)
    n_test = len(test_df)

    split = build_donor_group_splits(
        train_df, n_folds=n_folds, seed=seed, split_version=split_version
    )

    cache_dir = comp_dir / "outputs" / "derived_cache" / config.name
    cache_store = DerivedAssetStore(lock_timeout_sec=0.0)
    contract = build_cache_contract(comp_dir, raw_hashes, config, n_train=n_train, n_test=n_test)

    def _build(stage_dir: Path) -> None:
        s = int(config.image_size)
        e = int(config.eval_size)
        train_imgs = np.empty((n_train, s, s, 3), dtype=np.uint8)
        train_msks = np.empty((n_train, s, s), dtype=np.uint8)
        eval_msks = np.empty((n_train, e, e), dtype=np.uint8)

        for idx, (img_id, h, w, rle_val) in enumerate(
            zip(
                train_df["id"].astype(int).tolist(),
                train_df["img_height"].astype(int).tolist(),
                train_df["img_width"].astype(int).tolist(),
                train_df["rle"].tolist(),
                strict=True,
            )
        ):
            img_path = data_dir / "train_images" / f"{img_id}.tiff"
            train_imgs[idx] = _resize_rgb_image(img_path, s)
            rle_str = "" if pd.isna(rle_val) else str(rle_val)
            full_mask = decode_mask_rle(rle_str, (h, w))
            train_msks[idx] = _resize_binary_mask(full_mask, s)
            if e == s:
                eval_msks[idx] = train_msks[idx]
            else:
                eval_msks[idx] = _resize_binary_mask(full_mask, e)

        test_imgs = np.empty((n_test, s, s, 3), dtype=np.uint8)
        for idx, img_id in enumerate(test_df["id"].astype(int).tolist()):
            img_path = data_dir / "test_images" / f"{img_id}.tiff"
            test_imgs[idx] = _resize_rgb_image(img_path, s)

        np.save(stage_dir / "train_images.npy", train_imgs)
        np.save(stage_dir / "train_masks.npy", train_msks)
        np.save(stage_dir / "eval_masks.npy", eval_msks)
        np.save(stage_dir / "test_images.npy", test_imgs)
        meta: dict[str, Any] = {
            "data_hash": data_hash,
            "image_size": s,
            "eval_size": e,
            "n_train": n_train,
            "n_test": n_test,
            "train_ids": [int(x) for x in train_df["id"].tolist()],
            "test_ids": [int(x) for x in test_df["id"].tolist()],
        }
        (stage_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )

    files_dir, receipt = cache_store.get_or_compute(
        cache_dir, contract, upstream_roots={}, compute=_build, recorder=recorder
    )

    train_images = np.load(files_dir / "train_images.npy")
    train_masks = np.load(files_dir / "train_masks.npy")
    eval_masks = np.load(files_dir / "eval_masks.npy")
    test_images = np.load(files_dir / "test_images.npy")

    return HubmapDatasetBundle(
        raw_hashes=raw_hashes,
        data_hash=data_hash,
        cache_files_dir=files_dir,
        cache_receipt=receipt,
        train_df=train_df,
        test_df=test_df,
        split=split,
        train_images=train_images,
        train_masks=train_masks,
        eval_masks=eval_masks,
        test_images=test_images,
        image_size=int(config.image_size),
        eval_size=int(config.eval_size),
    )


def _apply_stain_color_aug(img_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """病理組織の染色差・露光差を模擬する決定論的な色空間拡張（[0, 1] float32 画像）。"""
    out = img_f.copy()
    # 1. チャネルごとのゲイン/バイアス（染色強度の揺らぎ）
    if rng.random() < 0.8:
        gains = rng.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
        biases = rng.uniform(-0.08, 0.08, size=(1, 1, 3)).astype(np.float32)
        out = out * gains + biases
    # 2. コントラスト・ガンマ変動
    if rng.random() < 0.5:
        mean_val = out.mean(axis=(0, 1), keepdims=True)
        contrast = float(rng.uniform(0.80, 1.25))
        out = (out - mean_val) * contrast + mean_val
    # 3. 彩度変動（グレースケール方向への補間）
    if rng.random() < 0.4:
        gray = 0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
        sat = float(rng.uniform(0.65, 1.35))
        out = gray + (out - gray) * sat
    return np.clip(out, 0.0, 1.0)


class SegmentationDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """キャッシュ済み画像・マスク配列から学習/検証用テンソルを生成する Dataset。"""

    def __init__(
        self,
        images: np.ndarray,
        masks: np.ndarray | None,
        *,
        augment: bool = False,
        stain_aug: bool = False,
        seed: int = 42,
    ) -> None:
        self.images = images
        self.masks = masks
        self.augment = augment
        self.stain_aug = stain_aug
        self.base_seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].astype(np.float32) / 255.0
        mask = (
            self.masks[idx].astype(np.float32)
            if self.masks is not None
            else np.zeros(img.shape[:2], dtype=np.float32)
        )

        if self.augment:
            rng = np.random.default_rng(self.base_seed + self._epoch * 100_003 + idx)
            # D4 幾何拡張（90度回転 + 左右/上下反転）
            k = int(rng.integers(0, 4))
            if k:
                img = np.rot90(img, k).copy()
                mask = np.rot90(mask, k).copy()
            if rng.random() < 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
            if rng.random() < 0.5:
                img = np.flipud(img).copy()
                mask = np.flipud(mask).copy()
            if self.stain_aug:
                img = _apply_stain_color_aug(img, rng)

        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask[None, :, :]))
        return img_t, mask_t


def submission_table_schema(n_rows: int) -> TableSchema:
    """提出 CSV のスキーマ契約（id, rle）。"""
    return TableSchema(
        columns=("id", "rle"),
        id_column="id",
        unique_id=True,
        expected_rows=n_rows,
        non_null_columns=("id",),
    )


def write_submission_csv(
    path: Path,
    test_df: pd.DataFrame,
    test_probs: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, object]:
    """テスト確率マップを各テスト画像の元解像度へ戻し、RLE 提出 CSV を書き出す。"""
    n = len(test_df)
    if test_probs.shape[0] != n or thresholds.shape != (n,):
        raise ValueError("test_probs / thresholds の件数が test_df と一致しません")
    if not np.all(np.isfinite(test_probs)):
        raise ValueError("test_probs に NaN/Inf が含まれています")
    thr_arr = np.asarray(thresholds, dtype=np.float32)
    if not np.all(np.isfinite(thr_arr)):
        raise ValueError("thresholds に NaN/Inf が含まれています")
    if np.any((thr_arr < 0.0) | (thr_arr > 1.0)):
        raise ValueError("thresholds に範囲外 [0, 1] の値が含まれています")

    rows: list[dict[str, object]] = []
    fg_pixels: list[int] = []
    for idx, (img_id, h, w) in enumerate(
        zip(
            test_df["id"].astype(int).tolist(),
            test_df["img_height"].astype(int).tolist(),
            test_df["img_width"].astype(int).tolist(),
            strict=True,
        )
    ):
        prob_map = np.clip(test_probs[idx], 0.0, 1.0).astype(np.float32)
        pil_prob = Image.fromarray(prob_map)
        resized = pil_prob.resize((w, h), resample=Image.Resampling.BILINEAR)
        prob_orig = np.asarray(resized, dtype=np.float32)
        mask_orig = prob_orig >= float(thresholds[idx])
        rle = encode_mask_rle(mask_orig)
        rows.append({"id": img_id, "rle": rle})
        fg_pixels.append(int(mask_orig.sum()))

    sub_df = pd.DataFrame(rows, columns=["id", "rle"])
    sub_df.to_csv(path, index=False)
    return {
        "n_rows": n,
        "test_ids": [int(x) for x in test_df["id"].tolist()],
        "fg_pixels": fg_pixels,
    }


_INT_ID_RE = re.compile(r"^-?\d+$")


def validate_submission_csv(path: Path, test_df: pd.DataFrame) -> None:
    """提出 CSV の列・厳密整数 ID・順序・RLE パース可能性を読み取り専用で厳密検証する。"""
    sub_df = pd.read_csv(path, dtype={"id": str, "rle": str}, keep_default_na=False)
    if list(sub_df.columns) != ["id", "rle"]:
        raise ValueError(f"提出 CSV の列が不正です: {list(sub_df.columns)}")
    if len(sub_df) != len(test_df):
        raise ValueError(f"提出 CSV の行数が不正です: {len(sub_df)} != {len(test_df)}")
    parsed_ids: list[int] = []
    for raw_id in sub_df["id"].tolist():
        s = str(raw_id).strip()
        if _INT_ID_RE.fullmatch(s) is None:
            raise ValueError(f"提出 CSV の id が厳密な整数ではありません: {raw_id!r}")
        parsed_ids.append(int(s))
    if not np.array_equal(
        np.asarray(parsed_ids, dtype=np.int64), test_df["id"].astype(np.int64).to_numpy()
    ):
        raise ValueError("提出 CSV の id 列が test.csv と一致しません")
    for rle_val, h, w in zip(
        sub_df["rle"].tolist(),
        test_df["img_height"].astype(int).tolist(),
        test_df["img_width"].astype(int).tolist(),
        strict=True,
    ):
        rle_str = str(rle_val)
        if rle_str.strip():
            decode_mask_rle(rle_str, (h, w))
