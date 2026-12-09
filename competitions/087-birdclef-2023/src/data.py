"""#087 BirdCLEF 2023 の正本入力監査・log-mel 変換・DerivedAssetStore キャッシュ管理。"""

from __future__ import annotations

import ast
import csv
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from numpy.typing import NDArray
from split import build_author_group_splits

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
from kumite.crossfit import split_roles
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import SourceSpec

RAW_CSV_FILES: tuple[str, ...] = (
    "train_metadata.csv",
    "sample_submission.csv",
)

EAST_AFRICA_LAT_MIN = -12.0
EAST_AFRICA_LAT_MAX = 12.0
EAST_AFRICA_LON_MIN = 28.0
EAST_AFRICA_LON_MAX = 45.0


@dataclass(frozen=True)
class CacheConfig:
    sample_rate: int = 32000
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 640
    fmin: float = 50.0
    fmax: float = 14000.0
    cache_seconds: int = 10
    window_seconds: int = 5

    @property
    def n_frames_cache(self) -> int:
        return (self.sample_rate * self.cache_seconds) // self.hop_length

    @property
    def n_frames_window(self) -> int:
        return (self.sample_rate * self.window_seconds) // self.hop_length

    @property
    def name(self) -> str:
        return (
            f"logmel_sr{self.sample_rate}_m{self.n_mels}_fft{self.n_fft}"
            f"_hop{self.hop_length}_s{self.cache_seconds}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": int(self.sample_rate),
            "n_mels": int(self.n_mels),
            "n_fft": int(self.n_fft),
            "hop_length": int(self.hop_length),
            "fmin": float(self.fmin),
            "fmax": float(self.fmax),
            "cache_seconds": int(self.cache_seconds),
            "window_seconds": int(self.window_seconds),
        }


@dataclass(frozen=True)
class BirdClefDatasetBundle:
    comp_dir: Path
    data_hash: str
    raw_hashes: dict[str, str]
    species: tuple[str, ...]
    train_df: pd.DataFrame
    train_mels: NDArray[np.float16]
    primary_targets: NDArray[np.uint8]
    secondary_targets: NDArray[np.uint8]
    splits: list[tuple[NDArray[np.int64], NDArray[np.int64]]]
    groups: list[str]
    audio_hashes: list[str]
    split_hash: str
    cache_dir: Path
    cache_files_dir: Path
    cache_receipt: dict[str, Any]
    test_soundscape_paths: tuple[Path, ...]


def load_species_list(data_dir: Path) -> tuple[str, ...]:
    """sample_submission.csv のヘッダーから公式 264 種リストを取得する。"""
    sub_path = data_dir / "sample_submission.csv"
    with sub_path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    if not header or header[0] != "row_id" or len(header) < 2:
        raise ValueError(f"不正な sample_submission.csv ヘッダー: {header[:5]}")
    species = tuple(header[1:])
    if len(set(species)) != len(species):
        raise ValueError("sample_submission.csv に重複する種コードがあります")
    return species


def compute_raw_input_hashes(data_dir: Path, *, max_workers: int = 8) -> dict[str, str]:
    """正本 CSV・全 train_audio・全 test_soundscapes の SHA-256 を採取する。"""
    hashes: dict[str, str] = {}
    for filename in RAW_CSV_FILES:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"必須データファイルが見つかりません: {path}")
        hashes[filename] = file_sha256(path)

    train_df = pd.read_csv(data_dir / "train_metadata.csv")
    audio_items: list[tuple[str, Path]] = []
    for fn in train_df["filename"].astype(str).tolist():
        rel = f"train_audio/{fn}"
        path = data_dir / "train_audio" / fn
        if not path.is_file():
            raise FileNotFoundError(f"学習音声が見つかりません: {path}")
        audio_items.append((rel, path))

    test_dir = data_dir / "test_soundscapes"
    if test_dir.is_dir():
        for path in sorted(test_dir.glob("*.ogg")):
            audio_items.append((f"test_soundscapes/{path.name}", path))

    def _hash_one(item: tuple[str, Path]) -> tuple[str, str]:
        return item[0], file_sha256(item[1])

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for rel, digest in pool.map(_hash_one, audio_items):
            hashes[rel] = digest

    return hashes


def compute_data_hash(raw_hashes: dict[str, str]) -> str:
    """正本入力マニフェスト全体の決定的な SHA-256 を返す。"""
    return canonical_sha256(dict(sorted(raw_hashes.items())))


def build_mel_basis(
    *,
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> NDArray[np.float32]:
    """librosa 互換の mel フィルタバンク行列 (n_mels, n_fft//2 + 1) を返す。"""
    basis = librosa.filters.mel(
        sr=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
    )
    return np.asarray(basis, dtype=np.float32)


def read_audio_mono(
    path: Path,
    *,
    sample_rate: int,
    max_samples: int | None = None,
) -> NDArray[np.float32]:
    """OGG/WAV 音声を 32 kHz モノラル float32 で読み込む。"""
    info = sf.info(str(path))
    if info.samplerate == sample_rate and max_samples is not None:
        wav, sr = sf.read(str(path), frames=max_samples, dtype="float32", always_2d=True)
    else:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr != sample_rate:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=sample_rate).astype(np.float32)
    if max_samples is not None and len(mono) > max_samples:
        mono = mono[:max_samples]
    return np.asarray(mono, dtype=np.float32)


def pad_or_crop_waveform(wav: NDArray[np.float32], target_samples: int) -> NDArray[np.float32]:
    """波形を target_samples 長に揃える（短い場合は繰り返しパディング、空ならゼロ）。"""
    n = len(wav)
    if n == target_samples:
        return wav
    if n > target_samples:
        return wav[:target_samples]
    if n == 0:
        return np.zeros(target_samples, dtype=np.float32)
    reps = (target_samples + n - 1) // n
    return np.tile(wav, reps)[:target_samples].astype(np.float32, copy=False)


def waveform_to_logmel(
    wav: NDArray[np.float32],
    *,
    mel_basis: NDArray[np.float32],
    n_fft: int,
    hop_length: int,
    expected_frames: int,
) -> NDArray[np.float32]:
    """単一波形から標準化済み log-mel スペクトログラム (n_mels, expected_frames) を計算する。

    ローカル評価・DerivedAsset キャッシュ生成・Kaggle CPU Notebook 推論で完全同一の計算を使う。
    """
    t_wav = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    window = torch.hann_window(n_fft, dtype=torch.float32)
    stft = torch.stft(
        t_wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        return_complex=True,
    )
    power = stft.abs().square()
    basis_t = torch.from_numpy(mel_basis)
    mel = torch.matmul(basis_t, power)
    log_mel = torch.log(mel.clamp_min(1e-6))
    arr = log_mel.numpy().astype(np.float32, copy=False)
    if arr.shape[1] >= expected_frames:
        arr = arr[:, :expected_frames]
    else:
        pad_width = expected_frames - arr.shape[1]
        arr = np.pad(arr, ((0, 0), (0, pad_width)), mode="edge")
    return np.ascontiguousarray(arr, dtype=np.float32)


def soundscape_to_window_mels(
    path: Path,
    config: CacheConfig,
    mel_basis: NDArray[np.float32],
) -> tuple[list[str], NDArray[np.float32]]:
    """環境録音ファイルを 5 秒窓に分割し、(row_ids, mels[n_windows, n_mels, n_frames_window]) を返す。"""
    wav = read_audio_mono(path, sample_rate=config.sample_rate, max_samples=None)
    win_samples = config.sample_rate * config.window_seconds
    total_sec = round(len(wav) / config.sample_rate)
    n_windows = max(1, total_sec // config.window_seconds)
    row_ids: list[str] = []
    mels = np.empty((n_windows, config.n_mels, config.n_frames_window), dtype=np.float32)
    for idx in range(n_windows):
        start = idx * win_samples
        end_sec = (idx + 1) * config.window_seconds
        clip = wav[start : start + win_samples]
        clip = pad_or_crop_waveform(clip, win_samples)
        mels[idx] = waveform_to_logmel(
            clip,
            mel_basis=mel_basis,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            expected_frames=config.n_frames_window,
        )
        row_ids.append(f"{path.stem}_{end_sec}")
    return row_ids, mels


def is_east_africa(df: pd.DataFrame) -> NDArray[np.bool_]:
    """東アフリカ近傍（lat ∈ [-12, 12], lon ∈ [28, 45]）の真偽マスクを返す。"""
    lat = pd.to_numeric(df["latitude"], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(df["longitude"], errors="coerce").to_numpy(dtype=np.float64)
    return (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (lat >= EAST_AFRICA_LAT_MIN)
        & (lat <= EAST_AFRICA_LAT_MAX)
        & (lon >= EAST_AFRICA_LON_MIN)
        & (lon <= EAST_AFRICA_LON_MAX)
    )


def compute_domain_weights(df: pd.DataFrame) -> NDArray[np.float32]:
    """録音品質（rating）と東アフリカ地域に基づくサンプル重み（平均 1.0）を返す。"""
    ratings = pd.to_numeric(df["rating"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    quality = np.where(ratings <= 0.0, 0.8, 0.5 + 0.1 * np.clip(ratings, 0.0, 5.0))
    ea_mask = is_east_africa(df)
    region = np.where(ea_mask, 1.5, 1.0)
    raw = quality * region
    norm = raw / float(np.mean(raw))
    return norm.astype(np.float32)


def build_cache_contract(
    comp_dir: Path,
    raw_hashes: dict[str, str],
    config: CacheConfig,
    *,
    n_train: int,
    n_classes: int,
) -> DerivedAssetContract:
    """DerivedAssetStore に渡す生成契約と出力スキーマ契約を構築する。"""
    data_hash = compute_data_hash(raw_hashes)
    generator = SourceSpec(
        root=comp_dir,
        files=("src/data.py", "src/split.py"),
        settings={
            "cache_config": config.to_dict(),
            "data_hash": data_hash,
            "n_train": n_train,
            "n_classes": n_classes,
        },
        import_roots=("src",),
    )
    output_contract = ArtifactContract(
        rules={
            "train_mels.npy": ArraySchema(
                shape=(n_train, config.n_mels, config.n_frames_cache),
                dtype="float16",
            ),
            "primary_targets.npy": ArraySchema(
                shape=(n_train, n_classes),
                dtype="uint8",
                min_value=0,
                max_value=1,
            ),
            "secondary_targets.npy": ArraySchema(
                shape=(n_train, n_classes),
                dtype="uint8",
                min_value=0,
                max_value=1,
            ),
            "meta.json": JsonSchema(
                required_keys=(
                    "data_hash",
                    "n_train",
                    "n_classes",
                    "species",
                    "cache_config",
                )
            ),
        },
        allow_extra=False,
    )
    runtime = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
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


def _encode_targets(
    df: pd.DataFrame,
    species: tuple[str, ...],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    sp_to_idx = {sp: i for i, sp in enumerate(species)}
    n = len(df)
    c = len(species)
    primary = np.zeros((n, c), dtype=np.uint8)
    secondary = np.zeros((n, c), dtype=np.uint8)
    for row_idx, (p_label, s_raw) in enumerate(
        zip(df["primary_label"].astype(str).tolist(), df["secondary_labels"].tolist(), strict=True)
    ):
        if p_label not in sp_to_idx:
            raise ValueError(f"未知の primary_label です: {p_label}")
        primary[row_idx, sp_to_idx[p_label]] = 1
        sec_list = ast.literal_eval(s_raw) if isinstance(s_raw, str) else list(s_raw)
        for s_label in sec_list:
            if s_label in sp_to_idx and s_label != p_label:
                secondary[row_idx, sp_to_idx[s_label]] = 1
    return primary, secondary


def load_or_build_dataset(
    comp_dir: Path,
    config: CacheConfig,
    *,
    n_folds: int = 5,
    seed: int = 42,
    recorder: CheckRecorder | None = None,
    max_workers: int = 8,
) -> BirdClefDatasetBundle:
    """正本ハッシュを検証し、DerivedAssetStore 経由で log-mel キャッシュを生成・再利用する。"""
    data_dir = comp_dir / "data"
    raw_hashes = compute_raw_input_hashes(data_dir, max_workers=max_workers)
    data_hash = compute_data_hash(raw_hashes)
    species = load_species_list(data_dir)
    train_df = pd.read_csv(data_dir / "train_metadata.csv")
    n_train = len(train_df)
    n_classes = len(species)

    audio_hashes = [raw_hashes[f"train_audio/{fn}"] for fn in train_df["filename"].astype(str)]
    splits, groups = build_author_group_splits(
        train_df["primary_label"].astype(str).tolist(),
        train_df["author"].astype(str).tolist(),
        audio_hashes,
        n_splits=n_folds,
        seed=seed,
    )
    split_hash = array_sha256(split_roles(n_train, splits))

    cache_dir = comp_dir / "outputs" / "derived_cache" / config.name
    cache_store = DerivedAssetStore(lock_timeout_sec=0.0)
    contract = build_cache_contract(
        comp_dir, raw_hashes, config, n_train=n_train, n_classes=n_classes
    )

    def _build(stage_dir: Path) -> None:
        mel_basis = build_mel_basis(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            n_mels=config.n_mels,
            fmin=config.fmin,
            fmax=config.fmax,
        )
        max_samples = config.sample_rate * config.cache_seconds
        filenames = train_df["filename"].astype(str).tolist()
        mels = np.empty((n_train, config.n_mels, config.n_frames_cache), dtype=np.float16)

        def _extract(idx_fn: tuple[int, str]) -> tuple[int, NDArray[np.float16]]:
            idx, fn = idx_fn
            wav = read_audio_mono(
                data_dir / "train_audio" / fn,
                sample_rate=config.sample_rate,
                max_samples=max_samples,
            )
            wav = pad_or_crop_waveform(wav, max_samples)
            mel = waveform_to_logmel(
                wav,
                mel_basis=mel_basis,
                n_fft=config.n_fft,
                hop_length=config.hop_length,
                expected_frames=config.n_frames_cache,
            )
            return idx, mel.astype(np.float16)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx, mel16 in pool.map(_extract, enumerate(filenames)):
                mels[idx] = mel16

        primary, secondary = _encode_targets(train_df, species)
        np.save(stage_dir / "train_mels.npy", mels)
        np.save(stage_dir / "primary_targets.npy", primary)
        np.save(stage_dir / "secondary_targets.npy", secondary)
        meta: dict[str, Any] = {
            "data_hash": data_hash,
            "n_train": n_train,
            "n_classes": n_classes,
            "species": list(species),
            "cache_config": config.to_dict(),
        }
        (stage_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    files_dir, receipt = cache_store.get_or_compute(
        cache_dir, contract, upstream_roots={}, compute=_build, recorder=recorder
    )

    train_mels = np.load(files_dir / "train_mels.npy")
    primary_targets = np.load(files_dir / "primary_targets.npy")
    secondary_targets = np.load(files_dir / "secondary_targets.npy")
    test_dir = data_dir / "test_soundscapes"
    test_paths = tuple(sorted(test_dir.glob("*.ogg"))) if test_dir.is_dir() else ()

    return BirdClefDatasetBundle(
        comp_dir=comp_dir,
        data_hash=data_hash,
        raw_hashes=raw_hashes,
        species=species,
        train_df=train_df,
        train_mels=train_mels,
        primary_targets=primary_targets,
        secondary_targets=secondary_targets,
        splits=splits,
        groups=groups,
        audio_hashes=audio_hashes,
        split_hash=split_hash,
        cache_dir=cache_dir,
        cache_files_dir=files_dir,
        cache_receipt=dict(receipt),
        test_soundscape_paths=test_paths,
    )


def submission_table_schema(species: tuple[str, ...], n_rows: int) -> TableSchema:
    """提出 CSV の TableSchema を返す。"""
    return TableSchema(
        columns=("row_id", *species),
        id_column="row_id",
        unique_id=True,
        expected_rows=n_rows,
        non_null_columns=("row_id", *species),
        finite_numeric_columns=species,
        numeric_bounds={sp: (0.0, 1.0) for sp in species},
    )
