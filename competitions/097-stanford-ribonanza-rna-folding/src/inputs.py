"""#097 Stanford Ribonanza RNA Folding の入力監査・配列エンコード・定数定義。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kumite.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = ROOT / "data"
DATA_VERSION = "kaggle-stanford-ribonanza-rna-folding-v1"

REQUIRED_FILES = (
    "train_data.csv",
    "test_sequences.csv",
)

# 提出列順（id, reactivity_DMS_MaP, reactivity_2A3_MaP）にターゲット軸を統一する。
TARGET_EXPERIMENTS = ("DMS_MaP", "2A3_MaP")
SUBMISSION_COLUMNS = ("id", "reactivity_DMS_MaP", "reactivity_2A3_MaP")
MAX_TRAIN_LEN = 206

# 塩基エンコード: 0=PAD, 1=A, 2=C, 3=G, 4=U
BASE_TO_ID: dict[str, int] = {"A": 1, "C": 2, "G": 3, "U": 4}
_ASCII_LUT = np.zeros(256, dtype=np.uint8)
_ASCII_LUT[ord("A")] = 1
_ASCII_LUT[ord("C")] = 2
_ASCII_LUT[ord("G")] = 3
_ASCII_LUT[ord("U")] = 4


@dataclass(frozen=True)
class DataManifest:
    """生データ 2 ファイルの SHA-256 マニフェスト。"""

    data_dir: Path
    file_hashes: dict[str, str]
    data_hash: str


def kumite_source_files(repo: Path = REPO) -> tuple[str, ...]:
    """SourceSpec で共通基盤 (src/kumite/*.py) の依存を追跡するための POSIX 相対パス一覧を返す。"""
    kumite_dir = repo / "src" / "kumite"
    if not kumite_dir.is_dir():
        raise FileNotFoundError(f"共通基盤ディレクトリが見つかりません: {kumite_dir}")
    return tuple(sorted(p.relative_to(repo).as_posix() for p in kumite_dir.glob("*.py")))


def fingerprint(mapping: dict[str, str]) -> str:
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_input(data_dir: Path = DATA) -> DataManifest:
    """必須データファイルの存在と SHA-256 を検証してマニフェストを返す。"""
    hashes: dict[str, str] = {}
    for name in REQUIRED_FILES:
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"必須データファイルがありません: {path}")
        hashes[name] = file_sha256(path)
    return DataManifest(data_dir=data_dir, file_hashes=hashes, data_hash=fingerprint(hashes))


def encode_sequence(seq: str) -> np.ndarray:
    """RNA 文字列 (A/C/G/U のみ) を uint8 配列 (1..4) に厳密エンコードする。"""
    raw = seq.encode("ascii")
    arr = _ASCII_LUT[np.frombuffer(raw, dtype=np.uint8)]
    if arr.size == 0 or np.any(arr == 0):
        raise ValueError(f"A/C/G/U 以外の文字を含む配列です: {seq[:32]!r}")
    return arr.copy()


def encode_sequences_padded(sequences: list[str], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """配列リストを (N, max_len) uint8 と長さ (N,) int16 に変換する。"""
    n = len(sequences)
    tokens = np.zeros((n, max_len), dtype=np.uint8)
    lengths = np.empty(n, dtype=np.int16)
    for i, seq in enumerate(sequences):
        enc = encode_sequence(seq)
        seq_len = int(enc.size)
        if seq_len > max_len:
            raise ValueError(f"配列長 {seq_len} が上限 {max_len} を超えています")
        tokens[i, :seq_len] = enc
        lengths[i] = seq_len
    return tokens, lengths
