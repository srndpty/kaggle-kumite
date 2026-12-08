"""#098 leash-BELKA のデータ準備・DerivedAssetStore キャッシュ契約・提出入出力。

大規模な train.parquet（2.95 億行 = 9,841 万分子 × 3 タンパク質）から、
BB 構造と実陽性率を保持した決定論的スナップショット・ECFP4・SMILES トークンを
`kumite.contracts.DerivedAssetStore` により原子的・契約検証付きで生成・再利用する。
"""

from __future__ import annotations

import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import rdkit
from metric import PROTEIN_NAMES
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from split import N_FOLDS, assign_bb_folds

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

COMPETITION_DIR = Path(__file__).resolve().parents[1]
RAW_FILES: tuple[str, ...] = ("train.parquet", "test.parquet", "sample_submission.csv")
CACHE_SCHEMA_VERSION = 1
MAX_SMILES_LEN = 144
ECFP_RADIUS = 2
ECFP_BITS = 1024
ECFP_PACKED_BYTES = ECFP_BITS // 8

# 学習・テスト全分子に現れる 36 文字の固定語彙（0 は PAD、1..36 が文字）
SMILES_CHARS: tuple[str, ...] = tuple("#()+-/123456789=@BCDFHINOS[]cilnorsy")
SMILES_CHAR_TO_ID: dict[str, int] = {ch: idx + 1 for idx, ch in enumerate(SMILES_CHARS)}
SMILES_VOCAB_SIZE = len(SMILES_CHARS) + 1  # 0 = PAD


@dataclass(frozen=True)
class CacheConfig:
    """派生スナップショット生成の設定（契約に封入される）。"""

    name: str = "belka_snapshot_v1"
    nonshare_per_fold: int = 20_000
    share_per_fold: int = 40_000
    train_pool_size: int = 300_000
    n_folds: int = N_FOLDS
    seed: int = 42
    max_smiles_len: int = MAX_SMILES_LEN
    ecfp_radius: int = ECFP_RADIUS
    ecfp_bits: int = ECFP_BITS

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "nonshare_per_fold": self.nonshare_per_fold,
            "share_per_fold": self.share_per_fold,
            "train_pool_size": self.train_pool_size,
            "n_folds": self.n_folds,
            "seed": self.seed,
            "max_smiles_len": self.max_smiles_len,
            "ecfp_radius": self.ecfp_radius,
            "ecfp_bits": self.ecfp_bits,
        }


@dataclass(frozen=True)
class BelkaDataset:
    """検証済みキャッシュからロードした実験用データセット。"""

    raw_hashes: dict[str, str]
    data_hash: str
    cache_receipt: dict[str, object]
    meta: dict[str, object]
    bb1_smiles: tuple[str, ...]
    bb23_smiles: tuple[str, ...]
    bb1_fold: np.ndarray  # (n_bb1_all,) int8; train に出現しない test-only BB は -1
    bb23_fold: np.ndarray  # (n_bb23_all,) int8; test-only BB は -1
    bb1_ecfp4: np.ndarray  # (n_bb1_all, 128) uint8 packed bits
    bb23_ecfp4: np.ndarray  # (n_bb23_all, 128) uint8 packed bits
    train_mol_id: np.ndarray  # (N_tr,) int64
    train_bb_idx: np.ndarray  # (N_tr, 3) int32
    train_y: np.ndarray  # (N_tr, 3) uint8
    train_val_fold: np.ndarray  # (N_tr,) int8 (-1 = train-only pool, 0..K-1 = val fold)
    train_is_nonshare: np.ndarray  # (N_tr,) uint8
    train_ecfp4: np.ndarray  # (N_tr, 128) uint8 packed bits
    train_smiles_tok: np.ndarray  # (N_tr, L) uint8
    train_smiles_len: np.ndarray  # (N_tr,) uint8
    test_bb_idx: np.ndarray  # (N_te_mol, 3) int32
    test_is_share: np.ndarray  # (N_te_mol,) uint8
    test_ecfp4: np.ndarray  # (N_te_mol, 128) uint8 packed bits
    test_smiles_tok: np.ndarray  # (N_te_mol, L) uint8
    test_smiles_len: np.ndarray  # (N_te_mol,) uint8
    test_row_id: np.ndarray  # (N_te_rows,) int64
    test_row_mol_idx: np.ndarray  # (N_te_rows,) int32
    test_row_prot_idx: np.ndarray  # (N_te_rows,) uint8


def compute_raw_input_hashes(data_dir: Path) -> dict[str, str]:
    """公式配布データ 3 ファイルの SHA-256 を計算する。"""
    hashes: dict[str, str] = {}
    for filename in RAW_FILES:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"必須データファイルが見つかりません: {path}")
        hashes[filename] = file_sha256(path)
    return hashes


def compute_data_hash(raw_hashes: dict[str, str], cache_manifest_sha256: str) -> str:
    """原本ハッシュと検証済み派生キャッシュのマニフェストを結合した data_hash を返す。"""
    return canonical_sha256(
        {
            "raw_hashes": dict(sorted(raw_hashes.items())),
            "cache_manifest_sha256": cache_manifest_sha256,
        }
    )


def encode_smiles_array(
    smiles_list: list[str], max_len: int = MAX_SMILES_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """SMILES 文字列リストを固定長 uint8 トークン配列と長さ配列へ可逆エンコードする。"""
    n = len(smiles_list)
    tokens = np.zeros((n, max_len), dtype=np.uint8)
    lengths = np.zeros(n, dtype=np.uint8)
    for i, s in enumerate(smiles_list):
        if len(s) > max_len:
            raise ValueError(f"SMILES 長が max_len={max_len} を超えました: len={len(s)}")
        lengths[i] = len(s)
        for j, ch in enumerate(s):
            tid = SMILES_CHAR_TO_ID.get(ch)
            if tid is None:
                raise ValueError(f"未知の SMILES 文字です: {ch!r} in {s!r}")
            tokens[i, j] = tid
    return tokens, lengths


def decode_smiles_row(tokens_row: np.ndarray, length: int) -> str:
    """uint8 トークン 1 行から元の SMILES 文字列を復元する。"""
    return "".join(SMILES_CHARS[int(t) - 1] for t in tokens_row[:length])


def _ecfp4_chunk_worker(args: tuple[list[str], int, int]) -> np.ndarray:
    """ProcessPoolExecutor 用ワーカー: SMILES チャンクの packed ECFP4 を計算する。"""
    chunk, radius, n_bits = args
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    packed_bytes = n_bits // 8
    out = np.zeros((len(chunk), packed_bytes), dtype=np.uint8)
    for i, s in enumerate(chunk):
        mol: Any = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"RDKit が SMILES を解釈できませんでした: {s!r}")
        fp = gen.GetFingerprintAsNumPy(mol)
        out[i] = np.packbits(fp)
    return out


def compute_ecfp4_packed(
    smiles_list: list[str],
    *,
    radius: int = ECFP_RADIUS,
    n_bits: int = ECFP_BITS,
    workers: int | None = None,
) -> np.ndarray:
    """SMILES リストから packed uint8 ECFP4 配列 (N, n_bits//8) を計算する。"""
    if n_bits % 8 != 0:
        raise ValueError(f"n_bits は 8 の倍数が必要です: {n_bits}")
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, n_bits // 8), dtype=np.uint8)
    n_workers = workers if workers is not None else min(16, max(1, (os.cpu_count() or 4) // 2))
    if n < 2000 or n_workers <= 1:
        return _ecfp4_chunk_worker((smiles_list, radius, n_bits))

    chunk_size = max(1000, (n + n_workers * 4 - 1) // (n_workers * 4))
    tasks = [
        (smiles_list[start : start + chunk_size], radius, n_bits)
        for start in range(0, n, chunk_size)
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        parts = list(pool.map(_ecfp4_chunk_worker, tasks))
    return np.vstack(parts)


def cache_output_contract(cfg: CacheConfig) -> ArtifactContract:
    """DerivedAssetStore に保存する全ファイルの厳密スキーマ契約を返す。"""
    packed = cfg.ecfp_bits // 8
    max_len = cfg.max_smiles_len
    return ArtifactContract(
        rules={
            "meta.json": JsonSchema(
                required_keys=(
                    "n_train_total_mols",
                    "n_train_snapshot_mols",
                    "n_oof_mols",
                    "n_oof_share_mols",
                    "n_oof_nonshare_mols",
                    "n_test_unique_mols",
                    "n_test_rows",
                    "n_bb1_train",
                    "n_bb1_all",
                    "n_bb23_train",
                    "n_bb23_all",
                    "smiles_vocab_size",
                )
            ),
            "bb1_smiles.json": JsonSchema(required_keys=("smiles",)),
            "bb23_smiles.json": JsonSchema(required_keys=("smiles",)),
            "bb1_fold.npy": ArraySchema(
                shape=(None,), dtype="int8", min_value=-1.0, max_value=float(cfg.n_folds - 1)
            ),
            "bb23_fold.npy": ArraySchema(
                shape=(None,), dtype="int8", min_value=-1.0, max_value=float(cfg.n_folds - 1)
            ),
            "bb1_ecfp4.npy": ArraySchema(shape=(None, packed), dtype="uint8"),
            "bb23_ecfp4.npy": ArraySchema(shape=(None, packed), dtype="uint8"),
            "train_mol_id.npy": ArraySchema(shape=(None,), dtype="int64", min_value=0.0),
            "train_bb_idx.npy": ArraySchema(shape=(None, 3), dtype="int32", min_value=0.0),
            "train_y.npy": ArraySchema(
                shape=(None, 3), dtype="uint8", min_value=0.0, max_value=1.0
            ),
            "train_val_fold.npy": ArraySchema(
                shape=(None,), dtype="int8", min_value=-1.0, max_value=float(cfg.n_folds - 1)
            ),
            "train_is_nonshare.npy": ArraySchema(
                shape=(None,), dtype="uint8", min_value=0.0, max_value=1.0
            ),
            "train_ecfp4.npy": ArraySchema(shape=(None, packed), dtype="uint8"),
            "train_smiles_tok.npy": ArraySchema(
                shape=(None, max_len),
                dtype="uint8",
                min_value=0.0,
                max_value=float(SMILES_VOCAB_SIZE - 1),
            ),
            "train_smiles_len.npy": ArraySchema(
                shape=(None,), dtype="uint8", min_value=1.0, max_value=float(max_len)
            ),
            "test_bb_idx.npy": ArraySchema(shape=(None, 3), dtype="int32", min_value=0.0),
            "test_is_share.npy": ArraySchema(
                shape=(None,), dtype="uint8", min_value=0.0, max_value=1.0
            ),
            "test_ecfp4.npy": ArraySchema(shape=(None, packed), dtype="uint8"),
            "test_smiles_tok.npy": ArraySchema(
                shape=(None, max_len),
                dtype="uint8",
                min_value=0.0,
                max_value=float(SMILES_VOCAB_SIZE - 1),
            ),
            "test_smiles_len.npy": ArraySchema(
                shape=(None,), dtype="uint8", min_value=1.0, max_value=float(max_len)
            ),
            "test_row_id.npy": ArraySchema(shape=(None,), dtype="int64", min_value=0.0),
            "test_row_mol_idx.npy": ArraySchema(shape=(None,), dtype="int32", min_value=0.0),
            "test_row_prot_idx.npy": ArraySchema(
                shape=(None,), dtype="uint8", min_value=0.0, max_value=2.0
            ),
        },
        allow_extra=False,
    )


def build_cache_contract(
    raw_hashes: dict[str, str],
    cfg: CacheConfig,
    *,
    comp_dir: Path = COMPETITION_DIR,
) -> DerivedAssetContract:
    """派生キャッシュの DerivedAssetContract を構築する。"""
    generator = SourceSpec(
        root=comp_dir,
        files=(
            "src/prepare.py",
            "src/split.py",
            "src/metric.py",
        ),
        settings=cfg.to_dict(),
        import_roots=("src",),
    )
    runtime = {
        "python": platform.python_version(),
        "polars": pl.__version__,
        "rdkit": rdkit.__version__,
        "numpy": np.__version__,
    }
    return DerivedAssetContract(
        name=cfg.name,
        schema_version=CACHE_SCHEMA_VERSION,
        input_hashes=raw_hashes,
        upstream_assets=(),
        generator=generator,
        runtime=runtime,
        output_contract=cache_output_contract(cfg),
    )


def verify_protein_mol_id_alignment(
    mol_ids_brd4: np.ndarray,
    mol_ids_hsa: np.ndarray,
    mol_ids_seh: np.ndarray,
    expected_count: int,
) -> None:
    """3 タンパク質間の分子 ID (id // 3) の一致・一意性・件数を厳密検証する。"""
    if not (mol_ids_brd4.size == mol_ids_hsa.size == mol_ids_seh.size == expected_count):
        raise ValueError(
            "3 タンパク質の分子数が一致しません: "
            f"BRD4={mol_ids_brd4.size}, HSA={mol_ids_hsa.size}, sEH={mol_ids_seh.size}, expected={expected_count}"
        )
    if mol_ids_brd4.size == 0:
        raise ValueError("分子 ID 配列が空です")
    if (
        mol_ids_brd4.size > 1
        and not bool(np.all(mol_ids_brd4[1:] > mol_ids_brd4[:-1]))
        and np.unique(mol_ids_brd4).size != mol_ids_brd4.size
    ):
        raise ValueError("BRD4 の分子 ID に重複が存在します")
    if not np.array_equal(mol_ids_brd4, mol_ids_hsa):
        raise ValueError("BRD4 と HSA の分子 ID 配列が一致しません（並び替え・欠落・重複の疑い）")
    if not np.array_equal(mol_ids_brd4, mol_ids_seh):
        raise ValueError("BRD4 と sEH の分子 ID 配列が一致しません（並び替え・欠落・重複の疑い）")


def _compute_snapshot_files(
    data_dir: Path, out_dir: Path, cfg: CacheConfig, workers: int | None = None
) -> None:
    """原本 Parquet からスナップショットと特徴量を計算し out_dir に書き出す。"""
    train_path = data_dir / "train.parquet"
    test_path = data_dir / "test.parquet"
    sample_sub_path = data_dir / "sample_submission.csv"

    # 1. テストデータの読み込みとユニーク分子化
    te_df = pl.read_parquet(test_path)
    ss_df = pl.read_csv(sample_sub_path)
    if te_df.height != ss_df.height:
        raise ValueError(
            f"test.parquet ({te_df.height}) と sample_submission.csv ({ss_df.height}) の行数が不一致です"
        )
    if not (te_df["id"] == ss_df["id"]).all():
        raise ValueError("test.parquet と sample_submission.csv の id 順が一致しません")

    # 2. 学習データの 3 タンパク質整列検証と分子単位 BB・ラベル抽出
    tr_scan = pl.scan_parquet(train_path)
    align_df = (
        tr_scan.group_by((pl.col("id") % 3).alias("mod3"), "protein_name")
        .agg(pl.len().alias("n"))
        .sort(["mod3", "protein_name"])
        .collect()
    )
    expected_pairs = [(0, "BRD4"), (1, "HSA"), (2, "sEH")]
    actual_pairs = [(int(r["mod3"]), str(r["protein_name"])) for r in align_df.to_dicts()]
    if actual_pairs != expected_pairs:
        raise ValueError(f"train.parquet の 3 タンパク質整列が想定と異なります: {actual_pairs}")
    counts_by_mod = [int(r["n"]) for r in align_df.to_dicts()]
    if len(set(counts_by_mod)) != 1:
        raise ValueError(f"タンパク質ごとの行数が一致しません: {counts_by_mod}")
    n_train_total_mols = counts_by_mod[0]

    # 3 タンパク質の binds と分子側 BB 列を取得（文字列全体ではなく辞書コード化して省メモリ化）
    brd4_df = (
        tr_scan.filter(pl.col("id") % 3 == 0)
        .select(
            (pl.col("id") // 3).alias("mol_id"),
            pl.col("buildingblock1_smiles").alias("bb1"),
            pl.col("buildingblock2_smiles").alias("bb2"),
            pl.col("buildingblock3_smiles").alias("bb3"),
            pl.col("binds").cast(pl.UInt8).alias("y_brd4"),
        )
        .collect()
    )
    hsa_df = (
        tr_scan.filter(pl.col("id") % 3 == 1)
        .select(
            (pl.col("id") // 3).alias("mol_id"),
            pl.col("binds").cast(pl.UInt8).alias("y_hsa"),
        )
        .collect()
    )
    seh_df = (
        tr_scan.filter(pl.col("id") % 3 == 2)
        .select(
            (pl.col("id") // 3).alias("mol_id"),
            pl.col("binds").cast(pl.UInt8).alias("y_seh"),
        )
        .collect()
    )
    y_brd4 = brd4_df["y_brd4"].to_numpy()
    y_hsa = hsa_df["y_hsa"].to_numpy()
    y_seh = seh_df["y_seh"].to_numpy()
    mol_ids_all = brd4_df["mol_id"].to_numpy()
    verify_protein_mol_id_alignment(
        mol_ids_all,
        hsa_df["mol_id"].to_numpy(),
        seh_df["mol_id"].to_numpy(),
        expected_count=n_train_total_mols,
    )
    del hsa_df, seh_df

    # 3. BB1 および BB2∪BB3 のグローバル語彙（train 側を先頭に、test-only を後ろに配置）
    tr_bb1_list = sorted(brd4_df["bb1"].unique().to_list())
    tr_bb2_set = set(brd4_df["bb2"].unique().to_list())
    tr_bb3_set = set(brd4_df["bb3"].unique().to_list())
    tr_bb23_list = sorted(tr_bb2_set | tr_bb3_set)

    te_bb1_set = set(te_df["buildingblock1_smiles"].unique().to_list())
    te_bb23_set = set(te_df["buildingblock2_smiles"].unique().to_list()) | set(
        te_df["buildingblock3_smiles"].unique().to_list()
    )
    bb1_all_list = tr_bb1_list + sorted(te_bb1_set - set(tr_bb1_list))
    bb23_all_list = tr_bb23_list + sorted(te_bb23_set - set(tr_bb23_list))

    bb1_to_idx = {s: i for i, s in enumerate(bb1_all_list)}
    bb23_to_idx = {s: i for i, s in enumerate(bb23_all_list)}

    bb1_codes = brd4_df["bb1"].replace_strict(bb1_to_idx, return_dtype=pl.Int32).to_numpy()
    bb2_codes = brd4_df["bb2"].replace_strict(bb23_to_idx, return_dtype=pl.Int32).to_numpy()
    bb3_codes = brd4_df["bb3"].replace_strict(bb23_to_idx, return_dtype=pl.Int32).to_numpy()
    del brd4_df

    # 4. BB1 / BB23 の 5-fold 均等割当（陽性分子数に基づく決定論的層化）
    any_pos = ((y_brd4 | y_hsa | y_seh) > 0).astype(np.int64)
    n_bb1_train = len(tr_bb1_list)
    n_bb23_train = len(tr_bb23_list)
    bb1_pos_counts = np.bincount(bb1_codes, weights=any_pos, minlength=n_bb1_train)
    bb23_pos_counts = np.bincount(bb2_codes, weights=any_pos, minlength=n_bb23_train) + np.bincount(
        bb3_codes, weights=any_pos, minlength=n_bb23_train
    )
    bb1_fold_train = assign_bb_folds(bb1_pos_counts, n_folds=cfg.n_folds, seed=cfg.seed)
    bb23_fold_train = assign_bb_folds(bb23_pos_counts, n_folds=cfg.n_folds, seed=cfg.seed + 1)

    bb1_fold_all = np.full(len(bb1_all_list), -1, dtype=np.int8)
    bb1_fold_all[:n_bb1_train] = bb1_fold_train
    bb23_fold_all = np.full(len(bb23_all_list), -1, dtype=np.int8)
    bb23_fold_all[:n_bb23_train] = bb23_fold_train

    f1 = bb1_fold_train[bb1_codes]
    f2 = bb23_fold_train[bb2_codes]
    f3 = bb23_fold_train[bb3_codes]

    # 5. 実陽性率保持の決定論的サンプリング
    rng = np.random.default_rng(cfg.seed)
    selected_positions: list[np.ndarray] = []
    selected_val_fold: list[np.ndarray] = []
    selected_is_nonshare: list[np.ndarray] = []

    # (a) 各 fold の対角ブロック（non-share 検証分子）から一様抽出
    used_mask = np.zeros(n_train_total_mols, dtype=bool)
    for k in range(cfg.n_folds):
        diag_pos = np.flatnonzero((f1 == k) & (f2 == k) & (f3 == k))
        if diag_pos.size < cfg.nonshare_per_fold:
            raise ValueError(
                f"fold {k} の対角ブロック分子数 ({diag_pos.size}) が nonshare_per_fold={cfg.nonshare_per_fold} 未満です"
            )
        chosen = np.sort(rng.choice(diag_pos, size=cfg.nonshare_per_fold, replace=False))
        used_mask[chosen] = True
        selected_positions.append(chosen)
        selected_val_fold.append(np.full(cfg.nonshare_per_fold, k, dtype=np.int8))
        selected_is_nonshare.append(np.ones(cfg.nonshare_per_fold, dtype=np.uint8))

    # (b) 各 fold の share 検証分子（f1 != k & f2 != k & f3 != k かつ未使用）から一様抽出
    for k in range(cfg.n_folds):
        cand_pos = np.flatnonzero((~used_mask) & (f1 != k) & (f2 != k) & (f3 != k))
        if cand_pos.size < cfg.share_per_fold:
            raise ValueError(
                f"fold {k} の share 候補分子数 ({cand_pos.size}) が share_per_fold={cfg.share_per_fold} 未満です"
            )
        chosen = np.sort(rng.choice(cand_pos, size=cfg.share_per_fold, replace=False))
        used_mask[chosen] = True
        selected_positions.append(chosen)
        selected_val_fold.append(np.full(cfg.share_per_fold, k, dtype=np.int8))
        selected_is_nonshare.append(np.zeros(cfg.share_per_fold, dtype=np.uint8))

    # (c) 学習専用プール（val_fold = -1、未使用分子から一様抽出）
    if cfg.train_pool_size > 0:
        rem_pos = np.flatnonzero(~used_mask)
        if rem_pos.size < cfg.train_pool_size:
            raise ValueError(
                f"残り分子数 ({rem_pos.size}) が train_pool_size={cfg.train_pool_size} 未満です"
            )
        chosen = np.sort(rng.choice(rem_pos, size=cfg.train_pool_size, replace=False))
        used_mask[chosen] = True
        selected_positions.append(chosen)
        selected_val_fold.append(np.full(cfg.train_pool_size, -1, dtype=np.int8))
        selected_is_nonshare.append(np.zeros(cfg.train_pool_size, dtype=np.uint8))

    pos_all = np.concatenate(selected_positions)
    val_fold_all = np.concatenate(selected_val_fold)
    is_nonshare_all = np.concatenate(selected_is_nonshare)

    # mol_id 昇順に並べ替えて決定論的な行順を固定する
    order = np.argsort(pos_all, kind="mergesort")
    pos_all = pos_all[order]
    val_fold_all = val_fold_all[order]
    is_nonshare_all = is_nonshare_all[order]

    train_mol_id = mol_ids_all[pos_all].astype(np.int64)
    train_bb_idx = np.stack(
        [bb1_codes[pos_all], bb2_codes[pos_all], bb3_codes[pos_all]], axis=1
    ).astype(np.int32)
    train_y = np.stack([y_brd4[pos_all], y_hsa[pos_all], y_seh[pos_all]], axis=1).astype(np.uint8)
    del bb1_codes, bb2_codes, bb3_codes, y_brd4, y_hsa, y_seh, mol_ids_all, f1, f2, f3, used_mask

    # 6. 抽出分子の molecule_smiles を train.parquet から結合取得
    target_ids_df = pl.DataFrame({"id": train_mol_id * 3})
    mol_smiles_df = (
        tr_scan.filter(pl.col("id") % 3 == 0)
        .select(["id", "molecule_smiles"])
        .join(target_ids_df.lazy(), on="id", how="inner")
        .sort("id")
        .collect()
    )
    if mol_smiles_df.height != train_mol_id.size:
        raise ValueError(
            f"抽出 molecule_smiles の件数が一致しません: {mol_smiles_df.height} vs {train_mol_id.size}"
        )
    if not np.array_equal(mol_smiles_df["id"].to_numpy(), train_mol_id * 3):
        raise ValueError("抽出 molecule_smiles の id 順が一致しません")
    train_smiles_list = mol_smiles_df["molecule_smiles"].to_list()
    del mol_smiles_df

    # 7. テストユニーク分子と行マッピングの構築
    te_unique_df = (
        te_df.select(
            [
                "molecule_smiles",
                "buildingblock1_smiles",
                "buildingblock2_smiles",
                "buildingblock3_smiles",
            ]
        )
        .unique(subset=["molecule_smiles"], maintain_order=True)
        .with_row_index("mol_idx")
    )
    te_mapped = te_df.join(
        te_unique_df.select(["molecule_smiles", "mol_idx"]),
        on="molecule_smiles",
        how="left",
    )
    if te_mapped["mol_idx"].null_count() > 0:
        raise ValueError("テスト分子のインデックス結合に欠損があります")

    prot_map = {name: i for i, name in enumerate(PROTEIN_NAMES)}
    test_row_id = te_mapped["id"].to_numpy().astype(np.int64)
    test_row_mol_idx = te_mapped["mol_idx"].to_numpy().astype(np.int32)
    test_row_prot_idx = (
        te_mapped["protein_name"].replace_strict(prot_map, return_dtype=pl.UInt8).to_numpy()
    )

    te_bb1_idx = (
        te_unique_df["buildingblock1_smiles"]
        .replace_strict(bb1_to_idx, return_dtype=pl.Int32)
        .to_numpy()
    )
    te_bb2_idx = (
        te_unique_df["buildingblock2_smiles"]
        .replace_strict(bb23_to_idx, return_dtype=pl.Int32)
        .to_numpy()
    )
    te_bb3_idx = (
        te_unique_df["buildingblock3_smiles"]
        .replace_strict(bb23_to_idx, return_dtype=pl.Int32)
        .to_numpy()
    )
    test_bb_idx = np.stack([te_bb1_idx, te_bb2_idx, te_bb3_idx], axis=1).astype(np.int32)
    test_is_share = (
        (te_bb1_idx < n_bb1_train) & (te_bb2_idx < n_bb23_train) & (te_bb3_idx < n_bb23_train)
    ).astype(np.uint8)
    test_smiles_list = te_unique_df["molecule_smiles"].to_list()

    # 8. ECFP4 と SMILES トークン配列の計算
    bb1_ecfp4 = compute_ecfp4_packed(
        bb1_all_list, radius=cfg.ecfp_radius, n_bits=cfg.ecfp_bits, workers=workers
    )
    bb23_ecfp4 = compute_ecfp4_packed(
        bb23_all_list, radius=cfg.ecfp_radius, n_bits=cfg.ecfp_bits, workers=workers
    )
    train_ecfp4 = compute_ecfp4_packed(
        train_smiles_list, radius=cfg.ecfp_radius, n_bits=cfg.ecfp_bits, workers=workers
    )
    test_ecfp4 = compute_ecfp4_packed(
        test_smiles_list, radius=cfg.ecfp_radius, n_bits=cfg.ecfp_bits, workers=workers
    )
    train_smiles_tok, train_smiles_len = encode_smiles_array(
        train_smiles_list, max_len=cfg.max_smiles_len
    )
    test_smiles_tok, test_smiles_len = encode_smiles_array(
        test_smiles_list, max_len=cfg.max_smiles_len
    )

    # 9. 全ファイルの書き出し
    oof_mask = val_fold_all >= 0
    meta: dict[str, object] = {
        "n_train_total_mols": int(n_train_total_mols),
        "n_train_snapshot_mols": int(train_mol_id.size),
        "n_oof_mols": int(np.sum(oof_mask)),
        "n_oof_share_mols": int(np.sum(oof_mask & (is_nonshare_all == 0))),
        "n_oof_nonshare_mols": int(np.sum(oof_mask & (is_nonshare_all == 1))),
        "n_test_unique_mols": len(test_smiles_list),
        "n_test_rows": int(test_row_id.size),
        "n_bb1_train": int(n_bb1_train),
        "n_bb1_all": len(bb1_all_list),
        "n_bb23_train": int(n_bb23_train),
        "n_bb23_all": len(bb23_all_list),
        "smiles_vocab_size": int(SMILES_VOCAB_SIZE),
        "train_snapshot_pos_counts": {
            name: int(np.sum(train_y[:, idx])) for idx, name in enumerate(PROTEIN_NAMES)
        },
        "oof_pos_counts": {
            name: int(np.sum(train_y[oof_mask, idx])) for idx, name in enumerate(PROTEIN_NAMES)
        },
    }

    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "bb1_smiles.json").write_text(
        json.dumps({"smiles": bb1_all_list}, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    (out_dir / "bb23_smiles.json").write_text(
        json.dumps({"smiles": bb23_all_list}, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    np.save(out_dir / "bb1_fold.npy", bb1_fold_all)
    np.save(out_dir / "bb23_fold.npy", bb23_fold_all)
    np.save(out_dir / "bb1_ecfp4.npy", bb1_ecfp4)
    np.save(out_dir / "bb23_ecfp4.npy", bb23_ecfp4)
    np.save(out_dir / "train_mol_id.npy", train_mol_id)
    np.save(out_dir / "train_bb_idx.npy", train_bb_idx)
    np.save(out_dir / "train_y.npy", train_y)
    np.save(out_dir / "train_val_fold.npy", val_fold_all)
    np.save(out_dir / "train_is_nonshare.npy", is_nonshare_all)
    np.save(out_dir / "train_ecfp4.npy", train_ecfp4)
    np.save(out_dir / "train_smiles_tok.npy", train_smiles_tok)
    np.save(out_dir / "train_smiles_len.npy", train_smiles_len)
    np.save(out_dir / "test_bb_idx.npy", test_bb_idx)
    np.save(out_dir / "test_is_share.npy", test_is_share)
    np.save(out_dir / "test_ecfp4.npy", test_ecfp4)
    np.save(out_dir / "test_smiles_tok.npy", test_smiles_tok)
    np.save(out_dir / "test_smiles_len.npy", test_smiles_len)
    np.save(out_dir / "test_row_id.npy", test_row_id)
    np.save(out_dir / "test_row_mol_idx.npy", test_row_mol_idx)
    np.save(out_dir / "test_row_prot_idx.npy", test_row_prot_idx)


def load_or_build_dataset(
    *,
    comp_dir: Path = COMPETITION_DIR,
    cfg: CacheConfig | None = None,
    recorder: CheckRecorder | None = None,
    allow_build: bool = True,
    workers: int | None = None,
) -> BelkaDataset:
    """DerivedAssetStore を通じて検証済みデータセットを取得（未構築なら原子的生成）する。"""
    cache_cfg = cfg or CacheConfig()
    data_dir = comp_dir / "data"
    cache_dir = comp_dir / "outputs" / "cache" / cache_cfg.name
    raw_hashes = compute_raw_input_hashes(data_dir)
    contract = build_cache_contract(raw_hashes, cache_cfg, comp_dir=comp_dir)
    store = DerivedAssetStore(lock_timeout_sec=0.0)

    if allow_build:
        files_dir, receipt = store.get_or_compute(
            cache_dir,
            contract,
            upstream_roots={},
            compute=lambda out_dir: _compute_snapshot_files(
                data_dir, out_dir, cache_cfg, workers=workers
            ),
            recorder=recorder,
        )
    else:
        files_dir, receipt = store.verify_cached(
            cache_dir,
            contract,
            upstream_roots={},
            recorder=recorder,
        )

    manifest_sha = str(receipt["manifest_sha256"])
    data_hash = compute_data_hash(raw_hashes, manifest_sha)
    return _load_dataset_from_files_dir(
        files_dir,
        raw_hashes=raw_hashes,
        data_hash=data_hash,
        receipt=receipt,
    )


def _load_dataset_from_files_dir(
    files_dir: Path,
    *,
    raw_hashes: dict[str, str],
    data_hash: str,
    receipt: dict[str, object],
) -> BelkaDataset:
    meta = cast(
        dict[str, object], json.loads((files_dir / "meta.json").read_text(encoding="utf-8"))
    )
    bb1_smiles = tuple(
        cast(
            list[str],
            json.loads((files_dir / "bb1_smiles.json").read_text(encoding="utf-8"))["smiles"],
        )
    )
    bb23_smiles = tuple(
        cast(
            list[str],
            json.loads((files_dir / "bb23_smiles.json").read_text(encoding="utf-8"))["smiles"],
        )
    )

    return BelkaDataset(
        raw_hashes=raw_hashes,
        data_hash=data_hash,
        cache_receipt=receipt,
        meta=meta,
        bb1_smiles=bb1_smiles,
        bb23_smiles=bb23_smiles,
        bb1_fold=np.load(files_dir / "bb1_fold.npy"),
        bb23_fold=np.load(files_dir / "bb23_fold.npy"),
        bb1_ecfp4=np.load(files_dir / "bb1_ecfp4.npy"),
        bb23_ecfp4=np.load(files_dir / "bb23_ecfp4.npy"),
        train_mol_id=np.load(files_dir / "train_mol_id.npy"),
        train_bb_idx=np.load(files_dir / "train_bb_idx.npy"),
        train_y=np.load(files_dir / "train_y.npy"),
        train_val_fold=np.load(files_dir / "train_val_fold.npy"),
        train_is_nonshare=np.load(files_dir / "train_is_nonshare.npy"),
        train_ecfp4=np.load(files_dir / "train_ecfp4.npy"),
        train_smiles_tok=np.load(files_dir / "train_smiles_tok.npy"),
        train_smiles_len=np.load(files_dir / "train_smiles_len.npy"),
        test_bb_idx=np.load(files_dir / "test_bb_idx.npy"),
        test_is_share=np.load(files_dir / "test_is_share.npy"),
        test_ecfp4=np.load(files_dir / "test_ecfp4.npy"),
        test_smiles_tok=np.load(files_dir / "test_smiles_tok.npy"),
        test_smiles_len=np.load(files_dir / "test_smiles_len.npy"),
        test_row_id=np.load(files_dir / "test_row_id.npy"),
        test_row_mol_idx=np.load(files_dir / "test_row_mol_idx.npy"),
        test_row_prot_idx=np.load(files_dir / "test_row_prot_idx.npy"),
    )


def load_historical_cache_for_data_hash(
    *,
    comp_dir: Path = COMPETITION_DIR,
    cache_name: str = "belka_snapshot_v1",
    expected_data_hash: str,
) -> tuple[BelkaDataset, Path]:
    """既存 historical run の data_hash に対応する不変キャッシュ世代をハッシュ全照合して読み込む。"""
    data_dir = comp_dir / "data"
    raw_hashes = compute_raw_input_hashes(data_dir)
    generations_dir = comp_dir / "outputs" / "cache" / cache_name / "generations"
    if not generations_dir.is_dir():
        raise FileNotFoundError(f"キャッシュ世代ディレクトリが存在しません: {generations_dir}")

    for gen_dir in sorted(p for p in generations_dir.iterdir() if p.is_dir()):
        manifest_path = gen_dir / "manifest.json"
        files_dir = gen_dir / "files"
        if not manifest_path.is_file() or not files_dir.is_dir():
            continue
        manifest_sha = file_sha256(manifest_path)
        candidate_data_hash = compute_data_hash(raw_hashes, manifest_sha)
        if candidate_data_hash != expected_data_hash:
            continue
        manifest_doc = cast(dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8")))
        expected_files = cast(dict[str, str], manifest_doc["files"])
        for rel_name, expected_sha in sorted(expected_files.items()):
            target = files_dir / rel_name
            if not target.is_file():
                raise FileNotFoundError(f"キャッシュファイルが欠落しています: {target}")
            if file_sha256(target) != expected_sha:
                raise ValueError(f"キャッシュファイルのハッシュが改ざん・破損しています: {target}")
        receipt: dict[str, object] = {
            "name": cache_name,
            "generation": str(manifest_doc["generation"]),
            "cache_hit": True,
            "manifest_sha256": manifest_sha,
            "files": expected_files,
        }
        return (
            _load_dataset_from_files_dir(
                files_dir,
                raw_hashes=raw_hashes,
                data_hash=candidate_data_hash,
                receipt=receipt,
            ),
            manifest_path,
        )

    raise FileNotFoundError(
        f"data_hash={expected_data_hash} に一致する検証済みキャッシュ世代が見つかりません"
    )


def submission_table_schema(expected_rows: int) -> TableSchema:
    """提出 CSV の TableSchema を返す。"""
    return TableSchema(
        columns=("id", "binds"),
        id_column="id",
        unique_id=True,
        expected_rows=expected_rows,
        non_null_columns=("id", "binds"),
        finite_numeric_columns=("id", "binds"),
        numeric_bounds={"binds": (0.0, 1.0)},
    )


def write_submission(
    path: Path,
    test_mol_preds: np.ndarray,
    dataset: BelkaDataset,
) -> dict[str, Any]:
    """ユニークテスト分子予測 (N_te_mol, 3) から公式提出 CSV (id,binds) を書き出す。"""
    preds = np.asarray(test_mol_preds, dtype=np.float64)
    n_te_mol = dataset.test_bb_idx.shape[0]
    if preds.shape != (n_te_mol, 3):
        raise ValueError(f"test_mol_preds の形状が不正です: {preds.shape} vs ({n_te_mol}, 3)")
    if not np.all(np.isfinite(preds)):
        raise ValueError("test_mol_preds に NaN / Inf が含まれています")
    if float(np.min(preds)) < 0.0 or float(np.max(preds)) > 1.0:
        raise ValueError("test_mol_preds が [0, 1] の範囲外です")

    row_preds = preds[dataset.test_row_mol_idx, dataset.test_row_prot_idx]
    out_df = pl.DataFrame(
        {
            "id": dataset.test_row_id,
            "binds": row_preds,
        }
    )
    out_df.write_csv(path)
    return {
        "n_rows": int(row_preds.size),
        "mean": float(np.mean(row_preds)),
        "min": float(np.min(row_preds)),
        "max": float(np.max(row_preds)),
    }


def validate_submission_csv(
    path: Path,
    dataset: BelkaDataset,
    *,
    expected_test_mol_preds: np.ndarray | None = None,
    atol: float = 1e-12,
) -> None:
    """提出 CSV の列・行数・ID 完全一致・有限性・確率範囲（および任意で全行展開一致）を検証する。"""
    df = pl.read_csv(path)
    if df.columns != ["id", "binds"]:
        raise ValueError(f"提出列が不正です: {df.columns}")
    if df.height != dataset.test_row_id.size:
        raise ValueError(f"提出行数が不正です: {df.height} vs {dataset.test_row_id.size}")
    ids = df["id"].to_numpy()
    if not np.array_equal(ids, dataset.test_row_id):
        raise ValueError("提出ファイルの id 列が test.parquet と一致しません")
    binds = df["binds"].to_numpy().astype(np.float64)
    if not np.all(np.isfinite(binds)):
        raise ValueError("提出ファイルの binds 列に NaN / Inf が含まれています")
    if float(np.min(binds)) < 0.0 or float(np.max(binds)) > 1.0:
        raise ValueError("提出ファイルの binds 列が [0, 1] の範囲外です")
    if expected_test_mol_preds is not None:
        expected_rows = np.asarray(expected_test_mol_preds, dtype=np.float64)[
            dataset.test_row_mol_idx, dataset.test_row_prot_idx
        ]
        if not np.allclose(binds, expected_rows, rtol=0.0, atol=atol):
            max_diff = float(np.max(np.abs(binds - expected_rows)))
            raise ValueError(
                f"提出ファイルの binds 列が保存済み test_pred の展開結果と不一致です（最大差 {max_diff:.3e}）"
            )
