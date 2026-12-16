"""#097 の派生キャッシュ（train_data.csv / test_sequences.csv → DerivedAssetStore 管理のコンパクト配列）。"""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from folds import compute_sequence_clusters
from inputs import (
    DATA,
    DATA_VERSION,
    MAX_TRAIN_LEN,
    REPO,
    ROOT,
    TARGET_EXPERIMENTS,
    DataManifest,
    encode_sequence,
    encode_sequences_padded,
    kumite_source_files,
)

from kumite.contracts import (
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    PinnedAsset,
    ValidatorContract,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

CACHE_DIR = ROOT / "outputs" / "derived_cache" / "seq_v2"
CACHE_SCHEMA_VERSION = 2
TRAIN_CACHE = "train_cache.npz"
TEST_CACHE = "test_cache.npz"
CACHE_SUMMARY = "cache_summary.json"
PROBE_COUNT_PER_BUCKET = 8


@dataclass(frozen=True)
class LoadedCache:
    """検証済み派生キャッシュから読み出した配列一式。"""

    generation_dir: Path
    generation_id: str
    asset_hashes: dict[str, str]
    tokens: np.ndarray  # (N_train, L_max) uint8
    seq_len: np.ndarray  # (N_train,) int16
    reactivity: np.ndarray  # (N_train, L_max, 2) float32 (0=DMS, 1=2A3)
    sn_filter: np.ndarray  # (N_train, 2) int8
    signal_to_noise: np.ndarray  # (N_train, 2) float32
    cluster_id: np.ndarray  # (N_train,) int32
    eval_seq_indices: np.ndarray  # (N_eval,) int32
    test_seq_len: np.ndarray  # (N_test,) int16
    test_id_min: np.ndarray  # (N_test,) int64
    test_id_max: np.ndarray  # (N_test,) int64
    test_future: np.ndarray  # (N_test,) int8
    test_tokens_concat: np.ndarray  # (N_test_positions,) uint8
    probe_seq_indices: np.ndarray  # (N_probe,) int32
    summary: dict[str, object]


def validate_train_cache_npz(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """train_cache.npz のキー・形状・dtype・値域および意味的不変条件を厳密検証する。"""
    max_len = int(str(settings["max_train_len"]))
    expected_keys = [
        "cluster_id",
        "eval_seq_indices",
        "reactivity",
        "seq_len",
        "signal_to_noise",
        "sn_filter",
        "tokens",
    ]
    with np.load(path) as data:
        if sorted(data.files) != expected_keys:
            raise ValueError(f"train_cache.npz のキー不一致: {sorted(data.files)}")
        tokens = data["tokens"]
        seq_len = data["seq_len"]
        reactivity = data["reactivity"]
        sn_filter = data["sn_filter"]
        snr = data["signal_to_noise"]
        cluster_id = data["cluster_id"]
        eval_idx = data["eval_seq_indices"]

        n = int(tokens.shape[0])
        if n <= 0 or tokens.shape != (n, max_len) or tokens.dtype != np.uint8:
            raise ValueError(f"tokens 形状/dtype 不正: {tokens.shape}, {tokens.dtype}")
        if int(tokens.max()) > 4:
            raise ValueError("tokens に範囲外 ID (>4) が含まれています")
        if seq_len.shape != (n,) or seq_len.dtype != np.int16:
            raise ValueError(f"seq_len 形状/dtype 不正: {seq_len.shape}, {seq_len.dtype}")
        if int(seq_len.min()) <= 0 or int(seq_len.max()) > max_len:
            raise ValueError(f"seq_len 値域不正: [{seq_len.min()}, {seq_len.max()}]")
        if reactivity.shape != (n, max_len, 2) or reactivity.dtype != np.float32:
            raise ValueError(f"reactivity 形状/dtype 不正: {reactivity.shape}, {reactivity.dtype}")
        if sn_filter.shape != (n, 2) or sn_filter.dtype != np.int8:
            raise ValueError(f"sn_filter 形状/dtype 不正: {sn_filter.shape}, {sn_filter.dtype}")
        if not np.all((sn_filter == 0) | (sn_filter == 1)):
            raise ValueError("sn_filter に 0/1 以外の値があります")
        if snr.shape != (n, 2) or snr.dtype != np.float32:
            raise ValueError(f"signal_to_noise 形状/dtype 不正: {snr.shape}, {snr.dtype}")
        if cluster_id.shape != (n,) or cluster_id.dtype != np.int32:
            raise ValueError(f"cluster_id 形状/dtype 不正: {cluster_id.shape}, {cluster_id.dtype}")
        if eval_idx.ndim != 1 or eval_idx.dtype != np.int32 or eval_idx.size == 0:
            raise ValueError("eval_seq_indices が不正または空です")
        if int(eval_idx[0]) < 0 or int(eval_idx[-1]) >= n:
            raise ValueError("eval_seq_indices に範囲外インデックスがあります")
        if eval_idx.size > 1 and np.any(np.diff(eval_idx) <= 0):
            raise ValueError("eval_seq_indices が厳密昇順ではありません")

        # P2-7: 有効位置内の PAD 不存在、配列長以降の全 PAD、配列長以降のラベル不存在、eval_seq_indices 完全一致
        pos_grid = np.arange(max_len, dtype=np.int16)[None, :]
        valid_pos = pos_grid < seq_len[:, None]
        if np.any(tokens[valid_pos] == 0):
            raise ValueError("有効配列長内に PAD (0) が含まれています")
        if np.any(tokens[~valid_pos] != 0):
            raise ValueError("配列長以降のパディング領域に非ゼロトークンが含まれています")
        pad_pos_3d = (~valid_pos)[:, :, None]
        if np.any(np.isfinite(np.where(pad_pos_3d, reactivity, np.nan))):
            raise ValueError("配列長以降のパディング領域に有限ラベルが含まれています")

        eval_mask = (sn_filter[:, None, :] == 1) & np.isfinite(reactivity)
        expected_eval_idx = np.flatnonzero(eval_mask.any(axis=(1, 2))).astype(np.int32)
        if not np.array_equal(eval_idx, expected_eval_idx):
            raise ValueError(
                f"eval_seq_indices が評価マスクと一致しません: got={eval_idx.size}, expected={expected_eval_idx.size}"
            )
    return {path.name: file_sha256(path)}


def validate_test_cache_npz(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """test_cache.npz のキー・ID 連続性・配列長一致・塩基範囲・future 値域・プローブ網羅を厳密検証する。"""
    _ = settings
    expected_keys = [
        "future",
        "id_max",
        "id_min",
        "probe_seq_indices",
        "seq_len",
        "tokens_concat",
    ]
    with np.load(path) as data:
        if sorted(data.files) != expected_keys:
            raise ValueError(f"test_cache.npz のキー不一致: {sorted(data.files)}")
        seq_len = data["seq_len"]
        id_min = data["id_min"]
        id_max = data["id_max"]
        future = data["future"]
        tokens_concat = data["tokens_concat"]
        probe_idx = data["probe_seq_indices"]

        n_test = int(seq_len.shape[0])
        if n_test <= 0 or seq_len.dtype != np.int16:
            raise ValueError(f"test seq_len 不正: {seq_len.shape}, {seq_len.dtype}")
        if id_min.shape != (n_test,) or id_min.dtype != np.int64:
            raise ValueError(f"id_min 不正: {id_min.shape}, {id_min.dtype}")
        if id_max.shape != (n_test,) or id_max.dtype != np.int64:
            raise ValueError(f"id_max 不正: {id_max.shape}, {id_max.dtype}")
        if future.shape != (n_test,) or future.dtype != np.int8:
            raise ValueError(f"future 不正: {future.shape}, {future.dtype}")
        if not np.all((future == 0) | (future == 1)):
            raise ValueError("test future 列に 0/1 以外の値が含まれています")
        if int(id_min[0]) != 0:
            raise ValueError(f"id_min[0] は 0 である必要があります: {id_min[0]}")
        spans = id_max - id_min + 1
        if not np.array_equal(spans, seq_len.astype(np.int64)):
            raise ValueError("id_max - id_min + 1 が seq_len と一致しません")
        if n_test > 1 and not np.all(id_min[1:] == id_max[:-1] + 1):
            raise ValueError("test の id_min..id_max が厳密連続ではありません")
        total_pos = int(id_max[-1]) + 1
        if tokens_concat.shape != (total_pos,) or tokens_concat.dtype != np.uint8:
            raise ValueError(
                f"tokens_concat 形状/dtype 不正: {tokens_concat.shape} vs expected ({total_pos},)"
            )
        if int(tokens_concat.min()) < 1 or int(tokens_concat.max()) > 4:
            raise ValueError("tokens_concat に 1..4 以外の塩基 ID が含まれています")
        if probe_idx.ndim != 1 or probe_idx.dtype != np.int32 or probe_idx.size == 0:
            raise ValueError("probe_seq_indices が不正です")
        if int(probe_idx.min()) < 0 or int(probe_idx.max()) >= n_test:
            raise ValueError("probe_seq_indices に範囲外インデックスがあります")

        # P2-5: 全 (future, seq_len) バケットがプローブに含まれていることを検証
        all_buckets = {(int(f), int(ln)) for f, ln in zip(future, seq_len, strict=True)}
        probe_buckets = {(int(future[i]), int(seq_len[i])) for i in probe_idx.tolist()}
        if probe_buckets != all_buckets:
            raise ValueError(
                f"probe_seq_indices が全 (future, seq_len) バケットを網羅していません: "
                f"got={sorted(probe_buckets)}, expected={sorted(all_buckets)}"
            )
    return {path.name: file_sha256(path)}


def select_probe_indices(
    future: np.ndarray,
    seq_len: np.ndarray,
    *,
    per_bucket: int = PROBE_COUNT_PER_BUCKET,
) -> np.ndarray:
    """export_reload パリティ検証用に全 (future, seq_len) バケットから決定的にプローブ配列を取得する。"""
    f = np.asarray(future, dtype=np.int8)
    lens = np.asarray(seq_len, dtype=np.int16)
    if f.shape != lens.shape or f.ndim != 1 or f.size == 0:
        raise ValueError("future と seq_len は同じ長さの非空 1 次元配列が必要です")
    buckets = sorted({(int(fv), int(lv)) for fv, lv in zip(f.tolist(), lens.tolist(), strict=True)})
    chosen: list[np.ndarray] = []
    for fv, lv in buckets:
        idx = np.flatnonzero((f == fv) & (lens == lv))[:per_bucket]
        if idx.size > 0:
            chosen.append(idx.astype(np.int32))
    if not chosen:
        raise ValueError("テスト配列が空のためプローブ配列を選べません")
    return np.concatenate(chosen).astype(np.int32)


def make_upstream_assets(manifest: DataManifest) -> tuple[PinnedAsset, ...]:
    """train_data.csv / test_sequences.csv を PinnedAsset として宣言する。"""
    return tuple(
        PinnedAsset(
            name=f"ribonanza_{Path(name).stem}",
            source_url=f"https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/data/{name}",
            revision=DATA_VERSION,
            files={name: sha},
            hash_origin="local_observed",
        )
        for name, sha in sorted(manifest.file_hashes.items())
    )


def make_cache_contract(
    *,
    manifest: DataManifest,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
) -> DerivedAssetContract:
    """DerivedAssetStore に渡す生成契約を構築する（共通基盤 kumite のソースも追跡）。"""
    rel_prefix = ROOT.relative_to(REPO).as_posix()
    comp_files = (
        f"{rel_prefix}/src/cache.py",
        f"{rel_prefix}/src/folds.py",
        f"{rel_prefix}/src/inputs.py",
    )
    tracked_files = tuple(sorted([*comp_files, *kumite_source_files(REPO)]))
    import_roots = ("src", f"{rel_prefix}/src")

    validator_source = SourceSpec(
        REPO,
        tracked_files,
        {"schema_version": CACHE_SCHEMA_VERSION, "max_train_len": max_train_len},
        import_roots=import_roots,
    )
    train_validator = ValidatorContract(
        validator_id="ribonanza_train_cache_v2",
        validate=validate_train_cache_npz,
        source=validator_source,
        settings={"max_train_len": max_train_len},
    )
    test_validator = ValidatorContract(
        validator_id="ribonanza_test_cache_v2",
        validate=validate_test_cache_npz,
        source=validator_source,
        settings={"schema_version": CACHE_SCHEMA_VERSION},
    )
    output_contract = ArtifactContract(
        rules={
            TRAIN_CACHE: train_validator,
            TEST_CACHE: test_validator,
            CACHE_SUMMARY: JsonSchema(
                required_keys=(
                    "schema_version",
                    "n_train_sequences",
                    "n_eval_sequences",
                    "n_eval_positions",
                    "n_clusters",
                    "max_train_len",
                    "n_test_sequences",
                    "n_test_positions",
                    "n_probe_sequences",
                    "n_probe_positions",
                    "probe_buckets",
                ),
                root_type="object",
            ),
        },
        allow_extra=False,
    )
    generator = SourceSpec(
        REPO,
        tracked_files,
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "max_train_len": max_train_len,
            "probe_per_bucket": probe_per_bucket,
            "data_hash": manifest.data_hash,
            "python": platform.python_version(),
        },
        import_roots=import_roots,
    )
    return DerivedAssetContract(
        name=f"ribonanza_seq_v{CACHE_SCHEMA_VERSION}",
        schema_version=CACHE_SCHEMA_VERSION,
        input_hashes=dict(manifest.file_hashes),
        upstream_assets=make_upstream_assets(manifest),
        generator=generator,
        runtime={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "polars": pl.__version__,
        },
        output_contract=output_contract,
    )


def _build_cache_files(
    stage: Path,
    *,
    data_dir: Path,
    max_train_len: int,
    probe_per_bucket: int,
) -> None:
    """train_data.csv と test_sequences.csv を正規化して stage に書き出す。"""
    train_csv = data_dir / "train_data.csv"
    test_csv = data_dir / "test_sequences.csv"

    react_cols = [f"reactivity_{i:04d}" for i in range(1, max_train_len + 1)]
    meta_cols = [
        "sequence_id",
        "sequence",
        "experiment_type",
        "reads",
        "signal_to_noise",
        "SN_filter",
    ]
    df_train = pl.read_csv(
        train_csv,
        columns=meta_cols + react_cols,
        schema_overrides={c: pl.Float32 for c in react_cols}
        | {"reads": pl.Int64, "signal_to_noise": pl.Float32, "SN_filter": pl.Int8},
    )

    exp_vals = set(df_train["experiment_type"].unique().to_list())
    if not exp_vals.issubset(set(TARGET_EXPERIMENTS)):
        raise ValueError(f"未知の experiment_type が含まれています: {sorted(exp_vals)}")

    # P2-7: 重複排除前に sequence_id <-> sequence の双方向 1 対 1 対応を厳密検査
    pair_unique = df_train.select(["sequence_id", "sequence"]).unique()
    if pair_unique["sequence_id"].n_unique() != pair_unique.height:
        raise ValueError("同一 sequence_id に異なる sequence が紐付いています")
    if pair_unique["sequence"].n_unique() != pair_unique.height:
        raise ValueError("異なる sequence_id が同一 sequence を持っています")

    # 重複 (sequence_id, experiment_type) は SN_filter 優先 → 最高 signal_to_noise → 最高 reads → 元行順先頭で集約
    collapsed = (
        df_train.with_row_index("_row_idx")
        .sort(
            ["sequence_id", "experiment_type", "SN_filter", "signal_to_noise", "reads", "_row_idx"],
            descending=[False, False, True, True, True, False],
        )
        .unique(subset=["sequence_id", "experiment_type"], keep="first")
        .drop("_row_idx")
    )

    seq_table = pair_unique.sort("sequence_id")
    seq_ids = seq_table["sequence_id"].to_list()
    sequences = seq_table["sequence"].to_list()
    n_train = len(seq_ids)
    sid_to_idx = pl.DataFrame(
        {"sequence_id": seq_ids, "_seq_idx": np.arange(n_train, dtype=np.int32)}
    )

    tokens, seq_len = encode_sequences_padded(sequences, max_train_len)
    cluster_id = compute_sequence_clusters(sequences)

    reactivity = np.full((n_train, max_train_len, 2), np.nan, dtype=np.float32)
    sn_filter = np.zeros((n_train, 2), dtype=np.int8)
    snr = np.full((n_train, 2), np.nan, dtype=np.float32)

    joined = collapsed.join(sid_to_idx, on="sequence_id", how="inner")
    for ch, exp_name in enumerate(TARGET_EXPERIMENTS):
        sub = joined.filter(pl.col("experiment_type") == exp_name)
        idx = sub["_seq_idx"].to_numpy()
        reactivity[idx, :, ch] = sub.select(react_cols).to_numpy().astype(np.float32, copy=False)
        sn_filter[idx, ch] = sub["SN_filter"].to_numpy().astype(np.int8, copy=False)
        snr[idx, ch] = sub["signal_to_noise"].to_numpy().astype(np.float32, copy=False)

    # 少なくとも 1 プローブが SN_filter==1 かつ有効位置を持つ配列を OOF 評価対象とする
    eval_mask = (sn_filter[:, None, :] == 1) & np.isfinite(reactivity)
    has_eval = eval_mask.any(axis=(1, 2))
    eval_seq_indices = np.flatnonzero(has_eval).astype(np.int32)
    n_eval_positions = int(eval_mask.sum())

    np.savez(
        stage / TRAIN_CACHE,
        tokens=tokens,
        seq_len=seq_len,
        reactivity=reactivity,
        sn_filter=sn_filter,
        signal_to_noise=snr,
        cluster_id=cluster_id,
        eval_seq_indices=eval_seq_indices,
    )

    df_test = pl.read_csv(
        test_csv,
        columns=["id_min", "id_max", "sequence_id", "sequence", "future"],
        schema_overrides={"id_min": pl.Int64, "id_max": pl.Int64, "future": pl.Int8},
    )
    id_min = df_test["id_min"].to_numpy().astype(np.int64, copy=False)
    id_max = df_test["id_max"].to_numpy().astype(np.int64, copy=False)
    future = df_test["future"].to_numpy().astype(np.int8, copy=False)
    test_seqs = df_test["sequence"].to_list()
    n_test = len(test_seqs)
    if n_test == 0:
        raise ValueError("test_sequences.csv が空です")
    if not np.all((future == 0) | (future == 1)):
        raise ValueError("test_sequences.csv の future 列に 0/1 以外の値があります")
    if int(id_min[0]) != 0 or (n_test > 1 and not np.all(id_min[1:] == id_max[:-1] + 1)):
        raise ValueError("test_sequences.csv の id_min..id_max が 0 始まりの厳密連番ではありません")

    total_positions = int(id_max[-1]) + 1
    test_seq_len = np.empty(n_test, dtype=np.int16)
    tokens_concat = np.empty(total_positions, dtype=np.uint8)
    for i, seq in enumerate(test_seqs):
        enc = encode_sequence(seq)
        expected_len = int(id_max[i] - id_min[i] + 1)
        if int(enc.size) != expected_len:
            raise ValueError(
                f"test 行 {i} の配列長 ({enc.size}) と id 幅 ({expected_len}) が不一致です"
            )
        test_seq_len[i] = expected_len
        tokens_concat[int(id_min[i]) : int(id_max[i]) + 1] = enc

    probe_seq_indices = select_probe_indices(future, test_seq_len, per_bucket=probe_per_bucket)
    n_probe_positions = int(test_seq_len[probe_seq_indices].astype(np.int64).sum())
    probe_buckets = sorted(
        {f"future={int(future[i])}_len={int(test_seq_len[i])}" for i in probe_seq_indices.tolist()}
    )

    np.savez(
        stage / TEST_CACHE,
        seq_len=test_seq_len,
        id_min=id_min,
        id_max=id_max,
        future=future,
        tokens_concat=tokens_concat,
        probe_seq_indices=probe_seq_indices,
    )

    summary: dict[str, object] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "n_train_sequences": n_train,
        "n_eval_sequences": int(eval_seq_indices.size),
        "n_eval_positions": n_eval_positions,
        "n_clusters": int(np.unique(cluster_id).size),
        "max_train_len": max_train_len,
        "n_test_sequences": n_test,
        "n_test_positions": total_positions,
        "n_probe_sequences": int(probe_seq_indices.size),
        "n_probe_positions": n_probe_positions,
        "probe_buckets": probe_buckets,
    }
    (stage / CACHE_SUMMARY).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _read_loaded_cache(
    gen_dir: Path,
    generation_id: str,
    asset_hashes: dict[str, str],
) -> LoadedCache:
    """検証済み世代ディレクトリからキャッシュ配列を読み込む。"""
    with np.load(gen_dir / TRAIN_CACHE) as tr:
        tokens = tr["tokens"].copy()
        seq_len = tr["seq_len"].copy()
        reactivity = tr["reactivity"].copy()
        sn_filter = tr["sn_filter"].copy()
        snr = tr["signal_to_noise"].copy()
        cluster_id = tr["cluster_id"].copy()
        eval_seq_indices = tr["eval_seq_indices"].copy()
    with np.load(gen_dir / TEST_CACHE) as te:
        test_seq_len = te["seq_len"].copy()
        test_id_min = te["id_min"].copy()
        test_id_max = te["id_max"].copy()
        test_future = te["future"].copy()
        test_tokens_concat = te["tokens_concat"].copy()
        probe_seq_indices = te["probe_seq_indices"].copy()
    summary = json.loads((gen_dir / CACHE_SUMMARY).read_text(encoding="utf-8"))
    return LoadedCache(
        generation_dir=gen_dir,
        generation_id=generation_id,
        asset_hashes=asset_hashes,
        tokens=tokens,
        seq_len=seq_len,
        reactivity=reactivity,
        sn_filter=sn_filter,
        signal_to_noise=snr,
        cluster_id=cluster_id,
        eval_seq_indices=eval_seq_indices,
        test_seq_len=test_seq_len,
        test_id_min=test_id_min,
        test_id_max=test_id_max,
        test_future=test_future,
        test_tokens_concat=test_tokens_concat,
        probe_seq_indices=probe_seq_indices,
        summary=summary,
    )


def load_or_build_cache(
    *,
    manifest: DataManifest,
    cache_dir: Path = CACHE_DIR,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
    recorder: CheckRecorder | None = None,
    read_only: bool = False,
) -> LoadedCache:
    """DerivedAssetStore 経由でキャッシュを検証・取得する（read_only=True では再生成を禁止）。"""
    contract = make_cache_contract(
        manifest=manifest,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
    )
    store = DerivedAssetStore()
    upstream_roots = {asset.name: manifest.data_dir for asset in contract.upstream_assets}
    if read_only:
        gen_path, gen_meta = store.verify_cached(
            cache_dir,
            contract,
            upstream_roots=upstream_roots,
            recorder=recorder,
        )
    else:
        gen_path, gen_meta = store.get_or_compute(
            cache_dir,
            contract,
            upstream_roots=upstream_roots,
            compute=lambda stage: _build_cache_files(
                stage,
                data_dir=manifest.data_dir,
                max_train_len=max_train_len,
                probe_per_bucket=probe_per_bucket,
            ),
            recorder=recorder,
        )
    if recorder is not None:
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": str(gen_meta["manifest_sha256"])},
            check=lambda: {
                "cache_hit": bool(gen_meta.get("cache_hit", False)),
                "generation": str(gen_meta.get("generation", gen_path.name)),
            },
        )
    raw_outputs = gen_meta.get("output_hashes") or gen_meta.get("outputs")
    if isinstance(raw_outputs, dict) and TEST_CACHE in raw_outputs:
        asset_hashes = {str(k): str(v) for k, v in raw_outputs.items()}
    else:
        asset_hashes = {
            name: file_sha256(gen_path / name) for name in (TRAIN_CACHE, TEST_CACHE, CACHE_SUMMARY)
        }
    return _read_loaded_cache(
        gen_path, str(gen_meta.get("generation", gen_path.name)), asset_hashes
    )


def main() -> None:
    """単体 CLI として派生キャッシュを構築・検証する。"""
    from inputs import audit_input

    manifest = audit_input(DATA)
    loaded = load_or_build_cache(manifest=manifest)
    print(f"cache generation={loaded.generation_id}")
    print(json.dumps(loaded.summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
