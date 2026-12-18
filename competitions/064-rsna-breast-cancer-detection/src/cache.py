"""#064 方式A 縮小 tar シャードの `DerivedAssetStore` 正式登録・照合。"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd
from dicom_prep import DicomPrepSpec
from inputs import (
    COMPETITION_SLUG,
    DATA_DIR,
    kumite_source_files,
    load_verified_tables,
)
from PIL import Image
from preprocess_kernel import (
    DICOM_WHEELS_KERNEL,
    DICOM_WHEELS_REVISION,
    PINNED_DICOM_WHEELS,
    PINNED_KUMITE_WHEEL,
)

from kumite.contracts import (
    ArtifactContract,
    ArtifactRule,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    PinnedAsset,
    ValidatorContract,
)
from kumite.kaggle_assets import (
    MANIFEST_FILE_NAME,
    inspect_deterministic_tar,
    merge_partial_manifests,
    shard_index,
    verify_complete_shard_cache,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

CACHE_SCHEMA_VERSION = 1
CONSISTENT_PREPROCESS_METADATA_KEYS = (
    "cache_id",
    "competition",
    "train_csv_sha256",
    "prep_code_sha256",
    "spec",
    "kumite_wheel",
    "dicom_wheels",
    "runtime_versions",
)


def expected_image_keys(train_df: pd.DataFrame) -> set[str]:
    """正本 `train.csv` から期待される全画像キー集合（`{patient_id}_{image_id}.jpg`）を返す。"""
    return {
        f"{pid}_{iid}.jpg"
        for pid, iid in zip(
            train_df["patient_id"].tolist(), train_df["image_id"].tolist(), strict=True
        )
    }


def image_key_to_shard(key: str, num_shards: int) -> int:
    """`{patient_id}_{image_id}.jpg` を決定論的にシャード番号へ写像する。"""
    if not key.endswith(".jpg"):
        raise ValueError(f"予期しない画像キー拡張子です: {key!r}")
    return shard_index(key.removesuffix(".jpg"), num_shards)


def verify_jpeg_bytes_against_spec(payload: bytes, spec: DicomPrepSpec) -> None:
    """実画像バイト列が契約上の JPEG 形式・RGB モード・解像度であることを検証する。"""
    if not payload:
        raise ValueError("空の画像バイト列です")
    with Image.open(io.BytesIO(payload)) as img:
        if img.format != "JPEG":
            raise ValueError(f"JPEG 形式が必要です（実際: {img.format!r}）")
        if img.mode != "RGB":
            raise ValueError(f"RGB モードが必要です（実際: {img.mode!r}）")
        if spec.image.mode == "square":
            expected_size = (spec.image.size, spec.image.size)
            if img.size != expected_size:
                raise ValueError(f"画像解像度が一致しません: {img.size} != {expected_size}")
        elif min(img.size) != spec.image.size:
            raise ValueError(f"短辺解像度が一致しません: min{img.size} != {spec.image.size}")
        img.load()


def derive_expected_remote_metadata(
    *,
    spec: DicomPrepSpec,
    train_csv_sha256: str,
    remote_runtime: Mapping[str, str],
) -> tuple[dict[str, object], str]:
    """現行 `dicom_prep.py`・`spec`・ピン留め wheel 定義から期待リモートメタデータを単一導出する。"""
    prep_code_sha = hashlib.sha256(
        Path(__file__).with_name("dicom_prep.py").read_bytes()
    ).hexdigest()
    meta: dict[str, object] = {
        "cache_id": spec.cache_id(),
        "competition": COMPETITION_SLUG,
        "train_csv_sha256": train_csv_sha256,
        "prep_code_sha256": prep_code_sha,
        "spec": spec.to_dict(),
        "kumite_wheel": dict(PINNED_KUMITE_WHEEL),
        "dicom_wheels": {
            "kernel": DICOM_WHEELS_KERNEL,
            "revision": DICOM_WHEELS_REVISION,
            "files": dict(sorted(PINNED_DICOM_WHEELS.items())),
        },
        "runtime_versions": dict(sorted(remote_runtime.items())),
    }
    return meta, prep_code_sha


def validate_shard_tar_file(path: Path) -> dict[str, str]:
    """`ValidatorContract` 用: 単一 tar シャードの安全性を検査し SHA-256 を返す。"""
    inspect_deterministic_tar(path)
    return {"sha256": file_sha256(path)}


def _validator_source() -> SourceSpec:
    return SourceSpec(
        root=REPO_ROOT,
        files=(
            "competitions/064-rsna-breast-cancer-detection/src/cache.py",
            "competitions/064-rsna-breast-cancer-detection/src/dicom_prep.py",
            "competitions/064-rsna-breast-cancer-detection/src/inputs.py",
            "competitions/064-rsna-breast-cancer-detection/src/preprocess_kernel.py",
            *kumite_source_files(),
        ),
        settings={"schema_version": CACHE_SCHEMA_VERSION},
        import_roots=("src", "competitions/064-rsna-breast-cancer-detection/src"),
    )


@dataclass(frozen=True)
class RegisteredShardCache:
    """`DerivedAssetStore` に正式登録・照合された完成キャッシュ。"""

    cache_id: str
    files_dir: Path
    receipt: dict[str, object]
    manifest: dict[str, object]
    num_shards: int


def build_shard_cache_contract(
    *,
    cache_id: str,
    num_shards: int,
    spec: DicomPrepSpec,
    train_csv_sha256: str,
    prep_code_sha256: str,
    upstream_metadata_asset: PinnedAsset,
    remote_runtime: Mapping[str, str],
    expected_remote_metadata: Mapping[str, object],
) -> DerivedAssetContract:
    """完成シャードキャッシュの `DerivedAssetContract` を構築する。"""
    rules: dict[str, ArtifactRule] = {
        MANIFEST_FILE_NAME: JsonSchema(
            required_keys=("schema_version", "manifest_kind", "num_shards", "shards", "metadata"),
            allowed_keys=("schema_version", "manifest_kind", "num_shards", "shards", "metadata"),
            root_type="object",
        )
    }
    validator = ValidatorContract(
        validator_id="rsna064_shard_tar_v1",
        source=_validator_source(),
        validate=validate_shard_tar_file,
    )
    for i in range(num_shards):
        rules[f"shard_{i:03d}.tar"] = validator

    generator = SourceSpec(
        root=REPO_ROOT,
        files=(
            "competitions/064-rsna-breast-cancer-detection/src/cache.py",
            "competitions/064-rsna-breast-cancer-detection/src/dicom_prep.py",
            "competitions/064-rsna-breast-cancer-detection/src/inputs.py",
            "competitions/064-rsna-breast-cancer-detection/src/preprocess_kernel.py",
            *kumite_source_files(),
        ),
        settings={
            "cache_id": cache_id,
            "num_shards": num_shards,
            "spec": spec.to_dict(),
            "expected_remote_metadata": dict(expected_remote_metadata),
        },
        import_roots=("src", "competitions/064-rsna-breast-cancer-detection/src"),
    )
    return DerivedAssetContract(
        name=cache_id,
        schema_version=CACHE_SCHEMA_VERSION,
        input_hashes={
            "train.csv": train_csv_sha256,
            "dicom_prep.py": prep_code_sha256,
        },
        upstream_assets=(upstream_metadata_asset,),
        generator=generator,
        runtime=dict(remote_runtime),
        output_contract=ArtifactContract(rules=rules, allow_extra=False),
    )


def register_shard_cache(
    *,
    staging_dir: Path,
    store_root: Path,
    partial_manifest_names: Iterable[str],
    num_shards: int,
    spec: DicomPrepSpec,
    remote_runtime: Mapping[str, str],
    data_dir: Path = DATA_DIR,
    expected_csv_hashes: dict[str, str] | None = None,
    verify_jpeg_decode: bool = True,
    recorder: CheckRecorder | None = None,
) -> RegisteredShardCache:
    """正本 `data_dir` と `spec` から期待条件を単一導出し、`DerivedAssetStore` へ正式登録する。

    - 全シャード・全正本画像キー・重複なし・所属一致・JPEG 形式/RGB/解像度・契約一致を通過した場合のみ公開。
    - 既存キャッシュ再利用時も、公開された `files_dir` から同一世代の `manifest.json` を再読み込みする。
    """
    tables = load_verified_tables(data_dir, expected_hashes=expected_csv_hashes)
    train_csv_sha = tables.pinned_assets.files["train.csv"]
    expected_meta, prep_code_sha = derive_expected_remote_metadata(
        spec=spec, train_csv_sha256=train_csv_sha, remote_runtime=remote_runtime
    )
    cache_id = spec.cache_id()
    exp_keys = expected_image_keys(tables.train)

    def _check_item(_key: str, payload: bytes) -> None:
        verify_jpeg_bytes_against_spec(payload, spec)

    def _key_shard(key: str) -> int:
        return image_key_to_shard(key, num_shards)

    _, manifest_sha, _ = merge_partial_manifests(
        staging_dir,
        partial_manifest_names=partial_manifest_names,
        num_shards=num_shards,
        expected_keys=exp_keys,
        consistent_metadata_keys=CONSISTENT_PREPROCESS_METADATA_KEYS,
        key_to_shard=_key_shard,
        verify_item_bytes=_check_item if verify_jpeg_decode else None,
        output_file_name=MANIFEST_FILE_NAME,
    )
    verify_complete_shard_cache(
        staging_dir,
        expected_num_shards=num_shards,
        expected_keys=exp_keys,
        key_to_shard=_key_shard,
        expected_metadata=expected_meta,
        expected_manifest_sha256=manifest_sha,
        verify_item_bytes=None,
        file_name=MANIFEST_FILE_NAME,
        allow_extra_files=True,
    )

    contract = build_shard_cache_contract(
        cache_id=cache_id,
        num_shards=num_shards,
        spec=spec,
        train_csv_sha256=train_csv_sha,
        prep_code_sha256=prep_code_sha,
        upstream_metadata_asset=tables.pinned_assets,
        remote_runtime=remote_runtime,
        expected_remote_metadata=expected_meta,
    )

    def _copy_into_stage(dest: Path) -> None:
        for i in range(num_shards):
            name = f"shard_{i:03d}.tar"
            shutil.copy2(staging_dir / name, dest / name)
        shutil.copy2(staging_dir / MANIFEST_FILE_NAME, dest / MANIFEST_FILE_NAME)

    store = DerivedAssetStore()
    files_dir, receipt = store.get_or_compute(
        store_root / cache_id,
        contract,
        upstream_roots={tables.pinned_assets.name: data_dir},
        compute=_copy_into_stage,
        recorder=recorder,
    )
    # 既存キャッシュ再利用時も含め、返却する files_dir と同一世代の manifest.json を必ず読み直す
    published_manifest = cast(
        dict[str, object], json.loads((files_dir / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
    )
    receipt_files = cast(dict[str, str], receipt["files"])
    if file_sha256(files_dir / MANIFEST_FILE_NAME) != receipt_files[MANIFEST_FILE_NAME]:
        raise ValueError("公開済み世代の manifest.json ハッシュが receipt と一致しません")

    return RegisteredShardCache(
        cache_id=cache_id,
        files_dir=files_dir,
        receipt=receipt,
        manifest=published_manifest,
        num_shards=num_shards,
    )


def verify_registered_shard_cache(
    *,
    store_root: Path,
    num_shards: int,
    spec: DicomPrepSpec,
    remote_runtime: Mapping[str, str],
    data_dir: Path = DATA_DIR,
    expected_csv_hashes: dict[str, str] | None = None,
    verify_jpeg_decode: bool = False,
    recorder: CheckRecorder | None = None,
) -> RegisteredShardCache:
    """公開済み `DerivedAssetStore` キャッシュを正本基準で読み取り専用照合する。"""
    tables = load_verified_tables(data_dir, expected_hashes=expected_csv_hashes)
    train_csv_sha = tables.pinned_assets.files["train.csv"]
    expected_meta, prep_code_sha = derive_expected_remote_metadata(
        spec=spec, train_csv_sha256=train_csv_sha, remote_runtime=remote_runtime
    )
    cache_id = spec.cache_id()
    contract = build_shard_cache_contract(
        cache_id=cache_id,
        num_shards=num_shards,
        spec=spec,
        train_csv_sha256=train_csv_sha,
        prep_code_sha256=prep_code_sha,
        upstream_metadata_asset=tables.pinned_assets,
        remote_runtime=remote_runtime,
        expected_remote_metadata=expected_meta,
    )
    store = DerivedAssetStore()
    files_dir, receipt = store.verify_cached(
        store_root / cache_id,
        contract,
        upstream_roots={tables.pinned_assets.name: data_dir},
        recorder=recorder,
    )
    manifest = verify_complete_shard_cache(
        files_dir,
        expected_num_shards=num_shards,
        expected_keys=expected_image_keys(tables.train),
        key_to_shard=lambda k: image_key_to_shard(k, num_shards),
        expected_metadata=expected_meta,
        verify_item_bytes=(
            (lambda _, b: verify_jpeg_bytes_against_spec(b, spec)) if verify_jpeg_decode else None
        ),
        file_name=MANIFEST_FILE_NAME,
        allow_extra_files=False,
    )
    return RegisteredShardCache(
        cache_id=cache_id,
        files_dir=files_dir,
        receipt=receipt,
        manifest=manifest,
        num_shards=num_shards,
    )


def verify_same_image_key_set(cache_a: RegisteredShardCache, cache_b: RegisteredShardCache) -> None:
    """通常版キャッシュと ROI 版キャッシュ等が同一の画像キー集合を持つことを照合する。"""
    if cache_a.cache_id == cache_b.cache_id:
        raise ValueError(f"比較対象は異なる cache_id である必要があります: {cache_a.cache_id!r}")

    def _collect(cache: RegisteredShardCache) -> set[str]:
        keys: set[str] = set()
        for i in range(cache.num_shards):
            for name, _ in inspect_deterministic_tar(cache.files_dir / f"shard_{i:03d}.tar"):
                keys.add(name)
        return keys

    keys_a = _collect(cache_a)
    keys_b = _collect(cache_b)
    if keys_a != keys_b:
        raise ValueError(
            f"キャッシュ間で画像キー集合が一致しません: "
            f"only_in_a={len(keys_a - keys_b)}, only_in_b={len(keys_b - keys_a)}"
        )
