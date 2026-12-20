"""#065 方式A 縮小 3D CT tar シャードの `DerivedAssetStore` 正式登録・照合。"""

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
from ct_prep import (
    SLICE_ORDER_RELATIONS,
    CtPrepSpec,
    SliceOrderRelation,
    count_duplicate_z,
    file_order_relation,
    sample_slice_indices,
    validate_cranial_caudal_z,
)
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

CACHE_SCHEMA_VERSION = 2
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


def expected_study_entry_keys(train_df: pd.DataFrame, spec: CtPrepSpec) -> set[str]:
    """正本 `train.csv` から期待される全シャードエントリキー集合を返す。"""
    keys: set[str] = set()
    for study_id in train_df["StudyInstanceUID"].astype(str).tolist():
        keys.add(f"{study_id}/meta.json")
        for idx in range(spec.num_slices):
            keys.add(f"{study_id}/{idx:03d}.jpg")
    return keys


def entry_key_to_shard(key: str, num_shards: int) -> int:
    """`{study_id}/...` を `study_id` 単位で決定論的にシャード番号へ写像する。"""
    if "/" not in key:
        raise ValueError(f"予期しないエントリキー形式です: {key!r}")
    study_id, _ = key.split("/", 1)
    if not study_id:
        raise ValueError(f"study_id が空です: {key!r}")
    return shard_index(study_id, num_shards)


META_JSON_KEYS: set[str] = {
    "total_slices",
    "file_order_relation",
    "duplicate_z_count",
    "sorted_file_numbers",
    "sorted_z_positions",
    "sampled_positions",
}


def _require_int(value: object, *, name: str, key: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} が {minimum} 以上の整数ではありません ({key}): {value!r}")
    return value


def verify_meta_json(key: str, meta: Mapping[str, object], spec: CtPrepSpec) -> SliceOrderRelation:
    """`meta.json` を全系列の整列結果として fail-closed 検証し、ファイル順との関係を返す。

    全スライスの整列済み Z 座標が有限・非増加であること、ファイル番号の一意性と
    `file_order_relation`・`duplicate_z_count` の再計算一致、抽出位置が全系列からの
    等間隔抽出仕様と一致することを要求する。キーの過不足・型違い（bool・文字列・None）は拒否する。
    """
    if set(meta) != META_JSON_KEYS:
        raise ValueError(
            f"meta.json のキー集合が契約と一致しません ({key}): "
            f"missing={sorted(META_JSON_KEYS - set(meta))}, extra={sorted(set(meta) - META_JSON_KEYS)}"
        )
    total = _require_int(meta["total_slices"], name="total_slices", key=key, minimum=1)

    fnums_obj = meta["sorted_file_numbers"]
    if not isinstance(fnums_obj, list) or len(cast(list[object], fnums_obj)) != total:
        raise ValueError(f"sorted_file_numbers の長さが total_slices と一致しません ({key})")
    fnums = [
        _require_int(x, name="sorted_file_numbers 要素", key=key, minimum=0)
        for x in cast(list[object], fnums_obj)
    ]
    if len(set(fnums)) != len(fnums):
        raise ValueError(f"sorted_file_numbers に重複があります ({key})")

    zs_obj = meta["sorted_z_positions"]
    if not isinstance(zs_obj, list) or len(cast(list[object], zs_obj)) != total:
        raise ValueError(f"sorted_z_positions の長さが total_slices と一致しません ({key})")
    zs = validate_cranial_caudal_z(cast(list[object], zs_obj), context=f"{key}: sorted_z_positions")
    # 前処理のソート仕様 (-z, file_number) に従い、同一 Z ではファイル番号昇順であることを要求する
    for i in range(total - 1):
        if zs[i] == zs[i + 1] and fnums[i] > fnums[i + 1]:
            raise ValueError(
                f"同一 Z のタイブレーク順（ファイル番号昇順）に違反しています ({key}, index={i}): "
                f"{fnums[i]} > {fnums[i + 1]}"
            )

    relation = meta["file_order_relation"]
    if type(relation) is not str or relation not in SLICE_ORDER_RELATIONS:
        raise ValueError(f"file_order_relation が不正です ({key}): {relation!r}")
    if relation != file_order_relation(fnums):
        raise ValueError(
            f"file_order_relation が sorted_file_numbers からの再計算と一致しません ({key}): "
            f"{relation!r} != {file_order_relation(fnums)!r}"
        )
    dup = _require_int(meta["duplicate_z_count"], name="duplicate_z_count", key=key, minimum=0)
    if dup != count_duplicate_z(zs):
        raise ValueError(f"duplicate_z_count が再計算と一致しません ({key}): {dup}")

    positions = meta["sampled_positions"]
    if positions != sample_slice_indices(total, spec.num_slices) or not all(
        type(x) is int for x in cast(list[object], positions)
    ):
        raise ValueError(f"sampled_positions が全系列からの等間隔抽出仕様と一致しません ({key})")
    return relation


def verify_entry_bytes_against_spec(key: str, payload: bytes, spec: CtPrepSpec) -> None:
    """実エントリバイト列（グレースケール JPEG または `meta.json`）を契約仕様で検証する。"""
    if not payload:
        raise ValueError(f"空のエントリバイト列です: {key!r}")
    if key.endswith("/meta.json"):
        verify_meta_json(key, parse_meta_json(payload), spec)
        return

    if not key.endswith(".jpg"):
        raise ValueError(f"未対応のエントリ拡張子です: {key!r}")
    with Image.open(io.BytesIO(payload)) as img:
        if img.format != "JPEG":
            raise ValueError(f"JPEG 形式が必要です ({key}, 実際: {img.format!r})")
        if img.mode != "L":
            raise ValueError(f"グレースケール (L) モードが必要です ({key}, 実際: {img.mode!r})")
        if spec.image.mode == "square":
            expected_size = (spec.image.size, spec.image.size)
            if img.size != expected_size:
                raise ValueError(f"画像解像度が一致しません ({key}): {img.size} != {expected_size}")
        elif min(img.size) != spec.image.size:
            raise ValueError(
                f"短辺解像度が一致しません ({key}): min{img.size} != {spec.image.size}"
            )
        img.load()


def derive_expected_remote_metadata(
    *,
    spec: CtPrepSpec,
    train_csv_sha256: str,
    remote_runtime: Mapping[str, str],
) -> tuple[dict[str, object], str]:
    """現行 `ct_prep.py`・`spec`・ピン留め wheel 定義から期待リモートメタデータを単一導出する。"""
    prep_code_sha = hashlib.sha256(Path(__file__).with_name("ct_prep.py").read_bytes()).hexdigest()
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
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/cache.py",
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/ct_prep.py",
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/inputs.py",
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/preprocess_kernel.py",
            *kumite_source_files(),
        ),
        settings={"schema_version": CACHE_SCHEMA_VERSION},
        import_roots=("src", "competitions/065-rsna-2022-cervical-spine-fracture-detection/src"),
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
    spec: CtPrepSpec,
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
        validator_id="rsna065_shard_tar_v1",
        source=_validator_source(),
        validate=validate_shard_tar_file,
    )
    for i in range(num_shards):
        rules[f"shard_{i:03d}.tar"] = validator

    generator = SourceSpec(
        root=REPO_ROOT,
        files=(
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/cache.py",
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/ct_prep.py",
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/inputs.py",
            "competitions/065-rsna-2022-cervical-spine-fracture-detection/src/preprocess_kernel.py",
            *kumite_source_files(),
        ),
        settings={
            "cache_id": cache_id,
            "num_shards": num_shards,
            "spec": spec.to_dict(),
            "expected_remote_metadata": dict(expected_remote_metadata),
        },
        import_roots=("src", "competitions/065-rsna-2022-cervical-spine-fracture-detection/src"),
    )
    return DerivedAssetContract(
        name=cache_id,
        schema_version=CACHE_SCHEMA_VERSION,
        input_hashes={
            "train.csv": train_csv_sha256,
            "ct_prep.py": prep_code_sha256,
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
    spec: CtPrepSpec,
    remote_runtime: Mapping[str, str],
    data_dir: Path = DATA_DIR,
    expected_csv_hashes: dict[str, str] | None = None,
    verify_item_decode: bool = True,
    recorder: CheckRecorder | None = None,
) -> RegisteredShardCache:
    """正本 `data_dir` と `spec` から期待条件を単一導出し、`DerivedAssetStore` へ正式登録する。"""
    tables = load_verified_tables(data_dir, expected_hashes=expected_csv_hashes)
    train_csv_sha = tables.pinned_assets.files["train.csv"]
    expected_meta, prep_code_sha = derive_expected_remote_metadata(
        spec=spec, train_csv_sha256=train_csv_sha, remote_runtime=remote_runtime
    )
    cache_id = spec.cache_id()
    exp_keys = expected_study_entry_keys(tables.train, spec)

    def _check_item(key: str, payload: bytes) -> None:
        verify_entry_bytes_against_spec(key, payload, spec)

    def _key_shard(key: str) -> int:
        return entry_key_to_shard(key, num_shards)

    _, manifest_sha, _ = merge_partial_manifests(
        staging_dir,
        partial_manifest_names=partial_manifest_names,
        num_shards=num_shards,
        expected_keys=exp_keys,
        consistent_metadata_keys=CONSISTENT_PREPROCESS_METADATA_KEYS,
        key_to_shard=_key_shard,
        verify_item_bytes=_check_item if verify_item_decode else None,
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
    spec: CtPrepSpec,
    remote_runtime: Mapping[str, str],
    data_dir: Path = DATA_DIR,
    expected_csv_hashes: dict[str, str] | None = None,
    verify_item_decode: bool = False,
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
        expected_keys=expected_study_entry_keys(tables.train, spec),
        key_to_shard=lambda k: entry_key_to_shard(k, num_shards),
        expected_metadata=expected_meta,
        verify_item_bytes=(
            (lambda k, b: verify_entry_bytes_against_spec(k, b, spec))
            if verify_item_decode
            else None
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


def parse_meta_json(payload: bytes) -> dict[str, object]:
    """`meta.json` を NaN/Infinity リテラルを拒否して読み込む。"""

    def _reject_constant(name: str) -> object:
        raise ValueError(f"meta.json に非有限リテラル {name} が含まれます")

    obj = json.loads(payload.decode("utf-8"), parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("meta.json のルートがオブジェクトではありません")
    return cast(dict[str, object], obj)


def audit_cache_slice_metadata(
    files_dir: Path,
    num_shards: int,
    expected_study_ids: Iterable[str],
    spec: CtPrepSpec,
) -> dict[str, int]:
    """全シャードの `{study_id}/meta.json` を実読込し、全系列のスライス順序・抽出位置・被覆を厳密監査する。"""
    import tarfile

    expected = set(expected_study_ids)
    seen: set[str] = set()
    relation_counts: dict[str, int] = dict.fromkeys(SLICE_ORDER_RELATIONS, 0)
    duplicate_z_studies = 0
    for i in range(num_shards):
        tar_path = files_dir / f"shard_{i:03d}.tar"
        with tarfile.open(tar_path, mode="r") as tf:
            for member in tf:
                if not member.name.endswith("/meta.json"):
                    continue
                study_id = member.name.removesuffix("/meta.json")
                if study_id in seen:
                    raise ValueError(f"meta.json が重複しています: {study_id!r}")
                stream = tf.extractfile(member)
                if stream is None:
                    raise ValueError(f"meta.json を読み出せません: {member.name!r}")
                meta = parse_meta_json(stream.read())
                relation_counts[verify_meta_json(member.name, meta, spec)] += 1
                if meta["duplicate_z_count"] != 0:
                    duplicate_z_studies += 1
                seen.add(study_id)
    if seen != expected:
        raise ValueError(
            f"meta.json の症例被覆が一致しません: "
            f"missing={len(expected - seen)}, extra={len(seen - expected)}"
        )
    return {
        "audited_studies": len(seen),
        "file_order_forward": relation_counts["forward"],
        "file_order_reversed": relation_counts["reversed"],
        "file_order_non_monotone": relation_counts["non_monotone"],
        "duplicate_z_studies": duplicate_z_studies,
        "num_slices": spec.num_slices,
    }
