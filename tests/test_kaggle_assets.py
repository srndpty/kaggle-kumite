"""`kumite.kaggle_assets` と `kumite.image_prep` の単体テスト（正常対照・異常対照）。"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
from PIL import Image

from kumite.image_prep import ImagePrepSpec, decode_rgb_bytes, resize_image_bytes
from kumite.kaggle_assets import (
    DatasetSpec,
    ShardRecord,
    inspect_deterministic_tar,
    merge_partial_manifests,
    read_tar_entries,
    shard_index,
    validate_dataset_metadata,
    verify_complete_shard_cache,
    verify_shard_manifest,
    write_dataset_metadata,
    write_deterministic_tar,
    write_shard_manifest,
)


def _sample_png(
    width: int = 80, height: int = 40, color: tuple[int, int, int] = (12, 34, 56)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _sample_jpeg(color: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_dataset_metadata_requires_explicit_licenses_and_rejects_tamper(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        DatasetSpec(dataset_id="owner/ds", title="DS")  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        DatasetSpec(dataset_id="owner/ds", title="DS", licenses=())

    spec = DatasetSpec(dataset_id="owner/rsna-512", title="RSNA 512", licenses=("unknown",))
    path = write_dataset_metadata(tmp_path, spec)
    assert validate_dataset_metadata(tmp_path, spec) == spec.to_payload()

    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["title"] = "Other"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_dataset_metadata(tmp_path, spec)


def test_shard_index_is_deterministic_and_in_range() -> None:
    values = [shard_index(f"img_{i:04d}", 16) for i in range(200)]
    assert all(0 <= v < 16 for v in values)
    assert len(set(values)) > 1
    assert shard_index("img_0042", 16) == shard_index("img_0042", 16)


def test_deterministic_tar_is_bit_reproducible_across_order(tmp_path: Path) -> None:
    entries_a = {"b.jpg": b"bbb", "a/c.jpg": b"ccc", "a/a.jpg": b"aaa"}
    entries_b = [("a/c.jpg", b"ccc"), ("b.jpg", b"bbb"), ("a/a.jpg", b"aaa")]
    path_a = tmp_path / "a.tar"
    path_b = tmp_path / "b.tar"
    sha_a = write_deterministic_tar(path_a, entries_a)
    sha_b = write_deterministic_tar(path_b, entries_b)
    assert sha_a == sha_b
    assert path_a.read_bytes() == path_b.read_bytes()
    assert read_tar_entries(path_a) == entries_a
    assert inspect_deterministic_tar(path_a) == [("a/a.jpg", 3), ("a/c.jpg", 3), ("b.jpg", 3)]


@pytest.mark.parametrize(
    "bad_name", ["", "/abs.jpg", "../escape.jpg", "a/../b.jpg", "a\\b.jpg", "C:a.jpg"]
)
def test_deterministic_tar_rejects_unsafe_names(tmp_path: Path, bad_name: str) -> None:
    with pytest.raises(ValueError):
        write_deterministic_tar(tmp_path / "bad.tar", [(bad_name, b"x")])


def test_deterministic_tar_rejects_duplicate_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_deterministic_tar(tmp_path / "dup.tar", [("a.jpg", b"1"), ("a.jpg", b"2")])


def test_inspect_tar_rejects_symlink_and_directory(tmp_path: Path) -> None:
    sym_tar = tmp_path / "sym.tar"
    with tarfile.open(sym_tar, "w") as archive:
        info = tarfile.TarInfo("link.jpg")
        info.type = tarfile.SYMTYPE
        info.linkname = "target.jpg"
        archive.addfile(info)
    with pytest.raises(ValueError):
        inspect_deterministic_tar(sym_tar)

    dir_tar = tmp_path / "dir.tar"
    with tarfile.open(dir_tar, "w") as archive:
        info = tarfile.TarInfo("subdir")
        info.type = tarfile.DIRTYPE
        archive.addfile(info)
    with pytest.raises(ValueError):
        inspect_deterministic_tar(dir_tar)


def test_complete_cache_rejects_partial_missing_wrong_key_and_bad_jpeg(tmp_path: Path) -> None:
    # レビュー P1-1 の異常対照: 宣言 16 シャード・実在 1 シャード・not_expected.jpg・非 JPEG バイト
    bad_dir = tmp_path / "bad_partial"
    bad_dir.mkdir()
    s0 = bad_dir / "shard_000.tar"
    sha0 = write_deterministic_tar(s0, {"not_expected.jpg": b"not-a-jpeg"})
    write_shard_manifest(
        bad_dir,
        {"shard_000.tar": ShardRecord(sha256=sha0, size_bytes=s0.stat().st_size, num_items=1)},
        num_shards=16,
        kind="partial",
    )
    # partial としての個別整合性は通るが、complete キャッシュとしては必ず拒否される
    verify_shard_manifest(bad_dir, expected_kind="partial")
    with pytest.raises(ValueError):
        verify_complete_shard_cache(
            bad_dir,
            expected_num_shards=16,
            expected_keys=["1_1.jpg"],
            verify_item_bytes=lambda _, b: decode_rgb_bytes(b),
        )

    # complete でも num_shards=16 に 1 シャードしか書けない
    with pytest.raises(ValueError):
        write_shard_manifest(
            bad_dir,
            {"shard_000.tar": ShardRecord(sha256=sha0, size_bytes=s0.stat().st_size, num_items=1)},
            num_shards=16,
            kind="complete",
        )

    # complete かつ 1 シャードでも、期待キー不一致・非 JPEG は拒否
    write_shard_manifest(
        bad_dir,
        {"shard_000.tar": ShardRecord(sha256=sha0, size_bytes=s0.stat().st_size, num_items=1)},
        num_shards=1,
        kind="complete",
    )
    with pytest.raises(OSError):
        verify_complete_shard_cache(
            bad_dir,
            expected_num_shards=1,
            expected_keys=["not_expected.jpg"],
            verify_item_bytes=lambda _, b: decode_rgb_bytes(b),
        )
    with pytest.raises(ValueError):
        verify_complete_shard_cache(
            bad_dir,
            expected_num_shards=1,
            expected_keys=["1_1.jpg"],
        )


def test_complete_cache_rejects_cross_shard_duplicate_and_wrong_assignment(tmp_path: Path) -> None:
    jpg = _sample_jpeg()
    k0 = "item_a.jpg"
    k1 = "item_b.jpg"
    p0 = tmp_path / "shard_000.tar"
    p1 = tmp_path / "shard_001.tar"
    # 重複キー
    sha0 = write_deterministic_tar(p0, {k0: jpg})
    sha1 = write_deterministic_tar(p1, {k0: jpg, k1: jpg})
    write_shard_manifest(
        tmp_path,
        {
            "shard_000.tar": ShardRecord(sha0, p0.stat().st_size, 1),
            "shard_001.tar": ShardRecord(sha1, p1.stat().st_size, 2),
        },
        num_shards=2,
        kind="complete",
    )
    with pytest.raises(ValueError, match="重複"):
        verify_complete_shard_cache(tmp_path, expected_num_shards=2, expected_keys=[k0, k1])

    # 所属シャード不一致
    sha1 = write_deterministic_tar(p1, {k1: jpg})
    write_shard_manifest(
        tmp_path,
        {
            "shard_000.tar": ShardRecord(sha0, p0.stat().st_size, 1),
            "shard_001.tar": ShardRecord(sha1, p1.stat().st_size, 1),
        },
        num_shards=2,
        kind="complete",
    )
    with pytest.raises(ValueError, match="所属シャード"):
        verify_complete_shard_cache(
            tmp_path,
            expected_num_shards=2,
            expected_keys=[k0, k1],
            key_to_shard=lambda k: 1 if k == k0 else 0,
        )


def test_merge_partial_manifests_and_reject_contract_mismatch(tmp_path: Path) -> None:
    jpg = _sample_jpeg()
    keys = [f"p{i}_i{i}.jpg" for i in range(6)]
    buckets: dict[int, dict[str, bytes]] = {0: {}, 1: {}}
    for k in keys:
        buckets[shard_index(k.removesuffix(".jpg"), 2)][k] = jpg

    p0 = tmp_path / "shard_000.tar"
    p1 = tmp_path / "shard_001.tar"
    sha0 = write_deterministic_tar(p0, buckets[0])
    sha1 = write_deterministic_tar(p1, buckets[1])

    meta_a: dict[str, object] = {"prep_code_sha256": "aaa", "spec": {"size": 512}}
    meta_b: dict[str, object] = {"prep_code_sha256": "bbb", "spec": {"size": 512}}
    write_shard_manifest(
        tmp_path,
        {"shard_000.tar": ShardRecord(sha0, p0.stat().st_size, len(buckets[0]))},
        num_shards=2,
        kind="partial",
        metadata=meta_a,
        file_name="manifest_000_000.json",
    )
    write_shard_manifest(
        tmp_path,
        {"shard_001.tar": ShardRecord(sha1, p1.stat().st_size, len(buckets[1]))},
        num_shards=2,
        kind="partial",
        metadata=meta_b,
        file_name="manifest_001_001.json",
    )
    # 異なる前処理契約の混合を拒否
    with pytest.raises(ValueError, match="前処理契約"):
        merge_partial_manifests(
            tmp_path,
            partial_manifest_names=["manifest_000_000.json", "manifest_001_001.json"],
            num_shards=2,
            expected_keys=keys,
            consistent_metadata_keys=["prep_code_sha256", "spec"],
            key_to_shard=lambda k: shard_index(k.removesuffix(".jpg"), 2),
        )
    assert not (tmp_path / "manifest.json").exists()

    # 契約一致なら統合・検証成功
    write_shard_manifest(
        tmp_path,
        {"shard_001.tar": ShardRecord(sha1, p1.stat().st_size, len(buckets[1]))},
        num_shards=2,
        kind="partial",
        metadata=meta_a,
        file_name="manifest_001_001.json",
    )
    out_path, out_sha, verified = merge_partial_manifests(
        tmp_path,
        partial_manifest_names=["manifest_000_000.json", "manifest_001_001.json"],
        num_shards=2,
        expected_keys=keys,
        consistent_metadata_keys=["prep_code_sha256", "spec"],
        key_to_shard=lambda k: shard_index(k.removesuffix(".jpg"), 2),
        verify_item_bytes=lambda _, b: decode_rgb_bytes(b),
        remove_partial_after_merge=True,
    )
    assert out_path.is_file()
    assert verified["manifest_kind"] == "complete"
    assert not (tmp_path / "manifest_000_000.json").exists()
    verify_complete_shard_cache(
        tmp_path,
        expected_num_shards=2,
        expected_keys=keys,
        expected_metadata=meta_a,
        expected_manifest_sha256=out_sha,
    )

    # P1-3: 既存完成マニフェストが存在する状態での再統合は即拒否され、既存ファイルが保持される
    orig_bytes = out_path.read_bytes()
    with pytest.raises(FileExistsError):
        merge_partial_manifests(
            tmp_path,
            partial_manifest_names=["manifest_000_000.json"],
            num_shards=2,
            expected_keys=keys,
            consistent_metadata_keys=["prep_code_sha256"],
        )
    assert out_path.read_bytes() == orig_bytes


def test_image_prep_short_side_square_and_invalid_bytes() -> None:
    raw = _sample_png(80, 40)
    spec_short = ImagePrepSpec(size=20, mode="short_side", jpeg_quality=90)
    out_a = resize_image_bytes(raw, spec_short)
    out_b = resize_image_bytes(raw, spec_short)
    assert out_a == out_b
    assert decode_rgb_bytes(out_a).size == (40, 20)

    spec_sq = ImagePrepSpec(size=24, mode="square")
    assert decode_rgb_bytes(resize_image_bytes(raw, spec_sq)).size == (24, 24)

    with pytest.raises(ValueError):
        resize_image_bytes(b"", spec_short)
    with pytest.raises(OSError):
        resize_image_bytes(b"not-an-image", spec_short)
