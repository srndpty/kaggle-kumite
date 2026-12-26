"""縮小シャードの照合が、仕様違反を実際に捕まえることを確かめる。

マニフェストのハッシュが合っていても、中身が仕様どおりに並んでいるとは限らない。
`audit_series_metadata` はそこを見る検査なので、違反する `meta.json` を作って落ちることを確かめる。
"""

import json
from pathlib import Path
from typing import Any

import pytest
from cache import MANIFEST_NAME, SeriesCache, audit_series_metadata, expected_member_keys
from ct_prep import CT_PREP_SPEC_VERSION, CtPrepSpec

from kumite.image_prep import ImagePrepSpec
from kumite.kaggle_assets import shard_index, write_deterministic_tar

SPEC = CtPrepSpec(num_slices=2, image=ImagePrepSpec(size=32))
NUM_SHARDS = 2


def _meta(series_id: str, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "spec_version": CT_PREP_SPEC_VERSION,
        "patient_id": "1",
        "series_id": series_id,
        "total_slices": 10,
        "sampled_indices": [0, 9],
        "sampled_instance_numbers": [1, 10],
        "z_first": 100.0,
        "z_last": -20.0,
        "duplicate_z": 0,
        "order_source": "train_dicom_tags.parquet",
    }
    payload.update(overrides)
    return payload


def _build_cache(tmp_path: Path, metas: dict[str, dict[str, Any]]) -> SeriesCache:
    """`metas` の系列だけを持つシャード群を作る（マニフェストは使わない）。"""
    per_shard: dict[int, dict[str, bytes]] = {index: {} for index in range(NUM_SHARDS)}
    for series_id, meta in metas.items():
        shard = shard_index(series_id, NUM_SHARDS)
        per_shard[shard][f"{series_id}/meta.json"] = json.dumps(meta).encode("utf-8")
        for position in range(SPEC.num_slices):
            per_shard[shard][f"{series_id}/{position:03d}.jpg"] = b"\xff\xd8\xff\xd9"
    for shard, entries in per_shard.items():
        write_deterministic_tar(tmp_path / f"shard_{shard:03d}.tar", entries)
    return SeriesCache(
        cache_id=SPEC.cache_id(),
        files_dir=tmp_path,
        num_shards=NUM_SHARDS,
        receipt={},
        manifest_sha256="0" * 64,
    )


def test_expected_member_keys_covers_every_slice_and_meta() -> None:
    keys = expected_member_keys(["11", "22"], SPEC)
    assert len(keys) == 2 * (SPEC.num_slices + 1)
    assert "11/meta.json" in keys
    assert "11/000.jpg" in keys and "11/001.jpg" in keys
    assert "11/002.jpg" not in keys


def test_expected_member_keys_rejects_duplicate_series() -> None:
    with pytest.raises(ValueError, match="系列 ID に重複"):
        expected_member_keys(["11", "11"], SPEC)


def test_audit_passes_for_a_well_formed_cache(tmp_path: Path) -> None:
    metas = {"11": _meta("11"), "22": _meta("22")}
    cache = _build_cache(tmp_path, metas)
    result = audit_series_metadata(cache, ["11", "22"], SPEC)
    assert result == {"series": 2, "duplicate_z_total": 0}


def test_audit_rejects_caudal_to_cranial_order(tmp_path: Path) -> None:
    """異常対照: Z が尾側 → 頭側に並んでいたら落ちること。"""
    metas = {"11": _meta("11", z_first=-20.0, z_last=100.0), "22": _meta("22")}
    cache = _build_cache(tmp_path, metas)
    with pytest.raises(ValueError, match="頭側->尾側ではありません"):
        audit_series_metadata(cache, ["11", "22"], SPEC)


def test_audit_rejects_wrong_slice_count(tmp_path: Path) -> None:
    metas = {"11": _meta("11", sampled_indices=[0]), "22": _meta("22")}
    cache = _build_cache(tmp_path, metas)
    with pytest.raises(ValueError, match="スライス数が仕様と違います"):
        audit_series_metadata(cache, ["11", "22"], SPEC)


def test_audit_rejects_wrong_spec_version(tmp_path: Path) -> None:
    metas = {"11": _meta("11", spec_version=CT_PREP_SPEC_VERSION + 1), "22": _meta("22")}
    cache = _build_cache(tmp_path, metas)
    with pytest.raises(ValueError, match="仕様版が違います"):
        audit_series_metadata(cache, ["11", "22"], SPEC)


def test_audit_rejects_wrong_order_source(tmp_path: Path) -> None:
    """異常対照: ファイル名順で並べた（parquet を使っていない）キャッシュを拒否すること。

    ct-probe で 6 系列中 1 本がファイル番号の逆順だったので、この取り違えは実在する。
    """
    metas = {"11": _meta("11", order_source="file_number"), "22": _meta("22")}
    cache = _build_cache(tmp_path, metas)
    with pytest.raises(ValueError, match="並び順の取得元が違います"):
        audit_series_metadata(cache, ["11", "22"], SPEC)


def test_audit_rejects_series_in_the_wrong_shard(tmp_path: Path) -> None:
    """異常対照: 系列が `shard_index` と違うシャードに入っていたら落ちること。"""
    metas = {"11": _meta("11"), "22": _meta("22")}
    _build_cache(tmp_path, metas)
    # 11 の meta.json を、本来とは別のシャードへ移す
    wrong = (shard_index("11", NUM_SHARDS) + 1) % NUM_SHARDS
    entries = {"11/meta.json": json.dumps(_meta("11")).encode("utf-8")}
    for position in range(SPEC.num_slices):
        entries[f"11/{position:03d}.jpg"] = b"\xff\xd8\xff\xd9"
    write_deterministic_tar(tmp_path / f"shard_{wrong:03d}.tar", entries)
    cache = SeriesCache(
        cache_id=SPEC.cache_id(),
        files_dir=tmp_path,
        num_shards=NUM_SHARDS,
        receipt={},
        manifest_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="想定と違うシャード"):
        audit_series_metadata(cache, ["11", "22"], SPEC)


def test_audit_rejects_missing_series(tmp_path: Path) -> None:
    """異常対照: 覆っていない系列があれば落ちること。"""
    metas = {"11": _meta("11")}
    cache = _build_cache(tmp_path, metas)
    with pytest.raises(ValueError, match=r"meta\.json の件数が系列数と違います"):
        audit_series_metadata(cache, ["11", "22"], SPEC)


def test_audit_counts_duplicate_z(tmp_path: Path) -> None:
    metas = {"11": _meta("11", duplicate_z=3), "22": _meta("22", duplicate_z=1)}
    cache = _build_cache(tmp_path, metas)
    assert audit_series_metadata(cache, ["11", "22"], SPEC)["duplicate_z_total"] == 4


def test_manifest_name_is_the_complete_one() -> None:
    """学習は complete マニフェストだけを読む（partial は統合前の途中状態）。"""
    assert MANIFEST_NAME == "manifest.json"


def _write_batch(
    directory: Path, batch: int, metas: dict[str, dict[str, Any]], *, order_source: str
) -> None:
    """1 バッチ分の tar と partial マニフェストを書く。"""
    from kumite.kaggle_assets import ShardRecord, write_shard_manifest

    per_shard: dict[int, dict[str, bytes]] = {index: {} for index in range(NUM_SHARDS)}
    for series_id, meta in metas.items():
        shard = shard_index(series_id, NUM_SHARDS)
        per_shard[shard][f"{series_id}/meta.json"] = json.dumps(meta).encode("utf-8")
        for position in range(SPEC.num_slices):
            per_shard[shard][f"{series_id}/{position:03d}.jpg"] = b"\xff\xd8\xff\xd9"
    records: dict[str, ShardRecord] = {}
    for shard, entries in per_shard.items():
        name = f"shard_{shard:03d}_batch{batch:02d}.tar"
        digest = write_deterministic_tar(directory / name, entries)
        records[name] = ShardRecord(
            sha256=digest,
            size_bytes=(directory / name).stat().st_size,
            num_items=len(entries),
        )
    write_shard_manifest(
        directory,
        records,
        num_shards=NUM_SHARDS,
        kind="partial",
        metadata={
            "competition": "rsna-2023-abdominal-trauma-detection",
            "spec": SPEC.to_dict(),
            "spec_version": CT_PREP_SPEC_VERSION,
            "order_source": order_source,
            "series_in_batch": [["1", series_id] for series_id in metas],
        },
        file_name=f"manifest_batch{batch:02d}.json",
    )


def test_merge_batch_shards_concatenates_and_verifies(tmp_path, monkeypatch) -> None:
    """2 バッチの tar を 1 本に連結し、complete マニフェストで照合できること。"""
    import cache as cache_module

    monkeypatch.setattr(cache_module, "cache_dir", lambda _spec: tmp_path)
    _write_batch(tmp_path, 0, {"11": _meta("11")}, order_source="train_dicom_tags.parquet")
    _write_batch(tmp_path, 1, {"22": _meta("22")}, order_source="train_dicom_tags.parquet")

    cache_module.merge_batch_shards(SPEC, num_shards=NUM_SHARDS, series_ids=["11", "22"], batches=2)
    loaded = cache_module.load_cache(SPEC, num_shards=NUM_SHARDS, expected_series=["11", "22"])
    assert loaded.num_shards == NUM_SHARDS
    assert audit_series_metadata(loaded, ["11", "22"], SPEC) == {
        "series": 2,
        "duplicate_z_total": 0,
    }
    # 連結元は削除せず隣へ退避する（連結が誤っていたときに戻せるように）。
    partials = tmp_path.parent / f"{tmp_path.name}-partials"
    assert (partials / "manifest_batch00.json").is_file()
    assert (partials / "shard_000_batch00.tar").is_file()
    assert not (tmp_path / "shard_000_batch00.tar").exists()


def test_merge_batch_shards_rejects_mixed_preprocessing_versions(tmp_path, monkeypatch) -> None:
    """異常対照: 並び順の取得元が違うバッチを混ぜたら落ちること。"""
    import cache as cache_module

    monkeypatch.setattr(cache_module, "cache_dir", lambda _spec: tmp_path)
    _write_batch(tmp_path, 0, {"11": _meta("11")}, order_source="train_dicom_tags.parquet")
    _write_batch(tmp_path, 1, {"22": _meta("22")}, order_source="file_number")
    with pytest.raises(ValueError, match="異なる版の混合禁止"):
        cache_module.merge_batch_shards(
            SPEC, num_shards=NUM_SHARDS, series_ids=["11", "22"], batches=2
        )


def test_merge_batch_shards_rejects_series_in_two_batches(tmp_path, monkeypatch) -> None:
    """異常対照: 同じ系列が 2 バッチに現れたら落ちること。"""
    import cache as cache_module

    monkeypatch.setattr(cache_module, "cache_dir", lambda _spec: tmp_path)
    _write_batch(tmp_path, 0, {"11": _meta("11")}, order_source="train_dicom_tags.parquet")
    _write_batch(tmp_path, 1, {"11": _meta("11")}, order_source="train_dicom_tags.parquet")
    with pytest.raises(ValueError, match="複数バッチに現れます"):
        cache_module.merge_batch_shards(SPEC, num_shards=NUM_SHARDS, series_ids=["11"], batches=2)


def test_merge_batch_shards_rejects_missing_series(tmp_path, monkeypatch) -> None:
    """異常対照: 期待する系列を覆っていなければ落ちること。"""
    import cache as cache_module

    monkeypatch.setattr(cache_module, "cache_dir", lambda _spec: tmp_path)
    _write_batch(tmp_path, 0, {"11": _meta("11")}, order_source="train_dicom_tags.parquet")
    with pytest.raises(ValueError, match="覆っていない系列があります"):
        cache_module.merge_batch_shards(
            SPEC, num_shards=NUM_SHARDS, series_ids=["11", "22"], batches=1
        )


def test_merge_batch_shards_refuses_to_overwrite(tmp_path, monkeypatch) -> None:
    """既存の完成マニフェストを上書きしないこと（やり直しは別ディレクトリ）。"""
    import cache as cache_module

    monkeypatch.setattr(cache_module, "cache_dir", lambda _spec: tmp_path)
    _write_batch(tmp_path, 0, {"11": _meta("11")}, order_source="train_dicom_tags.parquet")
    cache_module.merge_batch_shards(SPEC, num_shards=NUM_SHARDS, series_ids=["11"], batches=1)
    with pytest.raises(FileExistsError, match="上書きしない"):
        cache_module.merge_batch_shards(SPEC, num_shards=NUM_SHARDS, series_ids=["11"], batches=1)
