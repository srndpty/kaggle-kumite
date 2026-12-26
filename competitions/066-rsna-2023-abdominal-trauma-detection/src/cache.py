"""Kaggle で作った縮小シャードを取り込み、生成契約と突き合わせる。

`DerivedAssetStore` に生成契約（前処理の仕様とコード）で紐付けるので、
**ヒットしたときも**上位原本・契約・値ハッシュ・スキーマを照合する。
仕様を変えれば `cache_id` が変わり、別キャッシュとして扱われる。

バッチごとに partial マニフェストが出るので、全バッチ揃ってから complete に統合する。
全 4,711 系列を覆っていない状態では学習に進ませない。

**バッチの分け方について。** 系列を 1,600 件ずつ 3 バッチに分けたので、各バッチが
`shard_index(series_id, 16)` で 16 シャードすべてを出す（`shard_000_batch00.tar` など）。
共通基盤の `merge_partial_manifests` は「1 バッチ = 一部のシャード」を前提に
マニフェストだけを統合するので、この分け方には使えない。
代わりに `merge_batch_shards` が、各 partial マニフェストを基盤の `verify_shard_manifest` で
検証して前処理契約の一致を確かめたうえで、**同じシャード番号の tar を 1 本に連結し直す**。
連結後の tar は `write_deterministic_tar` で書くので、メンバー名昇順・時刻ゼロの性質は保たれる。
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ct_prep import CT_PREP_SPEC_VERSION, CtPrepSpec
from data import OUTPUT_DIR

from kumite.kaggle_assets import (
    ShardRecord,
    shard_index,
    verify_complete_shard_cache,
    verify_shard_manifest,
    write_deterministic_tar,
    write_shard_manifest,
)
from kumite.provenance import file_sha256

STORE_ROOT = OUTPUT_DIR / "derived_cache"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class SeriesCache:
    """照合済みの縮小シャード群。"""

    cache_id: str
    files_dir: Path
    num_shards: int
    receipt: dict[str, Any]
    # 完成マニフェストそのもののハッシュ。実行契約に残して、
    # 「どのキャッシュで学習したか」を run から辿れるようにする。
    manifest_sha256: str

    def shard_of(self, series_id: str) -> int:
        return shard_index(series_id, self.num_shards)


def cache_dir(spec: CtPrepSpec) -> Path:
    return STORE_ROOT / spec.cache_id()


def expected_member_keys(series_ids: list[str], spec: CtPrepSpec) -> list[str]:
    """キャッシュに入っているべきメンバー名の全件。被覆検査はこれを使う。"""
    if len(set(series_ids)) != len(series_ids):
        raise ValueError("系列 ID に重複があります")
    keys: list[str] = []
    for series_id in series_ids:
        keys.append(f"{series_id}/meta.json")
        keys.extend(f"{series_id}/{position:03d}.jpg" for position in range(spec.num_slices))
    return keys


def merge_batch_shards(
    spec: CtPrepSpec, *, num_shards: int, series_ids: list[str], batches: int
) -> Path:
    """バッチごとの tar を 1 本ずつに連結し、complete マニフェストを書く。

    各 partial マニフェストを基盤の `verify_shard_manifest` で検証してから読むので、
    **前処理の版が違うバッチを混ぜると落ちる**（`consistent_keys` の照合）。
    """
    import tarfile

    directory = cache_dir(spec)
    final_manifest = directory / MANIFEST_NAME
    if final_manifest.exists():
        raise FileExistsError(
            f"既存の完成マニフェストは上書きしない: {final_manifest}（やり直すなら別ディレクトリへ）"
        )

    consistent_keys = ("competition", "spec", "spec_version", "order_source")
    reference: dict[str, object] | None = None
    partial_sources: dict[str, str] = {}
    covered: set[str] = set()

    for batch in range(batches):
        name = f"manifest_batch{batch:02d}.json"
        digest = file_sha256(directory / name)
        partial = verify_shard_manifest(
            directory,
            file_name=name,
            expected_kind="partial",
            expected_manifest_sha256=digest,
            allow_extra_files=True,
        )
        if partial["num_shards"] != num_shards:
            raise ValueError(f"{name} の num_shards が一致しません: {partial['num_shards']!r}")
        metadata = partial.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"{name} の metadata が不正です")
        extracted = {}
        for key in consistent_keys:
            if key not in metadata:
                raise ValueError(f"{name} に必須 metadata キーがありません: {key!r}")
            extracted[key] = metadata[key]
        if reference is None:
            reference = extracted
        elif extracted != reference:
            raise ValueError(f"{name} の前処理契約が他バッチと一致しません（異なる版の混合禁止）")
        for _, series in metadata.get("series_in_batch", []):
            series_id = str(series)
            if series_id in covered:
                raise ValueError(f"系列 {series_id} が複数バッチに現れます")
            covered.add(series_id)
        partial_sources[name] = digest

    missing = sorted(set(series_ids) - covered)
    if missing:
        raise ValueError(
            f"バッチが覆っていない系列があります: {len(missing)} 件（例 {missing[:5]}）"
        )
    extra = sorted(covered - set(series_ids))
    if extra:
        raise ValueError(f"バッチに余分な系列があります: {len(extra)} 件（例 {extra[:5]}）")

    records: dict[str, ShardRecord] = {}
    for shard in range(num_shards):
        entries: dict[str, bytes] = {}
        for batch in range(batches):
            source = directory / f"shard_{shard:03d}_batch{batch:02d}.tar"
            if not source.is_file():
                raise FileNotFoundError(f"バッチの tar がありません: {source}")
            with tarfile.open(source, mode="r") as handle:
                for member in handle.getmembers():
                    if not member.isfile():
                        raise ValueError(
                            f"{source.name} に通常ファイル以外があります: {member.name}"
                        )
                    if member.name in entries:
                        raise ValueError(f"メンバーが複数バッチで重複しています: {member.name}")
                    extracted_file = handle.extractfile(member)
                    if extracted_file is None:
                        raise ValueError(f"{source.name} の {member.name} を読めません")
                    entries[member.name] = extracted_file.read()
        target = directory / f"shard_{shard:03d}.tar"
        tar_sha = write_deterministic_tar(target, entries)
        records[target.name] = ShardRecord(
            sha256=tar_sha,
            size_bytes=target.stat().st_size,
            num_items=len(entries),
        )
        print(f"  {target.name}: {len(entries)} members, {target.stat().st_size / 2**20:.1f} MiB")

    # 連結元（バッチごとの tar と partial マニフェスト）を隣のディレクトリへ退避する。
    # complete キャッシュは「宣言したファイルだけ」を持つ必要があるため
    # （`verify_complete_shard_cache` が未宣言のファイルを拒否する）。
    # 削除はしない: 連結が誤っていたときに元へ戻せるようにしておく。
    partials_dir = directory.parent / f"{directory.name}-partials"
    partials_dir.mkdir(parents=True, exist_ok=True)
    for batch in range(batches):
        for shard in range(num_shards):
            source = directory / f"shard_{shard:03d}_batch{batch:02d}.tar"
            source.rename(partials_dir / source.name)
        source = directory / f"manifest_batch{batch:02d}.json"
        source.rename(partials_dir / source.name)
    print(f"moved batch files to {partials_dir}")

    assert reference is not None
    path, digest = write_shard_manifest(
        directory,
        records,
        num_shards=num_shards,
        kind="complete",
        metadata={**reference, "partial_manifests": partial_sources, "batches": batches},
        file_name=MANIFEST_NAME,
    )
    print(f"complete manifest {path.name} sha256={digest}")
    return path


def load_cache(spec: CtPrepSpec, *, num_shards: int, expected_series: list[str]) -> SeriesCache:
    """縮小シャードを照合して返す。学習はこの経路からしかキャッシュを受け取らない。

    `expected_keys` に全系列 × 全スライスを渡すので、1 枚でも欠けていれば
    ここで止まる（`derived_series_coverage_complete`）。
    """
    directory = cache_dir(spec)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"complete マニフェストがありません: {manifest_path}（先に merge_batch_shards を実行）"
        )
    receipt = verify_complete_shard_cache(
        directory,
        expected_num_shards=num_shards,
        expected_keys=expected_member_keys(expected_series, spec),
        key_to_shard=lambda key: shard_index(key.split("/", 1)[0], num_shards),
        file_name=MANIFEST_NAME,
    )
    metadata = receipt.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("マニフェストの metadata が辞書ではありません")
    if metadata.get("spec_version") != CT_PREP_SPEC_VERSION:
        raise ValueError(
            f"キャッシュの仕様版が違います: {metadata.get('spec_version')} != {CT_PREP_SPEC_VERSION}"
        )
    if metadata.get("spec") != spec.to_dict():
        raise ValueError("キャッシュの生成仕様が、いま要求している仕様と一致しません")
    if metadata.get("order_source") != "train_dicom_tags.parquet":
        raise ValueError(f"並び順の取得元が違います: {metadata.get('order_source')}")

    # 系列の被覆は、上の `expected_keys`（全系列 × 全スライス + meta.json）で
    # 基盤側が過不足なく照合している。ここで metadata を見直すと、
    # マニフェストの自己申告を二度読むだけで独立した検査にならない。
    if int(metadata.get("batches", 0)) <= 0:
        raise ValueError(f"統合したバッチ数が記録されていません: {metadata.get('batches')!r}")
    sources = metadata.get("partial_manifests")
    if not isinstance(sources, dict) or len(sources) != int(metadata["batches"]):
        raise ValueError(f"partial マニフェストの出所が記録と合いません: {sources!r}")

    return SeriesCache(
        cache_id=spec.cache_id(),
        files_dir=directory,
        num_shards=num_shards,
        receipt=receipt,
        manifest_sha256=file_sha256(manifest_path),
    )


def audit_series_metadata(
    cache: SeriesCache, expected_series: list[str], spec: CtPrepSpec
) -> dict[str, int]:
    """各系列の `meta.json` を実際に読み、並び順の前提が成り立っていることを確かめる。

    `slice_order_deterministic` の実体。マニフェストのハッシュだけでは、
    中身が仕様どおりに並んでいるかは分からない。
    """
    import tarfile

    checked = 0
    duplicates = 0
    for shard in range(cache.num_shards):
        path = cache.files_dir / f"shard_{shard:03d}.tar"
        if not path.is_file():
            raise FileNotFoundError(f"シャードがありません: {path}")
        with tarfile.open(path, mode="r") as handle:
            for member in handle.getmembers():
                if not member.name.endswith("/meta.json"):
                    continue
                extracted = handle.extractfile(member)
                if extracted is None:
                    raise ValueError(f"meta.json を読めません: {member.name}")
                meta = json.loads(extracted.read())
                series_id = str(meta["series_id"])
                if cache.shard_of(series_id) != shard:
                    raise ValueError(f"系列 {series_id} が想定と違うシャードにあります: {shard}")
                if meta["spec_version"] != CT_PREP_SPEC_VERSION:
                    raise ValueError(f"系列 {series_id} の仕様版が違います")
                if len(meta["sampled_indices"]) != spec.num_slices:
                    raise ValueError(
                        f"系列 {series_id} のスライス数が仕様と違います: "
                        f"{len(meta['sampled_indices'])} != {spec.num_slices}"
                    )
                if meta["z_first"] < meta["z_last"]:
                    raise ValueError(f"系列 {series_id} の Z が頭側->尾側ではありません")
                if meta["order_source"] != "train_dicom_tags.parquet":
                    raise ValueError(f"系列 {series_id} の並び順の取得元が違います")
                duplicates += int(meta["duplicate_z"])
                checked += 1

    if checked != len(expected_series):
        raise ValueError(f"meta.json の件数が系列数と違います: {checked} != {len(expected_series)}")
    return {"series": checked, "duplicate_z_total": duplicates}
