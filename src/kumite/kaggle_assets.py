"""大容量コンペ（方式A）向けの Kaggle Dataset メタデータと決定論的 tar シャード管理。"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from kumite.provenance import file_sha256

MANIFEST_FILE_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 2
ManifestKind = Literal["partial", "complete"]


@dataclass(frozen=True)
class DatasetSpec:
    """Kaggle Dataset の `dataset-metadata.json` 仕様。

    コンペ由来データを誤って公開・CC0 化しないよう `licenses` は明示指定を必須とする。
    """

    dataset_id: str
    title: str
    licenses: tuple[str, ...]

    def __post_init__(self) -> None:
        if "/" not in self.dataset_id or not all(self.dataset_id.split("/", 1)):
            raise ValueError(f"dataset_id は 'owner/slug' 形式が必要です: {self.dataset_id!r}")
        if not self.title:
            raise ValueError("title は空にできません")
        if not self.licenses or any(not name.strip() for name in self.licenses):
            raise ValueError("licenses は空でない 1 件以上の明示指定が必要です")

    def to_payload(self) -> dict[str, object]:
        return {
            "title": self.title,
            "id": self.dataset_id,
            "licenses": [{"name": name} for name in self.licenses],
        }


def write_dataset_metadata(output: Path, spec: DatasetSpec) -> Path:
    """`dataset-metadata.json` を LF 改行で書き出す。"""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "dataset-metadata.json"
    path.write_text(json.dumps(spec.to_payload(), indent=2), encoding="utf-8", newline="\n")
    return path


def validate_dataset_metadata(output: Path, spec: DatasetSpec) -> dict[str, object]:
    """`dataset-metadata.json` が仕様と一致することを照合する。"""
    path = output / "dataset-metadata.json"
    actual = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
    if actual != spec.to_payload():
        raise ValueError(f"dataset-metadata.json の内容が仕様と一致しません: {path}")
    return actual


def shard_index(item_id: str, num_shards: int) -> int:
    """`item_id` を決定論的に `0 .. num_shards - 1` へ割り当てる。"""
    if not item_id:
        raise ValueError("item_id は空にできません")
    if num_shards <= 0:
        raise ValueError(f"num_shards は正の整数が必要です: {num_shards}")
    digest = hashlib.blake2b(item_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_shards


def validate_archive_member_name(name: str) -> str:
    """アーカイブ内の危険なパス（絶対パス・`..`・`\\`・NUL）を拒否する。"""
    if not name or "\x00" in name or "\\" in name:
        raise ValueError(f"不正なアーカイブメンバー名です: {name!r}")
    if name.startswith("/") or (len(name) >= 2 and name[1] == ":"):
        raise ValueError(f"絶対パスまたはドライブ指定は禁止です: {name!r}")
    posix = PurePosixPath(name)
    parts = posix.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"不正なパスセグメントが含まれます: {name!r}")
    if name != posix.as_posix():
        raise ValueError(f"正規化されていないアーカイブメンバー名です: {name!r}")
    return name


def write_deterministic_tar(
    output: Path, entries: Mapping[str, bytes] | Iterable[tuple[str, bytes]]
) -> str:
    """メンバー名昇順・時刻/所有者ゼロ固定で tar を書き出し、SHA-256 を返す。"""
    items: list[tuple[str, bytes]] = (
        list(cast(Mapping[str, bytes], entries).items())
        if isinstance(entries, Mapping)
        else list(entries)
    )
    items.sort(key=lambda pair: pair[0])

    seen: set[str] = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, mode="w", format=tarfile.PAX_FORMAT, pax_headers={}) as archive:
        for raw_name, payload in items:
            name = validate_archive_member_name(raw_name)
            if name in seen:
                raise ValueError(f"アーカイブメンバー名が重複しています: {name!r}")
            seen.add(name)
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            info.type = tarfile.REGTYPE
            archive.addfile(info, io.BytesIO(payload))
    return file_sha256(output)


def _check_regular_member(info: tarfile.TarInfo, seen: set[str]) -> str:
    if info.issym() or info.islnk() or not info.isreg():
        raise ValueError(f"通常ファイル以外の tar メンバーは禁止です: {info.name!r}")
    name = validate_archive_member_name(info.name)
    if name in seen:
        raise ValueError(f"tar メンバー名が重複しています: {name!r}")
    seen.add(name)
    return name


def inspect_deterministic_tar(path: Path) -> list[tuple[str, int]]:
    """tar 内の全メンバーの安全性を検査し `(name, size)` の一覧を返す。"""
    seen: set[str] = set()
    result: list[tuple[str, int]] = []
    with tarfile.open(path, mode="r:*") as archive:
        for info in archive:
            name = _check_regular_member(info, seen)
            result.append((name, int(info.size)))
    return result


def iter_tar_entries(path: Path) -> Iterator[tuple[str, bytes]]:
    """tar 内の通常ファイルを安全検査しながら `(name, bytes)` で逐次返す。"""
    seen: set[str] = set()
    with tarfile.open(path, mode="r:*") as archive:
        for info in archive:
            name = _check_regular_member(info, seen)
            stream = archive.extractfile(info)
            if stream is None:
                raise ValueError(f"tar メンバーを読み出せません: {name!r}")
            payload = stream.read()
            if len(payload) != info.size:
                raise ValueError(f"tar メンバーのサイズが一致しません: {name!r}")
            yield name, payload


def read_tar_entries(path: Path) -> dict[str, bytes]:
    """tar 内の全通常ファイルを辞書として読み込む。"""
    return dict(iter_tar_entries(path))


@dataclass(frozen=True)
class ShardRecord:
    """単一 tar シャードの証跡メタデータ。"""

    sha256: str
    size_bytes: int
    num_items: int

    def to_dict(self) -> dict[str, object]:
        return {
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "num_items": self.num_items,
        }


def write_shard_manifest(
    directory: Path,
    shards: Mapping[str, ShardRecord],
    *,
    num_shards: int,
    kind: ManifestKind = "partial",
    metadata: Mapping[str, object] | None = None,
    file_name: str = MANIFEST_FILE_NAME,
) -> tuple[Path, str]:
    """シャード群の `manifest.json` を書き出し `(path, sha256)` を返す。

    `kind` で部分バッチ出力（`"partial"`）と完成キャッシュ（`"complete"`）を明示区別する。
    """
    if num_shards <= 0:
        raise ValueError(f"num_shards は正の整数が必要です: {num_shards}")
    if kind not in ("partial", "complete"):
        raise ValueError(f"未対応の manifest kind です: {kind!r}")
    if not shards:
        raise ValueError("shards は 1 件以上必要です")
    if kind == "complete" and len(shards) != num_shards:
        raise ValueError(
            f"complete マニフェストには全 {num_shards} シャードが必要です（実際: {len(shards)}）"
        )
    payload: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "manifest_kind": kind,
        "num_shards": num_shards,
        "shards": {name: shards[name].to_dict() for name in sorted(shards)},
        "metadata": dict(metadata) if metadata is not None else {},
    }
    path = directory / file_name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    return path, file_sha256(path)


def verify_shard_manifest(
    directory: Path,
    *,
    file_name: str = MANIFEST_FILE_NAME,
    expected_kind: ManifestKind | None = None,
    expected_manifest_sha256: str | None = None,
    allow_extra_files: bool = False,
) -> dict[str, object]:
    """マニフェストに記載された個々のシャード（サイズ・SHA-256・安全性・件数）を検証する。

    注意: 本関数は部分シャードの整合性も扱えるよう、全キー被覆は検証しない。
    学習に用いる完成キャッシュの検証には必ず `verify_complete_shard_cache` を使うこと。
    """
    manifest_path = directory / file_name
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(f"シャードマニフェストがありません: {manifest_path}")
    actual_manifest_sha = file_sha256(manifest_path)
    if expected_manifest_sha256 is not None and actual_manifest_sha != expected_manifest_sha256:
        raise ValueError(
            f"マニフェストの SHA-256 が一致しません: {actual_manifest_sha} != {expected_manifest_sha256}"
        )

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("マニフェストは JSON オブジェクトである必要があります")
    manifest = cast(dict[str, object], raw)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"未対応のマニフェスト schema_version です: {manifest.get('schema_version')!r}"
        )
    kind = manifest.get("manifest_kind")
    if kind not in ("partial", "complete"):
        raise ValueError(f"不正な manifest_kind です: {kind!r}")
    if expected_kind is not None and kind != expected_kind:
        raise ValueError(f"manifest_kind が一致しません: {kind!r} != {expected_kind!r}")

    num_shards = manifest.get("num_shards")
    if type(num_shards) is not int or num_shards <= 0:
        raise ValueError(f"不正な num_shards です: {num_shards!r}")

    shards_obj = manifest.get("shards")
    if not isinstance(shards_obj, dict) or not shards_obj:
        raise ValueError("マニフェストの shards は 1 件以上のオブジェクトである必要があります")
    shards = cast(dict[str, object], shards_obj)
    if kind == "complete" and len(shards) != num_shards:
        raise ValueError(
            f"complete マニフェストのシャード数が num_shards と一致しません: {len(shards)} != {num_shards}"
        )

    expected_files = {file_name}
    for shard_name, spec_obj in shards.items():
        if not shard_name or "/" in shard_name or "\\" in shard_name:
            raise ValueError(f"不正なシャードファイル名です: {shard_name!r}")
        if not isinstance(spec_obj, dict):
            raise ValueError(f"シャード仕様がオブジェクトではありません: {shard_name!r}")
        spec = cast(dict[str, object], spec_obj)
        expected_files.add(shard_name)
        shard_path = directory / shard_name
        if shard_path.is_symlink() or not shard_path.is_file():
            raise ValueError(f"シャードが存在しないか通常ファイルではありません: {shard_path}")

        actual_size = shard_path.stat().st_size
        if spec.get("size_bytes") != actual_size:
            raise ValueError(f"シャードサイズが一致しません: {shard_name} ({actual_size})")
        actual_sha = file_sha256(shard_path)
        if spec.get("sha256") != actual_sha:
            raise ValueError(f"シャード SHA-256 が一致しません: {shard_name}")
        members = inspect_deterministic_tar(shard_path)
        if spec.get("num_items") != len(members):
            raise ValueError(f"シャード件数が一致しません: {shard_name} ({len(members)})")

    if not allow_extra_files:
        actual_entries = {entry.name for entry in directory.iterdir()}
        extra = sorted(actual_entries - expected_files)
        if extra:
            raise ValueError(f"マニフェスト未宣言のファイル・ディレクトリがあります: {extra}")
    return manifest


def verify_complete_shard_cache(
    directory: Path,
    *,
    expected_num_shards: int,
    expected_keys: Collection[str],
    shard_name_template: str = "shard_{index:03d}.tar",
    key_to_shard: Callable[[str], int] | None = None,
    expected_metadata: Mapping[str, object] | None = None,
    expected_manifest_sha256: str | None = None,
    verify_item_bytes: Callable[[str, bytes], object] | None = None,
    file_name: str = MANIFEST_FILE_NAME,
    allow_extra_files: bool = False,
) -> dict[str, object]:
    """完成キャッシュの完全性を検証する。

    以下をすべて満たさない場合は例外を送出する:
    - `manifest_kind == "complete"` かつ全 `expected_num_shards` の期待ファイル名と完全一致
    - `expected_metadata` の各キー・値が `manifest["metadata"]` と厳密一致
    - 全シャード間でキーの重複がない
    - `key_to_shard` 指定時、各キーが所定のシャードに格納されている
    - 全キー集合が `expected_keys` と厳密一致（欠落・余剰なし）
    - `verify_item_bytes` 指定時、全エントリのバイト列が検査（例: JPEG デコード）を通過
    """
    if expected_num_shards <= 0:
        raise ValueError(f"expected_num_shards は正の整数が必要です: {expected_num_shards}")
    expected_key_set = set(expected_keys)
    if len(expected_key_set) != len(expected_keys):
        raise ValueError("expected_keys に重複があります")

    manifest = verify_shard_manifest(
        directory,
        file_name=file_name,
        expected_kind="complete",
        expected_manifest_sha256=expected_manifest_sha256,
        allow_extra_files=allow_extra_files,
    )
    if manifest["num_shards"] != expected_num_shards:
        raise ValueError(
            f"num_shards が一致しません: {manifest['num_shards']!r} != {expected_num_shards}"
        )

    expected_shard_names = [shard_name_template.format(index=i) for i in range(expected_num_shards)]
    shards = cast(dict[str, object], manifest["shards"])
    if sorted(shards.keys()) != sorted(expected_shard_names):
        missing_s = sorted(set(expected_shard_names) - set(shards.keys()))
        extra_s = sorted(set(shards.keys()) - set(expected_shard_names))
        raise ValueError(f"シャード集合が一致しません: missing={missing_s}, extra={extra_s}")

    meta_obj = manifest.get("metadata")
    if not isinstance(meta_obj, dict):
        raise ValueError("マニフェストの metadata がオブジェクトではありません")
    meta = cast(dict[str, object], meta_obj)
    if expected_metadata is not None:
        for key, expected_val in expected_metadata.items():
            if key not in meta:
                raise ValueError(f"マニフェスト metadata に必須キーがありません: {key!r}")
            if meta[key] != expected_val:
                raise ValueError(
                    f"マニフェスト metadata[{key!r}] が期待値と一致しません: "
                    f"{meta[key]!r} != {expected_val!r}"
                )

    seen_keys: dict[str, str] = {}
    for idx, shard_name in enumerate(expected_shard_names):
        shard_path = directory / shard_name
        for item_key, payload in iter_tar_entries(shard_path):
            if item_key in seen_keys:
                raise ValueError(
                    f"シャード間でキーが重複しています: {item_key!r} "
                    f"({seen_keys[item_key]} と {shard_name})"
                )
            if key_to_shard is not None:
                assigned = key_to_shard(item_key)
                if assigned != idx:
                    raise ValueError(
                        f"キー {item_key!r} の所属シャードが不正です: "
                        f"実際={idx} ({shard_name}), 期待={assigned}"
                    )
            if verify_item_bytes is not None:
                verify_item_bytes(item_key, payload)
            seen_keys[item_key] = shard_name

    actual_key_set = set(seen_keys.keys())
    if actual_key_set != expected_key_set:
        missing_k = sorted(expected_key_set - actual_key_set)
        extra_k = sorted(actual_key_set - expected_key_set)
        raise ValueError(
            f"画像キー集合が正本と一致しません: "
            f"missing={len(missing_k)} (例: {missing_k[:3]}), "
            f"extra={len(extra_k)} (例: {extra_k[:3]})"
        )
    return manifest


def merge_partial_manifests(
    directory: Path,
    *,
    partial_manifest_names: Iterable[str],
    num_shards: int,
    expected_keys: Collection[str],
    consistent_metadata_keys: Iterable[str],
    shard_name_template: str = "shard_{index:03d}.tar",
    key_to_shard: Callable[[str], int] | None = None,
    verify_item_bytes: Callable[[str, bytes], object] | None = None,
    output_file_name: str = MANIFEST_FILE_NAME,
    remove_partial_after_merge: bool = False,
) -> tuple[Path, str, dict[str, object]]:
    """複数の部分マニフェスト（`partial`）の契約一致を照合し、完成マニフェストを生成する。

    異なる前処理バージョンや依存 wheel で作られたシャードの混合を拒否する。
    """
    names = sorted(partial_manifest_names)
    if not names:
        raise ValueError("partial_manifest_names は 1 件以上必要です")
    final_path = directory / output_file_name
    if final_path.exists() or final_path.is_symlink():
        raise FileExistsError(
            f"既存の完成マニフェストは上書きできません（先に別ディレクトリへ配置してください）: {final_path}"
        )
    consistent_keys = tuple(sorted(set(consistent_metadata_keys)))

    merged_shards: dict[str, ShardRecord] = {}
    reference_meta: dict[str, object] | None = None
    partial_sources: dict[str, str] = {}

    for name in names:
        partial_path = directory / name
        partial_sha = file_sha256(partial_path)
        partial = verify_shard_manifest(
            directory,
            file_name=name,
            expected_kind="partial",
            expected_manifest_sha256=partial_sha,
            allow_extra_files=True,
        )
        if partial["num_shards"] != num_shards:
            raise ValueError(
                f"部分マニフェスト {name} の num_shards が一致しません: {partial['num_shards']!r}"
            )
        meta_obj = partial.get("metadata")
        if not isinstance(meta_obj, dict):
            raise ValueError(f"部分マニフェスト {name} の metadata が不正です")
        meta = cast(dict[str, object], meta_obj)
        extracted: dict[str, object] = {}
        for k in consistent_keys:
            if k not in meta:
                raise ValueError(f"部分マニフェスト {name} に必須 metadata キーがありません: {k!r}")
            extracted[k] = meta[k]
        if reference_meta is None:
            reference_meta = extracted
        elif extracted != reference_meta:
            raise ValueError(
                f"部分マニフェスト {name} の前処理契約が他バッチと一致しません（異なる版の混合禁止）"
            )

        shards = cast(dict[str, dict[str, object]], partial["shards"])
        for shard_name, spec in shards.items():
            if shard_name in merged_shards:
                raise ValueError(f"シャード {shard_name!r} が複数バッチで重複しています")
            merged_shards[shard_name] = ShardRecord(
                sha256=str(spec["sha256"]),
                size_bytes=int(str(spec["size_bytes"])),
                num_items=int(str(spec["num_items"])),
            )
        partial_sources[name] = partial_sha

    if len(merged_shards) != num_shards:
        raise ValueError(
            f"統合後のシャード数が num_shards と一致しません: {len(merged_shards)} != {num_shards}"
        )

    assert reference_meta is not None
    combined_meta = dict(reference_meta)
    combined_meta["partial_manifests"] = partial_sources

    tmp_name = f".tmp-manifest-{uuid.uuid4().hex}.json"
    tmp_path, out_sha = write_shard_manifest(
        directory,
        merged_shards,
        num_shards=num_shards,
        kind="complete",
        metadata=combined_meta,
        file_name=tmp_name,
    )
    try:
        verified = verify_complete_shard_cache(
            directory,
            expected_num_shards=num_shards,
            expected_keys=expected_keys,
            shard_name_template=shard_name_template,
            key_to_shard=key_to_shard,
            expected_metadata=reference_meta,
            expected_manifest_sha256=out_sha,
            verify_item_bytes=verify_item_bytes,
            file_name=tmp_name,
            allow_extra_files=True,
        )
        tmp_path.replace(final_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if remove_partial_after_merge:
        for name in names:
            (directory / name).unlink()
        verify_shard_manifest(
            directory,
            file_name=output_file_name,
            expected_kind="complete",
            expected_manifest_sha256=out_sha,
            allow_extra_files=False,
        )
    return final_path, out_sha, verified
