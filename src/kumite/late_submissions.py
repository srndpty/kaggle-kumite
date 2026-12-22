"""Late Submission の記録と、Kaggle の提出一覧・手元のファイルの照合。

Kaggle の API は提出ファイルのハッシュを返さない。提出一覧で照合できるのは、提出番号・ファイル名・バイト数・
日時・説明・採点状態・スコアまでで、提出した中身が手元のファイルと同じことは、これらの一致からの推定になる。

#032 の `src/late.py` と同じ照合である。#032 の分析記録がそのファイルのハッシュを固定しているので、
元のファイルは残し、以後のコンペはこちらを使う。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kumite.provenance import file_sha256

# 提出一覧の項目 → 提出記録の項目
OFFICIAL_FIELDS = {
    "fileName": "file_name",
    "totalBytes": "file_bytes",
    "description": "description",
    "status": "status",
}


def parse_utc(text: str) -> datetime:
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError(f"時差の表記がありません: {text}")
    return parsed.astimezone(UTC)


def expect_equal(ref: object, what: str, actual: object, recorded: object) -> None:
    if actual != recorded:
        raise ValueError(f"提出 {ref}: {what}が一致しません（{actual!r} と {recorded!r}）")


def match_official(
    records: Sequence[Mapping[str, Any]], observed: Sequence[Mapping[str, Any]]
) -> None:
    """全ての提出記録と提出一覧を、数値の提出番号で 1 対 1 に照合する。過不足も失敗にする。"""
    rows = {row["ref"]: row for row in observed}
    refs = [r["submission_ref"] for r in records]
    if len(set(refs)) != len(refs) or len(rows) != len(observed):
        raise ValueError("提出番号が重複しています")
    if any(type(ref) is not int for ref in (*refs, *rows)):
        raise ValueError("提出番号が整数ではありません")
    if set(refs) != set(rows):
        raise ValueError(f"記録と提出一覧の提出番号が違います: {sorted(set(refs) ^ set(rows))}")
    for record in records:
        ref = record["submission_ref"]
        row = rows[ref]
        expect_equal(ref, "採点状態", row["status"], "COMPLETE")
        for official, own in OFFICIAL_FIELDS.items():
            expect_equal(ref, own, row[official], record[own])
        expect_equal(ref, "提出日時", parse_utc(row["date"]), parse_utc(record["submitted_at_utc"]))
        for side in ("public", "private"):
            expect_equal(ref, f"{side} スコア", float(row[f"{side}Score"]), record[f"{side}_score"])


def match_local_file(record: Mapping[str, Any], path: Path) -> None:
    """手元の提出ファイルが、記録と同じ名前・ハッシュ・バイト数であること。"""
    ref = record["submission_ref"]
    expect_equal(ref, "手元のファイル名", path.name, record["file_name"])
    expect_equal(ref, "手元のファイルのバイト数", path.stat().st_size, record["file_bytes"])
    expect_equal(ref, "手元のファイルのハッシュ", file_sha256(path), record["file_sha256"])


def match_file_time(record: Mapping[str, Any], path: Path) -> None:
    """手元の提出ファイルの更新日時が記録と一致し、提出より前であること。"""
    ref = record["submission_ref"]
    made = datetime.fromtimestamp(int(path.stat().st_mtime), UTC)
    expect_equal(ref, "手元のファイルの更新日時", made, parse_utc(record["file_mtime_utc"]))
    if made > parse_utc(record["submitted_at_utc"]):
        raise ValueError(f"提出 {ref}: ファイルの更新日時が提出日時より後です")
