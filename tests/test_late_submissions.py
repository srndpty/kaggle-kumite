from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from kumite.late_submissions import match_file_time, match_local_file, match_official
from kumite.provenance import file_sha256

Row = dict[str, Any]


def _case(tmp_path: Path) -> tuple[Row, Row, Path]:
    path = tmp_path / "s.csv"
    path.write_text("id,y\n1,2\n", encoding="utf-8")
    made = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    os.utime(path, (made.timestamp(), made.timestamp()))
    official: Row = {
        "ref": 7,
        "fileName": "s.csv",
        "totalBytes": path.stat().st_size,
        "description": "d",
        "status": "COMPLETE",
        "date": "2026-01-01T00:01:00.500Z",
        "publicScore": "0.5",
        "privateScore": "0.4",
    }
    record: Row = {
        "submission_ref": 7,
        "file_name": "s.csv",
        "file_bytes": path.stat().st_size,
        "file_sha256": file_sha256(path),
        "file_mtime_utc": made.isoformat(),
        "description": "d",
        "status": "COMPLETE",
        "submitted_at_utc": "2026-01-01T00:01:00.500+00:00",
        "public_score": 0.5,
        "private_score": 0.4,
    }
    return record, official, path


def test_matching_record_passes(tmp_path: Path) -> None:
    record, official, path = _case(tmp_path)
    match_official([record], [official])
    match_local_file(record, path)
    match_file_time(record, path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fileName", "other.csv"),
        ("totalBytes", 1),
        ("description", "x"),
        ("status", "ERROR"),
        ("date", "2026-01-01T00:02:00Z"),
        ("publicScore", "0.51"),
        ("privateScore", "0.41"),
        ("ref", 8),
        ("ref", "7"),
    ],
)
def test_official_mismatch_is_rejected(tmp_path: Path, field: str, value: object) -> None:
    record, official, _ = _case(tmp_path)
    with pytest.raises(ValueError):
        match_official([record], [{**official, field: value}])


def test_missing_and_duplicate_submissions_are_rejected(tmp_path: Path) -> None:
    record, official, _ = _case(tmp_path)
    with pytest.raises(ValueError, match="提出番号が違います"):
        match_official([record], [official, {**official, "ref": 8}])
    with pytest.raises(ValueError, match="重複"):
        match_official([record, record], [official])


def test_changed_local_file_is_rejected(tmp_path: Path) -> None:
    record, _, path = _case(tmp_path)
    path.write_text("id,y\n1,3\n", encoding="utf-8")  # 同じバイト数
    with pytest.raises(ValueError, match="ハッシュ"):
        match_local_file(record, path)
    with pytest.raises(ValueError, match="更新日時"):
        match_file_time(record, path)


def test_file_made_after_submission_is_rejected(tmp_path: Path) -> None:
    record, _, path = _case(tmp_path)
    with pytest.raises(ValueError, match="提出日時より後"):
        match_file_time({**record, "submitted_at_utc": "2025-12-31T23:59:59Z"}, path)
