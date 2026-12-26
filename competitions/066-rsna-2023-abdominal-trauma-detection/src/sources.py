"""#066 の原本記録。ローカルに置いた公式ファイルのサイズと SHA-256 を残し、以後は照合する。

取得元は Kaggle の公式コンペデータ（`kaggle competitions download -f <name>`）なので、
取得元固定（`upstream_pinned`）ではなくローカル観測（`local_observed`）として記録する。

**初回作成と検証を分ける。** 既存の記録があるときは決して上書きせず、照合だけを行う。
上書きできてしまうと、原本が差し替えられたことに気付けなくなる。

実行（リポジトリの根で）:
- 初回作成: `uv run python competitions/066-.../src/sources.py --create`
- 照合: `uv run python competitions/066-.../src/sources.py`
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data import ANALYSIS_DIR, COMPETITION_SLUG, DATA_DIR, LOCAL_FILES

from kumite.provenance import file_sha256

RECORD_PATH = ANALYSIS_DIR / "p0-sources.json"


def observe() -> dict[str, dict[str, Any]]:
    """いま手元にあるファイルのサイズと SHA-256 を測る。"""
    files: dict[str, dict[str, Any]] = {}
    for name in LOCAL_FILES:
        path = DATA_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"原本がありません: {path}")
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    return files


def source_digest() -> dict[str, Any]:
    files = observe()
    return {
        "competition": COMPETITION_SLUG,
        "hash_origin": "local_observed",
        "observed_at": datetime.now(UTC).strftime("%Y-%m-%d"),
        "note": (
            "生データ 460.34 GB / 1,500,872 ファイルのうち、ローカルに置くのはラベル系 CSV のみ。"
            "deprecated_files/ の旧版は使わない。"
        ),
        "files": files,
        "total_bytes": sum(entry["bytes"] for entry in files.values()),
    }


def verify_sources(record_path: Path = RECORD_PATH) -> dict[str, Any]:
    """記録と手元の原本が一致することを確かめる。不一致なら例外にする。

    P1・P2 の入口から呼ぶ。記録が無ければ、黙って通さずに作成を促す。
    """
    if not record_path.is_file():
        raise FileNotFoundError(
            f"原本の記録がありません: {record_path}（先に --create で作成すること）"
        )
    record: dict[str, Any] = json.loads(record_path.read_text(encoding="utf-8"))
    recorded: dict[str, dict[str, Any]] = record["files"]
    current = observe()

    problems: list[str] = []
    for name in sorted(set(recorded) | set(current)):
        if name not in recorded:
            problems.append(f"{name}: 記録に無いファイルが手元にある")
        elif name not in current:
            problems.append(f"{name}: 記録にあるファイルが手元に無い")
        elif recorded[name]["sha256"] != current[name]["sha256"]:
            problems.append(
                f"{name}: SHA-256 が違う（記録 {recorded[name]['sha256'][:12]}… / "
                f"手元 {current[name]['sha256'][:12]}…）"
            )
        elif recorded[name]["bytes"] != current[name]["bytes"]:
            problems.append(
                f"{name}: サイズが違う（記録 {recorded[name]['bytes']} / 手元 {current[name]['bytes']}）"
            )
    if problems:
        raise ValueError("原本が記録と一致しません:\n  " + "\n  ".join(problems))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create", action="store_true", help="記録が無いときに新規作成する（既存は上書きしない）"
    )
    args = parser.parse_args()

    if RECORD_PATH.is_file():
        verify_sources()
        print(f"原本は記録と一致しました: {RECORD_PATH}")
        return
    if not args.create:
        raise SystemExit(f"記録がありません: {RECORD_PATH}（作成するなら --create）")

    digest = source_digest()
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    RECORD_PATH.write_text(
        json.dumps(digest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    print(json.dumps(digest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
