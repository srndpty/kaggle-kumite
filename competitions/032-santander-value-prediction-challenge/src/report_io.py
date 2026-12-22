"""`analysis/` の JSON を、上書きせずに書き、読み取り専用で照合する。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from data import COMPETITION_DIR

from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256

ANALYSIS_DIR = COMPETITION_DIR / "analysis"


def loaded_code_files() -> dict[str, str]:
    """読み込み済みのモジュールのうち、このコンペの src/ と src/kumite にあるファイルのハッシュ。"""
    roots = (COMPETITION_DIR / "src", REPO_ROOT / "src")
    found = {Path(f).resolve() for m in sys.modules.values() if (f := getattr(m, "__file__", None))}
    return {
        path.relative_to(REPO_ROOT).as_posix(): file_sha256(path)
        for path in sorted(found)
        if any(path.is_relative_to(root) for root in roots)
    }


def run_report(compute: Callable[[], dict[str, Any]]) -> None:
    """--write <ID> は新規作成だけ、--audit <ID> は再計算して一致を確かめるだけ。

    集計値が 1 つでも違えば失敗する。コードだけが変わったときは、変わったファイルを表示する。
    """
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", metavar="ID")
    mode.add_argument("--audit", metavar="ID")
    args = parser.parse_args()
    path = ANALYSIS_DIR / f"{args.write or args.audit}.json"
    if args.write and path.exists():
        raise FileExistsError(f"{path} は既にあります。別の ID を使ってください")
    code_files = loaded_code_files()
    document = {"code_files": code_files, **compute()}
    text = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.write:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(text)
        return
    saved, actual = json.loads(path.read_text(encoding="utf-8")), json.loads(text)
    saved_code = saved.pop("code_files")
    del actual["code_files"]
    if saved != actual:
        raise ValueError(f"{path} と再計算の結果が一致しません")
    names = sorted(saved_code.keys() | code_files.keys())
    changed = [name for name in names if saved_code.get(name) != code_files.get(name)]
    print(f"集計値は一致しました: {path}")
    print(f"記録時から変わったコード: {changed or 'なし'}")
