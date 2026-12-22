"""#039 Quick, Draw! の原本取得（simplified だけ）。

`dev download 39` は train_raw（219GB）まで取得するので使わない。ここでは train_simplified の 340 ファイル・
test_simplified.csv・sample_submission.csv だけを、1 ファイルずつ直列に取得する（並列照会は 403/429 を招く）。
途中で止まっても、サイズが一覧と一致するファイルは飛ばして再開できる。

実行方法（リポジトリの根で）:
    uv run --with kaggle==2.2.6 python competitions/039-quickdraw-doodle-recognition/src/download.py

全件そろったら、名前・サイズ・SHA-256 を `source_files.json`（Git 管理）へ書く。既にあれば照合だけ行う。
"""

from __future__ import annotations

import importlib
import json
import shutil
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import requests

from kumite.provenance import file_sha256

COMPETITION = "quickdraw-doodle-recognition"
COMPETITION_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = COMPETITION_DIR / "data"
MANIFEST = COMPETITION_DIR / "source_files.json"
TRAIN_PREFIX = "train_simplified/"
SINGLE_FILES = ("test_simplified.csv", "sample_submission.csv")
N_CLASSES = 340
MAX_ATTEMPTS = 6
RETRY_STATUS = (429, 500, 502, 503, 504)
# 公式クライアントの版。1.7.4.2 はサブフォルダ内のファイル（train_simplified/...）が 404 になる。
# 2.2.6 で取れることを 2026-12-22 に確かめた。CLI は起動に毎回 20 秒近くかかるので、
# 1 プロセスの中で使い回す。
CLIENT_VERSION = "2.2.6"


def is_wanted(name: str) -> bool:
    return name.startswith(TRAIN_PREFIX) or name in SINGLE_FILES


def connect() -> Any:
    if version("kaggle") != CLIENT_VERSION:
        raise RuntimeError(f"kaggle=={CLIENT_VERSION} が必要です（冒頭の実行方法を参照）")
    api = importlib.import_module("kaggle.api.kaggle_api_extended").KaggleApi()
    api.authenticate()
    return api


def with_retry[T](label: str, action: Callable[[], T]) -> T:
    """一時的な失敗（429・5xx・接続断）だけ、待ち時間を延ばしながら再試行する。404 などはすぐ止める。"""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return action()
        except requests.RequestException as error:
            status = None if error.response is None else error.response.status_code
            if status is not None and status not in RETRY_STATUS:
                raise
            wait = 30 * 2**attempt
            print(f"{label}: 一時的な失敗（{status}）。{wait} 秒待つ", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{label}: {MAX_ATTEMPTS} 回失敗しました")


def list_files(api: Any) -> dict[str, int]:
    sizes: dict[str, int] = {}
    token: str | None = None
    while True:
        page = with_retry(
            "一覧",
            partial(api.competition_list_files, COMPETITION, page_token=token, page_size=200),
        )
        sizes.update({f.name: int(f.total_bytes) for f in page.files if is_wanted(f.name)})
        token = page.next_page_token
        if not token:
            break
        time.sleep(1)
    n_train = sum(name.startswith(TRAIN_PREFIX) for name in sizes)
    if n_train != N_CLASSES or not set(SINGLE_FILES) <= set(sizes):
        raise ValueError(f"ファイル一覧が想定と違います（train {n_train} 件）")
    return dict(sorted(sizes.items()))


def fetch(api: Any, name: str, size: int) -> None:
    dest = DATA_DIR / name
    tmp = DATA_DIR / "_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with_retry(
        name,
        partial(
            api.competition_download_file, COMPETITION, name, path=str(tmp), force=True, quiet=True
        ),
    )
    got = [p for p in tmp.rglob("*") if p.is_file()]
    if len(got) != 1:
        raise ValueError(f"{name}: 取得物が 1 件ではありません（{got}）")
    path = got[0]
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            if zf.namelist() != [dest.name]:
                raise ValueError(f"{name}: zip の中身が想定と違います（{zf.namelist()}）")
            # zip が拡張子 .csv のまま保存されることがある。同じ場所へ展開すると zip 自身を上書きする
            path = Path(zf.extract(dest.name, tmp / "extracted"))
    if path.stat().st_size != size:
        raise ValueError(f"{name}: サイズ {path.stat().st_size} が一覧の {size} と違います")
    dest.parent.mkdir(parents=True, exist_ok=True)
    path.replace(dest)
    shutil.rmtree(tmp)


def hash_files(names: list[str]) -> dict[str, dict[str, object]]:
    with ThreadPoolExecutor(8) as pool:
        digests = list(pool.map(lambda n: file_sha256(DATA_DIR / n), names))
    return {
        n: {"bytes": (DATA_DIR / n).stat().st_size, "sha256": d}
        for n, d in zip(names, digests, strict=True)
    }


def main() -> None:
    api = connect()
    sizes = list_files(api)
    todo = [n for n, s in sizes.items() if not _complete(n, s)]
    print(
        f"全 {len(sizes)} 件（{sum(sizes.values()) / 1e9:.1f}GB）、未取得 {len(todo)} 件",
        flush=True,
    )
    for i, name in enumerate(todo, 1):
        t0 = time.perf_counter()
        fetch(api, name, sizes[name])
        print(f"[{i}/{len(todo)}] {name} {time.perf_counter() - t0:.1f}s", flush=True)
    files = hash_files(list(sizes))
    if MANIFEST.exists():
        if json.loads(MANIFEST.read_text(encoding="utf-8"))["files"] != files:
            raise ValueError("取得した原本が source_files.json と一致しません")
        print("source_files.json と一致")
        return
    doc = {"competition": COMPETITION, "hash_origin": "local_observed", "files": files}
    MANIFEST.write_text(
        json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"書き出し: {MANIFEST.name}")


def _complete(name: str, size: int) -> bool:
    path = DATA_DIR / name
    return path.is_file() and path.stat().st_size == size


if __name__ == "__main__":
    main()
