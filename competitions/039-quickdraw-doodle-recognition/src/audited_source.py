"""計画を監査した時点のコードを復元し、そのコードで export する。

export は、CV の学習時と同じソースを要求する（共通ゲートと `experiment.read_audit`）。学習の後でコードを変えた
計画（P4 の計画。P6 で `models.py` と `render.py` を変えた）は、いまのコードでは export できない。
監査も共通ゲートも緩めず、監査記録のハッシュと一致する版を git の履歴から取り出し、別の場所で
その版の `experiment.py --export` をそのまま実行する。データと成果物だけを、元の場所へつなぐ。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import experiment
from experiment import load_plan

from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256

LINKED = ("data", "outputs")
Recover = Callable[[str, str], bytes]


def audited_files(plan_file: str) -> dict[str, str]:
    """計画の監査記録にある、ファイル名 → SHA-256。"""
    root = experiment.COMPETITION_DIR
    path = root / load_plan(root, plan_file).audit_file
    return json.loads(path.read_text(encoding="utf-8"))["source_files"]


def changed_files(plan_file: str) -> list[str]:
    """監査した時点から内容が変わったファイル。"""
    root = experiment.COMPETITION_DIR
    return [n for n, digest in audited_files(plan_file).items() if file_sha256(root / n) != digest]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True).stdout


def recover_from_git(name: str, digest: str) -> bytes:
    """履歴の中から、内容の SHA-256 が監査記録と一致する版を探す。"""
    path = (experiment.CODE_DIR / name).relative_to(REPO_ROOT).as_posix()
    for commit in _git("log", "--full-history", "--format=%H", "HEAD", "--", path).decode().split():
        found = subprocess.run(
            ["git", "show", f"{commit}:{path}"], cwd=REPO_ROOT, capture_output=True
        )
        if found.returncode == 0 and hashlib.sha256(found.stdout).hexdigest() == digest:
            return found.stdout
    raise ValueError(f"{name}: 監査した版（{digest[:12]}…）が git の履歴にありません")


def _link(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))  # 権限の要らないディレクトリの接続
    else:
        link.symlink_to(target, target_is_directory=True)


def _unlink(link: Path) -> None:
    """つないだ先には触れず、接続だけを外す。"""
    if link.is_junction():
        link.rmdir()
    elif link.is_symlink():
        link.unlink()


@contextmanager
def audited_workspace(plan_file: str, recover: Recover = recover_from_git) -> Generator[Path]:
    """監査時点のコード・計画・監査記録を置き、データと成果物をつないだ一時ディレクトリ。"""
    root = experiment.COMPETITION_DIR
    contents: dict[str, bytes] = {}
    for name, digest in audited_files(plan_file).items():
        current = (root / name).read_bytes()
        same = hashlib.sha256(current).hexdigest() == digest
        contents[name] = current if same else recover(name, digest)
        if hashlib.sha256(contents[name]).hexdigest() != digest:
            raise ValueError(f"{name}: 復元した内容が監査記録と一致しません")
    parent = Path(tempfile.mkdtemp(prefix="quickdraw-audited-"))
    work = parent / root.name
    try:
        work.mkdir()
        for name, raw in contents.items():
            (work / name).parent.mkdir(exist_ok=True)
            (work / name).write_bytes(raw)
        for name in (load_plan(root, plan_file).audit_file, "experiments.jsonl"):
            (work / name).parent.mkdir(exist_ok=True)
            shutil.copy2(root / name, work / name)
        for name in LINKED:
            _link(work / name, root / name)
        yield work
    finally:
        for name in LINKED:
            _unlink(work / name)
        if any((work / name).exists() for name in LINKED):
            raise RuntimeError(f"接続を外せなかったので、一時ディレクトリを残します: {work}")
        shutil.rmtree(parent)


def export_with_audited_source(
    export_id: str, plan_file: str, receipt: str, recover: Recover = recover_from_git
) -> Path:
    """監査時点の `experiment.py --export` を別プロセスで実行する。検査はその版のものが全て動く。"""
    with audited_workspace(plan_file, recover) as work:
        subprocess.run(
            [
                sys.executable,
                str(work / "src" / "experiment.py"),
                *("--export", export_id, "--plan", plan_file, "--receipt", receipt),
            ],
            cwd=work,
            check=True,
        )
    return experiment.COMPETITION_DIR / "outputs" / "exports" / "outputs" / "runs" / export_id
