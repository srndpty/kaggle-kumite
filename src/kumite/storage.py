"""コンペの `data` / `outputs` を別ドライブへ退避し、元の場所にディレクトリリンクを張る。

`data` と `outputs` は git 管理外で、合計が数百GB になる。作業ドライブを空けるため、
実体を退避先（既定 `D:/KaggleKumiteStorage`）に置き、コンペのディレクトリからはリンクで参照する。
移動は「コピー → 相対パスとサイズの照合 → 元を削除 → リンク」の順で行い、
照合に失敗したときは元を残したまま止める。

Windows ではリンクに junction を使う。symlink と違って特権や開発者モードが要らず、
これまで手作業で張られてきた 130 本余りのリンクも junction である。
"""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Kind = Literal["data", "outputs"]
Placement = Literal["link", "real", "missing"]

ENV_STORAGE_ROOT = "KUMITE_STORAGE_ROOT"
DEFAULT_STORAGE_ROOT = Path("D:/KaggleKumiteStorage")
RELOCATABLE: tuple[Kind, ...] = ("data", "outputs")
# junction の readlink はこの接頭辞を付けて返す。
_WIN_LONG_PATH_PREFIX = "\\\\?\\"


def storage_root() -> Path:
    """退避先。環境変数 `KUMITE_STORAGE_ROOT` があればそれを使う。"""
    value = os.environ.get(ENV_STORAGE_ROOT)
    return Path(value) if value else DEFAULT_STORAGE_ROOT


@dataclass(frozen=True)
class Placed:
    """コンペ 1 件の `data` または `outputs` の所在。"""

    dir_name: str
    kind: Kind
    placement: Placement
    link_target: Path | None


def is_link(path: Path) -> bool:
    """symlink または junction なら真。"""
    return path.is_symlink() or path.is_junction()


def placement_of(path: Path) -> Placement:
    """`link`（リンク）、`real`（実体）、`missing`（無い）のどれか。"""
    if is_link(path):
        return "link"
    if path.exists():
        return "real"
    return "missing"


def link_target(path: Path) -> Path | None:
    """リンクの指す先。リンクでなければ None。"""
    if not is_link(path):
        return None
    return Path(str(path.readlink()).removeprefix(_WIN_LONG_PATH_PREFIX))


def same_path(left: Path, right: Path) -> bool:
    """大文字小文字と区切り文字の違いを無視してパスを比べる（Windows の手作業リンク対策）。"""
    return os.path.normcase(str(left)) == os.path.normcase(str(right))


def make_link(link: Path, target: Path) -> None:
    """`link` が `target` を指すディレクトリリンクを作る。"""
    if os.name == "nt":
        # mklink は cmd の組み込みコマンドなので cmd 経由で呼ぶ。
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(target, target_is_directory=True)


def survey(competitions_dir: Path) -> list[Placed]:
    """全コンペの `data` / `outputs` の所在を、ディレクトリ名の順に返す。"""
    found: list[Placed] = []
    for directory in sorted(p for p in competitions_dir.iterdir() if p.is_dir()):
        for kind in RELOCATABLE:
            path = directory / kind
            found.append(Placed(directory.name, kind, placement_of(path), link_target(path)))
    return found


def file_sizes(root: Path) -> dict[str, int]:
    """ディレクトリ配下の「相対パス → バイト数」。リンクは辿らず、その有無だけを見る。"""
    sizes: dict[str, int] = {}
    for path in root.rglob("*"):
        if is_link(path):
            sizes[path.relative_to(root).as_posix()] = -1
        elif path.is_file():
            sizes[path.relative_to(root).as_posix()] = path.stat().st_size
    return sizes


def tree_size(root: Path) -> tuple[int, int]:
    """(合計バイト数, ファイル数)。"""
    sizes = [size for size in file_sizes(root).values() if size >= 0]
    return sum(sizes), len(sizes)


def _copy_tree(src: Path, dest: Path) -> None:
    shutil.copytree(src, dest, symlinks=True, dirs_exist_ok=True)


def relocate(competition_dir: Path, kind: Kind, root: Path) -> Placed:
    """`competition_dir / kind` を `root` 配下へ移し、元の場所にリンクを張る。

    既にリンクなら何もしない。実体が無ければ退避先に空のディレクトリを作ってリンクを張る。
    退避先に中身があるときと、コピー後の照合に失敗したときは、元を残して例外を投げる。
    """
    if kind not in RELOCATABLE:
        raise ValueError(f"退避できる対象ではありません: {kind}")
    src = competition_dir / kind
    dest = root / competition_dir.name / kind
    placement = placement_of(src)

    if placement == "link":
        current = link_target(src)
        if current is None or not same_path(current, dest):
            raise RuntimeError(f"リンクの指す先が退避先と違います: {src} -> {current}")
        return Placed(competition_dir.name, kind, "link", current)

    if placement == "real":
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f"退避先が空ではありません: {dest}")
        before = file_sizes(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _copy_tree(src, dest)
        after = file_sizes(dest)
        if before != after:
            raise RuntimeError(
                f"コピーの照合に失敗しました（元は残しています）: {src} -> {dest}"
                f" / 元 {len(before)} 件・退避先 {len(after)} 件"
            )
        shutil.rmtree(src)
    else:
        dest.mkdir(parents=True, exist_ok=True)

    make_link(src, dest)
    return Placed(competition_dir.name, kind, "link", dest)
