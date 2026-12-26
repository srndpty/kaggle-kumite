"""宣言した Python ソースの静的 import を、指定されたリポジトリ内で照合する。"""

import ast
import tokenize
from collections.abc import Iterable, Iterator
from pathlib import Path


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _walk_runtime_ast(node: ast.AST) -> Iterator[ast.AST]:
    """`if TYPE_CHECKING:` ブロックを除いて AST を走査する。"""
    yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and _is_type_checking_guard(child.test):
            for branch in child.orelse:
                yield from _walk_runtime_ast(branch)
            continue
        yield from _walk_runtime_ast(child)


def imported_top_level_modules(root: Path, files: Iterable[str]) -> frozenset[str]:
    """宣言済み Python ファイルのトップレベル import 名を収集する（補助的な矛盾検出用）。

    注意: 静的 import 解析は特性宣言との明白な矛盾を検出する補助機構であり、
    特定の import が存在しないことをもって外部モデル・派生資産・複数実行経路の
    不在を証明するものではない（動的 import、共通ヘルパー経由、別ライブラリ、
    subprocess 呼び出しなどは検出できない）。`if TYPE_CHECKING:` は誤拒否を避けるため除外する。
    """
    modules: set[str] = set()
    resolved_root = root.resolve()
    for name in sorted(set(files)):
        source = (resolved_root / name).resolve()
        if source.suffix != ".py" or not source.is_file():
            continue
        with tokenize.open(source) as file:
            tree = ast.parse(file.read(), filename=name)
        for node in _walk_runtime_ast(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top:
                        modules.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top:
                    modules.add(top)
    return frozenset(modules)


def _module_files(base: Path, parts: tuple[str, ...]) -> Iterator[Path]:
    for end in range(1, len(parts) + 1):
        package = base.joinpath(*parts[:end], "__init__.py")
        if package.is_file():
            yield package
    if parts:
        module = base.joinpath(*parts).with_suffix(".py")
        if module.is_file():
            yield module


def _imports(
    tree: ast.AST, source: Path, import_roots: tuple[Path, ...]
) -> Iterator[tuple[Path, tuple[str, ...]]]:
    for node in _walk_runtime_ast(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for base in import_roots:
                    yield base, tuple(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            parts = tuple(node.module.split(".")) if node.module else ()
            bases: tuple[Path, ...]
            if node.level > 0:
                if node.level > len(source.parents):
                    continue
                bases = (source.parents[node.level - 1],)
            else:
                bases = import_roots
            for base in bases:
                yield base, parts
                for alias in node.names:
                    if alias.name != "*":
                        yield base, (*parts, alias.name)


def verify_local_imports(root: Path, declared: set[str], import_roots: tuple[str, ...]) -> None:
    """静的 import で参照するローカルモジュールとパッケージ初期化ファイルを検査する。"""
    if not import_roots:
        raise ValueError("Python の検索ルートがありません")
    roots = tuple((root / name).resolve() for name in import_roots)
    for base in roots:
        if not base.is_relative_to(root) or not base.is_dir():
            raise ValueError(f"Python の検索ルートが不正です: {base}")

    for name in sorted(declared):
        source = root / name
        if source.suffix != ".py":
            continue
        with tokenize.open(source) as file:
            tree = ast.parse(file.read(), filename=name)
        for base, parts in _imports(tree, source, roots):
            if not base.is_relative_to(root):
                raise ValueError(f"{name}: 相対 import がソースルートの外を参照しています")
            for imported in _module_files(base, parts):
                relative = imported.relative_to(root).as_posix()
                if relative not in declared:
                    raise ValueError(f"{name}: 未宣言のローカル import: {relative}")


def kumite_source_files(repo: Path) -> tuple[str, ...]:
    """`SourceSpec` で共通基盤（`src/kumite/*.py`）を追跡するための POSIX 相対パス一覧。

    `verify_local_imports` は宣言されていないローカル import を拒否するので、
    共通基盤を使う run は `src/kumite` 全体を宣言する必要がある。

    #064・#065 は同じ内容を各自の `src/inputs.py` に持っている。そちらを呼び出しに
    書き換えるとファイルのハッシュが変わり、公開済み解析 manifest の `code_files` に
    記録された値と食い違って再監査契約が崩れるため、移行していない。
    新しいコンペはこちらを使う（3 度目のコピーを作らない）。
    """
    kumite_dir = repo / "src" / "kumite"
    if not kumite_dir.is_dir():
        raise FileNotFoundError(f"共通基盤ディレクトリが見つかりません: {kumite_dir}")
    files = tuple(sorted(path.relative_to(repo).as_posix() for path in kumite_dir.glob("*.py")))
    if not files:
        raise FileNotFoundError(f"共通基盤に Python ファイルがありません: {kumite_dir}")
    return files
