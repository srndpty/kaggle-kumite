import shutil
from pathlib import Path

import pytest

from kumite import storage
from kumite.storage import (
    DEFAULT_STORAGE_ROOT,
    ENV_STORAGE_ROOT,
    file_sizes,
    make_link,
    placement_of,
    relocate,
    storage_root,
    survey,
    tree_size,
)


def _competition(root: Path, name: str = "001-demo") -> Path:
    directory = root / name
    (directory / "data" / "nested").mkdir(parents=True)
    (directory / "data" / "train.csv").write_bytes(b"a,b\n1,2\n")
    (directory / "data" / "nested" / "extra.bin").write_bytes(b"\x00" * 16)
    (directory / "outputs").mkdir()
    (directory / "outputs" / "run.json").write_bytes(b"{}")
    return directory


def test_storage_root_prefers_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_STORAGE_ROOT, raising=False)
    assert storage_root() == DEFAULT_STORAGE_ROOT

    monkeypatch.setenv(ENV_STORAGE_ROOT, "E:/elsewhere")
    assert storage_root() == Path("E:/elsewhere")


def test_relocate_moves_the_tree_and_leaves_a_symlink(tmp_path: Path) -> None:
    directory = _competition(tmp_path / "competitions")
    root = tmp_path / "storage"
    before = file_sizes(directory / "data")

    placed = relocate(directory, "data", root)

    assert placed.placement == "link"
    assert placed.link_target == root / "001-demo" / "data"
    assert placement_of(directory / "data") == "link"
    assert file_sizes(root / "001-demo" / "data") == before
    # symlink 越しに元と同じ中身が読める。
    assert (directory / "data" / "nested" / "extra.bin").read_bytes() == b"\x00" * 16
    assert placement_of(directory / "outputs") == "real"


def test_relocate_is_idempotent(tmp_path: Path) -> None:
    directory = _competition(tmp_path / "competitions")
    root = tmp_path / "storage"
    relocate(directory, "data", root)
    before = file_sizes(root / "001-demo" / "data")

    placed = relocate(directory, "data", root)

    assert placed.placement == "link"
    assert file_sizes(root / "001-demo" / "data") == before


def test_relocate_rejects_a_symlink_pointing_elsewhere(tmp_path: Path) -> None:
    directory = _competition(tmp_path / "competitions")
    root = tmp_path / "storage"
    other = tmp_path / "other"
    other.mkdir()
    (directory / "outputs" / "run.json").unlink()
    (directory / "outputs").rmdir()
    make_link(directory / "outputs", other)

    with pytest.raises(RuntimeError, match="指す先"):
        relocate(directory, "outputs", root)


def test_relocate_creates_the_target_when_nothing_is_there(tmp_path: Path) -> None:
    directory = tmp_path / "competitions" / "002-empty"
    directory.mkdir(parents=True)
    root = tmp_path / "storage"

    placed = relocate(directory, "data", root)

    assert placed.link_target == root / "002-empty" / "data"
    assert (root / "002-empty" / "data").is_dir()
    assert placement_of(directory / "data") == "link"


def test_relocate_refuses_a_non_empty_target(tmp_path: Path) -> None:
    directory = _competition(tmp_path / "competitions")
    root = tmp_path / "storage"
    (root / "001-demo" / "data").mkdir(parents=True)
    (root / "001-demo" / "data" / "stale.csv").write_bytes(b"old")

    with pytest.raises(FileExistsError):
        relocate(directory, "data", root)

    # 元は消さない。
    assert (directory / "data" / "train.csv").is_file()
    assert placement_of(directory / "data") == "real"


def test_relocate_keeps_the_source_when_the_copy_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """コピーが欠けたら、照合で止まって元が残る（異常対照）。"""
    directory = _competition(tmp_path / "competitions")
    root = tmp_path / "storage"

    def _drop_one_file(src: Path, dest: Path) -> None:
        shutil.copytree(src, dest, symlinks=True, dirs_exist_ok=True)
        (dest / "nested" / "extra.bin").unlink()

    monkeypatch.setattr(storage, "_copy_tree", _drop_one_file)

    with pytest.raises(RuntimeError, match="照合に失敗"):
        relocate(directory, "data", root)

    assert (directory / "data" / "nested" / "extra.bin").is_file()
    assert placement_of(directory / "data") == "real"


def test_relocate_rejects_an_unknown_kind(tmp_path: Path) -> None:
    directory = _competition(tmp_path / "competitions")

    with pytest.raises(ValueError, match="退避できる対象"):
        relocate(directory, "src", tmp_path / "storage")  # type: ignore[arg-type]


def test_survey_reports_every_placement(tmp_path: Path) -> None:
    competitions = tmp_path / "competitions"
    directory = _competition(competitions)
    (directory / "outputs" / "run.json").unlink()
    (directory / "outputs").rmdir()
    relocate(directory, "data", tmp_path / "storage")

    found = {(p.kind, p.placement) for p in survey(competitions)}

    assert found == {("data", "link"), ("outputs", "missing")}


def test_tree_size_counts_files_only(tmp_path: Path) -> None:
    directory = _competition(tmp_path / "competitions")

    size, n_files = tree_size(directory / "data")

    assert n_files == 2
    assert size == len(b"a,b\n1,2\n") + 16
