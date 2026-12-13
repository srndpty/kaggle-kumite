import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from eda import summarize
from fragments import cv_sources
from PIL import Image


@pytest.fixture
def official_fixture(tmp_path):
    root = tmp_path / "train"
    manifest = tmp_path / "sources.json"
    fragments = {}
    for number in (1, 2):
        path = root / str(number)
        volume = path / "surface_volume"
        volume.mkdir(parents=True)
        for index in range(65):
            pixels = np.full((2, 2), number * 1000 + index, dtype=">u2")
            Image.frombytes("I;16B", (2, 2), pixels.tobytes()).save(volume / f"{index:02d}.tif")
        valid = np.array([[255, 255], [255, (number - 1) * 255]], dtype=np.uint8)
        labels = np.array([[255, 0], [(number - 1) * 255, 0]], dtype=np.uint8)
        Image.fromarray(valid).save(path / "mask.png")
        Image.fromarray(labels).save(path / "inklabels.png")
        fragments[str(number)] = {
            file.relative_to(path).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in path.rglob("*")
            if file.is_file()
        }
    manifest.write_text(json.dumps(fragments), encoding="utf-8")
    return root, manifest


def test_cv_and_eda_share_reader_without_opening_holdout_labels(official_fixture, monkeypatch):
    root, manifest = official_fixture
    label = root / "3/inklabels.png"
    label.parent.mkdir()
    label.write_bytes(b"holdout")
    original_open = Path.open
    opened = []

    def watch(path, *args, **kwargs):
        if path == label:
            pytest.fail("断片3の教師画像を開きました")
        opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", watch)
    first, second = cv_sources(root, 0, manifest=manifest)
    assert (first.fragment_id, second.fragment_id) == ("1", "2")
    assert tuple(f.fragment_id for f in cv_sources(root, 1, manifest=manifest)) == ("2", "1")
    values = first.read_slice(32, (2, 2))
    assert values.dtype == np.uint16
    np.testing.assert_array_equal(values, np.full((2, 2), 1032))
    with pytest.raises(ValueError, match="形状"):
        first.read_slice(32, (1, 4))
    with pytest.raises(ValueError, match="fold"):
        cv_sources(root, 2, manifest=manifest)
    eda = summarize(root.parent, manifest=manifest)
    assert set(eda) == {"1", "2"}
    assert root / "1/inklabels.png" in opened
    assert root / "2/inklabels.png" in opened


@pytest.mark.parametrize("other", ["1/surface_volume/64.tif", "2/surface_volume/64.tif"])
def test_cv_rejects_duplicate_slice(official_fixture, other):
    root, manifest = official_fixture
    (root / other).write_bytes((root / "1/surface_volume/00.tif").read_bytes())
    with pytest.raises(ValueError, match="内容が重複"):
        cv_sources(root, 0, manifest=manifest)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("1/surface_volume/00.tif", "1/surface_volume/01.tif"),
        ("1/surface_volume/00.tif", "2/surface_volume/00.tif"),
        ("1/mask.png", "2/mask.png"),
        ("1/inklabels.png", "2/inklabels.png"),
    ],
)
def test_cv_rejects_exchanged_originals(official_fixture, first, second):
    root, manifest = official_fixture
    original = (root / first).read_bytes()
    (root / first).write_bytes((root / second).read_bytes())
    (root / second).write_bytes(original)
    with pytest.raises(ValueError, match="SHA-256"):
        cv_sources(root, 0, manifest=manifest)


@pytest.mark.parametrize("file", ["surface_volume/00.tif", "mask.png", "inklabels.png"])
def test_cv_rejects_replacement(official_fixture, file):
    root, manifest = official_fixture
    (root / "1" / file).write_bytes(b"replacement")
    with pytest.raises(ValueError, match="SHA-256"):
        cv_sources(root, 0, manifest=manifest)


@pytest.mark.parametrize("file", ["mask.png", "inklabels.png"])
def test_cv_rejects_hard_link_before_opening_images(official_fixture, monkeypatch, file):
    root, manifest = official_fixture
    (root / "2" / file).unlink()
    os.link(root / "1" / file, root / "2" / file)
    original_open = Path.open

    def guard(path, *args, **kwargs):
        if path.is_relative_to(root):
            pytest.fail(f"配置の事前検査が終わる前に原本を開きました: {path}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    with pytest.raises(ValueError, match="同一ファイル参照"):
        cv_sources(root, 0, manifest=manifest)


def test_reader_rechecks_replacement_after_preflight(official_fixture):
    root, manifest = official_fixture
    first, _ = cv_sources(root, 0, manifest=manifest)
    (root / "1/inklabels.png").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="SHA-256"):
        first.read_labels((2, 2))
