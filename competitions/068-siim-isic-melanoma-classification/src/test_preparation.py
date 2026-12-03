from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from duplicate_candidates import close_pairs
from PIL import Image
from prepare_data import prepare
from split import split_rows


def test_extracts_only_matching_jpegs(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    train, test = tmp_path / "train.zip", tmp_path / "test.zip"
    (data / "train.csv").write_text("image_name\nISIC_1\n")
    (data / "test.csv").write_text("image_name\nISIC_2\n")
    pixels = BytesIO()
    Image.new("RGB", (4, 4)).save(pixels, format="JPEG")
    jpeg = pixels.getvalue()
    with ZipFile(train, "w") as output:
        output.writestr("nested/ISIC_1.jpg", jpeg)
        output.writestr("nested/ISIC_1.dcm", "dicom")
    with ZipFile(test, "w") as output:
        output.writestr("nested/ISIC_2.jpg", jpeg)
    prepare(train, test, data, extract=False)
    assert not (data / "jpeg").exists()
    prepare(train, test, data, extract=True)
    assert (data / "jpeg/train/ISIC_1.jpg").read_bytes() == jpeg
    assert (data / "jpeg/test/ISIC_2.jpg").read_bytes() == jpeg
    assert not list(data.rglob("*.dcm"))
    assert (data / "jpeg/manifest.json").is_file()
    with pytest.raises(FileExistsError):
        prepare(train, test, data, extract=True)
    (data / "test.csv").write_text("image_name\nISIC_3\n")
    with pytest.raises(ValueError, match="JPEG IDs differ"):
        prepare(train, test, data, extract=True)


def test_split_keeps_transitive_groups_and_excludes_conflicts() -> None:
    ids = [str(i) for i in range(100)]
    patients = [str(i // 2) for i in range(100)]
    labels = [i % 2 for i in range(100)]
    pairs = [("0", "2"), ("2", "4"), ("6", "7")]
    result = split_rows(ids, patients, labels, pairs)
    assert {fold for _, _, fold in result} == {-1, 0, 1, 2, 3, 4}
    assert len({(group, fold) for _, group, fold in result[:6]}) == 1
    assert [fold for _, _, fold in result[6:8]] == [-1, -1]
    assert result == split_rows(ids, patients, labels, reversed(pairs))


def test_duplicate_candidates_include_four_different_bands() -> None:
    near = sum(1 << bit for bit in [0, 13, 26, 39])
    far = (1 << 64) - 1
    assert list(close_pairs([("a", 0), ("b", near), ("c", far)])) == [("a", "b", 4)]


def test_corrupt_archive_leaves_no_dataset(tmp_path: Path) -> None:
    train, test = tmp_path / "train.zip", tmp_path / "test.zip"
    (tmp_path / "train.csv").write_text("image_name\nISIC_1\n")
    (tmp_path / "test.csv").write_text("image_name\nISIC_2\n")
    for path, image in ((train, "ISIC_1"), (test, "ISIC_2")):
        with ZipFile(path, "w") as archive:
            archive.writestr(f"{image}.jpg", b"corrupt")
    with pytest.raises(OSError):
        prepare(train, test, tmp_path, extract=True)
    assert not (tmp_path / "jpeg").exists()
