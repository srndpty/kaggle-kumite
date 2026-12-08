import csv
from pathlib import Path

import numpy as np
import pytest
from experiment import crop, official_frame
from PIL import Image
from prepare import load_fullbody_boxes, load_train_csv, summarize, write_dummy_submission

NL = chr(10)


def test_dummy_submission_keeps_sample_order(tmp_path: Path) -> None:
    sample = tmp_path / "sample_submission.csv"
    sample.write_text("image,predictions\nb.jpg,x\na.jpg,y\n", encoding="utf-8")
    dest = tmp_path / "dummy.csv"
    write_dummy_submission(sample, dest)
    with dest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["image"] for row in rows] == ["b.jpg", "a.jpg"]
    assert [row["predictions"] for row in rows] == ["new_individual", "new_individual"]


def test_train_summary_counts_individuals(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    path.write_text(
        "image,species,individual_id\na.jpg,sp,id1\nb.jpg,sp,id1\nc.jpg,other,id2\n",
        encoding="utf-8",
    )
    rows = load_train_csv(path)
    summary = summarize(rows)
    assert summary["rows"] == 3
    assert summary["individuals"] == 2
    assert summary["species"] == ["other", "sp"]
    assert summary["min_images_per_individual"] == 1
    assert summary["max_images_per_individual"] == 2


def test_official_frame_appends_sample_order(tmp_path: Path) -> None:
    data = tmp_path / "data"
    train_dir = data / "train_images"
    test_dir = data / "test_images"
    train_dir.mkdir(parents=True)
    test_dir.mkdir()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(train_dir / "a.jpg")
    Image.new("RGB", (8, 8), (4, 5, 6)).save(test_dir / "z.jpg")
    (data / "train.csv").write_text("image,species,individual_id\na.jpg,sp,id1\n", encoding="utf-8")
    (data / "sample_submission.csv").write_text("image,predictions\nz.jpg,x\n", encoding="utf-8")
    frame, paths = official_frame(tmp_path)
    assert frame.image == ("a.jpg", "z.jpg")
    assert frame.train == (True, False)
    assert paths == [train_dir / "a.jpg", test_dir / "z.jpg"]


def _boxes_csv(path: Path, conf: str, bbox: str) -> Path:
    path.write_text(f'image,conf,bbox{NL}a.jpg,{conf},"{bbox}"{NL}', encoding="utf-8")
    return path


def test_fullbody_boxes_reject_multiple_or_empty_boxes(tmp_path: Path) -> None:
    good = _boxes_csv(tmp_path / "good.csv", "[ 0.7]", "[[  1  2 30 40]]")
    assert load_fullbody_boxes(good) == {"a.jpg": (1, 2, 30, 40)}
    two = _boxes_csv(tmp_path / "two.csv", "[ 0.7 0.6]", "[[1 2 3 4] [5 6 7 8]]")
    with pytest.raises(ValueError, match="1 個"):
        load_fullbody_boxes(two)
    flat = _boxes_csv(tmp_path / "flat.csv", "[ 0.7]", "[[5 2 5 40]]")
    with pytest.raises(ValueError, match="0 以下"):
        load_fullbody_boxes(flat)
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    assert crop(image, (-3, 2, 50, 8)).shape == (6, 20, 3)
    with pytest.raises(ValueError, match="画像の外"):
        crop(image, (25, 0, 30, 5))
