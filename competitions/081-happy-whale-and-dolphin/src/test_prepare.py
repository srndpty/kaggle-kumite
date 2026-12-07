import csv
from pathlib import Path

from experiment import official_frame
from PIL import Image
from prepare import load_train_csv, summarize, write_dummy_submission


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
