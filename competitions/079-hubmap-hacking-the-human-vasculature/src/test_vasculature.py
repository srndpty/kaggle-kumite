import json
from pathlib import Path

import numpy as np
import pytest
from experiment import read_oof
from metric import Detection, average_precision, decode_bitmap, encode_bitmap, rank_matches
from submit_tiles import validate_submission
from tiles import Tile, split_tiles, validate_split

SAMPLE = "eNoLTDAwyrM3yI/PMwcAE94DZA=="


def test_official_sample_bitmap() -> None:
    mask = decode_bitmap(SAMPLE, (512, 512))
    assert 0 < mask.sum() < mask.size
    assert encode_bitmap(mask) == SAMPLE
    with pytest.raises(ValueError, match="画素数"):
        decode_bitmap(SAMPLE, (1024, 512))


def test_global_rank_and_duplicate_detection() -> None:
    mask = np.array([[True, False]])
    other = ~mask
    matches = rank_matches(
        {"first": [mask], "second": [other]},
        {
            "first": [Detection(0.8, mask), Detection(0.7, mask)],
            "second": [Detection(0.9, mask), Detection(0.6, other)],
        },
    )
    assert average_precision(matches, 2) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="信頼度"):
        rank_matches({"first": [mask]}, {"first": [Detection(float("nan"), mask)]})
    with pytest.raises(ValueError, match="ID"):
        rank_matches({"first": [mask]}, {})


def test_dataset2_cannot_cross_validation_slide() -> None:
    validation = Tile("a", 1, 1, 0, 0, ())
    neighbor = Tile("b", 1, 2, 0, 0, ())
    training = Tile("c", 2, 1, 0, 0, ())
    extra = Tile("d", 3, 2, 0, 0, ())
    assert split_tiles([validation, neighbor, training, extra], 1, include_dataset2=True) == (
        [training, extra],
        [validation],
    )
    with pytest.raises(ValueError, match="検証スライド"):
        validate_split([training, neighbor], [validation], 1)


def test_submission_rejects_wrong_id(tmp_path: Path) -> None:
    path = tmp_path / "submission.csv"
    path.write_text(
        f"id,height,width,prediction_string\na,512,512,0 1 {SAMPLE}\n", encoding="utf-8"
    )
    validate_submission(path, [tmp_path / "a.tif"])
    with pytest.raises(ValueError, match="ID"):
        validate_submission(path, [tmp_path / "b.tif"])


def test_oof_rejects_duplicate_or_dropped_tile(tmp_path: Path) -> None:
    path = tmp_path / "oof.json"
    first = Tile("a", 1, 1, 0, 0, ())
    second = Tile("b", 1, 1, 512, 0, ())
    row = {"id": "a", "slide": 1, "masks": []}
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert read_oof(path, [first]) == {"a": []}
    with pytest.raises(ValueError, match="タイル数"):
        read_oof(path, [first, second])
    path.write_text(json.dumps([row, row]), encoding="utf-8")
    with pytest.raises(ValueError, match="ID"):
        read_oof(path, [first, second])
