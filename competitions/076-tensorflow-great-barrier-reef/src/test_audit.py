import pytest
from audit import Annotation, split_videos
from evaluation import Frame


def test_holdout_and_matching_pixels_stay_out_of_training() -> None:
    keys = ["0-0", "1-0", "1-1", "1-2", "2-0", "2-1", "2-2"]
    rows = [
        Annotation(key, Frame(int(key[0]), int(key[-1]), 1), ((1.0, 1.0, 1.0, 1.0),))
        for key in keys
    ]
    hashes: dict[str, str] = dict(zip(keys, ("a", "b", "c", "a", "b", "d", "e"), strict=True))
    holdout, folds = split_videos(rows, hashes, holdout=True)
    assert holdout == 0
    assert folds == [
        {
            "validation_video": 1,
            "train": ["2-1", "2-2"],
            "validation": ["1-0", "1-1"],
            "excluded_duplicates": ["2-0"],
        },
        {
            "validation_video": 2,
            "train": ["1-1"],
            "validation": ["2-0", "2-1", "2-2"],
            "excluded_duplicates": ["1-0"],
        },
    ]
    hashes.pop("0-0")
    with pytest.raises(ValueError, match="frame hashes"):
        split_videos(rows, hashes, holdout=True)
