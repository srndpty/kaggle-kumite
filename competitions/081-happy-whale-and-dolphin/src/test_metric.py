import numpy as np
from metric import map_at_5, prediction_string

from kumite.ranking import average_precision


def test_map_at_5_matches_rank_positions() -> None:
    truth = "whale"
    first = [truth, "a", "b", "c", "d"]
    third = ["a", "b", truth, "c", "d"]
    missed = ["a", "b", "c", "d", "e"]
    assert map_at_5([first], [truth]) == 1.0
    assert map_at_5([third], [truth]) == np.float64(1.0 / 3.0)
    assert map_at_5([missed], [truth]) == 0.0
    pooled = map_at_5([first, third, missed], [truth, truth, truth])
    assert pooled == np.float64((1.0 + 1.0 / 3.0 + 0.0) / 3.0)
    hits = np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=np.int8)
    manual = float(average_precision(hits, np.ones(3, dtype=np.int64)).mean())
    assert pooled == manual


def test_prediction_string_drops_blanks_and_duplicates() -> None:
    assert prediction_string(["a", "a", "", "b", "c", "d", "e", "f"]) == "a b c d e"
    try:
        prediction_string(["", ""])
    except ValueError as error:
        assert "空" in str(error)
    else:
        raise AssertionError("空の予測を拒否していません")
