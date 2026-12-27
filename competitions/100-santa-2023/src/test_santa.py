from pathlib import Path

import numpy as np
import pytest
from santa import (
    Permutations,
    Puzzle,
    apply,
    cancel_inverses,
    erase_loops,
    first_solved,
    read_submission,
    rewrite_windows,
    score,
    solved,
    write_submission,
)


def state(*values: int) -> bytes:
    return np.array(values, dtype="<u2").tobytes()


@pytest.fixture
def legal() -> Permutations:
    a = np.array([1, 2, 0], dtype=np.intp)
    return {"a": a, "-a": np.argsort(a)}


def test_score_and_validation(legal: Permutations) -> None:
    initial = state(0, 1, 2)
    target = apply(initial, legal["a"])
    assert apply(target, legal["-a"]) == initial
    puzzle = Puzzle("type", initial, target, 0)
    assert score({1: puzzle}, {"type": legal}, {1: ("a",)}) == 1
    with pytest.raises(ValueError, match="ID"):
        score({1: puzzle}, {"type": legal}, {})
    with pytest.raises(ValueError, match="未知"):
        score({1: puzzle}, {"type": legal}, {1: ("z",)})
    with pytest.raises(ValueError, match="不一致"):
        score({1: puzzle}, {"type": legal}, {1: ()})
    assert solved(Puzzle("type", initial, target, 3), initial)
    assert not solved(Puzzle("type", initial, target, 2), initial)


def test_submission_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "submission.csv"
    write_submission(path, {1: (), 2: ("a", "-a")})
    assert read_submission(path) == {1: (), 2: ("a", "-a")}
    path.write_text("id,moves\n1,a\n1,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重複"):
        read_submission(path)


def test_shorteners(legal: Permutations) -> None:
    initial = state(0, 1, 2)
    target = apply(initial, legal["a"])
    puzzle = Puzzle("type", initial, target, 0)
    assert cancel_inverses(("a", "a", "-a")) == ("a",)
    assert first_solved(puzzle, ("a", "a", "-a"), legal) == ("a",)
    assert erase_loops(initial, ("a", "a", "a", "a"), legal) == ("a",)
    moves = ("a", "a", "a", "a")
    assert rewrite_windows(initial, moves, legal) == (("a",), 0)
    assert rewrite_windows(initial, moves, legal, max_candidates=1) == (moves, 1)
