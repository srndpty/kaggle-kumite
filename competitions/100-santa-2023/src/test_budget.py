from typing import Any

import numpy as np
import pytest
from review import budget
from test_protocol import synthetic


def run_check(**changes: Any) -> None:
    p = synthetic([0])
    kind = p.puzzles[0].kind
    names = [f"op{i:02}" for i in range(32)]
    p.legal[kind] = {name: np.arange(2, dtype=np.intp) for name in names}
    # 32 個の1手、30組の完全な2手ブロックと7個の端数。
    first = {name: 33 if i < 30 else 8 if i == 30 else 1 for i, name in enumerate(names)}
    stat = dict(windows=1, exhausted=1, tested=[1, 32, 967, 0], matches=[0] * 4, first=first)
    stat.update(changes)
    budget(p, p.sample, p.sample, {"search": {kind: stat}})


def test_exact_cap() -> None:
    run_check()


@pytest.mark.parametrize(
    "changes",
    [
        dict(exhausted=2, tested=[1, 32, 966, 1], first={"op00": 999}),
        dict(exhausted=2),
        dict(exhausted=0),
        dict(exhausted=-1),
        dict(tested=[1, 32, 966, 1]),
        dict(tested=[1, 31, 968, 0]),
        dict(tested=[1, 32, 967]),
        dict(matches=[0] * 5),
        dict(first={"op00": 999}),
        dict(windows=True),
        dict(exhausted=1.0),
        dict(matches=[0, -1, 1, 1]),
        dict(tested=[1, 32, 967.0, 0]),
        dict(first={"op00": 1000, "op01": -1}),
    ],
)
def test_impossible(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="探索"):
        run_check(**changes)


def test_small_space_and_early_stop() -> None:
    p = synthetic([0])
    stat = dict(
        windows=1, exhausted=0, tested=[1, 2, 4, 8], matches=[0] * 4, first={"a": 7, "b": 7}
    )
    detail = {"search": {p.puzzles[0].kind: stat}}
    budget(p, p.sample, p.sample, detail)
    stat["exhausted"] = 1
    with pytest.raises(ValueError, match="探索"):
        budget(p, p.sample, p.sample, detail)
    stat.update(exhausted=0, matches=[0, 0, 0, 1])
    budget(p, p.sample, {0: ("a",)}, detail)
    stat.update(matches=[0, 0, 1, 0])
    with pytest.raises(ValueError, match="探索"):
        budget(p, p.sample, {0: ()}, detail)
