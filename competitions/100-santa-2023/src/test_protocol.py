import json
from pathlib import Path

import numpy as np
import pytest
from audit import FAMILIES, ROOT, Problems, split
from protocol import CANDIDATES, assess_development, check_portfolio, plan_for, rescore, source_spec
from santa import Puzzle, load_puzzles, read_submission, write_submission

from kumite.runs import RunStore


def synthetic(ids: list[int]) -> Problems:
    initial = np.array([0, 1], dtype="<u2")
    puzzles = {
        i: Puzzle(FAMILIES[i % 3] + "_test", initial.tobytes(), initial[::-1].tobytes(), 0)
        for i in ids
    }
    legal = {
        p.kind: {"a": np.array([1, 0], dtype=np.intp), "b": np.arange(2, dtype=np.intp)}
        for p in puzzles.values()
    }
    return Problems(puzzles, legal, {i: ("a", "b") for i in ids})


def test_portfolio() -> None:
    p = synthetic([0, 1])
    parents = {name: dict(p.sample) for name in CANDIDATES[:-1]}
    parents["E01"][0] = parents["E03"][0] = ("a",)
    parents["E02"][1] = ("a",)
    chosen = {0: ("a",), 1: ("a",)}
    origin = {0: "E01", 1: "E02"}
    check_portfolio(p, parents, chosen, origin)
    with pytest.raises(ValueError, match="採用元"):
        check_portfolio(p, parents, chosen, {**origin, 0: "E03"})
    with pytest.raises(ValueError, match="最短"):
        check_portfolio(p, parents, p.sample, {0: "E00-r3", 1: "E00-r3"})
    parents["E04"][1] = ("z",)
    with pytest.raises(ValueError, match="未知"):
        check_portfolio(p, parents, chosen, origin)
    del parents["E04"]
    with pytest.raises(ValueError, match="過不足"):
        check_portfolio(p, parents, chosen, origin)


def test_partition() -> None:
    p = synthetic(list(range(30)))
    dev, held = split(p)
    assert split(p) == (dev, held)
    assert sorted(dev + held) == list(range(30))
    for i in range(3):
        for start in (0, 15):
            assert len(set(held).intersection(range(start + i, start + 15, 3))) == 1
    assert rescore(p, p.sample) == ([20, 20, 20], 60)
    with pytest.raises(ValueError, match="ID"):
        rescore(p, dict(reversed(list(p.sample.items()))))
    with pytest.raises(ValueError, match="ID"):
        rescore(p.subset(dev), p.sample)
    with pytest.raises(ValueError, match="長い"):
        rescore(p, {**p.sample, 0: ("a", "b", "b")})


def test_frozen_inputs() -> None:
    audit = json.loads((ROOT / "audit.json").read_text())
    plan = plan_for(audit)
    frozen = json.loads((ROOT / "selection-plan.json").read_text())
    assert frozen == dict(
        configuration=plan.configuration, candidates=list(plan.candidates), tolerance=plan.tolerance
    )
    source_spec(plan).snapshot()
    held = audit["holdout_ids"]
    ids = [i for i in range(398) if i not in held]
    assert len(ids) == 318
    with pytest.raises(ValueError, match="問題内容"):
        assess_development(synthetic(ids), plan)
    ids[0] = held[0]
    with pytest.raises(ValueError, match="隔離"):
        assess_development(synthetic(sorted(ids)), plan)


def test_changed_artifact(tmp_path: Path) -> None:
    (tmp_path / "experiments.jsonl").write_bytes((ROOT / "experiments.jsonl").read_bytes())
    folder = tmp_path / "outputs" / "runs" / "E00"
    folder.mkdir(parents=True)
    (folder / "submission.csv").write_text("id,moves\n0,a\n")
    with pytest.raises(ValueError, match="ハッシュ"):
        RunStore(tmp_path).artifact_path("E00", "submission.csv")


def test_csv(tmp_path: Path) -> None:
    path = tmp_path / "submission.csv"
    long = {1: ("a",) * 139629}
    write_submission(path, long)
    assert read_submission(path) == long
    path.write_text("moves,id\na,1\n")
    with pytest.raises(ValueError, match="列順"):
        read_submission(path)
    (tmp_path / "puzzle_info.csv").write_text("""puzzle_type,allowed_moves
cube_test,"{'a': [0,0]}"
""")
    with pytest.raises(ValueError, match="置換"):
        load_puzzles(tmp_path)
