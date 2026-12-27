import json
from pathlib import Path

import finalize
import pytest
from audit import identity, split
from metrics import breakdown, budget, complement
from protocol import CANDIDATES
from reproduce import beam
from run import CSV, DETAIL, solve
from santa import write_submission
from test_protocol import synthetic


def test_beam_and_limit() -> None:
    p = synthetic([0])
    q = p.puzzles[0]
    assert beam(q, p.legal[q.kind], p.sample[0]) == ("a",)
    assert beam(q, p.legal[q.kind], ("a",)) == ("a",)
    assert beam(q, {"b": p.legal[q.kind]["b"]}, p.sample[0]) == p.sample[0]


def test_unique_and_tied() -> None:
    p = synthetic([0, 1, 2])
    answers = {k: p.sample.copy() for k in CANDIDATES[:-1]}
    for k, i in [("E01", 0), ("E03", 0), ("E02", 1)]:
        answers[k][i] = ("a",)
    answers["E05"], detail = solve(p, "E05", answers, "")
    result = complement(p, answers, detail)
    assert result["gain"] == 1
    assert result["effects"]["E01"] == dict(chosen=1, unique=0, excluded=0)
    assert result["effects"]["E02"] == dict(chosen=1, unique=1, excluded=1)
    assert result["family"]["wreath"] == {"E00-r3": 1}


def test_influence_and_budget() -> None:
    p = synthetic(list(range(7)))
    p.sample[6] = ("a",) + ("b",) * 99
    out, d = solve(p, "E04", {"E03": p.sample}, "E03")
    report = breakdown(p, out)
    assert report["longest"] == 6
    assert report["without_longest"]["rate"] == 0 and report["median_rate"] == 0
    assert report["top5_share"] == 1
    by_type = budget(p, p.sample, out, d)
    assert by_type["cube_test"]["saved"] > 0
    d["search"]["cube_test"]["tested"][0] += 1
    with pytest.raises(ValueError, match="探索"):
        budget(p, p.sample, out, d)


def test_reconcile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = synthetic(list(range(15)))
    dev, held = split(p)
    monkeypatch.setattr(finalize, "ROOT", tmp_path)
    monkeypatch.setattr(finalize, "load_puzzles", lambda _: (p.puzzles, p.legal))
    settings = {"identity": identity(p.subset(held)), "winner": "E01", "base": "E03"}
    (tmp_path / "boundaries.json").write_text(json.dumps({"holdout": settings["identity"]}))
    (tmp_path / "selection").write_text(json.dumps({"winner": "E01"}))
    paths = {
        "selection": tmp_path / "selection",
        "development": tmp_path / "dev",
        "puzzles.csv": tmp_path / "puzzles.csv",
        "sample_submission.csv": tmp_path / "sample",
    }
    write_submission(paths["sample_submission.csv"], p.sample)
    write_submission(paths["development"], p.subset(dev).sample)
    write_submission(tmp_path / finalize.PRED, p.subset(held).sample)
    write_submission(tmp_path / CSV, p.sample)
    (tmp_path / DETAIL).write_text(json.dumps({"E01": {}}))
    assert finalize.evidence(tmp_path, settings=settings, input_paths=paths)["winner"] == "E01"
    write_submission(tmp_path / CSV, {**p.sample, held[0]: ("a",)})
    with pytest.raises(ValueError, match="提出"):
        finalize.evidence(tmp_path, settings=settings, input_paths=paths)
