import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import protocol
import pytest
from audit import ROOT, coverage, identity
from protocol import assess_development, plan_for
from santa import Search, apply, rewrite_windows
from test_protocol import synthetic
from test_santa import state

from kumite.runs import RunStore


@pytest.mark.parametrize("field", ["target", "wildcards", "legal", "sample", "initial"])
def test_changed_after_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    audit = json.loads((ROOT / "audit.json").read_text())
    p = synthetic([i for i in range(398) if i not in audit["holdout_ids"]])
    for name in ["quality-gates.toml", "audit.json"]:
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    (tmp_path / "boundaries.json").write_text(json.dumps({"development": identity(p)}))
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    plan = plan_for(audit)
    assess = assess_development(p, plan)
    i = next(iter(p.puzzles))
    q = p.puzzles[i]
    if field == "legal":
        p.legal[q.kind]["a"][0] = 0
    elif field == "sample":
        p.sample[i] = ("a",)
    elif field == "wildcards":
        p.puzzles[i] = replace(q, wildcards=1)
    elif field == "initial":
        p.puzzles[i] = replace(q, initial=q.target)
    else:
        p.puzzles[i] = replace(q, target=q.initial)
    with pytest.raises(ValueError, match="問題内容"):
        assess(lambda _: tmp_path, RunStore(ROOT).record("E00"))


def test_reference() -> None:
    assert apply(state(10, 20, 30, 40), np.array([2, 0, 3, 1], dtype=np.intp)) == state(
        30, 10, 40, 20
    )
    ref = list(range(19))
    actual = state(*ref)
    rng = np.random.default_rng(42)
    for _ in range(100):
        perm = rng.permutation(19).astype(np.intp)
        ref = [ref[int(i)] for i in perm]
        actual = apply(actual, perm)
        assert actual == state(*ref)


def test_budget() -> None:
    assert coverage(32)["reachable"] == [1, 32, 967, 0]
    ops = {str(i): np.roll(np.arange(7, dtype=np.intp), 1) for i in range(32)}
    stats = Search()
    moves = ("0",) * 4
    assert rewrite_windows(state(*range(7)), moves, ops, stats=stats) == (moves, 1)
    assert stats.tested == [1, 32, 967, 0] and stats.exhausted == stats.windows == 1
    assert sum(stats.first.values()) == 999 and stats.first["0"] > stats.first["9"]
