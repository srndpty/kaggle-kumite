"""全件対応表の被覆と旧19件の互換性。外部接続なし。"""

import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

Row = dict[str, Any]


@pytest.fixture(scope="module")
def module() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "path", [str(Path(__file__).parents[1]), *sys.path])
        return import_module("tools.phase5a.all_mappings")


@pytest.fixture(scope="module")
def idx(module: ModuleType) -> Row:
    return module.integrate(False)["index"]


@pytest.fixture(scope="module")
def full(module: ModuleType, idx: Row) -> Row:
    result: Row = module.build_all(idx)
    module.enrich(idx, result)
    return result


def test_coverage(full: Row, idx: Row):
    assert Counter(v["batch"] for v in full["coverage"].values()) == {0: 19, 1: 21, 2: 26, 3: 34}
    assert set(full["runs"]) == set(idx["Run"])
    assert Counter(v["series"] for v in full["runs"].values()) == {"legacy": 916, "phase4e": 3}
    for k, v in full["runs"].items():
        assert v["roles"] and (v["comparisons"] or v["reason"])
        for ref in v["comparisons"]:
            assert k in [p["key"] for p in full["comparisons"][ref]["pairs"]]


def test_old(module: ModuleType, idx: Row, full: Row):
    old = module.assemble(idx, module.read(module.PLAN))["comparisons"]
    assert len(old) == 178
    for k, v in old.items():
        assert {f: full["comparisons"][k][f] for f in v} == v
    rows = full["comparisons"]
    assert sum(v["purposes"]["single_effect_candidate"] for v in rows.values()) == 4
    for k in rows.keys() - old.keys():
        assert rows[k]["mapping"]["status"] == "pending"
        assert not rows[k]["purposes"]["single_effect_candidate"]


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "archive", "pair"])
def test_bad_mapping(module: ModuleType, idx: Row, monkeypatch: pytest.MonkeyPatch, mutation: str):
    read = module.read
    path = module.ROOT / "batch1.json"
    data = read(path)
    k = next(iter(data))
    if mutation == "duplicate":
        data[k].append(data[k][0])
    elif mutation == "missing":
        data.pop(k)
    elif mutation == "archive":
        data["061-planet-understanding-the-amazon-from-space"] = data.pop(k)
    else:
        data[k][0]["baseline"][1] = "wrong-attempt"

    def substitute(p: Path) -> Row:
        return data if p == path else read(p)

    monkeypatch.setattr(module, "read", substitute)
    monkeypatch.setattr(module, "PINS", [module.canonical_sha256(data), *module.PINS[1:]])
    with pytest.raises((ValueError, KeyError)):
        module.build_all(idx)


def test_followups(full: Row):
    notes = full["followups"]
    assert {"021", "022", "027", "041", "055", "075", "091"} <= {x["owner"][:3] for x in notes}
    assert [x["outcome"] for x in notes if x["owner"].startswith("055-")] == ["悪化", "改善"]
    assert all(
        not x["single_effect_candidate"] and (x.get("reason") or x.get("observations"))
        for x in notes
    )
    assert Counter(x["owner"][:3] for x in full["seeds"] if x["reversal"]) == {"007": 3, "090": 1}
    runs = [v for v in full["runs"].values() if v["owner"].startswith("057-")]
    assert Counter(v["attempt_evidence"]["attempt"] for v in runs) == {
        "r1": 4,
        "r2": 2,
        "r3": 5,
        "r4": 6,
        "r5": 6,
    }


def test_limits(full: Row):
    rows = list(full["comparisons"].values())
    assert any(
        v["owner"].startswith("020-") and v["role"] == "invalid" and not v["numeric"] for v in rows
    )
    assert any(
        v["owner"].startswith("037-") and v["aggregation"] == "recorded" and v["blocks"]
        for v in rows
    )
    assert any(v["owner"].startswith("098-") and "外側利用制約" in v["blocks"] for v in rows)
    assert len({v["principle_id"] for v in rows if v["design"] == "hierarchy"}) == 2


def test_both_ends(module: ModuleType):
    check = module.endpoints.selection
    p4 = dict(status="LINKED", basis="pooled", winner="A", candidates=["A", "Z"])
    p6 = dict(p4, winner="B", candidates=["A2", "B"])
    spec = dict(phase="unknown", basis="pooled", relation="stage")
    assert check([p6], "A", "B", spec)["status"] == "UNVERIFIED"
    assert check([p4, p6], "A", "B", spec)["status"] == "STAGE"
    assert check([p4, p6], "Z", "B", spec)["status"] == "UNVERIFIED"
    assert check([p6], "A2", "B", dict(spec, relation="rerun"))["relation"] == "rerun"
    with pytest.raises(ValueError):
        check([p4, p6], "A", "B", dict(spec, basis="mean_fold"))


def test_evidence(full: Row, module: ModuleType):
    rows = list(full["comparisons"].values())
    assert len(full["external_review"]) == 81
    proposals = [x for x in rows if x.get("former_proposal") and x["role"] == "main"]
    assert len(proposals) == 58
    for n, design in [("007", "E01--E02"), ("097", "E00--E01"), ("085", "E00-final--E01-final")]:
        assert all(
            x["factor"] == "compound" and x["other"]
            for x in rows
            if x["owner"].startswith(n) and x["design"] == design
        )
    for n, line in [("038", 45), ("039", 40)]:
        item = next(v for v in proposals if v["owner"].startswith(n))
        assert item["citation"]["lines"] == [line]
        with pytest.raises(ValueError):
            module.endpoints.anchored(item["owner"], ["report.md", line, "0" * 64])
    assert any(x["design"] == "B00-p6--E04" for x in proposals)
    capped = {
        x["series"]: round(x["raw"], 6)
        for x in rows
        if x["owner"].startswith("090-") and "capped" in x["design"] and x["aggregation"] != "fold"
    }
    assert capped == {"cv": 0.055784, "public": 0.12, "private": 0.136}
    balance = [x for x in rows if x["design"] == "balance"]
    assert {v["series"]: round(v["raw"], 5) for v in balance} == {
        "subgroup": -0.00111,
        "private": 0.0087,
    }
    assert all(
        v["cards"] == ["K104"] and v["opposites"] and not any(v["purposes"].values())
        for v in balance
    )
