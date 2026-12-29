"""Phase 5A.2c の異常対照。Git 管理の軽量証跡のみを使う。"""

import sys
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

Row = dict[str, Any]


@pytest.fixture(scope="module")
def m() -> ModuleType:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "path", [str(Path(__file__).parents[1]), *sys.path])
        return import_module("tools.phase5a.validation")


@pytest.fixture(scope="module")
def idx(m: ModuleType) -> Row:
    return m.integrate(False)["index"]


@pytest.fixture(scope="module")
def rep(m: ModuleType, idx: Row) -> Row:
    return m.evaluate(idx, True)


def test_full(m: ModuleType, idx: Row, rep: Row) -> None:
    data = m.snapshot(idx, rep, True)
    assert len(data["cards"]) == 113
    assert len(data["roles"]) == 919
    assert len(data["competitions"]) == 100
    assert len(data["planning_only"]) == 3
    assert data["metrics"]["private"]["numerator"] == 93
    assert data["metrics"]["csv"]["numerator"] == 6
    assert data["metrics"]["strict"]["numerator"] == 2
    assert data["metrics"]["alternative"]["members"] == ["100-santa-2023"]
    assert data["environment"]["055/F00"]["status"] == "UNVERIFIED"
    assert sum(d["approved"] for d in rep["decisions"]) == 20
    assert not all(d["verified"] for d in rep["decisions"] if d["approved"])
    assert len(rep["rows"]) == 1111
    assert sum(x["series"] == "cv" for x in rep["rows"].values()) == 1016


def test_identity(m: ModuleType, idx: Row) -> None:
    with pytest.raises(ValueError):
        m.unique([{"id": "run"}] * 2, "id")
    c = idx["Competition"].copy()
    c["018-old"] = c.pop(next(k for k in c if k.startswith("018-")))
    with pytest.raises(ValueError, match="旧枠"):
        m.catalog_check(dict(idx, Competition=c), m.read(m.CLOSE))


@pytest.mark.parametrize(
    "field",
    ["parents", "direction", "aggregation", "seed", "gain", "foreign", "attempt", "split_hash"],
)
def test_pair(m: ModuleType, idx: Row, rep: Row, field: str) -> None:
    x = deepcopy(
        next(
            v
            for v in rep["rows"].values()
            if v["owner"].startswith("027-") and v["design"] == "clusters" and v["role"] == "main"
        )
    )
    raw, _ = m.records(idx, sorted(idx["Competition"]), m.read(m.CLOSE))
    if field == "parents":
        x["parents"].pop()
    elif field == "foreign":
        x["owner"] = "001-otto-group-product-classification-challenge"
    elif field == "attempt":
        x["pairs"][0]["attempt"] = "other"
    elif field == "direction":
        x["maximize"] = not x["maximize"]
    elif field == "aggregation":
        x["aggregation"] = "pooled"
    elif field == "seed":
        x["seed"] += 1
    elif field == "split_hash":
        raw[x["parents"][0]]["split_hash"] = "0" * 64
    else:
        x["gain"] += 1
    with pytest.raises(ValueError):
        m.compare_row(x["id"], x, idx, raw)


@pytest.mark.parametrize(
    "mode", ["candidate", "counter", "alias", "zero", "dummy", "form", "scope", "file"]
)
def test_integrity(m: ModuleType, idx: Row, rep: Row, mode: str) -> None:
    if mode == "candidate":
        d = deepcopy(rep["decisions"])
        next(x for x in d if not x["approved"])["approved"] = True
        with pytest.raises(ValueError, match="昇格"):
            m.acceptance(idx, dict(rep, decisions=d), True)
    elif mode == "counter":
        c = deepcopy(rep["cards"])
        c["K001"]["semantic_counters"] = []
        with pytest.raises(ValueError, match="反例"):
            m.acceptance(idx, dict(rep, cards=c), True)
    elif mode == "alias":
        exports = deepcopy(idx["Export"])
        exports["100-santa-2023/export/final"]["pilot"]["route"] = "reported"
        with pytest.raises(ValueError, match="export ID"):
            m.links(dict(idx, Export=exports))
    elif mode == "file":
        evidence = deepcopy(idx["Evidence"])
        evidence["catalog/kaggle100_catalog.csv"]["actual"] = "f" * 64
        with pytest.raises(ValueError, match="指紋"):
            m.links(dict(idx, Evidence=evidence))
    elif mode == "scope":
        c = deepcopy(idx["Competition"])
        dep = next(d for x in c.values() for d in x["dependencies"] if d["kind"] == "parent")
        dep["parent"] = "bad"
        with pytest.raises(ValueError, match="親run"):
            m.records(dict(idx, Competition=c), sorted(c), m.read(m.CLOSE))
    else:
        events = deepcopy(idx["SubmissionEvent"])
        prefix = {"zero": "099", "dummy": "088", "form": "091"}[mode]
        target = next(
            x
            for x in events.values()
            if x["owner"].startswith(prefix) and (mode != "dummy" or x["role"] == "dummy")
        )
        if mode == "zero":
            target["private"] = None
        elif mode == "dummy":
            target["role"] = "final"
        else:
            target["public"] = 0
        with pytest.raises(ValueError):
            m.acceptance(dict(idx, SubmissionEvent=events), rep, True)


def test_evidence_level(m: ModuleType) -> None:
    m.match(0, 0.0, "zero")
    for v in (False, None, float("nan")):
        with pytest.raises(ValueError):
            m.match(0, v, "invalid")


@pytest.mark.parametrize(
    "field", ["status", "phase", "approved", "verified", "eligible", "swap", "diagnostic"]
)
def test_environment(m: ModuleType, rep: Row, field: str) -> None:
    data = deepcopy(rep)
    ds = data["decisions"]
    d = next(x for x in ds if x["id"].startswith("038-"))
    row = data["rows"][d["id"]]
    if field == "status":
        row["policy"]["status"] = "LINKED"
    elif field == "phase":
        row["phase"] = "selection"
    elif field == "diagnostic":
        for k, x in data["rows"].items():
            if k.startswith("055-") and x["role"] == "external":
                x["purposes"]["diagnostic"] = True
    elif field == "swap":
        other = next(x for x in ds if x["id"].startswith("035-"))
        for item in (d, other):
            item["verified"] = item["eligible"] = not item["verified"]
    else:
        d[field] = not d[field]
    with pytest.raises(ValueError):
        m.environment(data, True)


def test_numeric(m: ModuleType, rep: Row, tmp_path: Path) -> None:
    rows = rep["rows"]
    selected = [x for x in rows.values() if m.opposite(x)]
    extra = [x for x in selected if x["outcome"] == "改善" and not x.get("opposites")]
    assert (len(selected), len(extra)) == (472, 19)
    assert {c for x in extra for c in x["review_cards"]} == set(
        ["K003", "K012", "K025", "K046", "K047", "K066", "K079", "K084", "K097", "K100"]
    )
    web = next(
        x for x in extra if x["id"] == "supplement/028-web-traffic-time-series-forecasting/P01--P02"
    )
    assert [d > 0 for d in web["fold_delta"]] == [True, False, False, False, True]
    path = tmp_path / "numeric.csv"
    m.write_csv(path, [dict(id=x["id"]) for x in selected if x != web])
    with pytest.raises(ValueError, match="数値例外"):
        m.verify_exceptions(path, rows)
