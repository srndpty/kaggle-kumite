"""19件に限定した比較対応の回帰検査。"""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

Row = dict[str, Any]


@pytest.fixture(scope="module")
def module() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        root = Path(__file__).parents[1]
        mp.chdir(root)
        mp.setattr(sys, "path", [str(root), *sys.path])
        yield_module = import_module("tools.phase5a.compare")
    return yield_module


@pytest.fixture(scope="module")
def idx(module: ModuleType) -> Row:
    return module.integrate(False)["index"]


def first(rows: Row, n: int) -> Row:
    return next(v for k, v in rows.items() if k.startswith(f"{n:03}-"))


@pytest.mark.parametrize(
    "field", ["owner", "attempt", "seed", "data_hash", "split_hash", "split", "folds", "same"]
)
def test_parent(module: ModuleType, field: str):
    a = "001-x/legacy/r1/A"
    b = "001-x/legacy/r1/B"
    r: Row = dict(
        owner="001-x",
        run="A",
        series="legacy",
        seed=4,
        folds=3,
        data_hash="x",
        split_hash="y",
        split="z",
        attempt="r1",
    )
    runs = {a: r, b: dict(r, run="B")}
    module.validate_pair("001-x", [a, b], runs)
    runs[b][field] = "002-y"
    with pytest.raises(ValueError):
        module.validate_pair("001-x", [a, a if field == "same" else b], runs)


@pytest.mark.parametrize(
    "edit", ["seed", "duplicate", "omit", "factor", "target", "aggregation", "card"]
)
def test_coverage(module: ModuleType, idx: Row, edit: str):
    plan = module.read(module.PLAN)
    s = first(plan, 2)["designs"]
    if edit == "seed":
        s[0]["pairs"].pop()
    if edit == "duplicate":
        s.append(s[0])
    if edit == "omit":
        first(plan, 19)["pilot"].pop()
    if edit == "factor":
        first(plan, 21)["designs"][0]["factor"] = "single"
    if edit == "target":
        s[0]["population"] = "other"
    if edit == "aggregation":
        first(plan, 27)["designs"][0]["selection"] = "pooled"
    if edit == "card":
        first(plan, 21)["designs"][0].pop("level_line")
    with pytest.raises(ValueError, match="対応表"):
        module.assemble(idx, plan)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("maximize", False),
        ("metric", "RMSPE"),
        ("target", "fold-1"),
        ("series", "private"),
        ("parent", "002-x/legacy/None/E00"),
    ],
)
def test_observation(
    module: ModuleType, idx: Row, field: str, value: Any, monkeypatch: pytest.MonkeyPatch
):
    plan = module.read(module.PLAN)
    owner = next(k for k in plan if k.startswith("027-"))
    s = plan[owner]["designs"][0]
    ev = idx["Evaluation"][
        module.uid(owner + "/legacy/None/E00", "pearson", "cv", "pooled", "recorded")
    ]
    monkeypatch.setitem(ev, field, value)
    with pytest.raises(ValueError, match="評価条件"):
        module.mapped(idx, owner, s)


def test_scope(module: ModuleType, idx: Row, monkeypatch: pytest.MonkeyPatch):
    plan = module.read(module.PLAN)
    owner = next(k for k in plan if k.startswith("044-"))
    s = dict(plan[owner]["designs"][0], review="reviewed")
    assert idx["AuditVerdict"][owner]["retained_failures"]
    assert module.mapped(idx, owner, s)[0]["purposes"]["single_effect_candidate"]
    for factor in ("compound", "diagnostic", "unknown"):
        assert not module.mapped(idx, owner, dict(s, factor=factor))[0]["purposes"][
            "single_effect_candidate"
        ]
    monkeypatch.setitem(idx["Evidence"][f"competitions/{owner}/report.md"], "status", "FAIL")
    assert not module.mapped(idx, owner, s)[0]["purposes"]["single_effect_candidate"]


def test_snapshot(module: ModuleType, idx: Row):
    result = module.assemble(idx, module.read(module.PLAN))
    rows: Row = result["comparisons"]
    context: Row = result["contexts"]
    assert len(context) == 19 and len(result["runs"]) == 208
    assert all(v["comparisons"] or v["reason"] for v in result["runs"].values())
    assert all(rows[k].items() >= v.items() for k, v in idx["Comparison"].items())
    assert sum(v["purposes"]["single_effect_candidate"] for v in rows.values()) == 4
    assert all(
        not v["purposes"]["single_effect_candidate"]
        for v in rows.values()
        if v["mapping"]["status"] == "pending"
    )
    assert first(context, 99)["audit"]["external"]["private"] == 0
    events = first(context, 91)["events"]
    assert len(events) == 6 and all(
        e["error"] and e["status"] == "COMPLETE" and e["private"] is e["public"] is None
        for e in events.values()
    )
    for i in (21, 22):
        assert {
            v["outcome"]
            for v in rows.values()
            if v["owner"].startswith(f"{i:03}-")
            and "K028" in v["cards"]
            and v["aggregation"] == "mean_fold"
        } == {"改善", "悪化"}
    assert (
        sum(v["missing"] or 0 for v in result["runs"].values() if v["owner"].startswith("056-"))
        == 15
    )
    assert {
        v["design"] for v in rows.values() if v["owner"].startswith("041-") and v["blocks"]
    } == {"blend"}
    assert {
        v["aggregation"]: round(v["values"][1], 5)
        for v in rows.values()
        if v["design"] == "drift" and v["aggregation"] != "fold"
    } == {"mean_fold": 0.0909, "pooled": 0.08596}
    assert {v["target"]: v["raw"] for v in rows.values() if v["design"] == "portfolio"} == {
        "318": -278,
        "80": 0,
    }

    assert (
        first(context, 66)["selection"][
            next(k for k in first(context, 66)["selection"] if k.endswith("/adoption/final"))
        ]["adopted_stage"]
        is None
    )
    assert {v["role"] for v in first(context, 66)["events"].values()} == {
        "dummy",
        "failed",
        "final",
    }
    assert {v["role"]: v.get("private") for v in first(context, 88)["events"].values()} == {
        "pending": None,
        "dummy": 0.5,
    }
    assert all(not v["scored"] for v in first(context, 91)["event_links"].values())
    assert {k: v["reported_run"] for k, v in first(context, 55)["exports"].items()} == {
        "F00": "E03-r2",
        "F01": "E03-r2-pkg",
        "F02": "E03-dropout",
    }
    assert next(iter(first(context, 55)["event_links"].values()))["selection_bytes"] == {
        "F02": "UNVERIFIED"
    }
    assert {
        v["seed"]: v["outcome"]
        for v in rows.values()
        if v["design"] == "band-angle" and v["series"] == "cv"
    } == {42: "改善", 43: "悪化", 44: "改善"}
    assert [
        v["outcome"]
        for v in sorted(rows.values(), key=lambda x: x["target"])
        if v["design"] == "stopping"
    ] == ["悪化", "悪化", "改善", "悪化"]
    assert all(v["raw"] == 0 for v in rows.values() if v["design"] == "refit")
    assert {
        v["outcome"] for v in rows.values() if v["design"] == "nms" and v["aggregation"] == "pooled"
    } == {"改善", "悪化"}


@pytest.mark.parametrize(
    ("num", "line", "mutation"),
    [
        (75, 62, "swap"),
        (91, 10, "add"),
        (55, 57, "metric"),
        (75, 64, "move"),
        (55, 55, "swap"),
        (56, 32, "move"),
        (21, 12, "metric"),
        (22, 35, "direction"),
    ],
)
def test_display(
    module: ModuleType,
    idx: Row,
    num: int,
    line: int,
    mutation: str,
    monkeypatch: pytest.MonkeyPatch,
):
    plan = module.read(module.PLAN)
    name = next(k for k in plan if k.startswith(f"{num:03}-"))
    s = next(
        x
        for x in plan[name]["designs"]
        if any(
            k in x
            for k in (
                "level_line",
                "external_diagnostic",
                "class_lines",
                "old_labels",
                "external_lines",
            )
        )
    )
    path = (
        next(Path("knowledge").glob("K028*"))
        if num in (21, 22)
        else Path("competitions") / name / "report.md"
    )
    old = Path.read_text

    def changed(self: Path, encoding: str = "utf8") -> str:
        text = old(self, encoding)
        if self != path:
            return text
        lines = text.splitlines()
        i = line - 1
        if mutation == "swap":
            parts = lines[i].split("|")
            parts[2], parts[3] = parts[3], parts[2]
            lines[i] = "|".join(parts)
        elif mutation == "add":
            lines[i] += "追加|"
        elif mutation == "metric":
            lines[i] = lines[i].replace("micro-F1", "AUC").replace("WRMSSE", "WSPL")
        elif mutation == "move":
            lines[i], lines[i + 1] = lines[i + 1], lines[i]
        else:
            lines[i] = lines[i].replace("E01・E02", "E02・E01")
        return "\n".join(lines)

    monkeypatch.setattr(Path, "read_text", changed)
    with pytest.raises(ValueError):
        module.mapped(idx, name, s)


@pytest.mark.parametrize(
    ("num", "key", "bad"),
    [(27, "selection", "pooled"), (2, "rule", "one_seed"), (41, "rule", "majority_positive_mean")],
)
def test_independent(
    module: ModuleType, idx: Row, num: int, key: str, bad: str, monkeypatch: pytest.MonkeyPatch
):
    plan = module.read(module.PLAN)
    first(plan, num)["designs"][0][key] = bad
    monkeypatch.setattr(module, "COVERAGE", module.canonical_sha256(plan))
    with pytest.raises(ValueError, match="選定条件"):
        module.assemble(idx, plan)


@pytest.mark.parametrize("status", ["FAIL", "UNVERIFIED"])
def test_transfer(module: ModuleType, idx: Row, status: str, monkeypatch: pytest.MonkeyPatch):
    plan = module.read(module.PLAN)
    name = next(k for k in plan if k.startswith("055-"))
    s = dict(plan[name]["designs"][-1], review="reviewed", transfer=True)
    monkeypatch.setitem(idx["Evidence"][f"competitions/{name}/report.md"], "status", status)
    rows = module.mapped(idx, name, s)
    assert sum(x["role"] == "external" for x in rows) == 2
    assert all(not any(x["purposes"].values()) for x in rows)


def test_reversal(module: ModuleType, idx: Row):
    result = module.assemble(idx, module.read(module.PLAN))
    data: list[Row] = list(result["comparisons"].values())
    assert len(data) == 178
    ext = [x for x in data if x.get("diagnostic_link")]
    assert len(ext) == 2 and all(
        x["cards"] == ["K073"]
        and x["outcome"] == "悪化"
        and x["parents"][0].endswith("/E00-d1")
        and x["cv_parents"][0].endswith("/E00-r3")
        and not x["purposes"]["transfer_pair"]
        for x in ext
    )
    assert {
        x["aggregation"]: x["outcome"]
        for x in data
        if x["design"] == "clusters" and x["aggregation"] != "fold"
    } == {"mean_fold": "悪化", "pooled": "改善"}
    assert all(x["citation"]["path"] and "#" not in x["citation"]["path"] for x in data)
