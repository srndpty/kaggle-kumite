"""公開せず、Gitで参照できる比較と合成異常対照を検査する。"""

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
        return import_module("tools.phase5a3.findings")


@pytest.fixture(scope="module")
def inputs(m: ModuleType) -> tuple[Row, Row, Row]:
    validation = import_module("tools.phase5a.validation")
    idx = validation.integrate(False)["index"]
    rep = validation.evaluate(idx, True)
    return rep, validation.snapshot(idx, rep, True), idx


def test_scope(m: ModuleType, inputs: tuple[Row, Row, Row]) -> None:
    a = m.build(*inputs)
    assert a == m.build(*inputs)
    assert len(a["claims"]) == 19 and len(a["comparisons"]) == 144
    assert a["counts"]["runs"] == dict(legacy=916, phase4e=3)
    assert a["counts"]["designs"] == 350 and a["counts"]["positions"] == 1111
    assert a["counts"]["continuous"] == dict(R0=21, R1=76, R2=0, R3=0, R4=3)
    assert a["counts"]["individual"]["R3"]["FAIL"] == 7
    assert len(a["outside"]) == 604
    assert all(x["use"] != "採用" for x in a["coverage"] if x["relation"] == "unreviewed")
    assert {
        x["owner"][:3]
        for x in a["coverage"]
        if x["card"] == "K001" and x["relation"] == "counterexample"
    } == {"019", "024", "027"}
    assert a["uses"]["保留"] == 7
    assert sum(d["approved"] for d in a["candidates"]) == 20
    assert sum(d["eligible"] for d in a["candidates"]) == 12


@pytest.mark.parametrize(
    "fault", ["missing", "sign", "zero", "fold", "leak", "duplicate", "approval", "window"]
)
def test_reject(m: ModuleType, inputs: tuple[Row, Row, Row], fault: str) -> None:
    v, u, i = inputs
    v, u = deepcopy(v), deepcopy(u)
    rows = v["rows"]
    match fault:
        case "missing":
            v["coverage"] = [
                x
                for x in v["coverage"]
                if not (x["card"] == "K090" and x["relation"] == "counterexample")
            ]
        case "sign":
            rows["supplement/029-ventilator-pressure-prediction/E03--E04"]["raw"] = -0.0048
        case "zero":
            rows["100-santa-2023/portfolio/holdout/80/42"]["raw"] = None
        case "fold":
            rows["supplement/028-web-traffic-time-series-forecasting/P01--P02"]["fold_delta"] = [
                -1
            ] * 5
        case "leak":
            rows["100-santa-2023/replay/development/318/42"]["phase"] = "selection"
        case "duplicate":
            v["coverage"].append(v["coverage"][0])
        case "approval":
            u["metrics"]["private"]["members"].extend(u["metrics"]["alternative"]["members"])
        case "window":
            rows["019-rossmann-store-sales/stopping/cv/F0/42"]["raw"] += 1e-7
        case _:
            raise AssertionError(fault)
    with pytest.raises(ValueError):
        m.build(v, u, i)


def test_wrong_base(m: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "complete.json").write_text("{}", "utf8")
    with pytest.raises(ValueError, match="通常版指紋"):
        m.generate(tmp_path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("field", ["series", "seed", "parents", "raw", "remove"])
def test_exact_citation(m: ModuleType, inputs: tuple[Row, Row, Row], field: str) -> None:
    rows = deepcopy(inputs[0]["rows"])
    a = "061-statoil-iceberg-classifier-challenge/band-angle/cv/pooled/43"
    if field == "remove":
        del rows[a]
    elif field == "raw":
        rows[a][field] += 1e-10
    else:
        b = (
            a.replace("43", "44")
            if field != "series"
            else next(k for k in rows if k.startswith("061-") and "/private/" in k)
        )
        rows[a][field], rows[b][field] = rows[b][field], rows[a][field]
    with pytest.raises(ValueError, match="掲載観測差"):
        m.acceptance(rows)


def test_log_pairs(m: ModuleType, inputs: tuple[Row, Row, Row]) -> None:
    items = m.build(*inputs)["citations"]
    assert [x["display"] for x in items if x["claim"] == "F02" and x["use"] == "追加照合"] == [
        "-0.001796",
        "0.005130",
        "-0.013795",
        "-0.006481",
    ]
    assert [x["display"] for x in items if x["claim"] == "F05" and x["use"] == "追加照合"] == [
        "0.0000",
        "0.0237",
        "-0.0260",
    ]
    assert [
        x["runs"][0].split("/")[-1]
        for x in items
        if x["claim"] == "F16" and x["role"] == "主要根拠"
    ] == ["E00-r3"]
    assert len({x["id"] for x in items}) == len(items)
