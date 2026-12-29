"""内部審議での昇格・帰属・反例の退行検査。"""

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
        mp.setattr(sys, "path", [str(Path(__file__).parents[1]), *sys.path])
        return import_module("tools.phase5a.evidence_review")


@pytest.fixture(scope="module")
def review(module: ModuleType) -> Row:
    return module.evaluate(module.integrate(False)["index"], True)


def test_identity(module: ModuleType, review: Row) -> None:
    assert len(review["cards"]) == 113
    assert len(review["run_index"]) == 919
    assert review["summary"]["runs"] == {"legacy": 916, "phase4e": 3}
    assert review["summary"]["owners"] == 100
    assert len(review["run_review"]) == 206
    assert review["summary"]["roles"]["auxiliary"] == 73
    assert review["summary"]["variants"] == 9
    assert review["cards"]["K063"]["decision"] == "条件付き"
    assert review["cards"]["K063"]["state"]["index"] == "条件付き"
    assert review["cards"]["K028"]["data_groups"] == 1
    assert review["cards"]["K028"]["competitions"] == 2
    assert review["cards"]["K065"]["crosswalk"][0]["ids"][0].endswith("/E04-final")
    assert len(review["cards"]["K011"]["crosswalk"][0]["ids"]) == 2
    assert module.count_units(["021-a"] * 6 + ["022-b"] * 3) == dict(
        competitions=2, data_groups=1, families=["M5"]
    )
    assert len(review["rows"]) == 1111
    assert (
        sum(
            x.get("purposes", {}).get("single_effect_candidate", False)
            for x in review["rows"].values()
        )
        == 4
    )
    assert not any(x["approved"] for x in review["proposals"])
    assert any(x["original_proposal"] == "A" and x["category"] == "E" for x in review["proposals"])


@pytest.mark.parametrize("owner", ["018-old", "061-old", "003-other"])
def test_wrong_slot(module: ModuleType, owner: str) -> None:
    current = owner[:3] + "-current" if owner.startswith(("018", "061")) else "001-a"
    key = module.uid(current, "legacy", "r2", "E00")
    entry = dict(owner=current, series="legacy", attempt="r2", run="E00")
    with pytest.raises(ValueError):
        module.parent(key, owner, {key: entry})
    with pytest.raises(ValueError):
        module.parent(key, current, {key: dict(entry, attempt="r3")})
    with pytest.raises(KeyError):
        module.parent(key, current, {})


def test_unverified(module: ModuleType) -> None:
    receipt = dict(artifacts="UNVERIFIED", log="LOG", selection_bundle="MATCH")
    facts = dict(references=[dict(export_checks=dict(F00=receipt))], verified=True)
    with pytest.raises(ValueError):
        module.check_export(facts)
    receipt.update(artifacts="MATCH")
    module.check_export(facts)
    receipt.update(log="UNVERIFIED")
    with pytest.raises(ValueError):
        module.check_export(facts)


def test_source(module: ModuleType, tmp_path: Path) -> None:
    p = tmp_path / "report.md"
    p.write_text("A\nB", "utf8")
    ref = [str(p), 2, module.sha("B")]
    module.locate(ref)
    p.write_text("A\nC", "utf8")
    with pytest.raises(ValueError):
        module.locate(ref)
    p.unlink()
    with pytest.raises(FileNotFoundError):
        module.locate(ref)


def test_state_change(module: ModuleType) -> None:
    x = dict(original="条件付き再現", index="仮説", candidate="条件付き")
    decl = dict(original="条件付き再現", index="仮説", proposed="条件付き")
    module.check_card(dict(state=x, links=[]), decl)
    with pytest.raises(ValueError):
        module.check_card(dict(state=dict(x, index="再現"), links=[]), decl)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("factor", "compound"),
        ("phase", "post"),
        ("role", "diagnostic"),
        ("policy", {"status": "UNVERIFIED"}),
        ("purposes", {"single_effect_candidate": True}),
        ("blocks", ["FAIL"]),
    ],
)
def test_gate(module: ModuleType, field: str, bad: Any) -> None:
    x: Row = dict(
        parents=["a", "b"],
        phase="selection",
        role="main",
        factor="single",
        series="cv",
        numeric=True,
        policy=dict(status="LINKED"),
        mapping=dict(status="pending"),
        purposes=dict(single_effect_candidate=False),
        blocks=[],
    )
    decl = dict(parents=["a", "b"], factor="single", category="A")
    module.candidate(x, decl)
    x[field] = bad
    decl["factor"] = x["factor"]
    with pytest.raises(ValueError):
        module.candidate(x, decl)


@pytest.mark.parametrize("key", ["comparison_ids", "counterexamples", "card"])
def test_orphan(module: ModuleType, review: Row, key: str) -> None:
    cards = review["cards"].copy()
    if key == "card":
        del cards["K110"]
    else:
        cards["K110"] = dict(cards["K110"], **{key: [] if key == "counterexamples" else ["ghost"]})
    with pytest.raises(ValueError):
        module.reconcile(cards, review["rows"])


def test_reversals(module: ModuleType, review: Row) -> None:
    rows = review["rows"]
    cards = review["cards"]
    for cid in ("K073", "K104", "K113"):
        assert {"改善", "悪化"} <= {rows[k]["outcome"] for k in cards[cid]["comparison_ids"]}
    assert {
        rows[k]["outcome"] for k in cards["K113"]["comparison_ids"] if rows[k]["design"] == "refit"
    } == {"同値"}
    k = "100-santa-2023/portfolio/holdout/80/42"
    assert k in cards["K110"]["counterexamples"]
    prior = {p: v for p, v in rows.items() if not p.startswith("supplement/")}
    module.check_base(prior)
    del prior[k]
    with pytest.raises(ValueError):
        module.check_base(prior)


@pytest.mark.parametrize(
    "cid,design,expected,relation",
    [
        ("K090", "E00--E01", -0.024654, "support"),
        ("K090", "E03--E04", 0.004772, "counterexample"),
        ("K077", "E04--P6A-r2", 0.142033, "counterexample"),
        ("K036", "E01--E04", 0.005958, "conditional"),
        ("K036", "E01-seed2026--E04-seed2026", -0.008925, "counterexample"),
        ("K001", "external-E06--E07", -0.03803, "counterexample"),
        ("K001", "external-E07--E07F", -0.11338, "context"),
        ("K045", "E01--E03", -0.01871, "conditional"),
        ("K045", "E01--E04", -0.02467, "conditional"),
        ("K051", "B00--E01", 0.22328, "support"),
        ("K066", "E00-final--E01-final", 0.000215, "conditional"),
        ("K084", "E01--E03", -0.013144, "conditional"),
    ],
)
def test_documented_effects(
    review: Row, cid: str, design: str, expected: float, relation: str
) -> None:
    # 報告書の表示精度。#029 L18、#090 L29、#096 L43、#024 L11–12、#060 L12–13 等
    matches = [
        e
        for e in review["edges"]
        if e["card"] == cid
        and e["design"] == design
        and e["relation"] == relation
        and review["rows"][e["comparison"]]["series"] in ("cv", "private")
    ]
    assert len(matches) == 1
    left, right = review["rows"][matches[0]["comparison"]]["values"]
    assert right - left == pytest.approx(expected, abs=1e-5)


def test_claim_coverage(review: Row) -> None:
    assert len({(o["card"], o["owner"]) for o in review["coverage"]}) == 207
    assert review["summary"]["approved"] == 20
    assert review["summary"]["verified_approved"] < 20
    assert {x["owner"][:3] for x in review["coverage"] if x["status"] == "独立比較不要"} == {
        "094",
        "088",
        "038",
    }
    assert {
        x["relation"]
        for x in review["coverage"]
        if x["card"] == "K001" and x["owner"].startswith("027-")
    } == {"support", "counterexample"}
    assert any(
        x["relation"] == "counterexample" and x["owner"].startswith("019-")
        for x in review["coverage"]
        if x["card"] == "K001"
    )
    assert all(
        "起点別反例" not in x["note"] for x in review["proposals"] if x["owner"].startswith("028-")
    )
