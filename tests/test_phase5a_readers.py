"""5A.2a の所属・参照・比較の回帰境界。"""

import hashlib
import json
import sys
from graphlib import CycleError
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture
def m(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[1]
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "path", [str(root), *sys.path])
    return import_module("tools.phase5a.readers")


@pytest.mark.parametrize(
    "factor,review,expected",
    [
        (None, "reviewed", False),
        ("unknown", "reviewed", False),
        ("single", "pending", False),
        ("compound", "reviewed", False),
        ("diagnostic", "reviewed", False),
        ("single", "reviewed", True),
    ],
)
def test_purposes(m: ModuleType, factor: str | None, review: str, expected: bool):
    b = import_module("tools.phase5a.build")
    spec = dict(design="new", role="main", phase="selection", review=review, basis="合成")
    if factor:
        spec["factor"] = factor
    out = b.scope(spec, dict(gain=0), 0)
    assert out["numeric"] and out["purposes"]["descriptive_main"]
    assert out["purposes"]["single_effect_candidate"] is expected
    assert not b.scope(spec, dict(gain=0), 1)["purposes"]["single_effect_candidate"]


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_wrong_owner(m: ModuleType, side: str):
    b = import_module("tools.phase5a.build")
    spec: dict[str, Any] = dict(baseline="001-x/A", candidate="001-x/B", metric="m", seed=42)
    runs = {rid: dict(metric="m", seed=42) for rid in "AB"}
    assert b.endpoints(spec, "001-x", runs) == ("A", "B")
    spec[side] = spec[side].replace("001-x", "002-y")
    with pytest.raises(ValueError, match="比較所属"):
        b.endpoints(spec, "001-x", runs)


def test_evaluation_keys(m: ModuleType):
    index: dict[str, Any] = {}
    for owner in ("001-x", "002-y"):
        for metric in ("mae", "mse"):
            for target in ("all", "subset"):
                m.evaluation(
                    index, m.uid(owner, "legacy", "r1", "A"), metric, "cv", target, "t", 0, False
                )
    assert len(index) == 8
    with pytest.raises(ValueError, match="重複"):
        m.evaluation(index, m.uid("001-x", "legacy", "r1", "A"), "mae", "cv", "all", "t", 0, False)
    assert m.score(0) == m.score("0") == 0 and m.score("") is m.score(None) is None
    with pytest.raises(ValueError):
        m.score(False)


def test_dependencies(m: ModuleType):
    def run(parent: str):
        return dict(inputs={parent + "/oof": "x"}, artifacts={"oof": "x"})

    assert m.dependencies({"A": run("B")}, {})[0]["status"] == "DANGLING"
    for graph in ({"A": run("A")}, {"A": run("B"), "B": run("A")}):
        with pytest.raises(CycleError):
            m.dependencies(graph, {})
    assert m.dependencies({"A": run("pretrained")}, {})[0]["kind"] == "external_model"


def test_index_guard(m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c = import_module("tools.phase5a.cards")
    p = Path("K001-a.md")
    line = "| [K001](K001-a.md) | 仮説 | 説明 |"
    assert c.card_files([p], line, 1)["K001"][0] == p
    for files, listing in [
        ([p], ""),
        ([p, p], line),
        ([p], line + "\n" + line),
        ([p], line.replace("-a", "-b")),
    ]:
        with pytest.raises(ValueError):
            c.card_files(files, listing, 1)
    assert c.status("- 状態は仮説", "仮説")["variant"]
    assert c.status("- 状態: 確認済み（1 コンペ・対照実験あり）", "仮説")["candidate"] == "仮説"
    assert c.status("- 状態: 条件付き再現", "仮説")["mismatch"]
    assert c.status("- 状態は不明", "仮説")["review"] == "要審議"
    monkeypatch.chdir(tmp_path)
    Path("competitions/018-old").mkdir(parents=True)
    names = {18: "018-new"}
    runs = {"018-new": {"E00"}}
    old = c.reference("[#018](../competitions/018-old/report.md) E00", names, runs)
    assert old["status"] == "historical" and old["owner"] is None
    assert c.reference("#018 E09", names, runs)["status"] == "unresolved_run"
    assert c.reference("本文のみ", names, runs)["status"] == "unparsed"


def test_bytes_and_mode(m: ModuleType, tmp_path: Path):
    path = tmp_path / "a"
    assert m.available(path, True) == "NOT_LOCATED"
    path.write_bytes(b"doc\n")
    expected = hashlib.sha256(b"doc\r\n").hexdigest()
    assert m.available(path, False) == "UNVERIFIED" and m.available(path, True) == "PRESENT"
    assert m.diagnosis(path, expected) == "CRLF/LF"
    assert m.digest(path) != expected and path.read_bytes() == b"doc\n"
    assert m.diagnosis(path, "0" * 64) is None


def test_record_namespaces(m: ModuleType):
    doc: dict[str, Any] = dict(
        competition_id="001",
        results={},
        results_sha256=m.canonical_sha256({}),
        input_runs={"cv:E00": {"a": "one"}, "export:E00": {"a": "two"}},
    )
    logs = dict(E00=dict(artifacts=dict(a="one", b="other")))
    assert m.analysis_status(doc, "001-x", logs, {}) == "UNVERIFIED"
    assert m.analysis_status(doc, "001-x", logs, logs) == "FAIL"
    assert (
        m.analysis_status(doc, "001-x", logs, dict(E00=dict(artifacts=dict(a="two")))) == "LINKED"
    )


def test_all_records_and_regression(m: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    data = m.integrate(False)
    assert data == m.integrate(False)
    summary = data["summary"]
    assert summary["series"] == {"legacy": 916, "phase4e": 3} and summary["work"] == 27
    idx = data["index"]
    assert (
        len(idx["KnowledgeCard"]) == 113
        and len(idx["Competition"]) == len(idx["AuditVerdict"]) == 100
    )
    assert sum(c["state"]["variant"] for c in idx["KnowledgeCard"].values()) == 9

    def one(kind: str, num: int) -> dict[str, Any]:
        (key,) = [k for k in idx[kind] if k.startswith(f"{num:03}-")]
        return idx[kind][key]

    assert "停止" in one("AuditVerdict", 2)["constraints"]
    assert one("AuditVerdict", 17)["verdict"] == "完了・再審議"
    assert one("AuditVerdict", 44)["retained_failures"] == ["R3"]
    assert one("AuditVerdict", 41)["retained_failures"] == ["R1"]
    assert {x["kind"] for x in one("Competition", 41)["dependencies"]} == {
        "parent",
        "external_model",
    }
    assert "E03" in {x["parent"] for x in one("Competition", 75)["dependencies"]}
    assert one("Competition", 83)["receipt"] == "UNVERIFIED"
    assert (
        one("AuditVerdict", 99)["external"]["private"] == 0
        and one("AuditVerdict", 99)["missing"] == 18
    )
    missing = [r for r in idx["Run"].values() if r["phase4_missing"]]
    assert len(missing) == 5 and all(r["owner"].startswith("056-") for r in missing)
    assert sum(r["phase4_missing"] for r in missing) == 15
    events = [v for v in idx["SubmissionEvent"].values() if v["owner"].startswith("091-")]
    assert len(events) == 6 and all(
        v["status"] == "COMPLETE" and v["error"] and v["public"] is v["private"] is None
        for v in events
    )
    assert not any("/outputs/" in p for p, v in idx["Evidence"].items() if v["actual"])
    rows: list[tuple[Any, ...]] = []
    for key, comp in idx["Comparison"].items():

        def ref(side: str, comp: dict[str, Any] = comp) -> tuple[str, Any, bool]:
            e = idx["Evaluation"][comp[side]]
            r = idx["Run"][e["parent"]]
            assert r["owner"] == comp["competition"]
            return (
                "/".join((r["owner"], r["run"], e["series"], e["target"])),
                e["value"],
                e["maximize"],
            )

        a, left, direction = ref("baseline")
        b, right, _ = ref("candidate")
        rows.append(
            (
                key,
                a,
                b,
                left,
                right,
                direction,
                comp["role"],
                comp["phase"],
                comp["single_effect_exclusions"],
                comp["purposes"],
                comp["outcome"],
            )
        )
    # 5A.1 再レビュー版の30比較から独立に固定した指紋。
    assert (
        hashlib.sha256(json.dumps(sorted(rows), sort_keys=True).encode()).hexdigest()
        == "06ce6c37f97df5b3369e475ec5c87092032936f607a1e7d0a56ea890d3ef989a"
    )
    assert len(rows) == 30 and summary["pilot"]["designs"] == 10
    assert sum(x["purposes"]["single_effect_candidate"] for x in idx["Comparison"].values()) == 4
    monkeypatch.setattr(sys, "argv", ["readers", str(tmp_path), "--tracked-only"])

    def snapshot(local: bool) -> dict[str, Any]:
        return data

    monkeypatch.setattr(m, "integrate", snapshot)
    with pytest.raises(FileExistsError):
        m.main()

    for cid in ("K001", "K048", "K080", "K104"):
        (export,) = [r for r in idx["KnowledgeCard"][cid]["references"] if "export_checks" in r]
        assert export["status"] == "export_unverified"
        assert all(
            v["log"] == v["artifacts"] == "UNVERIFIED" for v in export["export_checks"].values()
        )
    assert any(
        set(r["unresolved"]) >= {"F01", "F02"} for r in idx["KnowledgeCard"]["K073"]["references"]
    )


def test_nested_scores(m: ModuleType):
    rows = m.observations(
        dict(
            ref=1,
            scores=dict(public=0, history=[dict(ref=2, scores=dict(public=0)), dict(public=0)]),
        )
    )
    assert [(r["ref"], r["public"]) for r in rows] == [("1", 0), ("2", 0), (None, 0)]


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("error", ["ERROR", "SubmissionStatus.ERROR"])
def test_error_order(m: ModuleType, reverse: bool, error: str):
    rows = m.observations([dict(ref=1, status=error), dict(ref=1, status="COMPLETE", public=0)])
    events: dict[str, Any] = {}
    for r in rows[::-1] if reverse else rows:
        m.join_event(events, "001-x", r, r["path"])
    (e,) = events.values()
    assert (
        e["error"]
        and e["status"] == "ERROR"
        and e["issues"] == ["conflict:status", "error_with_score"]
    )
    assert e["public"] == 0 and e["private"] is None
    ok, bad = m.observations(
        [
            dict(ref=1, status="COMPLETE", private=0),
            dict(ref=2, status="SubmissionStatus.COMPLETE", error_description="format"),
        ]
    )
    assert (
        not ok["error"] and bad["error"] and bad["status"] == "COMPLETE" and bad["private"] is None
    )


@pytest.mark.parametrize(
    ("inputs", "state", "reason"),
    [
        ({}, "UNVERIFIED", "NO_INPUT_RUNS"),
        ({"cv:A": {}}, "UNVERIFIED", "NO_ARTIFACTS"),
        ({"cv:B": {"x": "a"}}, "FAIL", "MISSING_RUN"),
        ({"A": {"x": "b"}}, "FAIL", "INPUT_HASH"),
        ({"A": {"y": "a"}}, "FAIL", "MISSING_ARTIFACT"),
        ({"export:A": {"x": "a"}}, "UNVERIFIED", "EXPORT_NOT_READ"),
    ],
)
def test_analysis_reasons(m: ModuleType, inputs: dict[str, Any], state: str, reason: str):
    notes: list[str] = []
    doc = dict(
        competition_id="001", results={}, results_sha256=m.canonical_sha256({}), input_runs=inputs
    )
    assert m.analysis_status(doc, "001-x", {"A": {"artifacts": {"x": "a"}}}, {}, notes) == state
    assert notes[0].split(":")[0] == reason
