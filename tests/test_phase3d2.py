"""Phase 3D.2 は外部接続や実データを必要としない。"""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import pytest

spec = spec_from_file_location("policy", Path(__file__).parents[1] / "tools/phase3d2/policy.py")
assert spec and spec.loader
p = module_from_spec(spec)
spec.loader.exec_module(p)
Doc = dict[str, Any]


def sample(n: int = 1) -> tuple[Doc, Doc, Doc]:
    checks = dict.fromkeys(
        ["integrity", "selection", "rescore", "export", "analysis", "external"], "UNVERIFIED"
    )
    b: Doc = dict(
        number=n, contract=0, runs=3, fold_runs=2, checked=3, checks=checks, scores=[], receipts=[]
    )
    c: Doc = dict(
        number=f"{n:03}",
        slug="sample",
        route="reported",
        verification="unverified",
        level="document",
        run="E01",
        public="",
        private="0",
        document="report.md",
        lines="4",
        binding=dict(cv="E01", selectors=[["selection.json", "winner", "A"]]),
    )
    d: Doc = dict(
        number=c["number"],
        slug="sample",
        historical="完了",
        contract=0,
        checks=checks,
        file_gaps=0,
        failures=[],
        route=c["route"],
        evidence=c["verification"],
        level=c["level"],
        run=c["run"],
        proof={},
        supplement="未実施",
        matched=0,
        fold_runs=2,
        final_verdict=None,
    )
    return b, c, d


@pytest.mark.parametrize(
    "route,group",
    [
        ("reported", "公式記載"),
        ("failed", "未達"),
        ("approval_pending", "未達"),
        ("local_replay", "代替審議"),
        ("public_labels", "代替審議"),
        ("runtime", "代替審議"),
        ("cli_only", "代替審議"),
    ],
)
def test_routes(route: str, group: str):
    b, c, d = sample(45)
    c.update(route=route, private=0 if route == "reported" else None)
    d.update(route=route)
    r = p.assess(b, c, d, "PASS", "PASS")
    assert r["B"]["group"] == group and r["B"]["verification"] == "unverified"
    assert r["historical"] == "完了" and r["final_verdict"] is None


@pytest.mark.parametrize("key", ["unavailable", "isolated", "replayed"])
def test_alternative(key: str):
    b, c, d = sample(46)
    c.update(route="local_replay", private="", verification="alternative_verified")
    proof: Doc = dict.fromkeys(("unavailable", "isolated", "replayed"), True)
    d.update(
        route=c["route"], evidence=c["verification"], proof=dict(selected="E01", alternative=proof)
    )
    r = p.assess(b, c, d, "PASS", "PASS")
    assert r["B"]["group"] == "代替承認候補"
    assert p.metrics([r])["公式記載の照合"]["counts"] == {"公式記載なし": 1}
    proof[key] = False
    with pytest.raises(ValueError):
        p.external(c, d)


@pytest.mark.parametrize("value", [False, None, "nan", "inf", ""])
def test_score(value: Any):
    _, c, d = sample()
    with pytest.raises(ValueError):
        p.external(dict(c, private=value), d)


def test_different_run():
    _, c, d = sample()
    d.update(evidence="final_official", proof=dict(selected="E02", submission_id=1, private=0))
    c.update(verification="final_official", receipt=dict(id=1))
    with pytest.raises(ValueError):
        p.external(c, d)


def test_levels():
    b, c, d = sample()
    b["checks"].update(
        integrity="FAIL", export="FAIL", selection="PASS", rescore="PASS", analysis="PASS"
    )
    d.update(failures=["integrity", "export"], matched=2, supplement="全件一致")
    r = p.assess(b, c, d, "PASS", "PASS")
    assert r["C"]["steps"] == dict(R0="PASS", R1="FAIL", R2="PASS", R3="FAIL", R4="PASS")
    assert r["C"]["highest"] == "R0" and r["D"]["independence"] == "外側利用確認"
    assert r["D"]["flag"] == "外側利用"
    assert r["work"] == ["D", "E"]


def test_common_and_controls():
    b, c, d = sample(24)
    b["checks"].update(dict.fromkeys(b["checks"], "PASS"))
    assert p.levels("PASS", b["checks"], 1, True)["highest"] == "R4"
    assert p.levels("PASS", b["checks"], 1, False)["highest"] == "R2"
    assert p.levels("PASS", b["checks"], 0, True)["highest"] == "R0"
    assert "E05L" in p.assess(b, c, d, "PASS", "PASS")["D"]["control"]


def test_supplement():
    b, c, d = sample()
    receipt: Doc = dict(
        path="selection.json",
        winner="E01",
        sha256="A",
        runs=["E00", "E01"],
        status="match",
        recalculated="match",
    )
    b.update(
        receipts=[receipt],
        scores=[dict(run=k, status="match", split="unknown") for k in receipt["runs"]],
    )
    r = p.assess(b, c, d, "PASS", "PASS")
    assert r["C"]["auxiliary_selection"] and r["C"]["steps"]["R2"] == "UNVERIFIED"
    for edit in [
        dict(winner="E00"),
        dict(sha256="B"),
        dict(runs=["E01", "E02"]),
        dict(recalculated="unverified"),
    ]:
        assert not p.auxiliary(dict(b, receipts=[{**receipt, **edit}]), c)


def test_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    b, c, _ = sample()
    root = Path("competitions/001-sample")
    root.mkdir(parents=True)
    log = root / "experiments.jsonl"
    report = root / "report.md"
    log.write_text(
        '{"run_id":"dummy","fold_scores":[0]}\n{"run_id":"diagnostic","fold_scores":[0]}\n{"run_id":"baseline_submission","fold_scores":[]}'
    )
    report.write_text("report")
    b["checks"]["runs"] = "PASS"
    ledger = Path("tmp/audits/phase3b-001/ledger.json")
    ledger.parent.mkdir(parents=True)
    runs = [
        dict(role=k, full_refit=False, score=0, id=k)
        for k in ("dummy", "diagnostic", "baseline_submission")
    ]
    old = dict(
        number=1,
        slug="sample",
        hashes={f.as_posix(): p.file_sha256(f) for f in (log, report)},
        runs=runs,
    )
    for role, expected in [("dummy", "UNVERIFIED"), ("candidate", "PASS")]:
        runs[0]["role"] = role
        ledger.write_text(json.dumps([old]))
        c["ledger_sha256"] = p.file_sha256(ledger)
        assert p.evidence(1, b, c) == (expected, "PASS", ["dummy"] if role == "candidate" else [])
    report.write_text("edited")
    assert p.evidence(1, b, c) == ("PASS", "FAIL", ["dummy"])
    log.unlink()
    assert p.evidence(1, b, c)[0] == "UNVERIFIED"


def test_overlap():
    b, c, d = sample(88)
    d.update(file_gaps=4)
    r = p.assess(b, c, d, "PASS", "PASS")
    assert r["work"] == ["A", "C"] and p.metrics([r])["実験実施"]["denominator"] == 1
    with pytest.raises(ValueError):
        p.assess(b, c, dict(d, final_verdict="pass"), "PASS", "PASS")


def test_verified_zero_and_discrepancy():
    b, c, d = sample(18)
    c.update(verification="final_official", receipt=dict(id=123))
    d.update(
        evidence="final_official",
        proof=dict(selected="E01", submission_id=123, private=0, public=None),
    )
    r = p.assess(b, c, d, "PASS", "PASS")
    assert r["B"]["private"] == 0 and r["C"]["steps"]["R3"] == "UNVERIFIED"
    with pytest.raises(ValueError):
        p.external(dict(c, public="0.2"), d)


def test_aggregate_preserves_history():
    rows: list[Doc] = []
    for n in range(1, 101):
        b, c, d = sample(n)
        rows.append(p.assess(b, c, d, "PASS", "PASS"))
    assert all(x["final_verdict"] is None and x["historical"] == "完了" for x in rows)
    result = p.metrics(rows)
    assert result["外部評価"]["counts"] == {"公式記載": 100}
    assert result["共通確認"]["counts"] == {"unverified": 100}
    assert result["R4"]["counts"] == {"UNVERIFIED": 100}
    assert p.render(rows, result).count("](../competitions/") >= 100


def test_pins_and_existing_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "old.json"
    path.write_text("changed")
    monkeypatch.setattr(p, "PINS", {path: "0" * 64})
    with pytest.raises(ValueError, match="監査台帳変更"):
        p.main("new")
    assert not Path("tmp/phase3d2-new/complete.json").exists()
    with pytest.raises(FileExistsError):
        p.main("new")


@pytest.mark.parametrize("case", ["separate", "same", "mismatch", "duplicate", "refit"])
def test_same_run_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str):
    monkeypatch.chdir(tmp_path)
    b, c, d = sample()
    root = Path("competitions/001-sample")
    root.mkdir(parents=True)
    log = root / "experiments.jsonl"
    report = root / "report.md"
    report.write_text("report")
    ids = {"mismatch": "C", "duplicate": "A"}
    records = [
        dict(run_id="A", fold_scores=[0] if case in ("same", "refit") else []),
        dict(run_id=ids.get(case, "B"), fold_scores=[0, 0]),
    ]
    log.write_text("\n".join(map(json.dumps, records)))
    b.update(runs=2, fold_runs=sum(bool(x["fold_scores"]) for x in records))
    b["checks"]["runs"] = "PASS"
    runs = [
        dict(id="A", role="candidate", full_refit=case == "refit", score=0),
        dict(id="B", role="diagnostic", full_refit=False, score=0),
    ]
    ledger = Path("tmp/audits/phase3b-001/ledger.json")
    ledger.parent.mkdir(parents=True)
    ledger.write_text(
        json.dumps(
            [
                dict(
                    number=1,
                    slug="sample",
                    hashes={f.as_posix(): p.file_sha256(f) for f in (log, report)},
                    runs=runs,
                )
            ]
        )
    )
    c["ledger_sha256"] = p.file_sha256(ledger)
    if case in ("duplicate", "mismatch"):
        with pytest.raises(ValueError, match="run ID"):
            p.evidence(1, b, c)
        return
    result = p.assess(b, c, d, *p.evidence(1, b, c))
    assert result["A"]["eligible_ids"] == (["A"] if case == "same" else [])
    assert result["A"]["status"] == ("PASS" if case == "same" else "UNVERIFIED")


def test_late_selection_note():
    b, c, d = sample(94)
    r = p.assess(b, c, d, "PASS", "PASS")
    assert r["D"]["flag"] == "選定制約" and r["D"]["line"] == 31
    assert r["D"]["independence"] == "UNVERIFIED" and r["B"]["group"] == "公式記載"
