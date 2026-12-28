"""監査時点の個別承認と進捗案の境界。"""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from kumite.provenance import file_sha256

Doc = dict[str, Any]


@pytest.fixture
def v(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[1]), *sys.path])
    return import_module("tools.phase3d3.verdict")


def row(n: int = 1) -> Doc:
    return dict(
        number=f"{n:03}",
        slug=f"s{n}",
        historical="完了",
        final_verdict=None,
        provisional="公式記載候補",
        work=[],
        A=dict(status="PASS", contract=1, eligible_ids=["E05"]),
        B=dict(
            group="公式記載",
            route="reported",
            verification="unverified",
            level="document",
            public=None,
            private=0,
            run="E05",
            source="report.md",
            lines="1",
            proof={},
            submission_id=None,
        ),
        C=dict(
            steps=dict(R0="PASS", R1="PASS", R2="UNVERIFIED", R3="UNVERIFIED", R4="UNVERIFIED"),
            highest="R1",
            file_gaps=0,
            input_gaps=0,
            legacy={},
            auxiliary_selection=["match"],
        ),
        D=dict(flag="未確認", independence="UNVERIFIED", detail="", control=None, line=None),
    )


def santa(v: ModuleType) -> tuple[Doc, Doc]:
    r = row(100)
    r.update(slug="santa-2023", historical=v.OPEN, provisional="代替承認候補")
    flags = dict(unavailable=True, isolated=True, replayed=True)
    r["B"].update(
        group=r["provisional"],
        route="local_replay",
        verification="alternative_verified",
        private=None,
        proof=dict(selected="E05", alternative=flags.copy()),
    )
    r["C"].update(highest="R4", steps={f"R{i}": "PASS" for i in range(5)})
    return r, dict(number="100", slug=r["slug"], alternative=flags, winner="E05")


@pytest.mark.parametrize("key", ["slug", "number", "historical", "final_verdict", "missing"])
def test_catalog(v: ModuleType, key: str):
    rows = [row(i) for i in range(1, 101)]
    scope = {r["number"]: (r["slug"], r["historical"]) for r in rows}
    v.validate(rows, scope)
    if key == "missing":
        rows.pop()
    else:
        rows[0][key] = rows[1][key] or "done"
        if key == "historical":
            rows[0][key] = v.OPEN
    with pytest.raises(ValueError):
        v.validate(rows, scope)


def test_pin(v: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    marker = tmp_path / "complete.json"
    with pytest.raises(FileNotFoundError):
        v.manifest(tmp_path)
    files: dict[str, str] = {}
    for name in ["provisional.md", "provisional.json"]:
        p = tmp_path / name
        p.write_bytes(b"proposal")
        files[name] = file_sha256(p)
    marker.write_text(json.dumps(files))
    with pytest.raises(ValueError, match="正式"):
        v.manifest(tmp_path)
    monkeypatch.setattr(v, "PIN", file_sha256(marker))
    assert v.manifest(tmp_path) == files
    (tmp_path / "provisional.json").write_bytes(b"other")
    with pytest.raises(ValueError, match="変更"):
        v.manifest(tmp_path)


@pytest.mark.parametrize("value", [None, False, float("inf"), "nan"])
def test_score(v: ModuleType, value: Any):
    r = row()
    assert v.decide(r, {})["axes"]["B"]["private"] == 0
    r["B"]["private"] = value
    with pytest.raises(ValueError):
        v.classify(r, {})


@pytest.mark.parametrize("axis", ["A", "R0", "verification", "route"])
def test_requirements(v: ModuleType, axis: str):
    r = row()
    if axis == "A":
        r["A"]["eligible_ids"] = []
    elif axis == "R0":
        r["C"]["steps"]["R0"] = "FAIL"
    else:
        r["B"][axis] = "alternative_verified"
    with pytest.raises(ValueError):
        v.classify(r, {})


@pytest.mark.parametrize(
    "key", ["unavailable", "isolated", "replayed", "number", "winner", "R4", "score"]
)
def test_individual_approval(v: ModuleType, key: str):
    r, p = santa(v)
    assert v.classify(r, p) == "alternative_approved"
    if key == "number":
        r["number"] = p["number"] = "078"
    elif key == "winner":
        p["winner"] = "E00"
    elif key == "R4":
        r["C"]["steps"][key] = "UNVERIFIED"
    elif key == "score":
        r["B"]["private"] = 0
    else:
        del p["alternative"][key]
        del r["B"]["proof"]["alternative"][key]
    with pytest.raises(ValueError):
        v.classify(r, p)


@pytest.mark.parametrize(
    ("n", "route"),
    [
        (17, "runtime"),
        (43, "public_labels"),
        (76, "runtime"),
        (78, "cli_only"),
        (88, "approval_pending"),
        (91, "failed"),
    ],
)
def test_pending(v: ModuleType, n: int, route: str):
    r = row(n)
    pending = n in (88, 91)
    r.update(
        historical=v.OPEN if pending else v.DONE, provisional="未達" if pending else "追加審議"
    )
    r["B"].update(group="未達" if pending else "代替審議", route=route, private=None)
    d = v.decide(r, {})
    assert d["audit_verdict"] == (
        "external_pending" if pending else "historical_complete_pending_review"
    )
    assert d["proposed_progress_status"] == r["historical"]
    r["B"].update(verification="alternative_verified")
    with pytest.raises(ValueError):
        v.classify(r, {})


@pytest.mark.parametrize(("n", "level"), [(41, "R1"), (35, "R3")])
def test_keep_failure(v: ModuleType, n: int, level: str):
    r = row(n)
    r["C"]["steps"][level] = "FAIL"
    if level == "R1":
        r["C"]["highest"] = "R0"
    out = v.decide(r, {})
    assert out["axes"]["C"]["steps"][level] == "FAIL"
    assert out["axes"]["C"]["steps"]["R2"] == "UNVERIFIED"
    assert v.metrics([out])["groups"]["関連選定の補助一致"]["counts"] == {"あり": 1}


def test_counts(v: ModuleType):
    s, p = santa(v)
    r = row()
    r["B"]["level"] = "export_csv"
    rows = [v.decide(r, p), v.decide(s, p)]
    summary = v.metrics(rows)
    nums = summary["numerators"]
    assert summary["denominator"] == nums["公式記載または承認済み代替"] == 2
    assert nums["最終公式スコア記録"] == nums["構造化提出証跡照合"] == nums["提出CSV結合確認"] == 1
    assert nums["厳密な共通公式確認"] == 0
    with pytest.raises(ValueError):
        v.metrics(rows + rows)
    patch = v.proposal(rows, f"| 完了 | 1 |\n| {v.OPEN} | 1 |\n| 100 | Santa | {v.OPEN} | x |\n")
    assert "+| 100 | Santa | 完了 |" in patch
    rows[0]["proposed_progress_status"] = v.OPEN
    with pytest.raises(ValueError):
        v.proposal(rows, "")


def test_publish(v: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    rows = [v.decide(row(), {})]
    v.publish("first", rows, {}, "")
    root = tmp_path / "tmp" / "phase3d3-first"
    before = {p: p.read_bytes() for p in root.iterdir()}
    assert root / "complete.json" in before
    with pytest.raises(FileExistsError):
        v.publish("first", rows, {}, "")

    def fail(*args: Any) -> None:
        raise OSError("disk")

    monkeypatch.setattr(v, "render", fail)
    with pytest.raises(OSError):
        v.publish("second", rows, {}, "")
    assert not (root.parent / "phase3d3-second" / "complete.json").exists()
    assert before == {p: p.read_bytes() for p in root.iterdir()}


def test_legacy(v: ModuleType):
    r = row(37)
    r["C"].update(input_gaps=9, legacy={"match": 9}, highest="R0")
    r["C"]["steps"]["R1"] = "UNVERIFIED"
    d = v.decide(r, {})
    assert "旧形式入力9参照" in " ".join(d["remaining_issues"])
    assert d["work"] == [] and d["axes"]["C"]["steps"]["R1"] == "UNVERIFIED"
    assert v.metrics([d])["input_gaps"] == 9 and v.metrics([d])["file_gaps"] == 0


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("ok", ""),
        ("score", "採点不能記録"),
        ("copy", "選定・export"),
        ("scope", "隔離の事前固定"),
        ("holdout", "分離・再生"),
        ("full", "分離・再生"),
    ],
)
def test_santa_files(
    v: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, expected: str
):
    monkeypatch.chdir(tmp_path)
    item = SimpleNamespace(number=100, slug="santa-2023")
    root = tmp_path / "fixture"
    sample = root / "data/sample_submission.csv"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"sample")
    attempts: list[Doc] = [
        dict(ref=i, status="ERROR", error="error", total_bytes=6, public="", private="")
        for i in (58879679, 60529634)
    ]
    if fault == "score":
        attempts[1]["private"] = 0
    plan = dict(
        configuration=dict(
            selection_scope="all" if fault == "scope" else "development",
            export=dict(first_holdout_evaluation=True, frozen_development_choice=True),
        )
    )
    selection = dict(plan=plan, winner="E05")
    docs: Doc = {
        "p0-submissions.json": dict(
            competition=item.slug, submissions=attempts, local_csv_sha256=file_sha256(sample)
        ),
        "selection-plan.json": plan,
        "selection.json": selection,
        "outputs/exports/outputs/runs/final/selection.json": dict(
            selection, winner="E00" if fault == "copy" else "E05"
        ),
        "audit.json": dict(development=dict(all=dict(n=318))),
    }
    for name, value in docs.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))
    hashes = {p.as_posix(): file_sha256(p) for p in root.rglob("*") if p.is_file()}
    old = dict(
        number=100,
        slug=item.slug,
        hashes=hashes,
        v3=dict(reason="58879679 60529634", external="unavailable", holdout=True),
        selection=dict(winner="E05"),
        export_winner="E05",
        requested_met=True,
        alternative=dict(unavailable=True, isolated=True, replayed=True),
        external=dict(
            classification="alternative_verified", official=False, conditions=dict(clean=True)
        ),
        replay=dict(holdout=dict(n=80, moves=9), full=dict(n=398, moves=15)),
    )
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps([old]))
    monkeypatch.setattr(v, "SANTA", ledger)
    monkeypatch.setattr(v, "SANTA_PIN", file_sha256(ledger))

    def catalog(path: Path) -> list[SimpleNamespace]:
        return [item]

    def audit(*args: Any) -> SimpleNamespace:
        return SimpleNamespace(directory=root, result={})

    def logs(a: Any, export: bool = False) -> None:
        pass

    def replay(a: Any, config: Doc, p0: Doc) -> None:
        a.result["replay"] = dict(
            holdout=dict(n=80, moves=9 + int(fault == "holdout")),
            full=dict(n=398, moves=15 + int(fault == "full")),
        )

    for fn, value in (
        ("catalog", catalog),
        ("Audit", audit),
        ("logs", logs),
        ("verify_replay", replay),
    ):
        monkeypatch.setattr(v, fn, value)
    if expected:
        with pytest.raises(ValueError, match=expected):
            v.santa()
    else:
        assert v.santa()["winner"] == "E05"
