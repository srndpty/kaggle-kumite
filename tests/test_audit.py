"""公式データも Kaggle 接続も使わない監査の異常対照。"""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from kumite.audit.cli import attempt, catalog, check_scope, inspect, run
from kumite.audit.external import alternative, classify, event, external, santa
from kumite.audit.inventory import (
    Audit,
    Doc,
    InvalidEvidence,
    artifacts,
    evidence_version,
    logs,
    parse_record,
)
from kumite.audit.selection import (
    check_receipt,
    export_link,
    roles,
    same_plan,
    saved_winner,
    selection,
    staged,
)
from kumite.audit.worker import verdict
from kumite.catalog import Competition
from kumite.crossfit import Split, split_roles
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import (
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_gated_cv,
    reserve_cv,
    selection_plan_hash,
    verify_cv_run,
    verify_dependencies,
)
from kumite.runs import RunStore

C = Competition(
    number=7,
    category="A",
    slug="current",
    title="題",
    url="url",
    learning_goal="goal",
    difficulty=1,
    compute="S",
)
HEAD = "number,category,title,slug,url,learning_goal,difficulty,compute\n"
ROW = "7,A,題,current,u,g,1,S\n"
PROGRESS = "| 007 | [題](competitions/007-current/README.md) | 完了 | — |\n"
LOG = "experiments.jsonl"


def fixture(root: Path) -> Path:
    (root / "catalog").mkdir()
    (root / "catalog/kaggle100_catalog.csv").write_text(HEAD + ROW, "utf8")
    (root / "PROGRESS.md").write_text(PROGRESS, "utf8")
    d = root / "competitions" / C.dir_name
    p = d / "outputs/runs/A/oof.npy"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"sample")
    for doc in ("README.md", "report.md"):
        (d / doc).write_text("例", "utf8")
    row = ExperimentRecord(
        competition_id="7",
        run_id="A",
        metric="MAE",
        greater_is_better=False,
        data_version="a",
        data_hash="b" * 64,
        split_version="f",
        split_hash="a" * 64,
        seed=0,
        hypothesis="h",
        changed_one_thing="c",
        model="m",
        fold_scores=[0.0],
        oof_score=0.0,
        code_version="x",
        artifacts={"oof.npy": file_sha256(p)},
    )
    (d / LOG).write_text(json.dumps(asdict(row)) + "\n", "utf8")
    return d


def items(doc: Doc) -> dict[str, str]:
    return {r["item"]: r["status"] for r in doc["checks"]}


@pytest.mark.parametrize("ident", ["007", "7", "007-current", "current", "007-old", "old", "008"])
def test_identity(tmp_path: Path, ident: str) -> None:
    info = json.loads((fixture(tmp_path) / LOG).read_text("utf8"))
    info["competition_id"] = ident
    if ident in ("007-old", "old", "008"):
        with pytest.raises(ValueError):
            parse_record(json.dumps(info), C)
    else:
        assert parse_record(json.dumps(info), C).competition_id == ident


@pytest.mark.parametrize("row", ["7,A,x,other,u,g,1,S", "8,A,y,current,u,g,1,S"])
def test_catalog_conflict(tmp_path: Path, row: str) -> None:
    fixture(tmp_path)
    (tmp_path / "catalog/kaggle100_catalog.csv").write_text(HEAD + ROW + row, "utf8")
    with pytest.raises(ValueError):
        catalog(tmp_path)


def test_run_scope_and_no_write(tmp_path: Path) -> None:
    d = fixture(tmp_path)
    p = tmp_path / "catalog/kaggle100_catalog.csv"
    p.write_text(HEAD + ROW + "8,A,x,second,u,g,1,S\n", "utf8")
    for folder in ["007-old", "008-second"]:
        new = d.parent / folder
        new.mkdir()
        (new / LOG).write_text(
            (d / LOG).read_text("utf8").replace('"7"', '"8"' if folder == "008-second" else '"7"'),
            "utf8",
        )

    (tmp_path / "PROGRESS.md").write_text(
        PROGRESS
        + "| 008 | [x](competitions/008-second/README.md) | 完了 | — |\n| 完了 | 2 |\n| **合計** | **2** |\n",
        "utf8",
    )

    def snapshot() -> dict[Path, tuple[int, str]]:
        return {
            f: (f.stat().st_mtime_ns, file_sha256(f))
            for f in tmp_path.rglob("*")
            if f.is_file() and "audits" not in f.parts
        }

    before = snapshot()
    for name in ("a", "b"):
        assert run(tmp_path, None, "inventory", name, expected=range(7, 9)) == 1
        out = tmp_path / "tmp/audits" / name
        summary = json.loads((out / "summary.json").read_text("utf8"))
        assert summary["unique_runs"] == summary["experimented"] == 2
        assert (out / "complete.json").exists()
    assert before == snapshot()
    dest = tmp_path / "tmp/audits"
    assert (dest / "a/ledger.json").read_bytes() == (dest / "b/ledger.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(tmp_path, None, "inventory", "a")
    with pytest.raises(ValueError):
        run(tmp_path, 7, "inventory", "../escape")
    with pytest.raises(ValueError):
        run(tmp_path, None, "integrity", "all")
    with pytest.raises(ValueError):
        run(tmp_path, 9, "inventory", "bad")
    assert not (dest / "bad/complete.json").exists()


@pytest.mark.parametrize(
    "mutation", ["duplicate", "truncated", "corrupt", "unknown", "empty", "nonfinite"]
)
def test_invalid_log(tmp_path: Path, mutation: str) -> None:
    d = fixture(tmp_path)
    line = (d / LOG).read_text("utf8")
    info = json.loads(line)
    bad = {
        "duplicate": line + line,
        "truncated": line.strip(),
        "corrupt": line + "{\n",
        "unknown": json.dumps({**info, "future": True}) + "\n",
        "empty": "",
        "nonfinite": json.dumps({**info, "oof_score": float("nan")}) + "\n",
    }
    (d / LOG).write_text(bad[mutation], "utf8")
    assert items(inspect(tmp_path, C, "inventory", PROGRESS))["runs"] == "FAIL"


def test_presence_not_integrity(tmp_path: Path) -> None:
    d = fixture(tmp_path)
    p = d / "outputs/runs/A/oof.npy"

    def result(level: str) -> dict[str, str]:
        return items(inspect(tmp_path, C, level, PROGRESS))

    assert result("inventory")["integrity"] == "UNVERIFIED"
    assert result("integrity")["integrity"] == "PASS"
    assert result("integrity")["rescore"] == "UNVERIFIED"
    p.write_bytes(b"foreign OOF")
    assert result("inventory")["presence"] == "PASS"
    assert result("integrity")["integrity"] == "FAIL"
    p.write_bytes(b"")
    assert result("inventory")["presence"] == "FAIL"
    p.unlink()
    assert result("integrity")["integrity"] == "UNVERIFIED"
    (d / "outputs").rename(d / "disconnected")
    assert result("inventory")["presence"] == "UNVERIFIED"


def test_inspection_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture(tmp_path)

    def fail(a: Audit) -> None:
        raise RuntimeError("secret")

    monkeypatch.setattr("kumite.audit.cli.inventory", fail)
    assert run(tmp_path, 7, "inventory", "exception") == 2
    out = tmp_path / "tmp/audits/exception"
    assert items(json.loads((out / "ledger.json").read_text("utf8"))[0])["inventory"] == "ERROR"
    assert "secret" not in (out / "exceptions.md").read_text("utf8")


@pytest.mark.parametrize(
    ("status", "score", "expected"),
    [
        ("COMPLETE", 0.0, "scored"),
        ("COMPLETE", "", "submitted_no_score"),
        ("COMPLETE", None, "submitted_no_score"),
        ("ERROR", None, "failed"),
    ],
)
def test_scores(status: str, score: object, expected: str) -> None:
    e = event("dummy", dict(submission=1, status=status, public_score=score))
    assert e["outcome"] == expected and e["private"] is None
    if expected == "scored":
        assert classify([e], True) == "dummy_only"
        assert classify([dict(e, role="baseline")], True) == "baseline_only"
        assert classify([dict(e, role="final")], False) == "final_unverified"
        assert classify([dict(e, role="final")], True) == "final_official"
    with pytest.raises(ValueError):
        event("final", dict(ref=1, status="COMPLETE", public="nan"))


@pytest.mark.parametrize("mask", range(8))
def test_alternative(mask: int) -> None:
    assert (
        alternative(bool(mask & 1), bool(mask & 2), bool(mask & 4)) == "alternative_verified"
    ) == (mask == 7)


def test_selection_and_export(tmp_path: Path) -> None:
    d = fixture(tmp_path)
    a = Audit(tmp_path, C, "integrity", "完了", "")
    proof = d / "outputs/runs/A/cv_evidence.json"
    proof.write_text("{}")
    digest = file_sha256(proof)
    r = replace(
        parse_record((d / LOG).read_text("utf8"), C), artifacts={"cv_evidence.json": digest}
    )
    a.runs["A"] = r
    a.result["runs"] = [dict(id="A", role="unknown")]
    plan: Doc = dict(candidates=["A"], tolerance=0.0)
    receipt: Doc = dict(plan=plan, winner="A", scores={"A": 0}, evidence={"A": digest})
    assert same_plan(plan, receipt)
    assert not same_plan(dict(plan, candidates=["A", "diagnostic"]), receipt)
    roles(a, dict(plan, diagnostic_only=dict(candidates=["A"])))
    assert items(a.finish())["eligibility"] == "FAIL"
    (d / "selection-plan.json").write_text(json.dumps(plan))
    p = d / "selection.json"
    p.write_text(json.dumps(dict(receipt, winner="B")))
    selection(a)
    assert items(a.finish())["selection"] == "FAIL"
    p.write_text(json.dumps(receipt))
    a.result["selection"] = dict(path=a.relative(p), winner="A")
    a.exports["final"] = replace(
        r, inputs={"cv:A/cv_evidence.json": digest}, artifacts={"selection.json": "b" * 64}
    )
    export_link(a)
    assert items(a.finish())["export"] == "FAIL"
    (d / "baseline.json").write_text(json.dumps(receipt))
    (d / "submissions.json").write_text(
        json.dumps(
            {
                key: dict(
                    submission=i,
                    status="COMPLETE",
                    private=0.1,
                    run_id="B",
                    selection_sha256=file_sha256(p),
                )
                for i, key in enumerate(["baseline", "final"], 1)
            }
        )
    )
    with pytest.raises(ValueError, match="提出と選定"):
        external(a)


def test_real_rescore_control(tmp_path: Path) -> None:
    d = fixture(tmp_path)
    original = parse_record((d / LOG).read_text("utf8"), C)
    store = RunStore(d)
    splits: list[Split] = [(np.array([1]), np.array([0])), (np.array([0]), np.array([1]))]
    row = replace(
        original,
        run_id="B",
        artifacts={},
        fold_scores=[0.0, 0.0],
        split_hash=array_sha256(split_roles(2, splits)),
    )
    spec = SourceSpec(d, ("README.md",), {"seed": 0})

    def score(
        y: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
        p: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ) -> float:
        return float(np.mean(abs(p - y)))

    y = np.array([0.1, 0.2])
    assess = dense_oof(y, splits, score, expected_shape=(2,), data_hash=row.data_hash)
    with reserve_cv(store, "B", spec, {}) as (res, before):
        publish_gated_cv(
            store,
            res,
            row,
            lambda path: np.save(path / "oof.npy", y),
            source=spec,
            before_training=before,
            assess=assess,
        )
    assert verify_cv_run(store, "B", assess).oof_score == 0.0
    bad = dense_oof(y[::-1], splits, score, expected_shape=(2,), data_hash=row.data_hash)

    def recheck(_: Audit) -> None:
        try:
            verify_cv_run(store, "B", bad)
        except ValueError as exc:
            raise InvalidEvidence("再採点") from exc

    a = Audit(tmp_path, C, "rescore", "完了", "")
    attempt(a, "rescore", recheck)
    assert items(a.finish())["rescore"] == "FAIL"


def test_isolation_order(tmp_path: Path) -> None:
    d = fixture(tmp_path)
    a = Audit(tmp_path, C, "integrity", "完了", "")
    a.result["v3"] = dict(external="unavailable", reason="公式採点エラー", holdout=True)
    a.mark("export", "PASS", "合成対照")
    (d / "p0-submissions.json").write_text(
        json.dumps(dict(competition=C.slug, submissions=[dict(ref=1, status="ERROR")]))
    )
    (d / "selection-plan.json").write_text(
        json.dumps(dict(configuration=dict(export=dict(first_holdout_evaluation=False))))
    )
    target = d / "outputs/exports/outputs/runs/final"
    target.mkdir(parents=True)
    (target / "holdout.json").write_text("{}")
    with pytest.raises(ValueError, match="隔離前"):
        santa(a, [])


def test_missing_authority_and_stale_plan(tmp_path: Path) -> None:
    d = fixture(tmp_path)
    a = Audit(tmp_path, C, "inventory", "完了", "")
    a.runs["A"] = replace(
        parse_record((d / LOG).read_text("utf8"), C), artifacts={"cv_evidence.json": "f" * 64}
    )
    a.result["runs"] = [dict(id="A", role="unknown")]
    doc = dict(
        plan=dict(candidates=["A"], tolerance=0.01),
        winner="A",
        scores=dict(A=0),
        evidence=dict(A="f" * 64),
    )
    (d / "selection.json").write_text(json.dumps(doc))
    (d / "selection-plan.json").write_text(json.dumps(dict(candidates=["A", "X"], tolerance=0.01)))
    selection(a)
    assert items(a.finish())["selection"] == "FAIL"
    assert not a.finish()["requested_met"]


@pytest.mark.parametrize(
    "maximize,basis,tol,expected",
    [
        (False, "pooled", 0, "A"),
        (True, "pooled", 0, "B"),
        (False, "mean_fold", 0, "B"),
        (True, "mean_fold", 0, "A"),
        (False, "pooled", 0.25, "B"),
        (True, "mean_fold", 0.25, "B"),
    ],
)
def test_saved_order(tmp_path: Path, maximize: bool, basis: str, tol: float, expected: str) -> None:
    d = fixture(tmp_path)
    a = Audit(tmp_path, C, "inventory", "完了", "")
    row = replace(parse_record((d / LOG).read_text("utf8"), C), greater_is_better=maximize)
    a.runs = dict(
        A=replace(row, oof_score=0.25, fold_scores=[0.25, 0.75]),
        B=replace(row, run_id="B", oof_score=0.5, fold_scores=[0.0, 0.5]),
    )
    scores = dict(A=0.25, B=0.5) if basis == "pooled" else dict(A=0.5, B=0.25)
    doc: Doc = dict(
        plan=dict(candidates=["B", "A"], tolerance=tol, score_basis=basis), scores=scores
    )
    assert saved_winner(a, doc) == expected
    doc["scores"] = dict(reversed(list(scores.items())))
    assert saved_winner(a, doc) == expected
    doc["winner"] = "B" if expected == "A" else "A"
    assert not check_receipt(a, doc, "saved")
    assert "勝者不一致" in a.checks[-1]["reason"]
    for other in (
        replace(row, split_version="z", fold_scores=[0.0, 0.5]),
        replace(row, fold_scores=[0.25]),
    ):
        a.runs["B"] = replace(other, run_id="B", oof_score=0.5)
        with pytest.raises(InvalidEvidence, match="比較条件"):
            saved_winner(a, doc)


@pytest.mark.parametrize("bad", [None, "", "x", "0" * 64, "unregistered", "missing", "ok"])
def test_cv_chain(tmp_path: Path, bad: str | None) -> None:
    d = fixture(tmp_path)
    a = Audit(tmp_path, C, "integrity", "完了", "")
    p = d / "outputs/runs/A/cv_evidence.json"
    p.write_text("{}")
    digest = file_sha256(p)
    h = digest if bad in ("unregistered", "missing", "ok") else bad
    if bad == "missing":
        p.unlink()
    row = parse_record((d / LOG).read_text("utf8"), C)
    if h is not None and bad != "unregistered":
        row = replace(row, artifacts={p.name: h})
    a.runs["A"] = row
    a.result["contract"] = 3
    doc: Doc = dict(
        plan=dict(candidates=["A"], tolerance=0), winner="A", scores={"A": 0}, evidence={"A": h}
    )
    receipt = d / "selection.json"
    receipt.write_text(json.dumps(doc))
    a.result["selection"] = dict(winner="A", path=a.relative(receipt))
    a.exports["final"] = replace(
        row,
        inputs={"cv:A/cv_evidence.json": h} if h is not None else {},
        artifacts={receipt.name: file_sha256(receipt)},
    )
    expected = {"ok": "PASS", "missing": "UNVERIFIED"}.get(bad or "", "FAIL")
    check_receipt(a, doc, "saved")
    assert a.checks[-1]["status"] == expected
    export_link(a)
    assert a.checks[-1]["status"] == expected
    if bad == "ok":
        a.exports["final"] = replace(a.exports["final"], inputs={})
        export_link(a)
        assert a.checks[-1]["status"] == "FAIL"
    doc.pop("evidence")
    check_receipt(a, doc, "saved")
    assert a.checks[-1]["status"] == "FAIL"
    a.result["contract"] = 0
    check_receipt(a, doc, "saved")
    assert a.checks[-1]["status"] == "UNVERIFIED"


@pytest.mark.parametrize(
    "code,marker,status",
    [
        (0, True, "PASS"),
        (0, False, "ERROR"),
        (20, True, "UNVERIFIED"),
        (21, True, "FAIL"),
        (9, True, "ERROR"),
        (None, True, "ERROR"),
    ],
)
def test_worker_exit(tmp_path: Path, code: int | None, marker: bool, status: str) -> None:
    a = Audit(tmp_path, C, "rescore", "完了", "")
    first = b"AUDIT:rescore\n"
    verdict(a, code, first if marker else b"")
    assert items(a.finish())["rescore"] == status
    b = Audit(tmp_path, C, "analysis", "完了", "")
    b.mark("integrity", "PASS", "合成対照")
    verdict(b, code, first + (b"AUDIT:analysis\n" if marker else b""))
    result = b.finish()
    assert items(result)["rescore"] == "PASS" and items(result)["analysis"] == status
    assert result["requested_met"] == (status == "PASS")
    if code != 0:
        partial = Audit(tmp_path, C, "analysis", "完了", "")
        verdict(partial, code, first)
        assert [(c["item"], c["status"]) for c in partial.checks] == [
            ("rescore", "PASS"),
            ("analysis", status),
        ]


@pytest.mark.parametrize("status", ["ERROR", "FAILED"])
@pytest.mark.parametrize("key", ["public", "private"])
def test_contradictory_score(status: str, key: str) -> None:
    with pytest.raises(InvalidEvidence, match="併存"):
        event("dummy", {"ref": 1, "status": status, key: 0.0})


@pytest.mark.parametrize("name", ["README.md", "report.md"])
@pytest.mark.parametrize("body", ["", "\ufeff \t\n"])
def test_empty_document(tmp_path: Path, name: str, body: str) -> None:
    (fixture(tmp_path) / name).write_text(body, "utf8")
    assert items(inspect(tmp_path, C, "inventory", PROGRESS))[name] == "FAIL"


@pytest.mark.parametrize("error", [KeyError, IndexError, ValueError, TypeError, RuntimeError])
def test_unexpected_error(tmp_path: Path, error: type[Exception]) -> None:
    a = Audit(tmp_path, C, "inventory", "完了", "")

    def fail(_: Audit) -> None:
        raise error()

    attempt(a, "inventory", fail)
    assert a.checks[-1]["status"] == "ERROR"
    p = tmp_path / "bad.json"
    p.write_text("{}")

    def malformed(b: Audit) -> None:
        _ = b.json(p)["required"]

    attempt(a, "inventory", malformed)
    assert a.checks[-1]["status"] == "FAIL"


def test_full_scope(tmp_path: Path) -> None:
    fixture(tmp_path)
    text = PROGRESS + "| 完了 | 1 |\n| **合計** | **1** |\n"
    (tmp_path / "PROGRESS.md").write_text(text, "utf8")
    with pytest.raises(ValueError):
        run(tmp_path, None, "inventory", "incomplete")
    assert not (tmp_path / "tmp/audits/incomplete/complete.json").exists()
    check_scope([C], text, range(7, 8))
    for broken in [
        text + PROGRESS,
        text.replace("current", "old"),
        text.replace("題", "別"),
        text.replace("**1**", "**2**"),
        text.replace("007", "008"),
    ]:
        with pytest.raises(ValueError):
            check_scope([C], broken, range(7, 8))
    with pytest.raises(ValueError):
        check_scope([C, replace(C, number=8, slug="extra")], text, range(7, 8))


@pytest.mark.parametrize(
    "mutation",
    [
        "ok",
        "FAIL",
        "ERROR",
        "UNVERIFIED",
        "count",
        "ids",
        "plan",
        "missing",
        "contradiction",
        "split",
        "moves",
        "winner",
    ],
)
def test_alternative_chain(tmp_path: Path, mutation: str) -> None:
    old = fixture(tmp_path)
    c = replace(C, slug="santa-2023")
    a = Audit(tmp_path, c, "rescore", "完了", "")
    d = a.directory
    root = d / "outputs/exports/outputs/runs/final"
    root.mkdir(parents=True)
    sample = d / "data/sample_submission.csv"
    sample.parent.mkdir()
    header = "id,moves\n"
    sample.write_text(header + "0,a.b\n1,c.d\n")
    train = d / "outputs/runs/A/submission.csv"
    train.parent.mkdir(parents=True)
    train.write_text(header + "0,a\n")
    (root / "isolated.csv").write_text(header + "1,c\n")
    (root / "submission.csv").write_text(header + "0,a\n1,c\n")

    def save(path: Path, **fields: object) -> str:
        path.write_text(json.dumps(fields))
        return file_sha256(path)

    p0 = save(
        d / "p0-submissions.json",
        competition=c.slug,
        local_csv_sha256=file_sha256(sample),
        submissions=[
            dict(status="ERROR", ref=1, public=0 if mutation == "contradiction" else None)
        ],
    )
    row = replace(
        parse_record((old / LOG).read_text("utf8"), C), artifacts={train.name: file_sha256(train)}
    )
    a.runs["A"] = row

    def group(n: int) -> Doc:
        return dict(all=dict(n=n, initial_moves=n * 2))

    audit = save(
        d / "audit.json",
        files={sample.name: file_sha256(sample)},
        p0_sha256=p0,
        data_hash=row.data_hash,
        split_hash=row.split_hash,
        holdout_ids=[0 if mutation == "ids" else 1],
        holdout=group(1),
        development=group(1),
        full=group(2),
    )
    plan = dict(
        audit_sha256="a" * 64 if mutation == "plan" else audit,
        gate_sha256=save(d / "quality-gates.toml"),
        boundaries_sha256=save(d / "boundaries.json"),
        data_hash=row.data_hash,
        split_hash=row.split_hash,
        split_version=row.split_version,
        selection_scope="development",
        export=dict(first_holdout_evaluation=True, frozen_development_choice=True, full_count=2),
    )
    save(d / "selection-plan.json", configuration=plan)
    save(
        root / "holdout.json",
        winner="X" if mutation == "winner" else "A",
        prediction_sha256=file_sha256(root / "isolated.csv"),
        holdout=dict(all=dict(n=2 if mutation == "count" else 1, initial=2, moves=1, saved=1)),
        full=dict(all=dict(n=2, initial=4, moves=3 if mutation == "moves" else 2, saved=2)),
    )
    a.exports["final"] = replace(
        row,
        split_hash="f" * 64 if mutation == "split" else row.split_hash,
        artifacts={p.name: file_sha256(p) for p in root.iterdir()},
    )
    a.result.update(
        v3=dict(external="unavailable", reason="公式採点不能", holdout=True),
        selection=dict(winner="A"),
        export_winner="A",
    )
    for key in ("integrity", "seal", "selection", "export", "rescore"):
        a.mark(key, "PASS", "合成対照")
    if mutation in ("FAIL", "ERROR", "UNVERIFIED"):
        a.mark("required", mutation, "合成対照")
    if mutation == "missing":
        sample.unlink()
    attempt(a, "external", external)
    result = a.finish()
    assert result["external"]["classification"] == (
        "alternative_verified" if mutation == "ok" else "alternative_insufficient"
    )
    expected = "UNVERIFIED" if mutation in ("missing", "FAIL", "ERROR", "UNVERIFIED") else "FAIL"
    assert items(result)["external"] == ("PASS" if mutation == "ok" else expected)
    assert not result["external"]["official"]


@pytest.mark.parametrize(
    "delta,adopted,status",
    [
        (0.002, "p4", "PASS"),
        (0.002, "p6", "FAIL"),
        (0.003, "p6", "PASS"),
        (0.003, "p4", "FAIL"),
        (0.003, "unknown", "UNVERIFIED"),
    ],
)
def test_stage_threshold(tmp_path: Path, delta: float, adopted: str, status: str) -> None:
    d = fixture(tmp_path)
    a = Audit(tmp_path, C, "inventory", "完了", "")
    a.result["runs"] = []
    rule = "P6（上位解法の再現）の勝者は、P4（自力の仮説）の勝者を 0.002 を超えて下回ったときだけ採用する"
    doc: Doc = dict(
        schema_version=1,
        rule=rule if adopted != "unknown" else "別規則",
        final_winner=adopted,
        metric="MAE",
        greater_is_better=False,
        score_basis="pooled",
        required_improvement=0.002,
        observed_improvement=delta,
        adopted_stage=adopted,
    )
    for stage, value in (("p4", delta), ("p6", 0.0)):
        conf = dict(stage=stage)
        digest = selection_plan_hash(SelectionPlan((stage,), 0.002, conf))
        proof = d / "outputs/runs" / stage / "cv_evidence.json"
        proof.parent.mkdir()
        proof.write_text(json.dumps(dict(plan_hash=digest)))
        a.runs[stage] = replace(
            parse_record((d / LOG).read_text("utf8"), C),
            run_id=stage,
            oof_score=value,
            artifacts={proof.name: file_sha256(proof)},
        )
        path = d / f"outputs/selection_{stage}.json"
        path.write_text(
            json.dumps(
                dict(
                    plan=dict(candidates=[stage], configuration=conf, tolerance=0.002),
                    winner=stage,
                    scores={stage: value},
                    evidence={stage: file_sha256(proof)},
                )
            )
        )
        doc[stage + "_winner"] = stage
        doc[stage + "_scores"] = {stage: value}
        doc[stage + "_receipt_sha256"] = file_sha256(path)
        doc[stage + "_plan_hash"] = digest
    (d / "outputs/final_selection.json").write_text(json.dumps(doc))
    attempt(a, "selection", staged)
    assert items(a.finish())["selection"] == status


def sealed_row(
    store: RunStore,
    row: ExperimentRecord,
    *,
    export: bool = False,
    execution: bool = False,
    fields: Doc | None = None,
) -> ExperimentRecord:
    """入力を確定してから証跡とログを作る。循環は証跡でなく固定のデータファイルを介す。"""
    root = store.runs_dir / row.run_id
    root.mkdir(parents=True, exist_ok=True)
    data = root / ("submission.csv" if export else "oof.npy")
    data.write_bytes(b"sample")
    manifest = {data.name: file_sha256(data)}
    identity = asdict(row)
    for k in ("created_at", "artifacts", "late_score", "conclusion", "next_experiment"):
        del identity[k]
    proof = root / ("export_evidence.json" if export else "cv_evidence.json")
    source = json.dumps({"execution": {"seed": 0}} if execution else {})
    proof.write_text(
        json.dumps(dict(source=source, record=identity, artifacts=manifest, **(fields or {}))),
        "utf8",
    )
    return replace(row, artifacts={**manifest, proof.name: file_sha256(proof)})


def inspect_artifacts(
    root: Path, rows: list[ExperimentRecord], exports: list[ExperimentRecord], contract: int
) -> Doc:
    a = Audit(root, C, "integrity", "完了", "")
    a.result["contract"] = contract
    for output, records in ((False, rows), (True, exports)):
        store = RunStore(a.directory / ("outputs/exports" if output else ""))
        if records:
            store.log_path.write_text(
                "".join(json.dumps(asdict(r)) + "\n" for r in records), "utf8"
            )
            for r in records:
                for key, h in r.artifacts.items():
                    assert file_sha256(store.artifact_path(r.run_id, key)) == h
        logs(a, output)
    artifacts(a)
    return a.finish()


@pytest.mark.parametrize(
    "name,mutation",
    [
        ("baseline", "ok"),
        ("baseline", "empty"),
        ("baseline", "no_namespace"),
        ("extra", "mixed"),
        ("extra", "empty"),
        ("final", "no_namespace"),
        ("legacy", "old"),
    ],
)
def test_all_export_inputs(tmp_path: Path, name: str, mutation: str) -> None:
    d = fixture(tmp_path)
    version = 0 if mutation == "old" else 1
    if version:
        (d / "quality-gates.toml").write_text("version = 1\n")
    row = parse_record((d / LOG).read_text("utf8"), C)
    cv = sealed_row(RunStore(d), row) if version else row
    inputs = {f"cv:A/{k}": v for k, v in cv.artifacts.items()}
    if mutation in ("empty", "old"):
        inputs = {}
    if mutation == "no_namespace":
        inputs = {k.removeprefix("cv:"): v for k, v in inputs.items()}
    if mutation == "mixed":
        inputs["A/oof.npy"] = inputs.pop("cv:A/oof.npy")
    out = RunStore(d / "outputs/exports")
    export = sealed_row(out, replace(row, run_id=name, inputs=inputs), export=True)
    if not version:
        export = replace(export, artifacts={"submission.csv": export.artifacts["submission.csv"]})
    result = inspect_artifacts(tmp_path, [cv], [export], version)
    ok = mutation in ("ok", "old")
    assert result["requested_met"] is ok
    assert items(result)["integrity"] == ("PASS" if ok else "FAIL")
    if not ok:
        assert result["broken"] == [name + " の export の空入力または cv: 欠落"]


@pytest.mark.parametrize("cycle", [0, 1, 2, 3])
def test_cv_dependency_graph(tmp_path: Path, cycle: int) -> None:
    d = fixture(tmp_path)
    (d / "quality-gates.toml").write_text("version = 1\n")
    store = RunStore(d)
    row = parse_record((d / LOG).read_text("utf8"), C)
    rows: list[ExperimentRecord] = []
    for i in range(cycle or 3):
        parent = "A" if i == cycle - 1 else chr(66 + i)
        inputs = {} if not cycle and i == 2 else {parent + "/oof.npy": row.artifacts["oof.npy"]}
        rows.append(sealed_row(store, replace(row, run_id=chr(65 + i), inputs=inputs)))
    result = inspect_artifacts(tmp_path, rows, [], 1)
    assert result["requested_met"] == (cycle == 0)
    if cycle:
        assert items(result)["integrity"] == "FAIL"
        assert len(result["broken"]) == cycle
        for r in rows:
            with pytest.raises(ValueError, match="循環"):
                verify_dependencies(store, r.inputs, run_id=r.run_id)


@pytest.mark.parametrize(
    "explicit,execution,contract,expected",
    [
        ("absent", False, 1, 1),
        ("absent", True, 2, 2),
        ("absent", True, 1, None),
        (1, False, 1, None),
        (2, True, 2, None),
        (True, False, 1, None),
        (3.0, True, 3, None),
        ("3", True, 3, None),
        (None, True, 3, None),
        (3, True, 2, None),
        (3, True, 3, 3),
    ],
)
def test_evidence_version(
    tmp_path: Path, explicit: object, execution: bool, contract: int, expected: int | None
) -> None:
    d = fixture(tmp_path)
    row = parse_record((d / LOG).read_text("utf8"), C)
    fields: Doc = {} if explicit == "absent" else {"gate_version": explicit}
    if explicit == 3:
        fields["assurance"] = dict(
            policy_hash="a" * 64,
            external_evaluation="official",
            dependency_contracts={},
            artifact_hashes=row.artifacts,
            artifact_contract_sha256="b" * 64,
            valid_masks_sha256={},
            reconciled_artifacts={},
            reconciliation_contracts={},
            checks=[{"name": "synthetic"}],
        )
    cv = sealed_row(RunStore(d), row, execution=execution, fields=fields)
    result = inspect_artifacts(tmp_path, [cv], [], contract)
    assert result["requested_met"] == (expected is not None)
    if expected is not None:
        assert result["runs"][0]["evidence_version"] == expected
    else:
        assert items(result)["integrity"] == "FAIL"
        assert result["broken"] == [f"competitions/{C.dir_name}/outputs/runs/A/cv_evidence.json"]
        a = Audit(tmp_path, C, "integrity", "完了", "")
        a.result["contract"] = contract
        with pytest.raises(InvalidEvidence, match="バージョン"):
            evidence_version(a, d / "outputs/runs/A/cv_evidence.json", cv)
