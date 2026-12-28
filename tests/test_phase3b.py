"""Phase 3B の補助検査は小さなログと終了記録だけで検証する。"""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest


def load(name: str) -> ModuleType:
    spec = spec_from_file_location(
        name, Path(__file__).parents[1] / "tools" / "phase3b" / f"{name}.py"
    )
    assert spec and spec.loader
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load("report")
rescore = load("rescore")


def batch(root: Path, key: str, code: str, content: str | None) -> Path:
    p = root / f"phase3b-{key}"
    p.mkdir()
    p.with_suffix(".log").write_text(code)
    if content is not None:
        (p / "39.jsonl").write_text(content)
    return p


@pytest.mark.parametrize("code", ["timeout", "2", "1"])
def test_retry(tmp_path: Path, code: str) -> None:
    batch(tmp_path, "rva", "39 0", '{"status":"match"}')
    batch(tmp_path, "rvb", f"39 {code}", None)
    attempts, active = report.history(tmp_path, ["rva", "rvb"])
    assert len(attempts[39]) == 2
    assert active[39] == ("rvb", code, [])


@pytest.mark.parametrize(
    ("code", "doc"), [("39 0", None), ("39 0", ""), ("39 0\n39 1", "{}"), ("1 0", "{}"), ("", "{}")]
)
def test_bad_batch(tmp_path: Path, code: str, doc: str | None) -> None:
    with pytest.raises(ValueError):
        list(report.batch_results(batch(tmp_path, "rva", code, doc)))


@pytest.mark.parametrize(("code", "expected"), [("0", "rva"), ("timeout", "rvg")])
def test_limited(tmp_path: Path, code: str, expected: str) -> None:
    batch(tmp_path, "rva", f"39 {code}", '{"status":"match"}')
    batch(tmp_path, "rvg", "39 0", '{"status":"match"}')
    assert report.history(tmp_path, ["rva", "rvg"])[1][39][0] == expected


def sample(log: Path) -> dict[str, object]:
    log.write_text(json.dumps(dict(run_id="A", oof_score=0.25, fold_scores=[0.0, 0.5])))
    return dict(
        number=39,
        batch="phase3b-rva",
        run="A",
        log_sha256=report.digest(log),
        score=0.25,
        error=0.0,
        fold_error=0.0,
        fold_scores=[0.0, 0.5],
        status="match",
        split="hash",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("score", 0.2),
        ("status", "review"),
        ("error", 0.1),
        ("fold_error", 0.1),
        ("fold_scores", [0.1, 0.5]),
        ("fold_scores", [float("inf"), 0.5]),
        ("number", 42),
        ("batch", "phase3b-old"),
        ("run", "B"),
        ("log_sha256", ""),
        ("score", float("nan")),
    ],
)
def test_mixed(tmp_path: Path, field: str, value: object) -> None:
    p = tmp_path / "log"
    x = sample(p)
    x[field] = value
    with pytest.raises(ValueError):
        report.reconcile(39, "rva", "0", [x], p)


def test_success_and_partial(tmp_path: Path) -> None:
    p = tmp_path / "log"
    x = sample(p)
    assert report.reconcile(39, "rva", "0", [x], p) == ({"A": 0.25}, [])
    assert report.reconcile(39, "rva", "timeout", [x], p) == ({}, [])
    assert report.reconcile(39, "rva", "2", [], p) == ({}, ["A"])
    with pytest.raises(ValueError):
        report.reconcile(39, "rva", "0", [], p)


def test_batch_replay(tmp_path: Path) -> None:
    log = tmp_path / "runs"
    doc = sample(log)
    folder = batch(tmp_path, "rva", "39 0", json.dumps(doc))
    targets = folder / "targets.txt"
    targets.write_text("39")
    _, latest = report.history(tmp_path, ["rva"])
    assert report.reconcile(39, *latest[39], log) == ({"A": 0.25}, [])
    targets.write_text("39 42")
    with pytest.raises(ValueError):
        report.history(tmp_path, ["rva"])


def test_truncated_retry(tmp_path: Path) -> None:
    log = tmp_path / "runs"
    doc = sample(log)
    content = json.dumps(doc) + '\n{"run":'
    batch(tmp_path, "rva", "39 2", content)
    _, latest = report.history(tmp_path, ["rva"])
    assert report.reconcile(39, *latest[39], log) == ({}, [])


@pytest.mark.parametrize(
    ("exc", "status", "rc"),
    [
        (RuntimeError(), "error", 2),
        (KeyError(), "error", 2),
        (FileNotFoundError(), "unverified", 0),
        (ValueError(), "review", 0),
    ],
)
def test_errors(exc: Exception, status: str, rc: int) -> None:
    class Record:
        run_id = "A"
        fold_scores = (1.0,)

    def fail(_: Record) -> None:
        raise exc

    seen: list[str] = []

    def capture(_: str, row: dict[str, str]) -> None:
        seen.append(row["status"])

    assert rescore.execute([Record()], fail, capture) == rc
    assert seen == [status]


@pytest.mark.parametrize("field", ["commit", "level", "targets", "audit_id", "inputs"])
def test_execution(field: str) -> None:
    inputs = {"x": "hash"}
    doc: dict[str, object] = dict(
        commit=report.BASE,
        level="analysis",
        audit_id="phase3b-039",
        targets=["039-test"],
        inputs=inputs,
    )
    report.execution(doc, 39, "test", inputs)
    doc[field] = "other"
    with pytest.raises(ValueError):
        report.execution(doc, 39, "test", inputs)
