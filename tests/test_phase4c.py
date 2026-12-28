"""Phase 4C の保存物調査。実データ・外部接続不要。"""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture
def m(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[1]), *sys.path])
    return import_module("tools.phase4c.locate")


def test_scope(m: ModuleType):
    counts = [
        (6, 18),
        (8, 54),
        (9, 18),
        (13, 40),
        (17, 18),
        (43, 42),
        (56, 15),
        (57, 110),
        (62, 26),
        (68, 43),
        (75, 42),
        (76, 14),
        (86, 54),
        (88, 63),
        (99, 18),
    ]
    rows: list[dict[str, Any]] = [
        dict(
            number=i,
            run_id=["E00", "E01", "E02", "E03", "S00"][j // 3] if i == 56 else "S00",
            section="runs",
            name=str(j),
        )
        for i, n in counts
        for j in range(n)
    ]
    assert len(rows) == 575
    m.validate(rows)
    for bad in (
        rows[:-1],
        [*rows[1:], rows[1]],
        [*rows, dict(rows[0], number=5)],
        [dict(r, run_id="E00-r2") if r["number"] == 56 else r for r in rows],
    ):
        with pytest.raises(ValueError):
            m.validate(bad)


def test_exact_run(m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    p = Path("competitions/006-a/outputs/runs/E00/oof.npy")
    p.parent.mkdir(parents=True)
    other = p.parents[1] / "E01" / p.name
    other.parent.mkdir()
    other.write_bytes(b"xyz")
    store = Path("store/006-a/outputs")
    store.mkdir(parents=True)
    r = dict(path=p.as_posix(), run_id="E00")

    def scan() -> dict[str, Any]:
        return m.scan([r], Path("store"), [], "win")[r["path"]]

    h = m.sha(other)
    assert m.status(h, scan()) == "unknown"
    p.write_bytes(b"abc")
    assert m.status(h, scan()) == "mismatch"
    assert m.status(None, scan()) == "candidate"
    copy = store / "runs/E00/oof.npy"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"xyz")
    checks = scan()
    assert m.status(h, checks) == "match"
    assert checks["win-link"]["sha256"] != checks["win-storage"]["sha256"]
    assert checks["win-link"]["size"] == 3


def test_denied(m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert m.probe(tmp_path, Path("missing"))["state"] == "absent"
    assert m.probe(tmp_path / "missing", Path("x"))["state"] == "unavailable"

    def denied(*args: Any, **kwargs: Any) -> None:
        raise PermissionError

    monkeypatch.setattr(Path, "stat", denied)
    assert m.probe(tmp_path, Path("x"))["state"] == "denied"


@pytest.mark.parametrize(
    "state", ["denied", "unavailable", "broken_link", "io_error", "not_file", "not_checked"]
)
def test_incomplete(m: ModuleType, state: str):
    assert m.status(None, {"a": {"state": "absent"}, "b": {"state": state}}) == (
        "not_checked" if state == "not_checked" else "blocked"
    )


def test_summary(m: ModuleType):
    r = dict(
        status="unknown",
        path="same",
        number=6,
        run_id="A",
        section="runs",
        expected_sha256=None,
        role="OOF",
        impact="比較",
        reason="missing",
        contract=1,
    )
    rows = [r, dict(r, run_id="B")]
    s = m.summary(rows)
    assert s == m.summary(rows[::-1])
    assert s["references"] == s["status"]["unknown"] == s["runs"] == 2
    assert s["unique_paths"] == s["path_status"]["unknown"] == 1
    assert s["status"]["match"] == s["status"]["not_checked"] == 0
    with pytest.raises(ValueError):
        m.summary([r, dict(r, status="match")])


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "extra",
        "missing",
        "zero",
        "link",
        "storage",
        "copy",
        "foreign",
        "added",
        "bool",
        "state",
        "sha",
        "size",
        "missing_hash",
        "negative",
        "type",
    ],
)
def test_coverage(m: ModuleType, fault: str):
    rows = [dict(path="a"), dict(path="b")]
    hit = dict(state="found", size=4, sha256="a" * 64)
    routes: dict[str, Any] = {
        "wsl-link": hit,
        "wsl-storage": {"state": "absent"},
        "wsl-copy-0": {"state": "denied"},
    }
    data: dict[str, Any] = {"a": routes, "b": routes.copy()}
    m.checked_routes(rows, "wsl", 1, data)
    copies = 1
    if fault == "empty":
        data.clear()
    elif fault == "extra":
        data["c"] = routes
    elif fault == "missing":
        del data["b"]
    elif fault == "zero":
        data["a"] = {}
    elif fault in ("link", "storage", "copy"):
        del routes["wsl-" + ("copy-0" if fault == "copy" else fault)]
    elif fault == "foreign":
        routes["win-link"] = routes.pop("wsl-link")
    elif fault == "added":
        routes["wsl-copy-1"] = hit
    elif fault == "bool":
        copies = True
    elif fault == "state":
        hit["state"] = "unknown"
    elif fault == "sha":
        hit["sha256"] = "g" * 64
    elif fault == "size":
        hit["size"] = False
    elif fault == "negative":
        hit["size"] = -1
    elif fault == "type":
        routes["wsl-link"] = None
    else:
        del hit["sha256"]
    with pytest.raises(ValueError):
        m.checked_routes(rows, "wsl", copies, data)


def test_duplicate(m: ModuleType):
    with pytest.raises(ValueError):
        m.unique_object([("a", {}), ("a", {})])


def test_support(m: ModuleType):
    support = import_module("tools.phase4c.support")
    assert support.date_jst("2026-12-06T17:36:37+00:00") == "2026-12-07"
    assert support.date_jst("") is None
    assert support.date_jst("2026-12-06") is None
    r = dict(run_id="E00", runtime_sec=2, impact="最終選定元")
    assert support.timing([r, r, dict(r, run_id="E01", runtime_sec=None)]) == dict(
        source_runtime=2, selected_runtime=2, unmeasured=["E01"]
    )
