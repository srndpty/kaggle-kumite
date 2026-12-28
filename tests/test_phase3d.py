"""判定資料は再現性と外部評価を分け、旧判定を変更しない。"""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import pytest

spec = spec_from_file_location("review", Path(__file__).parents[1] / "tools/phase3d/review.py")
assert spec and spec.loader
review = module_from_spec(spec)
spec.loader.exec_module(review)
Doc = dict[str, Any]
B: Doc = dict(
    number=1,
    slug="one",
    historical="未達",
    checks=dict.fromkeys(review.REQUIRED, "PASS"),
    met=True,
    contract=3,
    file_gaps=0,
    missing=0,
    legacy=[],
    scores=[],
    fold_runs=0,
    matched=0,
    unconfirmed=[],
    not_run=[],
    supplement=None,
    exit=None,
)
C: Doc = dict(
    number="001",
    slug="one",
    historical="未達",
    verification="unverified",
    route="reported",
    private="0",
    run="E00",
    level="document",
    late="private",
)


def test_scope():
    scope = {1: ("one", "未達")}
    assert review.build([B], [C], scope)[0]["final_verdict"] is None
    for rows in ([], [C, C], [dict(C, slug="old")], [dict(C, historical="完了")]):
        with pytest.raises(ValueError):
            review.build([B], rows, scope)


def test_fail_and_missing():
    row = review.decide(dict(B, checks=dict(integrity="FAIL", analysis="UNVERIFIED")), C)
    assert row["failures"] == ["integrity"]
    assert "analysis" in row["gaps"]
    assert row["historical"] == "未達" and row["final_verdict"] is None


def write(path: Path, doc: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf8")


def evidence(official: bool) -> Doc:
    kind = "final_official" if official else "alternative_verified"
    ev = dict(
        id=100,
        role="final" if official else "dummy",
        status="COMPLETE" if official else "ERROR",
        outcome="scored" if official else "failed",
        run="E00" if official else None,
        public=None,
        private=0 if official else None,
    )
    ext = dict(
        classification=kind,
        official=official,
        conditions=dict(clean=True, final_scored=official, bound=official),
        events=[ev],
    )
    paths = ["selection.json", "outputs/exports/outputs/runs/final/selection.json"]
    selectors = [[p, "winner", "a" * 64] for p in paths]
    hashes = {"competitions/001-one/" + p: "a" * 64 for p in paths}
    prior = dict(
        number=1,
        slug="one",
        external=ext,
        selection=dict(winner="E00"),
        export_winner="E00",
        hashes=hashes,
        alternative=dict(unavailable=True, isolated=True, replayed=True),
    )
    p = Path("tmp/audits/phase3b-001/ledger.json")
    write(p, [prior])
    return dict(
        C,
        verification=kind,
        external=ext,
        route="reported" if official else "local_replay",
        private=0 if official else "",
        binding=dict(number="001", role="cv", run="E00", cv="E00", selectors=selectors),
        inputs=hashes,
        checks=[dict(item=k, status="PASS") for k in (*review.REQUIRED, "seal")],
        receipt=dict(id=100, status="COMPLETE") if official else None,
        ledger_sha256=review.file_sha256(p),
    )


@pytest.mark.parametrize("official", [True, False])
def test_review_only(official: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    c = evidence(official)
    row = review.decide(B, c)
    assert row["final_verdict"] is None and "審議" in row["actions"][0]
    with pytest.raises(ValueError):
        review.decide(B, dict(c, external=dict(c["external"], official=not official)))


@pytest.mark.parametrize(
    "route",
    ["failed", "approval_pending", "runtime", "cli_only", "public_labels", "reported", "unknown"],
)
def test_wrong_route(route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="経路"):
        review.decide(B, dict(evidence(False), route=route))


@pytest.mark.parametrize(
    "change",
    [
        dict(route="other"),
        dict(verification="other"),
        dict(route="failed", public=0, private=""),
        dict(private=""),
        dict(private="nan"),
        dict(public="inf"),
        dict(private=float("-inf")),
        dict(public=False),
        dict(private=True),
        dict(private=[]),
        dict(public=Doc()),
    ],
)
def test_invalid(change: Doc):
    with pytest.raises(ValueError):
        review.decide(B, {**C, **change})


@pytest.mark.parametrize("v", [0, 0.0, "0"])
def test_zero(v: Any):
    assert review.decide(B, dict(C, public=v, private=v))["final_verdict"] is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("id", 101),
        ("run", "B00"),
        ("role", "baseline"),
        ("private", 0.1),
        ("public", 0),
        ("outcome", "failed"),
        ("status", "FAILED"),
    ],
)
def test_wrong_final(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: Any):
    monkeypatch.chdir(tmp_path)
    c = evidence(True)
    c["external"]["events"][0][key] = value
    with pytest.raises(ValueError):
        review.decide(B, c)


@pytest.mark.parametrize(
    "key", ["isolated", "replayed", "unavailable", "export_winner", "selection"]
)
def test_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str):
    monkeypatch.chdir(tmp_path)
    c = evidence(False)
    p = Path("tmp/audits/phase3b-001/ledger.json")
    a = review.load(p)[0]
    if key == "export_winner":
        a[key] = "B00"
    elif key == "selection":
        a[key]["winner"] = "B00"
    else:
        a["alternative"][key] = False
    write(p, [a])
    c["ledger_sha256"] = review.file_sha256(p)
    with pytest.raises(ValueError):
        review.decide(B, c)


def test_supplement_only():
    b = dict(
        B,
        checks=dict(integrity="FAIL", rescore="UNVERIFIED"),
        file_gaps=3,
        missing=4,
        legacy=[dict(status="match")],
        supplement="a",
        scores=[dict(status="match")],
        matched=1,
        fold_runs=1,
    )
    row = review.decide(b, C)
    assert row["supplement"] == "全件一致" and row["failures"] == ["integrity"]
    assert (
        row["input_gaps"] == 1
        and row["file_gaps"] == 3
        and row["checks"]["rescore"] == "UNVERIFIED"
    )


@pytest.fixture
def ledgers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    base = Path("tmp/phase3b-rv-final/index.json")
    folder = Path("tmp/phase3c-input")
    numbers = range(1, 101)
    write(base, [dict(B, number=n, slug=f"s{n}") for n in numbers])
    monkeypatch.setattr(review, "BASE", review.file_sha256(base))
    write(folder / "index.json", [dict(C, number=f"{n:03}", slug=f"s{n}") for n in numbers])
    write(folder / "summary.json", dict(count=100))
    write(folder / "inventory.md", "test")
    files = [
        Path("PROGRESS.md"),
        Path("catalog/kaggle100_catalog.csv"),
        *[Path("tools/phase3c") / p for p in ("audit.py", "bindings.jsonl", "sources.csv")],
    ]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    files[0].write_text(
        "".join(
            f"| {n:03} | [test](competitions/{n:03}-s{n}/README.md) | 未達 | test |\n"
            for n in numbers
        ),
        encoding="utf8",
    )
    files[1].write_text(
        "number,category,title,slug,url,learning_goal,difficulty,compute\n"
        + "".join(f"{n},test,test,s{n},test,test,1,test\n" for n in numbers)
    )
    write(
        folder / "complete.json",
        dict(
            inputs={p.name: review.file_sha256(p) for p in files},
            outputs={p.name: review.file_sha256(p) for p in folder.iterdir()},
        ),
    )
    return folder


def test_all(ledgers: Path):
    review.main("input", "out")
    dest = Path("tmp/phase3d-out")
    rows = review.load(dest / "review.json")
    assert len(rows) == 100 and all(r["final_verdict"] is None for r in rows)
    before = (dest / "complete.json").read_bytes()
    with pytest.raises(FileExistsError):
        review.main("input", "out")
    assert (dest / "complete.json").read_bytes() == before


@pytest.mark.parametrize(
    "path",
    [
        "tmp/phase3b-rv-final/index.json",
        "tools/phase3c/bindings.jsonl",
        "tmp/phase3c-input/index.json",
        "tmp/phase3c-input/summary.json",
        "tmp/phase3c-input/complete.json",
    ],
)
def test_tamper(ledgers: Path, path: str):
    if path.endswith("complete.json"):
        Path(path).unlink()
    else:
        Path(path).write_text("changed")
    with pytest.raises((ValueError, FileNotFoundError)):
        review.main("input", "out")
    assert not Path("tmp/phase3d-out/complete.json").exists()


def test_partial(ledgers: Path, monkeypatch: pytest.MonkeyPatch):
    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk")

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError):
        review.main("input", "out")
    assert not Path("tmp/phase3d-out/complete.json").exists()
    with pytest.raises(FileExistsError):
        review.main("input", "out")
