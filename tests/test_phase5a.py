"""5A.1 集計の境界。コンペ原本、GPU、外部照会を使わない。"""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture
def m(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[1]), *sys.path])
    return import_module("tools.phase5a.build")


def obs(value: float | None) -> dict[str, Any]:
    return dict(
        competition="019-x",
        run="E00",
        metric="rmspe",
        maximize=False,
        series="cv",
        target="F0",
        seed=42,
        value=value,
    )


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("competition", "018-y"),
        ("maximize", True),
        ("metric", "auc"),
        ("series", "private"),
        ("target", "F1"),
        ("seed", 43),
    ],
)
def test_alignment(m: ModuleType, field: str, wrong: object):
    with pytest.raises(ValueError, match="比較条件"):
        m.delta(obs(1), {**obs(2), field: wrong})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_numbers(m: ModuleType, bad: float):
    with pytest.raises(ValueError):
        m.delta(obs(1), obs(bad))


def test_metric(m: ModuleType):
    assert m.delta(obs(2), obs(0))["gain"] == 2
    assert m.delta(obs(0), obs(1))["relative"] is None
    assert m.delta(obs(2), obs(None))["outcome"] == "未確認"
    assert m.delta(obs(-1), obs(1))["relative"] is None
    assert m.delta(obs(0), obs(0))["outcome"] == "同値"

    def auc(x: float):
        return dict(obs(x), maximize=True, metric="auc")

    assert m.delta(auc(0.2), auc(0.8))["outcome"] == "改善"
    assert m.delta(auc(0.2), auc(0.8))["relative"] is None


def test_old_slot(m: ModuleType):
    old = dict(number="18", slug="old")
    with pytest.raises(ValueError):
        m.catalog([old, dict(number="018", slug="new")])
    with pytest.raises(ValueError):
        m.catalog([old, dict(number="061", slug="old")])
    with pytest.raises(ValueError):
        m.membership("018-old", "018-new")
    assert {m.membership(t, "018-new") for t in ("18", "018", "new", "018-new")} == {
        "padded",
        "number",
        "directory",
        "slug",
    }


def test_events(m: ModuleType):
    official = dict(role="final", private=0, status="COMPLETE")
    assert m.final_value(official) == 0
    for changed in [
        dict(role="dummy"),
        dict(role="baseline"),
        dict(private=None),
        dict(status="ERROR"),
    ]:
        assert m.final_value({**official, **changed}) is None


def test_units(m: ModuleType):
    a = dict(
        competition="061-a",
        design="band",
        role="main",
        phase="selection",
        numeric=True,
        purposes=dict(descriptive_main=True),
    )
    obs = [
        dict(a, fold=f, seed=s, attempt=t) for f in range(5) for s in (42, 43) for t in ("r1", "r2")
    ]
    assert m.counts(obs) == dict(competitions=1, designs=1, observations=20)
    assert m.counts([*obs, dict(a, competition="062-b")])["designs"] == 2
    for changed in [dict(role="diagnostic"), dict(phase="excluded"), dict(role="invalid")]:
        with pytest.raises(ValueError):
            m.counts([{**a, **changed}])


def test_counterexample(m: ModuleType):
    a = dict(
        design="portfolio",
        cards=["K110"],
        series="development",
        numeric=True,
        purposes=dict(descriptive_main=True),
        role="main",
        phase="selection",
    )
    b = dict(a, series="holdout", purposes=dict(descriptive_main=False), role="context")
    m.coverage(100, [a, b])
    for incomplete in [[a], [b], [a, dict(b, cards=[])]]:
        with pytest.raises(ValueError):
            m.coverage(100, incomplete)
    with pytest.raises(ValueError):
        m.coverage(61, [])
    with pytest.raises(ValueError):
        m.coverage(19, [])


def test_rebuild(m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def synthetic() -> dict[str, Any]:
        return dict(survey=dict(cards=1), examples=[m.delta(obs(1), obs(2))])

    monkeypatch.setattr(m, "build", synthetic)

    def emit(folder: str) -> dict[str, bytes]:
        dest = tmp_path / folder
        monkeypatch.setattr(sys, "argv", ["build", str(dest)])
        m.main()
        assert json.loads((dest / "complete.json").read_bytes())["outputs"][
            "examples.json"
        ] == m.digest(dest / "examples.json")
        return {p.name: p.read_bytes() for p in dest.iterdir()}

    assert emit("a") == emit("b")
    with pytest.raises(FileExistsError):
        emit("a")


def test_seven_lightweight(m: ModuleType, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(Path(__file__).parents[1])
    result = m.build(local=False)
    a, b, c, d, e, f, g = result["examples"]
    assert [x["id"][:3] for x in result["examples"]] == [
        "001",
        "018",
        "019",
        "061",
        "066",
        "088",
        "100",
    ]
    assert (
        len(
            [
                x
                for x in a["comparisons"]
                if not x["purposes"]["descriptive_main"] and x["outcome"] == "比較不能"
            ]
        )
        == 2
    )
    assert b["gate"] == 3 and b["selection"]["final"]["winner"] == "E02"
    assert b["analysis"]["stage"] == 2 and b["exports"][0]["log_link"] == "UNVERIFIED"
    assert (
        c["analysis"]["fits"] == 27
        and sum(x["purposes"]["descriptive_main"] for x in c["comparisons"]) == 1
    )
    assert [x["outcome"] for x in c["comparisons"] if x["design"] == "stopping"] == [
        "悪化",
        "悪化",
        "改善",
        "悪化",
    ]
    assert [x["outcome"] for x in d["comparisons"] if x["design"] == "band-angle"] == [
        "改善",
        "悪化",
        "改善",
        "悪化",
        "悪化",
    ]
    assert [x["role"] for x in e["events"]] == ["dummy", "failed", "final"]
    assert e["official_private"] == 0.52839 and e["events"][1]["private"] is None
    assert f["official_private"] is None and f["audit"]["file_gaps"] == 63
    assert g["official_private"] is None and not g["runs"]["E06"]["selection_stages"]
    assert [x["gain"] for x in g["comparisons"][:4]] == [278, 0, 17935, 3504]
    assert result["counts"]["designs"] == 10
    assert e["selection"]["final"]["verification"] == "UNVERIFIED"
    for item in (a, c, f):
        assert not any(x["purposes"]["single_effect_candidate"] for x in item["comparisons"])
    assert a["comparisons"][0]["numeric"] is False
    assert c["comparisons"][0]["purposes"]["diagnostic"]
    band = d["comparisons"][0]
    assert band["factor"] == "compound" and not band["purposes"]["single_effect_candidate"]
    pool = f["comparisons"][0]
    assert pool["numeric"] and pool["mapping"]["status"] == "pending"
    assert "保存物63参照不足" in pool["single_effect_exclusions"]
    assert g["comparisons"][1]["purposes"]["transfer_pair"]
    assert b["comparisons"][0]["purposes"]["single_effect_candidate"]
    for item in result["examples"]:
        assert all(
            x["baseline"] in item["evaluations"] and x["candidate"] in item["evaluations"]
            for x in item["comparisons"]
        )


@pytest.mark.parametrize("bad", [True, float("inf"), float("nan")])
def test_invalid_with_missing(m: ModuleType, bad: float):
    for pair in [(None, bad), (bad, None)]:
        with pytest.raises(ValueError, match="無効スコア"):
            m.delta(obs(pair[0]), obs(pair[1]))


def test_error_scores(m: ModuleType):
    for field in ("public", "private"):
        row: dict[str, Any] = dict(status="ERROR", public="", private=None)
        m.santa_error(row)
        for bad in (0, "0", False):
            row[field] = bad
            with pytest.raises(ValueError, match="サンプル"):
                m.santa_error(row)


@pytest.mark.parametrize(
    "change", ["public", "null", "swap", "official", "status", "hash", "zero", "run"]
)
def test_receipt(m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str):
    import shutil

    monkeypatch.chdir(Path(__file__).parents[1])
    k = m.catalog(m.table(m.CAT))[61]
    folder = Path("competitions") / k
    src = m.table(m.SOURCE)[60]
    audit = next(x for x in m.BASE.read_text("utf8").splitlines() if x.startswith("|[061]"))
    closure = m.read(m.CLOSE)
    dest = tmp_path / folder
    dest.mkdir(parents=True)
    for p in folder.glob("*"):
        if p.is_file():
            shutil.copyfile(p, dest / p.name)
    shutil.copytree("catalog", tmp_path / "catalog")
    (tmp_path / "knowledge").mkdir()
    card = next(Path("knowledge").glob("K112-*.md"))
    shutil.copyfile(card, tmp_path / card)
    monkeypatch.chdir(tmp_path)
    path = folder / "submissions.json"
    archive = folder / "official.json"
    receipts = m.read(path)
    base, final = receipts["baseline"], receipts["final"]
    official = m.read(archive)
    saved = next(x for x in official if x["ref"] == base["submission_ref"])
    expected = "保存公式"
    if change == "null":
        final["submission_ref"] = None
        expected = "構造化提出ID"
    elif change == "swap":
        base["submission_ref"], final["submission_ref"] = (
            final["submission_ref"],
            base["submission_ref"],
        )
    elif change == "run":
        base["run_id"] = final["run_id"]
        expected = "提出説明"
    elif change == "official":
        saved["privateScore"] = "0.9"
    elif change == "status":
        saved["status"] = "ERROR"
    elif change == "zero":
        saved["publicScore"] = "0"
        base["public_score"] = 0
    else:
        assert base["public_score"] == 0.32616
        base["public_score"] = 0.9
    path.write_text(json.dumps(receipts), encoding="utf8")
    archive.write_text(json.dumps(official), encoding="utf8")
    if change == "hash":
        expected = "原資料ハッシュ"
    else:
        src["receipt_sha256"] = m.digest(path)
    if change == "zero":
        events = m.prototype(61, k, src, audit, closure, False)["events"]
        assert next(x for x in events if x["role"] == "baseline")["public"] == 0
    else:
        with pytest.raises(ValueError, match=expected):
            m.prototype(61, k, src, audit, closure, False)


@pytest.mark.parametrize(
    ("gain", "chosen"), [(0.002, "p4"), (0.001, "p4"), (0.12546170529076073, "p6")]
)
def test_stage_boundary(m: ModuleType, gain: float, chosen: str):
    from dataclasses import replace

    from kumite.experiments import ExperimentRecord

    first = ExperimentRecord(
        competition_id="066",
        run_id="a",
        metric="loss",
        greater_is_better=False,
        data_version="v",
        data_hash="a",
        split_version="v",
        split_hash="b",
        seed=42,
        hypothesis="",
        changed_one_thing="",
        model="",
        fold_scores=[gain],
        oof_score=gain,
        code_version="",
    )
    second = replace(first, run_id="b", fold_scores=[0.0], oof_score=0.0)
    doc = dict(
        metric="loss",
        greater_is_better=False,
        score_basis="pooled",
        required_improvement=0.002,
        observed_improvement=gain,
        p4_winner="a",
        p6_winner="b",
        adopted_stage=chosen,
        final_winner="a" if chosen == "p4" else "b",
    )
    assert m.adoption(doc, first, second)["adopted_stage"] == chosen
    for mutation in [
        dict(required_improvement=0.001),
        dict(observed_improvement=gain + 0.01),
        dict(adopted_stage="p6" if chosen == "p4" else "p4"),
        dict(final_winner="b" if chosen == "p4" else "a"),
        dict(p6_winner="a"),
    ]:
        with pytest.raises(ValueError):
            m.adoption({**doc, **mutation}, first, second)
    with pytest.raises(ValueError):
        m.adoption(doc, first, replace(second, split_hash="c"))


@pytest.mark.parametrize("target", ["catalog", "sources", "audit"])
@pytest.mark.parametrize("fault", ["duplicate", "range", "old"])
def test_ledgers(m: ModuleType, target: str, fault: str):
    rows = [
        dict(number=f"{i:03}", slug=f"s{i}", document="report.md", lines="1") for i in range(1, 101)
    ]
    cat = [r.copy() for r in rows]
    lines = [
        f"|[{r['number']}](../competitions/{r['number']}-{r['slug']}/report.md#L1)|" for r in rows
    ]
    m.ledgers(m.catalog(cat), rows, lines)
    if target == "audit":
        lines[17] = (
            lines[18]
            if fault == "duplicate"
            else lines[17].replace("018", "101")
            if fault == "range"
            else lines[17].replace("s18", "old")
        )
    else:
        items = cat if target == "catalog" else rows
        if fault == "duplicate":
            items[17] = items[18].copy()
        elif fault == "range":
            items[17]["number"] = "101"
        else:
            items[17]["slug"] = "old"
    with pytest.raises(ValueError):
        m.ledgers(m.catalog(cat), rows, lines)


def test_survey_receipt_mismatch(m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    for n, k in [(79, "079-x"), (61, "061-y")]:
        p = Path("competitions") / k
        p.mkdir(parents=True)
        doc = p / "report.md"
        doc.write_bytes(b"record")
        path = p / (m.POINTERS[n][0] + ".json")
        path.write_bytes(b"{}\r\n")
        src = dict(document=doc.name, document_sha256=m.digest(doc), receipt_sha256=m.digest(path))
        path.write_bytes(b"{}\n")
        if n == 61:
            with pytest.raises(ValueError, match="代表提出記録"):
                m.receipt_files({n: k}, {n: src}, False)
        else:
            verified, result = m.receipt_files({n: k}, {n: src}, False)
            assert path.as_posix() not in verified
            assert result[path.as_posix()] == dict(
                status="FAIL", actual=m.digest(path), expected=src["receipt_sha256"]
            )
