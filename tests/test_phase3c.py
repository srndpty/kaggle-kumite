"""外部評価の証拠水準と取り違えの合成対照。"""

import json
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

spec = spec_from_file_location(
    "external_audit", Path(__file__).parents[1] / "tools/phase3c/audit.py"
)
assert spec and spec.loader
audit = module_from_spec(spec)
spec.loader.exec_module(audit)

Doc = dict[str, Any]
S = dict(ref="123", public="0.0", private="0.0", run="E01", route="reported")
ROW = dict(ref=123, status="COMPLETE", public=0, private=0)
CHECKS = ["selection", "seal", "analysis", "integrity", "external", "export", "rescore"]


def test_zero_and_same_value():
    assert audit.receipt(ROW, S, "E01")["id"] == 123
    for body in ["123 0.0 0.0", "123 0.0 Public と Private は同じ値"]:
        s = dict(**S, lines="1", document_sha256=sha256(body.encode()).hexdigest())
        audit.cited(s, body)
        with pytest.raises(ValueError, match="資料変更"):
            audit.cited(s, body + "x")
    with pytest.raises(ValueError, match="引用値"):
        audit.cited(dict(**S, lines="1", document_sha256=sha256(b"123 0.0").hexdigest()), "123 0.0")


@pytest.mark.parametrize(
    "change",
    [
        dict(private=None),
        dict(public=""),
        dict(public="nan"),
        dict(private=0.2),
        dict(ref=124),
        dict(status="FAILED"),
        dict(error_description="bad format"),
    ],
)
def test_wrong_score(change: Doc):
    with pytest.raises(ValueError):
        audit.receipt({**ROW, **change}, S, "E01")


def test_run_reference():
    with pytest.raises(ValueError, match="提出run"):
        audit.receipt(ROW, S, "E00")
    with pytest.raises(ValueError, match="重複"):
        audit.summarize([S, S])


def test_late():
    s = dict(public="0.3", private="0.124")
    assert [audit.relation(x, s) for x in [0.3, 0.124, 0.1241, 0.8, None]] == [
        "public",
        "private",
        "rounded_private",
        "review",
        "missing",
    ]


def fresh() -> Doc:
    return dict(
        checks=[dict(item=k, status="PASS") for k in CHECKS],
        selection=dict(winner="E01"),
        export_winner="E01",
        external=dict(
            classification="alternative_verified",
            conditions=dict(clean=True),
            official=False,
            events=[],
        ),
    )


@pytest.mark.parametrize("key", CHECKS)
def test_alternative_incomplete(key: str):
    row = fresh()
    s = dict(run="E01", route="local_replay")
    assert audit.verified(row, s) == "alternative_verified"
    row["checks"][CHECKS.index(key)]["status"] = "UNVERIFIED"
    with pytest.raises(ValueError):
        audit.verified(row, s)


def test_wrong_export():
    row = fresh()
    row["export_winner"] = "E00"
    with pytest.raises(ValueError):
        audit.verified(row, dict(run="E01", route="local_replay"))


def test_no_promotion():
    row = fresh()
    ev = dict(role="final", outcome="scored", public=0, private=0, run="E01")
    row["external"].update(classification="final_official", official=True, events=[ev])
    assert audit.verified(row, S) == "final_official"
    for key, value in [("role", "dummy"), ("role", "baseline"), ("run", "B00"), ("private", None)]:
        row["external"]["events"] = [{**ev, key: value}]
        with pytest.raises(ValueError):
            audit.verified(row, S)


def test_output_protected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp/phase3c-test").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        audit.main("test")
    with pytest.raises(ValueError):
        audit.main("../test")


@pytest.mark.parametrize("fault", ["role", "duplicate", "export", "csv", "selection", "missing"])
def test_export_chain(tmp_path: Path, fault: str):
    folder = tmp_path / "outputs/exports/outputs/runs/F00"
    folder.mkdir(parents=True)
    (folder / "submission.csv").write_bytes(b"one")
    (folder / "selection.json").write_bytes(b"{}")
    (tmp_path / "outputs/selection-p6.json").write_bytes(
        b"other" if fault == "selection" else b"{}"
    )
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    proof = dict(
        record=dict(run_id="B00" if fault == "export" else "F00", competition_id="028"),
        artifacts=hashes,
    )
    evidence = folder / "export_evidence.json"
    evidence.write_text(json.dumps(proof))
    hashes[evidence.name] = sha256(evidence.read_bytes()).hexdigest()
    old = dict(exports=[dict(id="F00", artifacts=hashes)])
    row = dict(
        **ROW,
        phase="P7",
        export="F00",
        role="baseline" if fault == "role" else "final",
        file_bytes=3,
        file_sha256="0" * 64 if fault == "csv" else hashes["submission.csv"],
    )
    doc = dict(competition="test", submissions=[row] * (2 if fault == "duplicate" else 1))
    if fault == "missing":
        (folder / "submission.csv").unlink()
    msg = {
        "role": "P7 export",
        "duplicate": "too many",
        "export": "export所属",
        "csv": "提出CSV",
        "selection": "選定参照",
        "missing": "submission.csv",
    }
    with pytest.raises(FileNotFoundError if fault == "missing" else ValueError, match=msg[fault]):
        audit.late(
            SimpleNamespace(number=28, slug="test"),
            tmp_path,
            old,
            dict(S, number="028", run="F00"),
            doc,
        )


def binding(number: int) -> Doc:
    return json.loads(audit.BINDINGS.read_bytes().splitlines()[number - 1])


def test_official_columns():
    text = (
        "\n" * 51
        + "| 提出 | Local Public 窓 | Kaggle Public | Kaggle Private |\n\n\n\n| E05 final | 0.20149 | 0.20150 | 0.20434 |"
    )
    b = binding(22)
    s = dict(lines="52,56", public="0.20150", private="0.20434")
    audit.check_table(text, s, b)
    assert audit.relation(0.2015, s) == "public"
    for a in [dict(s, public="0.20149"), dict(s, public=s["private"], private=s["public"])]:
        with pytest.raises(ValueError, match="公式列"):
            audit.check_table(text, a, b)
    with pytest.raises(ValueError, match="対象行"):
        audit.check_table(text.replace("E05 final", "E00 baseline"), s, b)


@pytest.mark.parametrize("n,wrong", [(36, "E02"), (52, "E03"), (53, "E01"), (60, "E05")])
def test_initial_run_rejected(n: int, wrong: str, tmp_path: Path):
    b = binding(n)
    with pytest.raises(ValueError, match="対象run"):
        audit.bind(
            dict(number=b["number"], run=wrong),
            b,
            tmp_path,
            dict(runs=[dict(id=wrong), dict(id=b["run"])]),
            "",
        )


@pytest.mark.parametrize("edit", ["different", "same_winner"])
def test_final_receipt(tmp_path: Path, edit: str):
    p = tmp_path / "selection-final.json"
    p.write_text('{"winner":"E03-final"}')
    h = audit.file_sha256(p)
    b: Doc = dict(
        number="088", run="E03-final", role="cv", cv="E03-final", selectors=[[p.name, "winner", h]]
    )
    old = dict(runs=[dict(id="E03-final")])
    s = dict(number="088", run="E03-final")
    audit.bind(s, b, tmp_path, old, "")
    p.write_text(
        '{"winner":"E03-final","other":true}' if edit == "same_winner" else '{"winner":"E03"}'
    )
    if edit == "different":
        b["selectors"][0][2] = audit.file_sha256(p)
    with pytest.raises(ValueError, match="選定winner"):
        audit.bind(s, b, tmp_path, old, "")


def test_failure_history():
    rows: list[Doc] = [
        dict(
            submission_id=i,
            run_id=r,
            description="Kumite 091 " + desc,
            status="COMPLETE",
            error_description="format",
            public_score=None,
            private_score=None,
        )
        for i, r, desc in [
            (58829037, None, "P0 constant predictions"),
            (58829515, None, "P0 test IDs"),
            (58829683, None, "P0 all test CSVs"),
            (58829856, "E01", "E01 baseline"),
            (58830351, "E04", "E04 final"),
            (58838775, "E04", "E04 lexical IDs"),
        ]
    ]
    doc = dict(selection=dict(run_id="E04"), submissions=rows)
    audit.failed_attempts(doc)
    with pytest.raises(ValueError, match="提出集合"):
        audit.failed_attempts(dict(doc, submissions=rows[:1]))
    for change in [
        dict(run_id="E01"),
        dict(status="ERROR"),
        dict(private_score=0),
        dict(error_description=""),
        dict(submission_id=58830351),
    ]:
        with pytest.raises(ValueError):
            audit.failed_attempts(dict(doc, submissions=[*rows[:-1], {**rows[-1], **change}]))


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "mask_dice",
        "sub_fg_pixels",
        "reloaded_fg_pixels",
        "sub_mask_sha256",
        "reloaded_mask_sha256",
        "exact_mask_equal",
    ],
)
def test_individual_parity(field: str):
    digest = "c4c72c8b257552bf9a65dbf41827910596245e7d7257b777bd3309a7ec367e9d"
    img: Doc = dict(
        id=10078,
        mask_dice=1.0,
        sub_fg_pixels=1118,
        reloaded_fg_pixels=1118,
        sub_mask_sha256=digest,
        reloaded_mask_sha256=digest,
        exact_mask_equal=True,
    )
    p = dict(
        export_id="F00", submission_csv_sha256="a" * 64, images=[img], all_exact_mask_equal=True
    )
    audit.masks(p, "a" * 64)
    with pytest.raises(ValueError):
        audit.masks(p, "b" * 64)
    img[field] = False if field == "exact_mask_equal" else 0
    with pytest.raises(ValueError, match="マスク個別"):
        audit.masks(p, "a" * 64)
