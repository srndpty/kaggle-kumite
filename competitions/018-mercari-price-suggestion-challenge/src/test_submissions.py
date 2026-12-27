"""実データや Kaggle 認証を必要としない提出記録の回帰テスト。"""

import json
from pathlib import Path
from typing import Any

import finalize
import pandas as pd
import portable
import pytest
from verification import submissions as audit

from kumite.provenance import file_sha256


def save(path: Path, obj: object) -> str:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return file_sha256(path)


def frame(path: Path, prices: list[float], ids: tuple[int, ...] = (9, 2)) -> str:
    pd.DataFrame({"test_id": ids, "price": prices}).to_csv(path, index=False)
    return file_sha256(path)


@pytest.fixture()
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for module in (audit, finalize, portable):
        monkeypatch.setattr(module, "SIZE", 2)
    data = tmp_path / "data"
    data.mkdir()
    sample = frame(data / portable.SAMPLE, [0, 0])
    (data / portable.STAGE).write_bytes(b"test")
    save(
        tmp_path / "input-audit.json",
        {"files": {portable.SAMPLE: sample, portable.STAGE: file_sha256(data / portable.STAGE)}},
    )
    out = tmp_path / "outputs"
    logs = []
    items = []
    for i, (key, receipt) in enumerate(audit.RECEIPTS.items(), 1):
        run = "B00" if i == 1 else "E02"
        params = {"recipe": run}
        logs.append(
            json.dumps(dict(competition_id=audit.SLUG, run_id=run, late_score=i, params=params))
        )
        export = out / "exports/outputs/runs" / key
        remote = out / ("remote-" + key)
        script = out / ("script-" + key)
        for directory in (export, remote, script):
            directory.mkdir(parents=True)
        kernel = "shion5/kumite-mercari-018-" + key
        save(
            script / "kernel-metadata.json",
            dict(id=kernel, code_file="run.py", competition_sources=[audit.SLUG]),
        )
        code = save(script / "run.py", run)
        info = save(export / "notebook.json", dict(script_sha256=code))
        chosen = save(tmp_path / receipt, dict(winner=run))
        save(export / "selection.json", dict(winner=run))
        local = frame(export / "submission.csv", [i, 4])
        other = frame(remote / "submission.csv", [i, 4])
        evidence = save(
            export / "export_evidence.json",
            {
                "record": dict(run_id=key, params=params),
                "artifacts": {
                    "selection.json": chosen,
                    "submission.csv": local,
                    "notebook.json": info,
                },
            },
        )
        items.append(
            dict(
                export=key,
                run_id=run,
                submission=i,
                kernel=kernel,
                version=1,
                date_utc=f"2026-01-0{i}T00:00:00Z",
                status="COMPLETE",
                public=0.25,
                private=i,
                selection_sha256=chosen,
                script_sha256=code,
                export_evidence_sha256=evidence,
                local_csv_sha256=local,
                remote_csv_sha256=other,
                id_order_equal=True,
                max_abs_price_error=0,
            )
        )
    (tmp_path / "experiments.jsonl").write_text("\n".join(logs), encoding="utf-8")
    save(
        tmp_path / "submissions.json",
        dict(competition=audit.SLUG, stage=2, rows=2, sample_sha256=sample, submissions=items),
    )
    return tmp_path


def test_history_is_optional(case: Path) -> None:
    audit.verify(case)
    history = case / "official.csv"
    text = "ref,fileName,date,status,publicScore,privateScore\n" + "".join(
        f"{i},submission.csv,2026-01-0{i} 00:00:00,SubmissionStatus.COMPLETE,0.25,{i}\n"
        for i in (1, 2)
    )
    history.write_text(text, encoding="utf-8")
    audit.verify(case, history)
    history.write_text(text.replace("0.25", "0.3"), encoding="utf-8")
    with pytest.raises(ValueError, match="公式スコア"):
        audit.verify(case, history)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("run_id", "E02"),
        ("submission", 2),
        ("export", "final"),
        ("private", 1.5),
        ("public", float("nan")),
        ("private", float("inf")),
        ("public", None),
        ("status", "PENDING"),
        ("id_order_equal", False),
        ("selection_sha256", "x"),
        ("export_evidence_sha256", "x"),
        ("script_sha256", "x"),
        ("local_csv_sha256", "x"),
        ("remote_csv_sha256", "x"),
        ("kernel", "shion5/kumite-mercari-018-final"),
    ],
)
def test_manifest_damage(case: Path, key: str, bad: Any) -> None:
    path = case / "submissions.json"
    m = audit.load(path)
    m["submissions"][0][key] = bad
    save(path, m)
    with pytest.raises(ValueError):
        audit.verify(case)


@pytest.mark.parametrize(
    "damage", ["swap", "missing", "absent_score", "order", "rows", "price", "file", "script", "run"]
)
def test_evidence_damage(case: Path, damage: str) -> None:
    path = case / "submissions.json"
    m = audit.load(path)
    first, last = m["submissions"]
    out = case / "outputs"
    remote = out / "remote-baseline/submission.csv"
    if damage == "swap":
        first["export"], last["export"] = "final", "baseline"
    elif damage == "missing":
        m["submissions"].pop()
    elif damage == "absent_score":
        del first["private"]
    elif damage == "order":
        first["remote_csv_sha256"] = frame(remote, [4, 1], (2, 9))
    elif damage == "rows":
        first["remote_csv_sha256"] = frame(remote, [1], (9,))
    elif damage == "price":
        first["remote_csv_sha256"] = frame(remote, [2, 4])
        first["max_abs_price_error"] = 1
    elif damage == "file":
        remote.unlink()
    elif damage == "script":
        first["script_sha256"] = save(out / "script-baseline/run.py", "E02")
    else:
        ev = out / "exports/outputs/runs/baseline/export_evidence.json"
        record = audit.load(ev)
        record["record"]["params"]["recipe"] = "E02"
        first["export_evidence_sha256"] = save(ev, record)
    save(path, m)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        audit.verify(case)
