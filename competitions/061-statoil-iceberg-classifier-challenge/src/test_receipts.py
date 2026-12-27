"""実ファイル・提出履歴の対応を合成データで破壊する。"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from inputs import ROOT
from receipts import check

from kumite.provenance import file_sha256


def test_receipts(tmp_path: Path) -> None:
    ids = np.array([f"{i:08d}" for i in range(8424)])
    receipts = {}
    exports = {}
    records: dict[str, dict[str, Any]] = {}
    logs = []
    observed = []
    for ref, (key, run) in enumerate([("baseline", "B00"), ("final", "E01")], start=1):
        folder = tmp_path / key
        folder.mkdir()
        exports[key] = folder
        csv = folder / "submission.csv"
        pd.DataFrame(dict(id=ids, is_iceberg=ref / 10)).to_csv(csv, index=False)
        receipt = tmp_path / (key + ".json")
        receipt.write_text(json.dumps(dict(winner=run)))
        receipts[key] = receipt
        (folder / "selection.json").write_bytes(receipt.read_bytes())
        sha = file_sha256(csv)
        proof = folder / "export_evidence.json"
        proof.write_text(
            json.dumps(
                dict(
                    artifacts={"submission.csv": sha},
                    record=dict(run_id=key, inputs={f"cv:{run}/cv_evidence.json": run}),
                )
            )
        )
        note = f"Kumite 061 {key} {run} {sha}"
        date = "2026-12-27T17:14:00Z"
        logs.append(
            dict(
                run_id=run,
                competition_id=ROOT.name[4:],
                late_score=0.34,
                artifacts={"cv_evidence.json": run},
            )
        )
        observed.append(
            dict(
                ref=ref,
                fileName=csv.name,
                totalBytes=csv.stat().st_size,
                date=date,
                description=note,
                status="COMPLETE",
                publicScore=".31",
                privateScore=".34",
            )
        )
        records[key] = dict(
            submission_ref=ref,
            file_name=csv.name,
            file_bytes=csv.stat().st_size,
            file_sha256=sha,
            description=note,
            submitted_at_utc=date,
            status="COMPLETE",
            public_score=0.31,
            private_score=0.34,
            run_id=run,
            selection_sha256=file_sha256(receipt),
            export_evidence_sha256=file_sha256(proof),
        )

    def verify(items: dict[str, dict[str, Any]]) -> None:
        check(items, observed, logs, receipts, exports, ids)

    verify(records)
    for field, value in [
        ("submission_ref", 1),
        ("private_score", np.inf),
        ("public_score", 0.5),
        ("selection_sha256", "x"),
        ("export_evidence_sha256", "x"),
        ("run_id", "B00"),
        ("file_sha256", "x"),
    ]:
        with pytest.raises(ValueError):
            verify({**records, "final": {**records["final"], field: value}})
    with pytest.raises(ValueError):
        verify({"final": records["baseline"], "baseline": records["final"]})
    with pytest.raises(ValueError):
        verify({"baseline": records["baseline"]})
    logs[1]["late_score"] = 0.35
    with pytest.raises(ValueError):
        verify(records)
    logs[1]["late_score"] = 0.34
    path = exports["final"] / "submission.csv"
    path.write_bytes((exports["baseline"] / "submission.csv").read_bytes())
    with pytest.raises(ValueError):
        verify(records)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        verify(records)
