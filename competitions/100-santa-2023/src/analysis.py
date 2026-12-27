"""選定済みの開発結果・追試・隔離評価を照合して集計する。"""

import argparse
import json
from typing import Any

from audit import ROOT, Problems
from finalize import EVIDENCE, EXPORT, EXPORTS, finalize
from metrics import breakdown, budget, complement
from protocol import CANDIDATES, assess_development, development
from run import CSV, DETAIL, RECEIPT, STORE, schema
from santa import read_submission

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_cv_run

RUNS = (*CANDIDATES, "E06")


def calculate(p: Problems) -> dict[str, Any]:
    solutions = {k: read_submission(STORE.artifact_path(k, CSV)) for k in RUNS}
    details = {k: json.loads(STORE.artifact_path(k, DETAIL).read_text()) for k in RUNS}
    base = min(CANDIDATES[1:4], key=lambda k: sum(map(len, solutions[k].values())))
    if details["E04"]["parent"] != base or any(details[k]["recipe"] != k for k in RUNS):
        raise ValueError("候補・親の不一致")
    return dict(
        development={k: breakdown(p, v) for k, v in solutions.items()},
        portfolio=complement(p, solutions, details["E05"]),
        budget=budget(p, solutions[base], solutions["E04"], details["E04"]),
        parent=base,
        export=json.loads(EXPORTS.artifact_path(EXPORT, EVIDENCE).read_text()),
    )


def analyze(write: bool) -> None:
    chosen = finalize("verify")
    p, plan = development()
    assess = assess_development(p, plan)
    inputs = {}
    for k in RUNS:
        record = verify_cv_run(
            STORE, k, assess, artifact_contract=schema(p), require_level="semantic_reverified"
        )
        inputs[k] = dict(record.artifacts)
    files = [
        ROOT / "src" / f"{name}.py"
        for name in (
            "analysis",
            "metrics",
            "audit",
            "santa",
            "protocol",
            "run",
            "finalize",
            "reproduce",
        )
    ]
    files.extend(
        [
            RECEIPT,
            ROOT / "boundaries.json",
            ROOT / "selection-plan.json",
            ROOT / "audit.json",
            ROOT / "quality-gates.toml",
        ]
    )
    repo = ROOT.parents[1]
    expected = AnalysisInputContract(
        analysis_id="santa-p7",
        competition_id=ROOT.name[4:],
        input_runs=inputs,
        parameters={"winner": chosen.winner, "export": EXPORT},
        code_files={f.relative_to(repo).as_posix(): file_sha256(f) for f in files},
        external_outputs=dict(EXPORTS.record(EXPORT).artifacts),
    )
    path = ROOT / "analysis-p7.json"
    if write:
        write_analysis_bundle(path, AnalysisManifest(**expected, results=calculate(p)))
    report = audit_analysis_bundle(
        path,
        cv_store=STORE,
        repo_root=repo,
        external_root=EXPORTS.artifact_path(EXPORT, CSV).parent,
        expected_inputs=expected,
        recompute=lambda _: calculate(p),
        require_level="analysis_reproduced",
    )
    print(report.level, report.unverified_aspects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["write", "verify"])
    analyze(parser.parse_args().action == "write")
