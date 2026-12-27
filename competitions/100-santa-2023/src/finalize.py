"""選定を再検証し、隔離評価を export と一緒に封印する。"""

import argparse
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from audit import FILES, ROOT, Problems, identity, split
from metrics import breakdown, budget, complement
from protocol import CANDIDATES, assess_development, check_identity, development, rescore
from run import CSV, DETAIL, RECEIPT, STORE, Solution, checked, solve, spec, table
from santa import load_puzzles, read_submission, write_submission

from kumite.contracts import ArtifactContract, JsonSchema, ReconcilerContract, TableSchema
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import (
    Selection,
    audit_export,
    create_export_recorder,
    publish_export,
    verify_selection,
)
from kumite.runs import RunStore

EXPORTS = RunStore(ROOT / "outputs/exports")
PRED = "isolated.csv"
EVIDENCE = "holdout.json"
EXPORT = "final"
EXTRA = tuple(f"competitions/{ROOT.name}/src/{name}.py" for name in ("metrics", "finalize"))


def recipes(winner: str, base: str) -> tuple[str, ...]:
    if winner == "E05":
        return CANDIDATES
    if winner == "E04":
        return (base, winner)
    return (winner,)


def evidence(
    directory: Path, *, settings: Mapping[str, object], input_paths: Mapping[str, Path]
) -> Mapping[str, object]:
    if json.loads(input_paths["selection"].read_text())["winner"] != settings["winner"]:
        raise ValueError("選定記録不一致")
    full = Problems(
        *load_puzzles(input_paths[FILES[0]].parent), read_submission(input_paths[FILES[-1]])
    )
    dev, held = split(full)
    p = full.subset(held)
    winner = str(settings["winner"])
    base = str(settings["base"])
    if json.loads((ROOT / "boundaries.json").read_text())["holdout"] != settings["identity"]:
        raise ValueError("隔離契約の変更")

    if identity(p) != settings["identity"]:
        raise ValueError("隔離問題の変更")
    answers = {}
    for name in recipes(winner, base):
        answers[name] = read_submission(directory / (PRED if name == winner else name + ".csv"))
        rescore(p, answers[name])
    final = answers[winner]
    submission = read_submission(directory / CSV)
    training = read_submission(input_paths["development"])
    if (
        list(submission) != list(full.puzzles)
        or {i: submission[i] for i in dev} != training
        or {i: submission[i] for i in held} != final
    ):
        raise ValueError("提出と開発・隔離解が不一致")
    details = json.loads((directory / DETAIL).read_text())
    if sorted(details) != sorted(answers):
        raise ValueError("診断対象が不一致")
    report: dict[str, Any] = dict(
        winner=winner,
        base=base,
        holdout=breakdown(p, final),
        full=breakdown(full, submission),
        prediction_sha256=file_sha256(directory / PRED),
    )
    if "E04" in answers:
        if details["E04"]["parent"] != base:
            raise ValueError("E04 親の変更")
        report["budget"] = budget(p, answers[base], answers["E04"], details["E04"])
    if winner == "E05":
        report["portfolio"] = complement(p, answers, details[winner])
    return report


def validate(full: Problems, path: Path) -> None:
    rescore(full, read_submission(path / CSV))


def finalize(action: str) -> Selection:
    dev, plan = development()
    assess = assess_development(dev, plan)
    selected = verify_selection(STORE, plan, RECEIPT, assess)
    winner = selected.winner
    base = min(CANDIDATES[1:4], key=selected.scores.__getitem__)
    if STORE.record("E04").params["base"] != base:
        raise ValueError("開発親が再計算と不一致")
    full = Problems(*load_puzzles(ROOT / "data"), read_submission(ROOT / "data" / FILES[-1]))
    p = full.subset(split(full)[1])
    check_identity(full, plan, "full")
    check_identity(p, plan, "holdout")
    source = spec(plan, winner)
    extended = replace(source, files=(*source.files, *EXTRA))
    names = recipes(winner, base)
    settings = dict(
        winner=winner,
        base=base,
        identity=json.loads((ROOT / "boundaries.json").read_text())["holdout"],
    )
    reconcile = ReconcilerContract(
        "santa_isolated",
        extended,
        evidence,
        settings=settings,
        input_paths={
            "selection": RECEIPT,
            "development": STORE.artifact_path(winner, CSV),
            **{k: ROOT / "data" / k for k in FILES},
        },
    )
    rules: dict[str, TableSchema | JsonSchema] = {
        CSV: table(full),
        PRED: table(p),
        EVIDENCE: JsonSchema(required_keys=("winner", "holdout", "full")),
        DETAIL: JsonSchema(required_keys=names),
    }
    for k in names[:-1]:
        rules[k + ".csv"] = table(p)
    schema = ArtifactContract(
        rules=rules,
        roles={CSV: "submission", PRED: "holdout_prediction", EVIDENCE: "holdout_evidence"},
    )
    if action == "export":
        rec = create_export_recorder(STORE, EXPORT, source, export_files=EXTRA)

        def write(path: Path, record: ExperimentRecord) -> None:
            if record.run_id != winner:
                raise ValueError("勝者不一致")
            checked(rec, p, plan, "holdout", p.sample)
            answers: dict[str, Solution] = {}
            details = {}
            for k in names:
                out, details[k] = solve(p, k, answers, base if k == "E04" else "")
                check_identity(p, plan, "holdout")
                rescore(p, out)
                answers[k] = out
                write_submission(path / (PRED if k == winner else k + ".csv"), out)
            (path / DETAIL).write_text(json.dumps(details, sort_keys=True))
            combined = read_submission(STORE.artifact_path(winner, CSV)) | answers[winner]
            if set(combined) != set(full.puzzles):
                raise ValueError("全問の過不足")
            write_submission(path / CSV, {i: combined[i] for i in full.puzzles})
            (path / EVIDENCE).write_text(json.dumps(reconcile(path), allow_nan=False))

        publish_export(
            STORE,
            EXPORT,
            plan=plan,
            receipt=RECEIPT,
            assess=assess,
            source=source,
            write=write,
            required_outputs=tuple(rules),
            validate_outputs=lambda path: validate(full, path),
            export_files=EXTRA,
            recorder=rec,
            artifact_contract=schema,
            reconcilers={EVIDENCE: reconcile},
        )
    report = audit_export(
        EXPORTS,
        EXPORT,
        expected_selection=selected,
        artifact_contract=schema,
        reconcilers={EVIDENCE: reconcile},
        require_level="semantic_reverified",
    )
    folder = EXPORTS.artifact_path(EXPORT, CSV).parent
    validate(full, folder)
    print(
        winner, report.level, json.loads((folder / EVIDENCE).read_text())["full"]["all"], flush=True
    )
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export", "verify"])
    finalize(parser.parse_args().action)
