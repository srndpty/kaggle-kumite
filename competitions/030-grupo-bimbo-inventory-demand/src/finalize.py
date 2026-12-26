"""候補を再採点して選定し、選定確定後だけ全量で再学習する。"""

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
from design import ROOT, TARGET, WEEK
from experiment import DATA, STORE, cv_contract, effective, load, peak_mb, predict, source
from protocol import PLAN, assess_oof

from kumite.checks import validate_regression
from kumite.contracts import ArtifactContract, TableSchema
from kumite.experiments import ExperimentRecord
from kumite.quality_gates import (
    audit_export,
    create_export_recorder,
    publish_export,
    select_runs,
    verify_cv_run,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

RECEIPT = ROOT / "selection.json"
EXPORTS = RunStore(ROOT / "outputs/exports")
CSV = "submission.csv"


def submission_contract(n: int) -> ArtifactContract:
    return ArtifactContract(
        rules={
            CSV: TableSchema(
                columns=("id", TARGET),
                id_column="id",
                expected_rows=n,
                non_null_columns=("id", TARGET),
                finite_numeric_columns=(TARGET,),
                numeric_bounds={TARGET: (0.0, None)},
            )
        },
        roles={CSV: "submission"},
    )


def check_frame(frame: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    if (
        frame.columns != ["id", TARGET]
        or not frame["id"].equals(test["id"])
        or frame["id"].n_unique() != len(test)
    ):
        raise ValueError("提出行 ID の重複・順序・列不一致")
    values = frame[TARGET].to_numpy()
    validate_regression(values, len(test), lower=0.0)
    return values


def finalize(action: str, export_id: str) -> None:
    rows, test = load()
    assess = assess_oof(rows[TARGET].to_numpy(), rows[WEEK].to_numpy(), DATA)
    if action == "select":
        for run_id in PLAN.candidates:
            verify_cv_run(
                STORE,
                run_id,
                assess,
                artifact_contract=cv_contract(len(rows)),
                require_level="semantic_reverified",
            )
        selection = select_runs(STORE, PLAN, assess)
        print(selection.winner, selection.scores)
        write_selection(RECEIPT, selection)
        return
    chosen = verify_selection(STORE, PLAN, RECEIPT, assess)
    print("選定照合済み", chosen.winner, flush=True)
    contract = submission_contract(len(test))
    if action == "export":
        cfg = effective(PLAN, chosen.winner, 42)
        spec = source(cfg)
        files = (f"competitions/{ROOT.name}/src/finalize.py",)
        recorder = create_export_recorder(STORE, export_id, spec, export_files=files)
        predictions: list[np.ndarray] = []

        def write(path: Path, record: ExperimentRecord) -> None:
            if record.run_id != chosen.winner:
                raise ValueError("勝者が変化")
            start = time.perf_counter()
            values = predict(rows, test, cfg, recorder, export=True)
            frame = test.select("id").with_columns(pl.Series(TARGET, values))
            predictions.append(check_frame(frame, test))
            frame.write_csv(path / CSV)
            print(
                "全量学習と予測",
                round(time.perf_counter() - start, 2),
                "秒",
                round(peak_mb()),
                "MiB",
                flush=True,
            )

        def validate(path: Path) -> None:
            after = check_frame(pl.read_csv(path / CSV), test)
            recorder.verify_parity(
                "export_reload",
                boundary="export_reload",
                left_label="推論",
                left=predictions[0],
                right_label="再読込",
                right=after,
                subject_paths={CSV: path / CSV},
            )

        publish_export(
            STORE,
            export_id,
            plan=PLAN,
            receipt=RECEIPT,
            assess=assess,
            source=spec,
            write=write,
            required_outputs=(CSV,),
            validate_outputs=validate,
            export_files=files,
            recorder=recorder,
            artifact_contract=contract,
        )
    report = audit_export(
        EXPORTS,
        export_id,
        expected_selection=chosen,
        artifact_contract=contract,
        require_level="semantic_reverified",
    )
    path = EXPORTS.artifact_path(export_id, CSV)
    check_frame(pl.read_csv(path), test)
    print(path, report.level, report.unverified_aspects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "export", "verify"])
    parser.add_argument("--export-id", default="final")
    args = parser.parse_args()
    finalize(args.action, args.export_id)
