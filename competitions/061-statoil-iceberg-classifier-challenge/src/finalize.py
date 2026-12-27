"""選定、全行再学習、保存済み CSV の再検証。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from design import PLAN, assess_oof
from experiment import (
    BASE,
    CONTRACT,
    STORE,
    SUBJECT,
    config,
    independent,
    inspect_features,
    inspect_inputs,
    load,
    probabilities,
    source,
)
from inputs import ROOT, TARGET, Images, validate_submission
from network import fit_predict, setup

from kumite.contracts import ArtifactContract, JsonSchema, TableSchema
from kumite.experiments import ExperimentRecord
from kumite.quality_gates import (
    AssessOOF,
    audit_export,
    create_export_recorder,
    publish_export,
    select_runs,
    verify_cv_run,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

EXPORTS = RunStore(ROOT / "outputs/exports")
CSV = "submission.csv"
INFO = "fit.json"
RECEIPTS = {"baseline": ROOT / "baseline.json", "final": ROOT / "selection.json"}


def schema(ids: np.ndarray) -> ArtifactContract:
    return ArtifactContract(
        rules={
            CSV: TableSchema(
                columns=("id", TARGET),
                id_column="id",
                expected_rows=8424,
                expected_ids=ids.tolist(),
                non_null_columns=("id", TARGET),
                finite_numeric_columns=(TARGET,),
                numeric_bounds={TARGET: (0.0, 1.0)},
            ),
            INFO: JsonSchema(
                required_keys=("initial", "parameters", "order", "width", "train", "scaling")
            ),
        },
        roles={CSV: "submission"},
    )


def read_csv(path: Path, ids: np.ndarray) -> np.ndarray:
    frame = pd.read_csv(
        path, dtype={"id": str}, float_precision="round_trip", keep_default_na=False
    )
    validate_submission(frame, ids)
    return frame[TARGET].to_numpy()


def finalize(
    action: str, key: str, data: tuple[Images, Images, np.ndarray], assess: AssessOOF
) -> str:
    train, test, folds = data
    ids = test.ids
    plan = BASE if key == "baseline" else PLAN
    receipt = RECEIPTS[key]
    for name in plan.candidates:
        record = verify_cv_run(
            STORE, name, assess, artifact_contract=CONTRACT, require_level="semantic_reverified"
        )
        if record.params != config(name):
            raise ValueError("候補契約不一致")
    if action == "select":
        chosen = select_runs(STORE, plan, assess)
        print(chosen.winner, chosen.scores, flush=True)
        write_selection(receipt, chosen)
        return chosen.winner
    chosen = verify_selection(STORE, plan, receipt, assess)
    cfg = config(chosen.winner)
    contract = schema(ids)
    if action == "export":
        setup()
        spec = source(cfg)
        paths = (f"competitions/{ROOT.name}/src/finalize.py",)
        rec = create_export_recorder(STORE, key, spec, export_files=paths)
        predictions: list[np.ndarray] = []

        def write(path: Path, record: ExperimentRecord) -> None:
            if record.run_id != chosen.winner or record.params != cfg:
                raise ValueError("選定不一致")
            inspect_inputs(rec, train, test, folds)
            tr, va = np.arange(len(train.ids)), np.arange(len(ids))
            inspect_features(rec, train, test, [(tr, va)], cfg)
            rec.run(
                "outer_validation_label_independence",
                kind="invariant",
                boundary="feature_build",
                subject_hashes=SUBJECT,
                check=lambda: independent(
                    train, np.flatnonzero(folds != 0), np.flatnonzero(folds == 0), cfg
                )[1],
            )
            raw, stats = fit_predict(train, test, tr, va, cfg)
            values = probabilities(rec, raw, len(ids))
            frame = pd.DataFrame({"id": ids, TARGET: values})
            validate_submission(frame, ids)
            predictions.append(values)
            frame.to_csv(path / CSV, index=False)
            (path / INFO).write_text(json.dumps(stats, allow_nan=False), "utf8")

        def check(path: Path) -> None:
            reloaded = read_csv(path / CSV, ids)
            np.testing.assert_array_equal(predictions[0], reloaded)
            rec.verify_parity(
                "export_reload",
                boundary="export_reload",
                left_label="予測",
                left=predictions[0],
                right_label="CSV",
                right=reloaded,
                subject_paths={CSV: path / CSV},
            )

        publish_export(
            STORE,
            key,
            plan=plan,
            receipt=receipt,
            assess=assess,
            source=spec,
            write=write,
            required_outputs=(CSV, INFO),
            validate_outputs=check,
            export_files=paths,
            recorder=rec,
            artifact_contract=contract,
        )
    report = audit_export(
        EXPORTS,
        key,
        expected_selection=chosen,
        artifact_contract=contract,
        require_level="semantic_reverified",
    )
    path = EXPORTS.artifact_path(key, CSV)
    values = read_csv(path, ids)
    print(key, chosen.winner, report.level, len(values), path, flush=True)
    return chosen.winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=RECEIPTS)
    parser.add_argument("actions", nargs="+", choices=["select", "export", "audit"])
    args = parser.parse_args()
    data = load()
    assess = assess_oof(*data)
    for action in args.actions:
        finalize(action, args.key, data, assess)
