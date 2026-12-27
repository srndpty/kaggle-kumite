"""保存 OOF から選定し、選定記録に結合した提出物を生成・監査する。"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bridge import bundle, program
from design import AUDIT, DATA, PLAN, ROOT, assess_oof
from experiment import (
    BASE_PLAN,
    DATA_HASH,
    STORE,
    contract,
    effective,
    independence,
    inspect_inputs,
    inspect_matrix,
    load,
    source,
    transform,
)
from portable import SIZE, check_ids, documents, fit, hashed, infer, stage_ids, unit

from kumite.checks import validate_regression
from kumite.contracts import ArtifactContract, JsonSchema, TableSchema
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256, peak_memory_mb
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

EXPORTS = RunStore(ROOT / "outputs/exports")
CSV = "submission.csv"
INFO = "notebook.json"
RECEIPT = ROOT / "selection.json"
FILES = json.loads(AUDIT.read_text(encoding="utf-8"))["files"]


def submission_contract() -> ArtifactContract:
    return ArtifactContract(
        rules={
            CSV: TableSchema(
                columns=("test_id", "price"),
                id_column="test_id",
                expected_rows=SIZE,
                non_null_columns=("test_id", "price"),
                finite_numeric_columns=("price",),
                numeric_bounds={"price": (0.0, None)},
            ),
            INFO: JsonSchema(required_keys=("script_sha256", "iterations", "seconds", "peak_mb")),
        },
        roles={CSV: "submission"},
    )


def read_csv(path: Path, ids: np.ndarray) -> np.ndarray:
    frame = pd.read_csv(path, float_precision="round_trip")
    if list(frame) != ["test_id", "price"] or len(frame) != SIZE:
        raise ValueError("提出列または件数")
    check_ids(frame.test_id.to_numpy(), ids)
    values = frame.price.to_numpy(dtype=np.float64)
    validate_regression(values, SIZE, lower=0)
    return values


def script(cfg: dict[str, Any]) -> str:
    return program() + f"\nnotebook({cfg!r}, {FILES!r})\n"


def finalize(action: str, key: str) -> None:
    plan, receipt = (BASE_PLAN, ROOT / "baseline.json") if key == "baseline" else (PLAN, RECEIPT)
    rows, folds = load()
    assess = assess_oof(rows, folds)
    for name in plan.candidates:
        verify_cv_run(
            STORE,
            name,
            assess,
            artifact_contract=contract(len(rows)),
            require_level="semantic_reverified",
        )
    if action == "select":
        chosen = select_runs(STORE, plan, assess)
        print(chosen.winner, chosen.scores)
        write_selection(receipt, chosen)
        return
    chosen = verify_selection(STORE, plan, receipt, assess)
    cfg = effective(chosen.winner)
    code = script(cfg)
    digest = hashlib.sha256(code.encode()).hexdigest()
    ids = stage_ids(DATA, FILES)
    schema = submission_contract()
    if action == "export":
        spec = source(cfg)
        paths = (f"competitions/{ROOT.name}/src/finalize.py",)
        rec = create_export_recorder(STORE, key, spec, export_files=paths)
        predicted: list[np.ndarray] = []

        def write(path: Path, record: ExperimentRecord) -> None:
            t = time.monotonic()
            if record.run_id != chosen.winner or record.params != cfg:
                raise ValueError("選定構成の不一致")
            inspect_inputs(rec, rows, folds, cfg)
            x = unit(hashed(documents(rows), cfg))
            inspect_matrix(rec, x, rows, cfg)
            y = rows.price.to_numpy(dtype=np.float64)
            rec.run(
                "outer_validation_label_independence",
                kind="invariant",
                boundary="feature_build",
                subject_hashes={"data": DATA_HASH},
                check=lambda: independence(
                    x, y, np.flatnonzero(folds != 0), np.flatnonzero(folds == 0), cfg
                ),
            )
            model = fit(x, y, np.arange(len(y)), cfg)
            del x
            print("再学習", model.n_iter_, flush=True)
            raw = infer(DATA, ids, model, cfg)
            values = transform(rec, raw, SIZE)
            predicted.append(values)
            pd.DataFrame({"test_id": ids, "price": values}).to_csv(path / CSV, index=False)
            info = dict(
                script_sha256=digest,
                iterations=int(np.asarray(model.n_iter_).item()),
                seconds=time.monotonic() - t,
                peak_mb=peak_memory_mb(),
            )
            (path / INFO).write_text(json.dumps(info), encoding="utf-8")

        def validate(path: Path) -> None:
            rec.verify_parity(
                "export_reload",
                boundary="export_reload",
                left_label="予測",
                left=predicted[0],
                right_label="再読込",
                right=read_csv(path / CSV, ids),
                subject_paths={CSV: path / CSV},
            )
            if json.loads((path / INFO).read_text(encoding="utf-8"))["script_sha256"] != digest:
                raise ValueError("スクリプト不一致")

        publish_export(
            STORE,
            key,
            plan=plan,
            receipt=receipt,
            assess=assess,
            source=spec,
            write=write,
            required_outputs=(CSV, INFO),
            validate_outputs=validate,
            export_files=paths,
            recorder=rec,
            artifact_contract=schema,
        )
    audit = audit_export(
        EXPORTS,
        key,
        expected_selection=chosen,
        artifact_contract=schema,
        require_level="semantic_reverified",
    )
    meta = json.loads(EXPORTS.artifact_path(key, INFO).read_text(encoding="utf-8"))
    if meta["script_sha256"] != digest:
        raise ValueError("export と現在の生成コードが不一致")
    local = read_csv(EXPORTS.artifact_path(key, CSV), ids)
    print(key, chosen.winner, audit.level, meta, flush=True)
    if action == "compare":
        remote_path = ROOT / "outputs" / ("remote-" + key) / CSV
        remote = read_csv(remote_path, ids)
        diff = np.abs(local - remote)
        print("max abs", diff.max(), "max scaled", np.max(diff / (1 + local)), flush=True)
        np.testing.assert_allclose(remote, local, rtol=1e-5, atol=1e-5)
        print("照合済み", file_sha256(remote_path))
    elif action == "export":
        bundle(ROOT / "outputs" / ("script-" + key), key, code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "export", "audit", "compare"])
    parser.add_argument("key", choices=["baseline", "final"])
    args = parser.parse_args()
    finalize(args.action, args.key)
