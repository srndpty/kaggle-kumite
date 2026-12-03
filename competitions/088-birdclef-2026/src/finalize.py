"""P4 証跡から最終候補を再認証し、選定後に全データで再学習する。"""

import argparse
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from dataset import Dataset
from model import Training, fit, require_training_sources
from submission import preview_ids
from submission import write as write_notebook
from train import COMP, ROOT, TRIALS, Trial, assess, plan_from, run_cv, source, training_environment

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import checked_bytes, code_version, file_sha256
from kumite.quality_gates import (
    SelectionPlan,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_selection,
    write_selection,
)
from kumite.runs import CV_EVIDENCE, RunStore

P4_PLAN = COMP / "selection-plan.json"
P4_RECEIPT = COMP / "outputs" / "selection-p4.json"
FINAL_PLAN = COMP / "selection-plan-final.json"
FINAL_RECEIPT = COMP / "outputs" / "selection-final.json"


def replicate(
    store: RunStore,
    data: Dataset,
    plan: SelectionPlan,
    original: str,
    run: str,
    contract: dict[str, object],
) -> Path:
    assess_oof = partial(assess, data)
    record = verify_cv_run(store, original, assess_oof)
    inputs = {f"{original}/{name}": digest for name, digest in record.artifacts.items()}
    settings = {**record.params, **contract}
    spec = source(settings, FINAL_PLAN)
    with reserve_cv(store, run, spec, inputs, plan) as (reservation, seal):
        rerun = replace(
            record,
            run_id=run,
            params=settings,
            inputs=inputs,
            artifacts={},
            code_version=code_version(spec.root),
            hypothesis="P4 の保存 OOF を再認証",
        )

        def write(path: Path) -> None:
            for name, digest in record.artifacts.items():
                if name != CV_EVIDENCE:
                    (path / name).write_bytes(
                        checked_bytes(store.artifact_path(original, name), digest)
                    )

        return publish_gated_cv(
            store, reservation, rerun, write, source=spec, before_training=seal, assess=assess_oof
        )


def p4_contract(store: RunStore, data: Dataset) -> tuple[str, dict[str, object]]:
    digest = file_sha256(P4_RECEIPT)
    winner = verify_selection(store, plan_from(P4_PLAN), P4_RECEIPT, partial(assess, data)).winner
    checked_bytes(P4_RECEIPT, digest)
    record = store.record(winner)
    return winner, {
        "p4_receipt_sha256": digest,
        "p4_winner": winner,
        "p4_winner_params": record.params,
        "p4_winner_cv": record.artifacts[CV_EVIDENCE],
    }


def recorded_training(record: ExperimentRecord) -> Training:
    require_training_sources(REPO_ROOT, record.params.get("training_sources"))
    if record.params.get("environment") != training_environment():
        raise ValueError("Training environment differs from CV")
    return Training(**record.params["training"])


def export(store: RunStore, data: Dataset, plan: SelectionPlan, owner: str) -> Path:
    judge = partial(assess, data)
    selection = verify_selection(store, plan, FINAL_RECEIPT, judge)
    selected = store.record(selection.winner)
    config = recorded_training(selected)
    preview = preview_ids(
        checked_bytes(ROOT / "sample_submission.csv", data.table_hashes["sample_submission.csv"])
    )
    spec = source(selected.params, FINAL_PLAN)

    def write(path: Path, record: ExperimentRecord) -> None:
        p = record.params
        device = torch.device(str(p["device"]))
        net, losses, exposure = fit(
            data,
            np.arange(len(data.windows)),
            config=config,
            device=device,
        )
        checkpoint = path / "birdclef088-weights.pt"
        torch.save(net.cpu().state_dict(), checkpoint)
        (path / "exposure.json").write_text(json.dumps(exposure), encoding="utf-8")
        (path / "loss.json").write_text(json.dumps(losses), encoding="utf-8")
        write_notebook(
            path, data.species, owner, preview=preview, weights_hash=file_sha256(checkpoint)
        )

    def validate(path: Path) -> None:
        from submission import code

        data.verify_tables()
        notebook = json.loads((path / "submit.ipynb").read_text(encoding="utf-8"))
        expected = code(data.species, file_sha256(path / "birdclef088-weights.pt"), preview=preview)
        if len(notebook["cells"]) != 1 or "".join(notebook["cells"][0]["source"]) != expected:
            raise ValueError("Notebook source differs")
        compile(expected, "submit.ipynb", "exec")
        meta = json.loads((path / "kernel-metadata.json").read_text(encoding="utf-8"))
        if (
            meta["dataset_sources"] != [f"{owner}/kumite-088-final-weights"]
            or meta["enable_internet"]
            or meta["enable_gpu"]
            or not meta["is_private"]
        ):
            raise ValueError("Invalid Kaggle notebook configuration")

    return publish_export(
        store,
        "final-088",
        plan=plan,
        receipt=FINAL_RECEIPT,
        assess=judge,
        source=spec,
        write=write,
        validate_outputs=validate,
        required_outputs=(
            "birdclef088-weights.pt",
            "loss.json",
            "exposure.json",
            "submit.ipynb",
            "kernel-metadata.json",
        ),
    )


def main() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--owner", default="shion5")
    args = parser.parse_args()
    data, store = Dataset(ROOT), RunStore(COMP)
    plan = plan_from(FINAL_PLAN)
    winner, contract = p4_contract(store, data)
    if args.action == "cv":
        parent = store.record(winner)
        config = recorded_training(parent)
        if plan.candidates != (*[f"{run}-final" for run in TRIALS], "E04-final"):
            raise ValueError("Unexpected final experiment candidates")
        existing = {record.run_id for record in store.records()}
        for original in TRIALS:
            run = original + "-final"
            if run not in existing:
                print(replicate(store, data, plan, original, run, contract), flush=True)
        if "E04-final" not in existing:
            record = store.record(winner)
            variant = Trial(
                mil=config.mil,
                strong=config.strong,
                frequency_mask=True,
                hypothesis="４メル帯域を隠すと周波数特性の変動への頑健性が上がる",
            )
            print(
                run_cv(
                    data,
                    "E04-final",
                    variant,
                    FINAL_PLAN,
                    device=torch.device(str(record.params["device"])),
                    training=replace(config, frequency_mask=True),
                    inputs={f"{winner}/{CV_EVIDENCE}": record.artifacts[CV_EVIDENCE]},
                    contract=contract,
                ),
                flush=True,
            )
        return
    for run in plan.candidates:
        record = store.record(run)
        if any(record.params.get(k) != v for k, v in contract.items()):
            raise ValueError("Final candidate was built against a different P4 contract")
    if args.action == "select":
        write_selection(FINAL_RECEIPT, select_runs(store, plan, partial(assess, data)))
        print(FINAL_RECEIPT)
    else:
        print(export(store, data, plan, args.owner))


if __name__ == "__main__":
    main()
