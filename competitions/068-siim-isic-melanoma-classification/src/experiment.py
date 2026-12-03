"""固定分割での学習、再採点による選定、全量学習による提出生成。"""

import argparse
import hashlib
import shutil
import tempfile
import time
import tomllib
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from create_split import audit_inputs, audit_path
from models import INITIAL_SHA256, INITIAL_WEIGHTS
from PIL import __version__ as pillow_version
from sklearn.metrics import roc_auc_score
from split import N_FOLDS, SEED, SPLIT_VERSION
from training import BATCH_SIZE, EPOCHS, IMAGE_SIZE, LEARNING_RATE, fit_model, load_predictor

from kumite.crossfit import FoldOutput, cross_fit_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    reserve_cv,
    select_runs,
    verify_parent_execution,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
DATA = COMP / "data"
SHARED = (
    "__init__",
    "crossfit",
    "cv_run",
    "experiments",
    "paths",
    "provenance",
    "quality_gates",
    "runs",
    "source_audit",
)


def validate_predictions(values: np.ndarray, count: int) -> None:
    if (
        values.shape != (count,)
        or not np.isfinite(values).all()
        or not ((values >= 0) & (values <= 1)).all()
    ):
        raise ValueError("Invalid probability vector")


def score(y: np.ndarray, values: np.ndarray) -> float:
    validate_predictions(values, len(y))
    return float(roc_auc_score(y, values))


def contract(split_path: Path, *, historical: bool = False):
    audit = audit_inputs(DATA, COMP / "outputs" / "reviewed-near-duplicates.csv", split_path.name)
    split_payload = split_path.read_bytes()
    if split_payload != audit.split or audit_path(split_path).read_bytes() != audit.document:
        raise ValueError("Saved split disagrees with independently rebuilt duplicate audit")
    train, query, sample = (pd.read_csv(BytesIO(payload)) for payload in audit.csvs)
    assignments = pd.read_csv(BytesIO(split_payload))
    if (
        list(train["image_name"]) != list(assignments["image_name"])
        or not train["image_name"].is_unique
    ):
        raise ValueError("Training ID order differs from fixed split")
    if list(query["image_name"]) != list(sample["image_name"]) or not query["image_name"].is_unique:
        raise ValueError("Test ID order differs from submission sample")
    folds = assignments["fold"].to_numpy()
    if set(folds) - {-1} != set(range(N_FOLDS)):
        raise ValueError("Invalid validation fold IDs")
    used = folds >= 0
    for groups in (train["patient_id"], assignments["group_id"]):
        if (
            groups.isna().any()
            or assignments.loc[used, "fold"].groupby(groups.loc[used]).nunique().gt(1).any()
        ):
            raise ValueError("Patient or duplicate group crosses folds")
    labels = train["target"].to_numpy()
    if set(labels) != {0, 1}:
        raise ValueError("Invalid targets")
    splits = [
        (np.flatnonzero(used & (folds != k)), np.flatnonzero(folds == k)) for k in range(N_FOLDS)
    ]
    if any(set(labels[rows]) != {0, 1} for pair in splits for rows in pair):
        raise ValueError("Fold lacks both classes")
    data_hash = audit.legacy_hash if historical else hashlib.sha256(audit.document).hexdigest()
    return train, query, labels, splits, data_hash, assignments, audit.images


def candidate_source(variant: str) -> SourceSpec:
    comp_relative = COMP.relative_to(REPO_ROOT).as_posix()
    return SourceSpec(
        REPO_ROOT,
        (
            "uv.lock",
            *(f"src/kumite/{module}.py" for module in SHARED),
            *(
                f"{comp_relative}/src/{module}.py"
                for module in ("experiment", "training", "models", "split", "create_split")
            ),
        ),
        {
            "variant": variant,
            "seed": SEED,
            "image_size": IMAGE_SIZE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
        },
        ("src", f"{comp_relative}/src"),
    )


def execution_contract(variant: str, data_hash: str, device: torch.device) -> ExecutionContract:
    base = variant.removesuffix("-flip")
    settings: dict[str, object] = {
        "variant": base,
        "seed": SEED,
        "cv_seed_rule": "seed + fold",
        "full_train_rows": "union of validated rows",
        "device": str(device),
        "lock_sha256": file_sha256(REPO_ROOT / "uv.lock"),
        "sources": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("training.py", "models.py")
        },
    }
    if base != "E01":
        settings.update(
            {
                "backbone": "efficientnet_b0",
                "initial_weights": INITIAL_WEIGHTS.name,
                "initial_sha256": INITIAL_SHA256,
                "torch": str(torch.__version__),
                "pillow": pillow_version,
                "accelerator": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu",
                "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "dtype": "float32",
                "optimizer": {
                    "name": "AdamW",
                    "lr": LEARNING_RATE,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "weight_decay": 0.01,
                },
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "image_size": IMAGE_SIZE,
                "positive_weight": 5 if base == "E03" else 1,
            }
        )
    return ExecutionContract(data_hash, settings)


def load_plan(path: Path) -> tuple[SelectionPlan, dict[str, str], str | None]:
    settings = tomllib.loads(path.read_text(encoding="utf-8"))
    variants: dict[str, str] = settings["variants"]
    plan = SelectionPlan(tuple(settings["candidates"]), settings["tolerance"], settings)
    if set(variants) != set(plan.candidates):
        raise ValueError("Plan candidates and variants differ")
    return plan, variants, settings.get("parent_run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    parser.add_argument("--run")
    parser.add_argument("--plan", type=Path, default=COMP / "selection.toml")
    parser.add_argument("--split", type=Path, default=COMP / "outputs" / "patient-duplicate-v1.csv")
    parser.add_argument("--receipt", type=Path, default=COMP / "outputs" / "selection.json")
    args = parser.parse_args()
    if args.action != "select" and not args.run:
        parser.error("--run is required for cv and export")
    plan, variants, parent = load_plan(args.plan)
    train, query, labels, splits, data_hash, _, digests = contract(args.split)
    assess = dense_oof(labels, splits, score, expected_shape=labels.shape, data_hash=data_hash)
    store = RunStore(COMP)
    parent_evidence: dict[str, str] = {}
    if parent is not None:
        p4_plan, _, p4_parent = load_plan(COMP / "selection.toml")
        if p4_parent is not None:
            raise ValueError("Unexpected parent in P4 plan")
        p4 = verify_selection(store, p4_plan, COMP / "outputs" / "selection.json", assess)
        if p4.winner != parent:
            raise ValueError("P6 parent is not the verified P4 winner")
        parent_evidence = p4.evidence
    if args.action == "select":
        write_selection(args.receipt, select_runs(store, plan, assess))
        return

    train_images = DATA / "jpeg" / "train"
    test_images = DATA / "jpeg" / "test"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def source_for(variant: str) -> SourceSpec:
        source = candidate_source(variant)
        execution = execution_contract(variant, data_hash, device)
        if parent is not None:
            verify_parent_execution(store, parent, execution)
        return replace(
            source,
            execution=execution,
            settings={**source.settings, "p4_evidence": parent_evidence},
        )

    if args.action == "cv":
        variant = variants[args.run]
        source = source_for(variant)
        roles_hash = array_sha256(split_roles(len(train), splits))
        inputs: dict[str, str] = {}
        if parent is not None:
            record = store.record(parent)
            if (
                record.model not in {"E00", "E03"}
                or variant.removesuffix("-flip") != record.model
                or record.data_hash != data_hash
                or record.split_hash != roles_hash
            ):
                raise ValueError("Parent CV is incompatible with the requested image ablation")
            inputs = store.input_hashes(parent, *(f"fold-{k}.model" for k in range(N_FOLDS)))
        start = time.perf_counter()
        with (
            reserve_cv(store, args.run, source, inputs, plan) as (reservation, evidence),
            tempfile.TemporaryDirectory(dir=COMP / "outputs") as temp,
        ):
            artifacts = Path(temp)
            fold_index = iter(range(N_FOLDS))

            def fit(train_ids: np.ndarray, valid_ids: np.ndarray) -> FoldOutput:
                k = next(fold_index)
                if parent is None:
                    predict = fit_model(
                        variant,
                        train.iloc[train_ids],
                        train_images,
                        digests=digests,
                        seed=SEED + k,
                        device=device,
                        save=artifacts / f"fold-{k}.model",
                    )
                else:
                    predict = load_predictor(
                        variant,
                        store.artifact_path(parent, f"fold-{k}.model"),
                        inputs[f"{parent}/fold-{k}.model"],
                        digests=digests,
                        device=device,
                    )
                predictions = predict(train.iloc[valid_ids].drop(columns="target"), train_images)
                validate_predictions(predictions, len(valid_ids))
                return FoldOutput(predictions, np.empty(0))

            result = cross_fit_splits(len(train), splits, fit)
            evaluation = Evaluation(
                "068",
                "roc_auc",
                True,
                score,
                data_hash,
                SPLIT_VERSION,
                roles_hash,
                SEED,
            )

            def write_artifacts(destination: Path) -> None:
                for path in artifacts.iterdir():
                    shutil.copyfile(path, destination / path.name)

            publish_cv_run(
                store,
                reservation,
                evaluation,
                Trial(
                    variant,
                    variant,
                    variant,
                    "2020",
                    params=dict(execution_contract(variant, data_hash, device).training),
                    inputs=inputs,
                ),
                labels,
                splits,
                result,
                time.perf_counter() - start,
                write_artifacts,
                save_query=False,
                gate=(source, evidence, labels.shape),
            )
        return

    selected = verify_selection(store, plan, args.receipt, assess)
    variant = variants[selected.winner]

    def write(destination: Path, _record: object) -> None:
        used = np.sort(np.concatenate([valid for _, valid in splits]))
        predict = fit_model(
            variant,
            train.iloc[used],
            train_images,
            digests=digests,
            seed=SEED,
            device=device,
            save=destination / "final.model",
        )
        predictions = predict(query, test_images)
        validate_predictions(predictions, len(query))
        query.assign(target=predictions)[["image_name", "target"]].to_csv(
            destination / "submission.csv", index=False
        )

    def validate(destination: Path) -> None:
        result = pd.read_csv(destination / "submission.csv")
        if list(result.columns) != ["image_name", "target"] or list(result["image_name"]) != list(
            query["image_name"]
        ):
            raise ValueError("Submission contract mismatch")
        saved = result["target"].to_numpy(dtype=np.float64)
        validate_predictions(saved, len(query))
        weights = destination / "final.model"
        metadata = weights.with_suffix(".metadata.joblib")
        predict = load_predictor(
            variant,
            weights,
            file_sha256(weights),
            digests=digests,
            device=device,
            metadata_digest=file_sha256(metadata)
            if variant.removesuffix("-flip") == "E02"
            else None,
        )
        if not np.allclose(saved, predict(query, test_images), rtol=0, atol=1e-7):
            raise ValueError("Reloaded model predictions differ from submission")

    required = ("submission.csv", "final.model")
    if variant.removesuffix("-flip") == "E02":
        required += ("final.metadata.joblib",)
    publish_export(
        store,
        args.run,
        plan=plan,
        receipt=args.receipt,
        assess=assess,
        source=source_for(variant),
        write=write,
        required_outputs=required,
        validate_outputs=validate,
    )


if __name__ == "__main__":
    main()
