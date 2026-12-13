"""選定証跡とソース照合後の隔離採点・提出作成。"""

import argparse
import csv
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile

import numpy as np
import torch
from experiment import (
    COMP,
    DATA,
    REPO,
    STORE,
    CVData,
    counts,
    data_hash,
    load_plan,
    metrics,
    recipe_for,
    source_for,
)
from fragments import HOLDOUT, MANIFEST, VerifiedFragment, cv_sources
from ink_model import fit, infer, load_volume
from PIL import Image
from submission import predict_submission, restored

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    JsonSchema,
    ReconcilerContract,
    TableSchema,
    ValidatorContract,
)
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import (
    SourceSpec,
    audit_export,
    create_export_recorder,
    publish_export,
    verify_selection,
)
from kumite.rle import parse
from kumite.runs import RunStore

MODEL = "weights.pt"
PRED = "isolated.npy"
EVIDENCE = "isolated-metrics.json"
CSV = "submission.csv"
PROFILE = "training.json"
ARTIFACTS = (MODEL, PRED, EVIDENCE, CSV, PROFILE)
EXPORT_FILES = tuple(
    (COMP / "src" / name).relative_to(REPO).as_posix() for name in ("finalize.py", "submission.py")
)
EXPORT_STORE = RunStore(COMP / "outputs" / "exports")


def official_label_digest() -> str:
    output = COMP / "outputs" / "official-holdout-label.sha256"
    if output.exists():
        return output.read_text(encoding="utf-8").strip()
    with TemporaryDirectory(dir=COMP / "outputs") as directory:
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "vesuvius-challenge-ink-detection",
                "-f",
                "train%2F3%2Finklabels.png",
                "-p",
                directory,
                "-q",
            ],
            check=True,
        )
        (downloaded,) = Path(directory).iterdir()
        if is_zipfile(downloaded):
            with ZipFile(downloaded) as archive:
                reference = Path(directory) / "inklabels.png"
                reference.write_bytes(archive.read("inklabels.png"))
        else:
            reference = downloaded
        digest = file_sha256(reference)
    output.write_text(digest + "\n", encoding="utf-8")
    return digest


def holdout_fragment(label_hash: str) -> VerifiedFragment:
    source = json.loads(MANIFEST.read_bytes())[HOLDOUT]
    return VerifiedFragment(DATA / HOLDOUT, {**source, "inklabels.png": label_hash})


def evidence(directory: Path, *, settings: Mapping[str, object]) -> Mapping[str, object]:
    digest = str(settings["labels_sha256"])
    fragment = holdout_fragment(digest)
    valid = fragment.read_valid()
    truth = fragment.read_labels(valid.shape)[valid]
    probability = np.load(directory / PRED, mmap_mode="r", allow_pickle=False)
    values = counts(probability, truth)
    tp, predicted, positive, total = (int(value) for value in values)
    return {
        "fragment": HOLDOUT,
        "labels_sha256": digest,
        "prediction_sha256": file_sha256(directory / PRED),
        "counts": {
            "tp": tp,
            "fp": predicted - tp,
            "fn": positive - tp,
            "tn": total - positive - predicted + tp,
        },
        **metrics(values),
    }


def validate_checkpoint(path: Path) -> Mapping[str, str]:
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (
        not isinstance(state, dict)
        or not state
        or any(
            not isinstance(value, torch.Tensor) or not torch.isfinite(value).all().item()
            for value in state.values()
        )
    ):
        raise ValueError("保存重みのスキーマが不正です")
    return {"checkpoint": file_sha256(path)}


def validate_submission(path: Path) -> None:
    with (path / CSV).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            shape_path = COMP / "data" / "test" / row["Id"] / "mask.png"
            with Image.open(shape_path) as image:
                parse(row["Predicted"], (image.height, image.width))


def execute(plan_path: Path, receipt: Path, *, verify_only: bool) -> Path:
    data = CVData(cv_sources(DATA, 0))
    plan = load_plan(plan_path)
    selected = verify_selection(STORE, plan, receipt, data.assess)
    recipe = recipe_for(selected.winner, plan)
    source = source_for(recipe, plan_path)
    cv_evidence = json.loads(STORE.artifact_path(selected.winner, "cv_evidence.json").read_bytes())
    sealed_source = cv_evidence["source"]
    if sealed_source != source.snapshot():
        raise ValueError("選定 run のソースと現在の契約が一致しません")

    label_hash = official_label_digest()
    fragment = holdout_fragment(label_hash)
    valid = fragment.read_valid()
    run_id = "final-099"
    validation_source = SourceSpec(
        REPO, (*source.files, *EXPORT_FILES), source.settings, source.import_roots, source.execution
    )
    reconcile = ReconcilerContract(
        "vesuvius_holdout_v1", validation_source, evidence, settings={"labels_sha256": label_hash}
    )
    contract = ArtifactContract(
        {
            MODEL: ValidatorContract("vesuvius_model_v1", validation_source, validate_checkpoint),
            PRED: ArraySchema((int(valid.sum()),), "float32", min_value=0.0, max_value=1.0),
            EVIDENCE: JsonSchema(
                required_keys=(
                    "fragment",
                    "labels_sha256",
                    "prediction_sha256",
                    "counts",
                    "f05",
                    "precision",
                    "recall",
                    "positive_rate",
                )
            ),
            PROFILE: JsonSchema(required_keys=("training_sec", "peak_vram_mib", "parameters")),
            CSV: TableSchema(
                ("Id", "Predicted"), id_column="Id", expected_ids=("a", "b"), expected_rows=2
            ),
        },
        roles={
            MODEL: "model",
            PRED: "holdout_prediction",
            EVIDENCE: "holdout_evidence",
            CSV: "submission",
        },
    )
    if verify_only:
        audit_export(
            EXPORT_STORE,
            run_id,
            artifact_contract=contract,
            reconcilers={EVIDENCE: reconcile},
            require_level="semantic_reverified",
            expected_selection=selected,
        )
        return EXPORT_STORE.artifact_path(run_id, EVIDENCE).parent

    recorder = create_export_recorder(STORE, run_id, source, export_files=EXPORT_FILES)

    def write(directory: Path, winner) -> None:
        if winner.run_id != selected.winner:
            raise ValueError("選定済みレシピが一致しません")
        subject = {"cv_data": data_hash(), "labels_sha256": label_hash}
        real_truth = []

        def verify_isolation() -> dict[str, object]:
            real_truth.append(fragment.read_labels(valid.shape)[valid])
            return {"training": list(data.fragments), "holdout": HOLDOUT}

        recorder.run(
            "fragment_isolation",
            kind="invariant",
            boundary="prepare",
            subject_hashes=subject,
            check=verify_isolation,
        )
        training = [
            (data.volume(key, recipe.depth), data.valid[key], data.labels[key])
            for key in sorted(data.fragments)
        ]
        model, profile = fit(training, recipe)
        del training
        torch.save(model.state_dict(), directory / MODEL)
        volume = load_volume(fragment, recipe.depth, valid.shape)
        shape = list(volume.shape)
        recorder.run(
            "surface_volume_alignment",
            kind="invariant",
            boundary="prepare",
            subject_hashes=subject,
            check=lambda: {"shape": shape},
        )
        prediction = infer(model, volume, valid, recipe)[valid]
        counts(prediction, real_truth[0])
        np.save(directory / PRED, prediction, allow_pickle=False)
        recorder.run(
            "valid_pixel_coverage",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes=subject,
            check=lambda: {"pixels": int(prediction.size)},
        )
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={**subject, "probability": array_sha256(prediction)},
            check=lambda: {"pixels": int(prediction.size)},
        )
        checkpoint = directory / MODEL
        portable = restored(checkpoint, recipe, "cuda")
        replay = infer(portable, volume, valid, recipe)[valid]
        del volume
        model_inputs = {MODEL: checkpoint, PRED: directory / PRED}
        recorder.verify_parity(
            "execution_path_parity",
            boundary="pre_postprocess",
            left_label="local",
            left=prediction,
            right_label="portable",
            right=replay,
            subject_paths=model_inputs,
        )
        predict_submission(portable, COMP / "data", directory / CSV, recipe)
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="before_save",
            left=prediction,
            right_label="reloaded",
            right=replay,
            subject_paths={**model_inputs, CSV: directory / CSV},
        )
        (directory / EVIDENCE).write_text(
            json.dumps(reconcile(directory), indent=2) + "\n", encoding="utf-8"
        )
        (directory / PROFILE).write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    return publish_export(
        STORE,
        run_id,
        plan=plan,
        receipt=receipt,
        assess=data.assess,
        source=source,
        write=write,
        required_outputs=ARTIFACTS,
        validate_outputs=validate_submission,
        export_files=EXPORT_FILES,
        recorder=recorder,
        artifact_contract=contract,
        reconcilers={EVIDENCE: reconcile},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(execute(args.plan, args.receipt, verify_only=args.verify))


if __name__ == "__main__":
    main()
