"""確定した候補を再学習し、隔離動画と公式サンプルで検証する。"""

import argparse
import csv
import io
import json
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile

import numpy as np
import torch
from audit import COMP, Annotation
from evaluation import Frame, PreviousFrame, detection_counts, f2_score, validate_box
from experiment import (
    ANNOTATIONS,
    ARCHIVE,
    DATA,
    OUT,
    REPO,
    SIZE,
    SPLITS,
    infer,
    load_design,
    load_plan,
    make_assessor,
    read_predictions,
    recipe_for,
    save_predictions,
    source_spec,
)
from reef_model import (
    DEVICE,
    WEIGHT_NAME,
    WEIGHT_SHA,
    Recipe,
    architecture,
    check_raw_head,
    fit,
    predict,
)
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from kumite.contracts import (
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    ReconcilerContract,
    TableSchema,
    ValidatorContract,
)
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec, publish_export, verify_export, verify_selection
from kumite.runs import RunStore

MODEL = "reef.pt"
PREDICTIONS = "predictions.json"
EVIDENCE = "holdout_evidence.json"
SAMPLE = "sample_submission.csv"
NOTEBOOK = "replay.ipynb"
OUTPUTS = (MODEL, PREDICTIONS, EVIDENCE, SAMPLE, NOTEBOOK)


def load_model(path: Path, recipe: Recipe) -> FasterRCNN:
    model = architecture(recipe)
    model.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.roi_heads.box_predictor.register_forward_hook(check_raw_head)
    return model.to(DEVICE).eval()


def write_sample(model: FasterRCNN, recipe: Recipe, path: Path) -> None:
    sample_path = DATA / "example_test.npy"
    raw = io.BytesIO(sample_path.read_bytes())
    if is_zipfile(raw):
        with ZipFile(raw) as archive:
            raw = io.BytesIO(archive.read(sample_path.name))
    images = np.load(raw, allow_pickle=False)
    with (DATA / "test.csv").open(encoding="utf-8-sig", newline="") as stream:
        frames = list(csv.DictReader(stream))
    with (DATA / "example_sample_submission.csv").open(encoding="utf-8-sig", newline="") as stream:
        template = list(csv.DictReader(stream))
    if images.dtype != np.uint8 or images.shape != (len(frames), SIZE[1], SIZE[0], 3):
        raise ValueError("Unexpected official sample image schema")
    carry = PreviousFrame()
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_num", "annotations"))
        for index, (pixels, frame, row) in enumerate(zip(images, frames, template, strict=True)):
            if int(row["row_num"]) != index:
                raise ValueError("Sample row order differs from the template")
            image = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
            observed = predict(model, image, recipe.threshold)
            key = Frame(int(frame["video_id"]), int(frame["video_frame"]), int(frame["sequence"]))
            detected = carry.update(key, observed) if recipe.carries else observed
            writer.writerow(
                (
                    index,
                    " ".join(
                        " ".join(str(value) for value in (entry.confidence, *entry.box))
                        for entry in detected
                    ),
                )
            )


def validate_sample(path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["row_num", "annotations"]:
            raise ValueError("Unexpected sample submission columns")
        rows = list(reader)
    if [row["row_num"] for row in rows] != ["0", "1", "2"]:
        raise ValueError("Unexpected sample submission IDs")
    for row in rows:
        values = [float(value) for value in row["annotations"].split()]
        if len(values) % 5:
            raise ValueError("Incomplete prediction in sample replay")
        for confidence, x, y, w, h in zip(*(iter(values),) * 5, strict=True):
            if not 0 <= confidence <= 1:
                raise ValueError("Invalid score in sample replay")
            validate_box((x, y, w, h), *SIZE)


def replay_notebook(recipe_name: str) -> dict[str, object]:
    source = [
        "import subprocess, sys\n",
        "from pathlib import Path\n",
        "root = Path.cwd()  # Run this notebook from the repository root.\n",
        "export = Path(input('Export directory: ')).resolve()\n",
        "script = root / 'competitions/076-tensorflow-great-barrier-reef/src/export_reef.py'\n",
        f"subprocess.run([sys.executable, str(script), 'replay', '--recipe', {recipe_name!r}, "
        "'--checkpoint', str(export / 'reef.pt'), '--sample-output', "
        "str(export.parent / 'sample-replayed.csv')], check=True)\n",
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "cells": [
            {
                "id": "reef-replay",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source,
            }
        ],
    }


def holdout_evidence(directory: Path, holdout_rows: Sequence[Annotation]) -> Mapping[str, object]:
    predictions = read_predictions(directory / PREDICTIONS)
    truth = {row.image_id: row.boxes for row in holdout_rows}
    if [key for key, _ in predictions] != list(truth):
        raise ValueError("Holdout predictions do not match the isolated frame IDs")
    counts = detection_counts(truth, predictions, dict.fromkeys(truth, SIZE))
    return {
        "video": holdout_rows[0].frame.video,
        "frames": len(holdout_rows),
        "predictions_sha256": file_sha256(directory / PREDICTIONS),
        "counts": [list(item) for item in counts],
        "f2": f2_score(counts),
    }


def validate_checkpoint(path: Path) -> Mapping[str, str]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not state or not all(bool(torch.isfinite(value).all()) for value in state.values()):
        raise ValueError("Malformed checkpoint")
    return {"checkpoint_sha256": file_sha256(path)}


def reconcile_holdout(directory: Path, *, input_paths: Mapping[str, Path]) -> Mapping[str, object]:
    from audit import read_annotations

    split = json.loads(input_paths["split"].read_text(encoding="utf-8"))
    isolated = [
        row
        for row in read_annotations(input_paths["annotations"])
        if row.frame.video == split["holdout_video"]
    ]
    return holdout_evidence(directory, isolated)


def export(run_id: str, *, verify_only: bool) -> Path:
    annotations, holdout, folds = load_design()
    archive_hash, annotations_hash, split_hash = map(file_sha256, (ARCHIVE, ANNOTATIONS, SPLITS))
    data_hash = sha256(f"{archive_hash}:{annotations_hash}".encode("ascii")).hexdigest()
    plan = load_plan("p6")
    validation = [ids for _, ids in folds]
    development_ids = {key for group in validation for key in group}
    development = [row for row in annotations if row.image_id in development_ids]
    isolated = [row for row in annotations if row.frame.video == holdout]
    assess = make_assessor(
        {row.image_id: row for row in annotations}, validation, data_hash, split_hash
    )
    store = RunStore(COMP)
    receipt = OUT / "selection-p6.json"
    selected = verify_selection(store, plan, receipt, assess)
    recipe_name = selected.winner.split("-")[0]
    recipe = recipe_for(recipe_name)
    source = source_spec(recipe, "p6", data_hash, split_hash)

    validation_source = SourceSpec(
        REPO,
        tuple(
            path.relative_to(REPO).as_posix()
            for path in (
                Path(__file__),
                Path(__file__).with_name("audit.py"),
                Path(__file__).with_name("evaluation.py"),
                Path(__file__).with_name("experiment.py"),
            )
        ),
        {},
    )
    reconcile = ReconcilerContract(
        "reef_holdout_v1",
        validation_source,
        reconcile_holdout,
        input_paths={"annotations": ANNOTATIONS, "split": SPLITS},
    )

    def validate(path: Path) -> None:
        reconcile(path)
        validate_sample(path / SAMPLE)
        if json.loads((path / NOTEBOOK).read_text(encoding="utf-8")) != replay_notebook(
            recipe_name
        ):
            raise ValueError("Unexpected replay Notebook code")

    contract = ArtifactContract(
        rules={
            MODEL: ValidatorContract(
                "reef_checkpoint_v1",
                validation_source,
                validate_checkpoint,
            ),
            PREDICTIONS: JsonSchema(
                root_type="array", min_items=len(isolated), max_items=len(isolated)
            ),
            EVIDENCE: JsonSchema(
                required_keys=("video", "frames", "predictions_sha256", "counts", "f2")
            ),
            NOTEBOOK: JsonSchema(required_keys=("nbformat", "cells", "metadata")),
            SAMPLE: TableSchema(
                columns=("row_num", "annotations"),
                id_column="row_num",
                expected_rows=3,
                expected_ids=["0", "1", "2"],
            ),
        },
        roles={
            MODEL: "model",
            PREDICTIONS: "holdout_prediction",
            EVIDENCE: "holdout_evidence",
            SAMPLE: "submission",
        },
    )
    if verify_only:
        verify_export(
            RunStore(OUT / "exports"),
            run_id,
            artifact_contract=contract,
            reconcilers={EVIDENCE: reconcile},
            require_level="semantic_reverified",
        )
        return OUT / "exports"

    def write(path: Path, winner: ExperimentRecord) -> None:
        if winner.run_id != selected.winner:
            raise ValueError("Export winner differs from the verified selection")
        with ZipFile(ARCHIVE) as archive:
            model = fit(archive, development, recipe, DATA / WEIGHT_NAME)
            torch.save(model.state_dict(), path / MODEL)
            save_predictions(path / PREDICTIONS, infer(model, archive, isolated, recipe))
            write_sample(model, recipe, path / SAMPLE)
        (path / EVIDENCE).write_text(json.dumps(reconcile(path), allow_nan=False), encoding="utf-8")
        (path / NOTEBOOK).write_text(
            json.dumps(replay_notebook(recipe_name), indent=2), encoding="utf-8"
        )
        if file_sha256(ARCHIVE) != archive_hash or file_sha256(ANNOTATIONS) != annotations_hash:
            raise ValueError("Source data changed during export")

    def checks(path: Path, recorder: CheckRecorder) -> None:
        checkpoint = path / MODEL
        model = load_model(checkpoint, recipe)
        recorder.register_asset_hashes(
            {"torchvision_coco": WEIGHT_SHA, "official_archive": archive_hash}
        )
        recorder.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"official_archive": archive_hash, "torchvision_coco": WEIGHT_SHA},
            check=lambda: {"origin": "Kaggle and Torchvision"},
        )
        recorder.run(
            "video_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"split": split_hash, "data_hash": data_hash},
            check=lambda: {"holdout": holdout, "development_rows": len(development)},
        )
        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"checkpoint": checkpoint},
            subject_hashes={"torchvision_coco": WEIGHT_SHA},
            check=lambda: {"state_entries": len(model.state_dict())},
        )
        with ZipFile(ARCHIVE) as archive:
            reloaded = infer(model, archive, isolated, recipe)
        original = read_predictions(path / PREDICTIONS)
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_paths={"predictions": path / PREDICTIONS},
            check=lambda: {"frames": len(reloaded)},
        )
        left = np.asarray(
            [(*entry.box, entry.confidence) for _, group in original for entry in group]
        )
        right = np.asarray(
            [(*entry.box, entry.confidence) for _, group in reloaded for entry in group]
        )
        if [(key, len(group)) for key, group in original] != [
            (key, len(group)) for key, group in reloaded
        ]:
            raise ValueError("Reloaded model predictions changed frame IDs or box counts")
        np.testing.assert_allclose(left, right, atol=1e-6, rtol=0.0)
        # Validate the published sample bytes through the same reloaded model.
        with TemporaryDirectory() as temporary:
            sample_path = Path(temporary) / SAMPLE
            write_sample(model, recipe, sample_path)
            replayed = sample_path.read_bytes()
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=np.frombuffer((path / SAMPLE).read_bytes(), dtype=np.uint8),
            right=np.frombuffer(replayed, dtype=np.uint8),
            left_label="training_model",
            right_label="reloaded_model",
            atol=0.0,
            rtol=0.0,
            subject_paths={name: path / name for name in (MODEL, PREDICTIONS, SAMPLE)},
        )

    return publish_export(
        store,
        run_id,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=source,
        write=write,
        required_outputs=OUTPUTS,
        validate_outputs=validate,
        export_files=(Path(__file__).relative_to(REPO).as_posix(),),
        check_outputs=checks,
        artifact_contract=contract,
        reconcilers={EVIDENCE: reconcile},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "verify", "replay"))
    parser.add_argument("--run-id", default="final")
    parser.add_argument("--recipe")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sample-output", type=Path)
    args = parser.parse_args()
    if args.action == "replay":
        if not (args.checkpoint and args.sample_output and args.recipe):
            parser.error("replay requires --recipe, --checkpoint, and --sample-output")
        recipe = recipe_for(args.recipe)
        write_sample(load_model(args.checkpoint, recipe), recipe, args.sample_output)
    else:
        print(export(args.run_id, verify_only=args.action == "verify"))


if __name__ == "__main__":
    main()
