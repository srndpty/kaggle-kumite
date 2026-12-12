"""Publish selected #075 detector and audit actual CSV/holdout semantics."""

import argparse
import csv
import json
import math
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import torch
from assets import ROOT, dicom_bytes, load_active, load_test_digests, partition_ids, registration
from cv import (
    DEVICE,
    assess_for,
    dump,
    filtered,
    get_dependency,
    independence,
    load_checkpoint,
    predict_fold,
    register_assets,
    run_map,
    saved_checkpoint,
    train_model,
)
from detector import Letterbox, capture_roi_before_nms, model_at
from inference import candidate_batch
from plan import stage_plan
from prepare import SOURCE, verify
from preprocess import normalized_dicom
from review_gates import audit_holdout
from runtime import EXECUTION_FILES, Data, Prediction, read_predictions, score_predictions, software
from stages import adopt_stage
from torchvision.models.detection import FasterRCNN

from kumite.contracts import (
    ArtifactContract,
    ArtifactRole,
    CheckRecorder,
    JsonSchema,
    ReconcilerContract,
    TableSchema,
    ValidatorContract,
)
from kumite.experiments import ExperimentRecord
from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import publish_export
from kumite.runs import RunStore

SUBMISSION = "submission.csv"
TEST_PRED = "test-predictions.json"
# Keep prediction JSON distinct from the gate's holdout-evidence filename convention.
HOLDOUT = "isolated-predictions.json"
EVIDENCE = "holdout-evidence.json"
MODEL = "final.pt"
BUDGET = "training-budget.json"
EXPORT_FILES = ("src/export075.py", "src/review_gates.py")


def replay_parity_inputs(
    holdout: dict[str, Prediction], test: dict[str, Prediction]
) -> dict[str, object]:
    """Compare in the persisted JSON representation, including candidate order."""
    return cast(
        dict[str, object],
        json.loads(json.dumps({"holdout": holdout, "test": test}, allow_nan=False)),
    )


def submission_rows(
    predictions: dict[str, Prediction], ids: tuple[str, ...]
) -> list[tuple[str, str]]:
    if set(predictions) != set(ids) or len(ids) != len(set(ids)):
        raise ValueError("submission predictions differ from official sample IDs")
    rows = []
    for key in ids:
        row = predictions[key]
        values: list[str] = []
        for label, score, (x0, y0, x1, y1) in row["candidates"]:
            if (
                type(label) is not int
                or label not in range(15)
                or not math.isfinite(score)
                or not 0 <= score <= 1
                or not 0 <= x0 < x1 <= row["width"]
                or not 0 <= y0 < y1 <= row["height"]
                or (label == 14 and (x0, y0, x1, y1) != (0, 0, 1, 1))
            ):
                raise ValueError("invalid submission geometry or score")
            values.extend(
                (
                    str(label),
                    repr(float(score)),
                    str(math.floor(x0)),
                    str(math.floor(y0)),
                    str(math.ceil(x1)),
                    str(math.ceil(y1)),
                )
            )
        if not values:
            raise ValueError("empty submission row")
        rows.append((key, " ".join(values)))
    return rows


def write_submission(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("image_id", "PredictionString"))
        writer.writerows(rows)


def compare_submission(
    path: Path, predictions: dict[str, Prediction], ids: tuple[str, ...]
) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    expected = submission_rows(predictions, ids)

    def normalize(value: str) -> list[tuple[int, float, int, int, int, int]]:
        tokens = value.split()
        return [
            (int(a), float(b), int(c), int(d), int(e), int(f))
            for a, b, c, d, e, f in zip(*(iter(tokens),) * 6, strict=True)
        ]

    if header != ["image_id", "PredictionString"] or len(rows) != len(expected):
        raise ValueError("submission CSV differs from the expectation")
    for actual, (key, value) in zip(rows, expected, strict=True):
        if len(actual) != 2 or actual[0] != key or normalize(actual[1]) != normalize(value):
            raise ValueError("submission CSV predictions differ from expected predictions")


def reconcile_holdout(
    directory: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, object]:
    bundle, annotations = load_active(
        input_paths["annotations"], input_paths["split"], registration()
    )
    observed = json.loads(
        checked_bytes(input_paths["metadata"], cast(str, settings["metadata_sha256"]))
    )["train"]
    dimensions = {key: (int(item["cols"]), int(item["rows"])) for key, item in observed.items()}
    # These scoring-only values are never used as inference inputs.
    data = Data(
        input_paths["annotations"],
        input_paths["split"],
        directory,
        directory,
        bundle,
        annotations,
        dimensions,
        "",
        "",
    )
    ids = tuple(cast(list[str], settings["test_ids"]))
    compare_submission(directory / SUBMISSION, read_predictions(directory / TEST_PRED), ids)
    _, holdout = partition_ids(data.active, "holdout")
    score = score_predictions(data, read_predictions(directory / HOLDOUT), holdout)
    return {"metric": "reader-linkage-proxy-v2", "images": len(holdout), "score": score}


def verified_source(data: Data, store: RunStore, winner: str):
    execution = get_dependency(store, winner)
    recipe = cast(dict[str, object], store.record(winner).params["effective"])
    if execution.data_hash != data.data_hash or execution.training["settings"] != recipe:
        raise ValueError("chosen CV execution does not match the registered data or recipe")
    return replace(SOURCE, files=EXECUTION_FILES, settings=recipe, execution=execution)


def predict_test(
    model: FasterRCNN,
    data: Data,
    test: dict[str, str],
    settings: Mapping[str, object],
) -> dict[str, Prediction]:
    model.eval()
    capture_roi_before_nms(model)
    resolution = cast(int, settings["resolution"])
    percentile = settings["normalize"] != "linear representable DICOM range"
    result: dict[str, Prediction] = {}
    keys = list(test)
    with ZipFile(data.archive) as archive:
        for pos in range(0, len(keys), 4):
            batch = keys[pos : pos + 4]
            transforms, images = [], []
            for key in batch:
                gray = torch.from_numpy(
                    normalized_dicom(
                        dicom_bytes(archive, key, test[key], test=True), percentile=percentile
                    )
                )
                layout = Letterbox(gray.shape[1], gray.shape[0], resolution)
                transforms.append(layout)
                images.append(layout.image(gray).to(DEVICE))
            predicted = candidate_batch(model, images, transforms, tta=settings["tta"] != "off")
            for key, layout, candidates in zip(batch, transforms, predicted, strict=True):
                result[key] = {
                    "width": layout.width,
                    "height": layout.height,
                    "candidates": candidates,
                }
    return filtered(result, cast(float, settings["nms"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "audit"))
    for name in ("annotations", "split", "archive", "weights", "sample", "test-inventory"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--attempt", default="")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-id", default="F00")
    args = parser.parse_args()
    data = Data.read(args.annotations, args.split, args.archive, args.weights)
    test = load_test_digests(args.sample, args.test_inventory, registration())
    test_ids = tuple(test)
    cv = RunStore(ROOT)
    exports = RunStore(ROOT / "outputs" / "exports")
    suffix = "-" + args.attempt if args.attempt else ""
    assess = assess_for(data)
    p4 = stage_plan("P4", run_map("P4", suffix))
    p4_path = ROOT / "outputs" / "selection" / f"p4{suffix}.json"
    from kumite.quality_gates import verify_selection

    ref = verify_selection(cv, p4, p4_path, assess)
    p6 = stage_plan(
        "P6", run_map("P6", suffix), p4_recipe=str(cv.record(ref.winner).params["recipe"])
    )
    p6_path = p4_path.with_name(f"p6{suffix}.json")
    chosen = adopt_stage(cv, p4, p4_path, p6, p6_path, assess)
    receipt = p4_path if chosen.plan == p4 else p6_path
    source = verified_source(data, cv, chosen.winner)
    export_source = replace(source, files=(*source.files, *EXPORT_FILES))
    roles: dict[str, ArtifactRole] = {
        SUBMISSION: "submission",
        MODEL: "model",
        HOLDOUT: "holdout_prediction",
        EVIDENCE: "holdout_evidence",
    }
    contract = ArtifactContract(
        rules={
            SUBMISSION: TableSchema(
                ("image_id", "PredictionString"), id_column="image_id", expected_ids=test_ids
            ),
            MODEL: ValidatorContract("export_checkpoint", export_source, saved_checkpoint),
            TEST_PRED: JsonSchema(min_items=len(test), max_items=len(test)),
            HOLDOUT: JsonSchema(min_items=1),
            EVIDENCE: JsonSchema(required_keys=("metric", "images", "score")),
            BUDGET: JsonSchema(min_items=1),
        },
        roles=roles,
    )
    metadata = ROOT / "outputs" / "p2-review" / "dicom.json"
    observation = json.loads((ROOT / "review-eda.json").read_bytes())
    reconcile = ReconcilerContract(
        "holdout_and_submission",
        export_source,
        reconcile_holdout,
        settings={
            "test_ids": list(test_ids),
            "metadata_sha256": observation["input_sha256"]["dicom"],
        },
        input_paths={"annotations": data.annotations, "split": data.split, "metadata": metadata},
    )
    reconcilers = {EVIDENCE: reconcile}
    _, holdout = partition_ids(data.active, "holdout")

    def post_score() -> float:
        path = exports.artifact_path(args.run_id, HOLDOUT)
        return score_predictions(data, read_predictions(path), holdout)

    if args.action == "audit":
        score = audit_holdout(
            cv,
            exports,
            args.run_id,
            chosen.plan,
            receipt,
            assess,
            contract,
            reconcilers,
            post_score,
        )
        print({"verified_holdout": score, "selected": chosen.winner})
        return

    training = get_dependency(cv, chosen.winner).training
    if training["runtime"] != software() or training["loader_workers"] != args.workers:
        raise ValueError("export load/runtime differs from the chosen CV contract")
    settings = source.settings
    kept: list[FasterRCNN] = []

    def write(path: Path, winner: ExperimentRecord) -> None:
        if winner.run_id != chosen.winner:
            raise ValueError("export selection changed")
        torch.manual_seed(75)
        model = model_at(cast(int, settings["resolution"]), data.weights, DEVICE)
        budget = train_model(model, data, "holdout", settings, args.workers)
        torch.save(model.state_dict(), path / MODEL)
        kept.append(model)
        now = time.perf_counter()
        hold = filtered(
            predict_fold(model, data, holdout, settings, args.workers), cast(float, settings["nms"])
        )
        predictions = predict_test(model, data, test, settings)
        dump(path / HOLDOUT, hold)
        dump(path / TEST_PRED, predictions)
        write_submission(path / SUBMISSION, submission_rows(predictions, test_ids))
        dump(path / EVIDENCE, reconcile(path))
        dump(path / BUDGET, {**budget, "inference_seconds": time.perf_counter() - now})

    def checks(path: Path, recorder: CheckRecorder) -> None:
        register_assets(recorder, data)
        recorder.run(
            "grouped_split",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data.data_hash},
            check=lambda: (
                verify(data.active["images"], {row["image_id"] for row in data.rows}),
                {"holdout": len(holdout)},
            )[1],
        )
        recorder.run(
            "label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": data.data_hash},
            check=lambda: independence(
                data, settings["training_truth"] != "exact coordinate union"
            ),
        )
        original = kept.pop()
        del original
        reload: list[FasterRCNN] = []

        def load() -> dict[str, object]:
            loaded = model_at(cast(int, settings["resolution"]), data.weights, DEVICE)
            load_checkpoint(loaded, path / MODEL, file_sha256(path / MODEL))
            reload.append(loaded)
            return {"strict_export_reload": True}

        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            check=load,
            subject_paths={"weights": data.weights, MODEL: path / MODEL},
        )
        model = reload.pop()
        replay_hold = filtered(
            predict_fold(model, data, holdout, settings, args.workers), cast(float, settings["nms"])
        )
        replay_test = predict_test(model, data, test, settings)
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_paths={TEST_PRED: path / TEST_PRED},
            check=lambda: {"raw_boundaries": "RPN and ROI"},
        )
        recorder.run(
            "raw_detection_values",
            kind="invariant",
            boundary="pre_postprocess",
            subject_paths={HOLDOUT: path / HOLDOUT},
            check=lambda: {"images": len(replay_hold)},
        )
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="saved",
            right_label="reloaded",
            left={
                "holdout": read_predictions(path / HOLDOUT),
                "test": read_predictions(path / TEST_PRED),
            },
            right=replay_parity_inputs(replay_hold, replay_test),
            subject_paths={name: path / name for name in (MODEL, HOLDOUT, SUBMISSION)},
        )

    publish_export(
        cv,
        args.run_id,
        plan=chosen.plan,
        receipt=receipt,
        assess=assess,
        source=source,
        write=write,
        required_outputs=(MODEL, SUBMISSION, HOLDOUT, EVIDENCE),
        validate_outputs=lambda path: compare_submission(
            path / SUBMISSION, read_predictions(path / TEST_PRED), test_ids
        ),
        export_files=EXPORT_FILES,
        check_outputs=checks,
        artifact_contract=contract,
        reconcilers=reconcilers,
    )
    print(f"Published {args.run_id} from {chosen.winner}")


if __name__ == "__main__":
    main()
