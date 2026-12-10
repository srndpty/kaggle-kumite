"""公開済み予測から検出誤りを再集計し、証跡と集計コードに結び付ける。"""

import argparse
import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from audit import COMP, Annotation
from evaluation import Detection, PreviousFrame, detection_counts, f2_score, iou, matched_labels
from experiment import (
    ANNOTATIONS,
    ARCHIVE,
    OOF,
    OUT,
    SIZE,
    SPLITS,
    load_design,
    make_assessor,
    oof_contract,
    read_predictions,
)
from export_reef import EVIDENCE, PREDICTIONS, SAMPLE, export

from kumite.contracts import AnalysisManifest, write_analysis_bundle
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore

SMALL_AREA = 32**2
DIAGNOSTIC_IOU = 0.5


def diagnostics(
    annotations: Sequence[Annotation],
    predictions: list[tuple[str, list[Detection]]],
) -> dict[str, object]:
    truth = {row.image_id: row.boxes for row in annotations}
    counts = detection_counts(truth, predictions, dict.fromkeys(truth, SIZE))
    small = seen_small = empty_fp = 0
    for key, detections in predictions:
        boxes = truth[key]
        if not boxes:
            empty_fp += len(detections)
            continue
        small_indices = {index for index, box in enumerate(boxes) if box[2] * box[3] < SMALL_AREA}
        ordered = sorted(detections, key=lambda item: -item.confidence)
        matched = matched_labels(
            [[iou(guess.box, box) for box in boxes] for guess in ordered],
            len(boxes),
            DIAGNOSTIC_IOU,
        )
        small += len(small_indices)
        seen_small += len(small_indices & matched)
    return {
        "f2": f2_score(counts),
        "counts": [list(item) for item in counts],
        "empty_frame_false_positives": empty_fp,
        "small_labels": small,
        "small_missed_at_iou_0_5": small - seen_small,
    }


def compare_carry(
    annotations: Sequence[Annotation],
    predictions: list[tuple[str, list[Detection]]],
) -> dict[str, object]:
    frames = {row.image_id: row.frame for row in annotations}
    continuation = PreviousFrame()
    replayed = [
        (key, list(continuation.update(frames[key], observed))) for key, observed in predictions
    ]
    groups = {
        str(video): [row for row in annotations if row.frame.video == video]
        for video in sorted({row.frame.video for row in annotations})
    }
    groups["all"] = list(annotations)
    by_video: dict[str, object] = {}
    for group, rows in groups.items():
        ids = {row.image_id for row in rows}
        by_video[group] = {
            "base": diagnostics(rows, [item for item in predictions if item[0] in ids]),
            "carry": diagnostics(rows, [item for item in replayed if item[0] in ids]),
        }
    return by_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--export-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    annotations, holdout, folds = load_design()
    by_id = {row.image_id: row for row in annotations}
    validations = [ids for _, ids in folds]
    valid_rows = [by_id[key] for ids in validations for key in ids]
    data_hash = sha256(
        f"{file_sha256(ARCHIVE)}:{file_sha256(ANNOTATIONS)}".encode("ascii")
    ).hexdigest()
    split_hash = file_sha256(SPLITS)
    assess = make_assessor(by_id, validations, data_hash, split_hash)
    store = RunStore(COMP)
    inputs: dict[str, dict[str, str]] = {}
    results: dict[str, object] = {}
    for run_id in args.run_ids:
        record = verify_cv_run(
            store,
            run_id,
            assess,
            artifact_contract=oof_contract(validations),
            require_level="semantic_reverified",
        )
        inputs[run_id] = {name: record.artifacts[name] for name in (OOF, "cv_evidence.json")}
        results[run_id] = {
            "fold_f2": record.fold_scores,
            **diagnostics(valid_rows, read_predictions(store.artifact_path(run_id, OOF))),
        }
    if "E00-r2" not in inputs:
        raise ValueError("E00-r2 is required for the fixed-detection carry replay")
    results["carry_only_replay"] = compare_carry(
        valid_rows, read_predictions(store.artifact_path("E00-r2", OOF))
    )
    export(args.export_id, verify_only=True)
    exports = RunStore(OUT / "exports")
    exported = exports.record(args.export_id)
    inputs[f"export:{args.export_id}"] = {
        name: exported.artifacts[name]
        for name in (PREDICTIONS, EVIDENCE, SAMPLE, "export_evidence.json", "selection.json")
    }
    selected = json.loads(
        exports.artifact_path(args.export_id, "selection.json").read_text(encoding="utf-8")
    )["winner"]
    if selected not in args.run_ids:
        raise ValueError("The selected CV run is missing from the analysis inputs")
    results["external_evaluation"] = {
        "kind": "isolated_video",
        "selected_run_id": selected,
        "video": holdout,
        **diagnostics(
            [row for row in annotations if row.frame.video == holdout],
            read_predictions(exports.artifact_path(args.export_id, PREDICTIONS)),
        ),
    }
    paths = [
        Path(__file__).with_name(name)
        for name in (
            "analyze_reef.py",
            "audit.py",
            "evaluation.py",
            "experiment.py",
            "export_reef.py",
        )
    ]
    write_analysis_bundle(
        args.output,
        AnalysisManifest(
            analysis_id="076-final",
            competition_id="076",
            input_runs=inputs,
            code_files={path.relative_to(COMP).as_posix(): file_sha256(path) for path in paths},
            parameters={
                "small_area_px": SMALL_AREA,
                "data_sha256": data_hash,
                "split_sha256": split_hash,
            },
            results=results,
            external_outputs={},
        ),
    )


if __name__ == "__main__":
    main()
