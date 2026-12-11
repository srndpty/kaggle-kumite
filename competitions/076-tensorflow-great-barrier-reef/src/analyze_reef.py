"""公開済み予測から検出誤りを再集計し、証跡と集計コードに結び付ける。"""

import argparse
import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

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
    load_plan,
    make_assessor,
    oof_contract,
    read_predictions,
)
from export_reef import EVIDENCE, PREDICTIONS, SAMPLE, SAMPLE_DIGESTS, export

from kumite.contracts import AnalysisManifest, verify_analysis_bundle, write_analysis_bundle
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


SOURCE_BUNDLE = COMP / "evidence" / "analysis-sources.zip"


def compute_analysis(
    run_ids: list[str], export_id: str, *, historical: bool, reproduction: str | None = None
) -> AnalysisManifest:
    archive_hash = file_sha256(ARCHIVE)
    annotations, holdout, folds = load_design(archive_hash)
    by_id = {row.image_id: row for row in annotations}
    validations = [ids for _, ids in folds]
    valid_rows = [by_id[key] for ids in validations for key in ids]
    data_hash = sha256(f"{archive_hash}:{file_sha256(ANNOTATIONS)}".encode("ascii")).hexdigest()
    split_hash = file_sha256(SPLITS)
    assess = make_assessor(by_id, validations, data_hash, split_hash)
    store = RunStore(COMP)
    inputs: dict[str, dict[str, str]] = {}
    results: dict[str, object] = {}
    for run_id in run_ids:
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
    baseline = "E00-r2" if reproduction is None else load_plan("p4", reproduction).candidates[0]
    if baseline not in inputs:
        raise ValueError(f"{baseline} is required for the fixed-detection carry replay")
    results["carry_only_replay"] = compare_carry(
        valid_rows, read_predictions(store.artifact_path(baseline, OOF))
    )
    export(export_id, verify_only=True, reproduction=reproduction)
    exports = RunStore(OUT / "exports")
    exported = exports.record(export_id)
    inputs[f"export:{export_id}"] = {
        name: exported.artifacts[name]
        for name in (PREDICTIONS, EVIDENCE, SAMPLE, "export_evidence.json", "selection.json")
    }
    selected = json.loads(
        exports.artifact_path(export_id, "selection.json").read_text(encoding="utf-8")
    )["winner"]
    if selected not in run_ids:
        raise ValueError("The selected CV run is missing from the analysis inputs")
    results["external_evaluation"] = {
        "kind": "isolated_video",
        "selected_run_id": selected,
        "video": holdout,
        **diagnostics(
            [row for row in annotations if row.frame.video == holdout],
            read_predictions(exports.artifact_path(export_id, PREDICTIONS)),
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
    parameters: dict[str, object] = {
        "small_area_px": SMALL_AREA,
        "data_sha256": data_hash,
        "split_sha256": split_hash,
    }
    if not historical:
        parameters.update(
            pixel_audit_sha256=file_sha256(OUT / "pixels.json"),
            sample_input_sha256=SAMPLE_DIGESTS,
        )
        paths.append(Path(__file__).with_name("reef_model.py"))
    if reproduction is not None:
        parameters["reproduction"] = reproduction
    return AnalysisManifest(
        analysis_id="076-final" if historical else "076-final-review",
        competition_id="076",
        input_runs=inputs,
        code_files={path.relative_to(COMP).as_posix(): file_sha256(path) for path in paths},
        parameters=parameters,
        results=results,
    )


def verify_manifest(path: Path, current: AnalysisManifest, code_root: Path) -> None:
    def recompute(saved: AnalysisManifest) -> dict[str, object]:
        if (saved.analysis_id, saved.competition_id, saved.input_runs, saved.parameters) != (
            current.analysis_id,
            current.competition_id,
            current.input_runs,
            current.parameters,
        ):
            raise ValueError("Saved analysis input contract differs")
        return dict(current.results)

    verify_analysis_bundle(
        path,
        cv_store=RunStore(COMP),
        repo_root=code_root,
        export_store=RunStore(OUT / "exports"),
        recompute=recompute,
        require_level="analysis_reproduced",
    )


def verify_archived_manifest(path: Path, current: AnalysisManifest, version: str) -> None:
    saved = json.loads(path.read_bytes())
    if saved["code_files"].keys() != current.code_files.keys():
        raise ValueError("Archived analysis source list differs")
    with TemporaryDirectory() as temporary, ZipFile(SOURCE_BUNDLE) as archive:
        root = Path(temporary)
        for name in current.code_files:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(f"{version}/{name}"))
        verify_manifest(path, current, root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--historical", action="store_true", help="Verify the original published manifest"
    )
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--export-id", required=True)
    parser.add_argument("--reproduction")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.write and (args.historical or args.output.exists()):
        parser.error("Choose a new output file for the current analysis")
    if args.verify and not args.output.is_file():
        parser.error("Choose an existing manifest")
    if args.historical and args.reproduction is not None:
        parser.error("--historical refers to the original experiment")
    current = compute_analysis(
        args.run_ids,
        args.export_id,
        historical=args.historical,
        reproduction=args.reproduction,
    )
    if args.write:
        write_analysis_bundle(args.output, current)
    elif args.historical:
        verify_archived_manifest(args.output, current, "original")
    elif (
        args.reproduction is None
        and json.loads(args.output.read_bytes())["code_files"] != current.code_files
    ):
        verify_archived_manifest(args.output, current, "review")
    else:
        verify_manifest(args.output, current, COMP)
    if args.verify:
        print("analysis_reproduced")


if __name__ == "__main__":
    main()
