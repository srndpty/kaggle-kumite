"""Reproduce additional review diagnostics from pinned #075 evidence."""

import argparse
import json
import math
import platform
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import torch
from analysis075 import diagnostics, resolve, traces
from assets import ROOT, partition_ids
from cv import DEVICE, get_dependency, learning_targets, load_checkpoint, predict_fold
from detector import Letterbox, model_at
from export075 import SUBMISSION, TEST_PRED, compare_submission, submission_rows
from inference import extract_candidates
from metric import annotation_truth
from runtime import Data, Prediction, oof_scores, read_predictions

from kumite.contracts import AnalysisInputContract
from kumite.provenance import file_sha256
from kumite.runs import RunStore


def holdout_independence(data: Data, *, merge: bool) -> dict[str, int]:
    fit, holdout = partition_ids(data.active, "holdout")
    changed = [
        dict(row, class_id="14" if row["class_id"] != "14" else "0")
        if row["image_id"] in holdout
        else row
        for row in data.rows
    ]
    if learning_targets(data, "holdout", data.rows, merge=merge) != learning_targets(
        data, "holdout", changed, merge=merge
    ):
        raise ValueError("isolated labels changed final training inputs")
    return {
        "training": len(fit),
        "holdout": len(holdout),
        "changed_annotation_rows": sum(a != b for a, b in zip(data.rows, changed, strict=True)),
    }


def rounded_prediction(prediction: Prediction) -> Prediction:
    return {
        **prediction,
        "candidates": [
            (label, score, (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)))
            for label, score, (x0, y0, x1, y1) in prediction["candidates"]
        ],
    }


def rounding(data: Data, oof: dict[str, Prediction]) -> dict[str, object]:
    rounded = {key: rounded_prediction(row) for key, row in oof.items()}
    ids = tuple(oof)
    if submission_rows(rounded, ids) != submission_rows(oof, ids):
        raise ValueError("rounded predictions differ from the actual submission geometry")
    _, original_ap = oof_scores(data, oof)
    _, rounded_ap = oof_scores(data, rounded)
    truth = annotation_truth([row for row in data.rows if row["image_id"] in oof])
    metadata = {key: {"PhotometricInterpretation": "", "BitsStored": ""} for key in oof}
    raw_stats = diagnostics(oof, traces(oof, truth), truth, metadata)
    rounded_stats = diagnostics(rounded, traces(rounded, truth), truth, metadata)
    return {
        "float": original_ap,
        "rounded": rounded_ap,
        "float_per_class": raw_stats["per_class_ap"],
        "rounded_per_class": rounded_stats["per_class_ap"],
        "float_area_tp": raw_stats["bbox_area_tp"],
        "rounded_area_tp": rounded_stats["bbox_area_tp"],
        "area_support": raw_stats["bbox_area_counts"],
    }


def roi_observation(
    output: dict[str, torch.Tensor], geometry: Letterbox
) -> tuple[float, float, int]:
    before = float(output["scores"].max()) if len(output["scores"]) else 0.0
    saved = extract_candidates(output, geometry)
    return before, max((row[1] for row in saved), default=0.0), len(output["scores"])


def sample_replay(data: Data, store: RunStore) -> dict[str, object]:
    """Use complete batches as in CV. E03 and E05 share the E00 checkpoint."""
    import inference

    population = sorted(partition_ids(data.active, "0")[1])
    keys = set(population[:24])
    comparisons: dict[str, object] = {}
    for run in ("E00", "E01", "E02", "E04", "E05", "F00-r3"):
        source = "E03" if run in ("E05", "F00-r3") else run
        execution = get_dependency(store, source)
        settings = cast(dict[str, object], execution.training["settings"])
        model = model_at(cast(int, settings["resolution"]), data.weights, DEVICE)
        checkpoint = "fold-0.pt"
        if run == "F00-r3":
            final_store = RunStore(ROOT / "outputs/exports")
            load_checkpoint(
                model,
                final_store.artifact_path(run, "final.pt"),
                final_store.record(run).artifacts["final.pt"],
            )
        else:
            load_checkpoint(
                model,
                store.artifact_path(source, checkpoint),
                store.record(source).artifacts[checkpoint],
            )
        observations: list[tuple[float, float, int]] = []

        def observe(output: dict[str, torch.Tensor], geometry: Letterbox, observed=observations):
            observed.append(roi_observation(output, geometry))
            return extract_candidates(output, geometry)

        inference.extract_candidates = observe
        try:
            chosen_keys = (
                set(sorted(partition_ids(data.active, "holdout")[1])[:24])
                if run == "F00-r3"
                else keys
            )
            actual = predict_fold(model, data, chosen_keys, settings, 0)
            if run == "E05":
                canonical = observations.copy()
                observations.clear()
                tta = cast(dict[str, object], get_dependency(store, run).training["settings"])
                predict_fold(model, data, keys, tta, 0)
                observations[:] = [
                    (
                        max(observations[i * 2 + j][0], observations[i * 2 + j + 4][0]),
                        max(observations[i * 2 + j][1], observations[i * 2 + j + 4][1]),
                        observations[i * 2 + j][2] + observations[i * 2 + j + 4][2],
                    )
                    for i in range(0, len(canonical), 4)
                    for j in range(4)
                ]
        finally:
            inference.extract_candidates = extract_candidates
        historical = read_predictions(store.artifact_path(source, "raw.json"))
        same = sum(
            json.dumps(actual[key], sort_keys=True) == json.dumps(historical[key], sort_keys=True)
            for key in keys
            if run != "F00-r3"
        )
        comparisons[run] = {
            "images": len(keys),
            "same_as_saved_original": None if run == "F00-r3" else same,
            "roi_candidates_observed": sum(count for _, _, count in observations),
            "uncapped_max_changed": sum(before != retained for before, retained, _ in observations),
            "all_candidates_removed": sum(
                count > 0 and retained == 0 for _, retained, count in observations
            ),
            "emitted_no_finding_with_different_max": sum(
                before != kept and kept < 0.05 for before, kept, _ in observations
            ),
        }
        del model
    comparisons["E03"] = comparisons["E00"]
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "split", "archive", "weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sample-replay", action="store_true")
    args = parser.parse_args()
    data = Data.read(args.annotations, args.split, args.archive, args.weights)
    store = RunStore(ROOT)
    historical, _, winner, decision = resolve(store, data, "", "p7-review-supplement")
    repo = ROOT.parents[1]
    code_files = dict(historical["code_files"])
    for path in (
        ROOT / "registration.json",
        ROOT / "review-eda.json",
        ROOT / "src/review075.py",
        ROOT / "evidence/F00-r3-export075.py.b64",
        repo / "uv.lock",
    ):
        code_files[path.relative_to(repo).as_posix()] = file_sha256(path)
    parameters = dict(historical["parameters"])
    parameters.update(
        {
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "rounding": "outward integer rounding from submission_rows",
        }
    )
    inputs: AnalysisInputContract = {
        "analysis_id": historical["analysis_id"],
        "competition_id": historical["competition_id"],
        "input_runs": historical["input_runs"],
        "code_files": code_files,
        "parameters": parameters,
        "external_outputs": historical["external_outputs"],
    }
    export_root = ROOT / "outputs/exports/outputs/runs/F00-r3"
    parameters["final_artifacts"] = {
        name: file_sha256(export_root / name) for name in (SUBMISSION, TEST_PRED)
    }
    original_submission = read_predictions(export_root / TEST_PRED)
    compare_submission(export_root / SUBMISSION, original_submission, tuple(original_submission))
    oof = read_predictions(store.artifact_path(winner, "oof.json"))

    def compute():
        return {
            "rounding": rounding(data, oof),
            "holdout_label_independence": holdout_independence(data, merge=False),
            "adoption": decision,
        }

    from review_gates import verify_analysis, write_analysis

    if args.action == "verify":
        before = file_sha256(args.manifest)
        print(verify_analysis(args.manifest, inputs, store, repo, compute).level)
        try:
            resolve(store, replace(data, population="f" * 64), "", inputs["analysis_id"])
        except ValueError as error:
            if "active evaluation population" not in str(error):
                raise
        else:
            raise RuntimeError("actual resolver accepted a different evaluation population")
        different = inputs.copy()
        different["parameters"] = {**parameters, "numpy_version": "different"}
        try:
            verify_analysis(args.manifest, different, store, repo, compute)
        except ValueError as error:
            if "入力契約" not in str(error):
                raise
        else:
            raise RuntimeError("different independently resolved runtime accepted")
        if file_sha256(args.manifest) != before:
            raise RuntimeError("analysis verification changed the manifest")
        print("actual resolve population control rejected; manifest hash unchanged")
    else:
        write_analysis(args.manifest, inputs, compute)
    if args.sample_replay:
        print(json.dumps(sample_replay(data, store), indent=2))


if __name__ == "__main__":
    main()
