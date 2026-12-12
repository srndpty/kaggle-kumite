"""Reproducible paired analysis for #075, with separate write and verify modes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from assets import ROOT, registration
from cv import assess_for, run_map
from metric import CLASSES, Box, Truth, annotation_truth, average_precision, iou
from plan import stage_plan
from prepare import groups
from review_gates import verify_analysis, write_analysis
from runtime import Data, Prediction, oof_scores, read_predictions, score_predictions
from stages import adopt_stage

from kumite.contracts import AnalysisInputContract
from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import CV_EVIDENCE, verify_selection
from kumite.runs import RunStore

BOOTSTRAP_DRAWS = 200
BOOTSTRAP_MAX = 4000
BOOTSTRAP_SEED = 7507


class Event(NamedTuple):
    image: str
    tp: bool
    duplicate: bool
    match: int | None


def traces(pred: dict[str, Prediction], truth: Truth) -> dict[int, list[Event]]:
    ranked: dict[int, list[tuple[float, str, Box]]] = defaultdict(list)
    for key, image in pred.items():
        for label, score, (x0, y0, x1, y1) in image["candidates"]:
            ranked[label].append((-score, key, (x0, y0, x1, y1)))
    result = {}
    for label in CLASSES:
        matched: set[tuple[str, int]] = set()
        events = []
        for _, key, box in sorted(ranked[label]):
            boxes = truth[label].get(key, [])
            overlaps = [iou(box, candidate) for candidate in boxes]
            best = max(range(len(overlaps)), key=overlaps.__getitem__, default=-1)
            qualifies = best >= 0 and overlaps[best] > 0.4
            duplicate = qualifies and (key, best) in matched
            tp = qualifies and not duplicate
            if tp:
                matched.add((key, best))
            events.append(Event(key, tp, duplicate, best if tp else None))
        result[label] = events
    return result


def weighted_ap(events: list[Event], counts: Counter[str], positives: int) -> float:
    tp = seen = 0
    precision = []
    for item in events:
        weight = counts[item.image]
        if not weight:
            continue
        seen += weight
        if item.tp:
            tp += weight
        precision.append((weight if item.tp else 0, tp / seen))
    area = envelope = 0.0
    for hits, value in reversed(precision):
        envelope = max(value, envelope)
        area += hits * envelope
    return area / positives


def paired_bootstrap(
    left: dict[int, list[Event]],
    right: dict[int, list[Event]],
    truth: Truth,
    membership: dict[str, str],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    maximum: int = BOOTSTRAP_MAX,
) -> dict[str, object]:
    members: dict[str, list[str]] = defaultdict(list)
    for key, group in membership.items():
        members[group].append(key)
    keys = sorted(members)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    margins = []
    rejected = 0
    for _ in range(maximum):
        sampled = Counter(int(i) for i in rng.integers(0, len(keys), size=len(keys)))
        weights: Counter[str] = Counter(
            {key: sampled[index] for index, group in enumerate(keys) for key in members[group]}
        )
        positive = {
            label: sum(len(boxes) * weights[key] for key, boxes in truth[label].items())
            for label in CLASSES
        }
        if not all(positive.values()):
            rejected += 1
            continue
        margins.append(
            sum(
                weighted_ap(right[label], weights, positive[label])
                - weighted_ap(left[label], weights, positive[label])
                for label in CLASSES
            )
            / 15
        )
        if len(margins) == draws:
            return {
                "draws": draws,
                "rejected": rejected,
                "unit": "verified duplicate-image group",
                "quantiles": np.quantile(margins, (0.025, 0.5, 0.975)).tolist(),
            }
    raise ValueError("bootstrap cannot draw the registered number of complete-class samples")


def diagnostics(
    pred: dict[str, Prediction],
    events: dict[int, list[Event]],
    truth: Truth,
    metadata: dict[str, dict[str, str]],
) -> dict[str, object]:
    TP: Counter[str] = Counter()
    FP: Counter[str] = Counter()
    close_total = close_found = 0
    area_counts: Counter[str] = Counter()
    area_found: Counter[str] = Counter()
    stratum_support: Counter[str] = Counter()
    by_class = {}
    for label in CLASSES:
        rows = [
            (key, score, (coords[0], coords[1], coords[2], coords[3]))
            for key, image in pred.items()
            for cls, score, coords in image["candidates"]
            if cls == label
        ]
        by_class[str(label)] = average_precision(rows, truth[label])
        if label == 14:
            continue
        matched = {(event.image, event.match) for event in events[label] if event.tp}
        for event in events[label]:
            key = ";".join(
                metadata[event.image][field]
                for field in ("PhotometricInterpretation", "BitsStored")
            )
            (TP if event.tp else FP)[key] += 1
        for key, boxes in truth[label].items():
            width, height = pred[key]["width"], pred[key]["height"]
            stratum = ";".join(
                metadata[key][field] for field in ("PhotometricInterpretation", "BitsStored")
            )
            stratum_support[stratum] += len(boxes)
            for j, box in enumerate(boxes):
                x0, y0, x1, y1 = box
                area = (x1 - x0) * (y1 - y0) / (width * height)
                bin_name = "lt_0.01" if area < 0.01 else ("lt_0.05" if area < 0.05 else "ge_0.05")
                found = (key, j) in matched
                area_counts[bin_name] += 1
                area_found[bin_name] += found
                if any(iou(box, other) > 0 for k, other in enumerate(boxes) if k != j):
                    close_total += 1
                    close_found += found
    return {
        "per_class_ap": by_class,
        "finding_tp": sum(TP.values()),
        "finding_fp": sum(FP.values()),
        "duplicate_fp": sum(event.duplicate for label in range(14) for event in events[label]),
        "nearby_truth": close_total,
        "nearby_tp": close_found,
        "bbox_area_counts": dict(area_counts),
        "bbox_area_tp": dict(area_found),
        "dicom_stratum_tp": dict(TP),
        "dicom_stratum_fp": dict(FP),
        "dicom_stratum_support": dict(stratum_support),
    }


def resolve(
    store: RunStore,
    data: Data,
    suffix: str,
    analysis_id: str,
) -> tuple[AnalysisInputContract, str, str, dict[str, object]]:
    p4 = stage_plan("P4", run_map("P4", suffix))
    base = p4.candidates[0]
    receipts = ROOT / "outputs" / "selection"
    p4_path = receipts / f"p4{suffix}.json"
    p6_path = receipts / f"p6{suffix}.json"
    assess = assess_for(data)
    ref = verify_selection(store, p4, p4_path, assess)
    p6 = stage_plan(
        "P6", run_map("P6", suffix), p4_recipe=str(store.record(ref.winner).params["recipe"])
    )
    challenger = verify_selection(store, p6, p6_path, assess)
    chosen = adopt_stage(store, p4, p4_path, p6, p6_path, assess)
    run_inputs = {}
    for run in (*p4.candidates, *p6.candidates):
        current = store.record(run)
        names = ("oof.json", "budget.json", CV_EVIDENCE)
        for name in names:
            store.artifact_path(run, name)
        run_inputs[run] = {name: current.artifacts[name] for name in names}
    files = (
        "src/analysis075.py",
        "src/review_gates.py",
        "src/metric.py",
        "src/runtime.py",
        "src/stages.py",
        "src/prepare.py",
        "src/plan.py",
        "src/assets.py",
        "src/cv.py",
    )
    repo = ROOT.parents[1]
    code = {(ROOT / name).relative_to(repo).as_posix(): file_sha256(ROOT / name) for name in files}
    for dependency in (
        "contracts.py",
        "quality_gates.py",
        "experiments.py",
        "runs.py",
        "provenance.py",
    ):
        path = f"src/kumite/{dependency}"
        code[path] = file_sha256(repo / path)
    decision: dict[str, object] = {
        "p4_winner": ref.winner,
        "p4_scores": ref.scores,
        "p6_winner": challenger.winner,
        "p6_scores": challenger.scores,
        "chosen": chosen.winner,
    }
    inputs: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "075",
        "input_runs": run_inputs,
        "code_files": code,
        "parameters": {
            "population": data.population,
            "split_sha256": registration()["split_sha256"],
            "data_hash": data.data_hash,
            "dicom_audit_sha256": json.loads((ROOT / "review-eda.json").read_bytes())[
                "input_sha256"
            ]["dicom"],
            "winner": chosen.winner,
            "baseline": base,
            "p4_receipt_sha256": file_sha256(p4_path),
            "p6_receipt_sha256": file_sha256(p6_path),
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_missing_positive": "discard whole draw and retry; maximum 4000",
        },
        "external_outputs": {},
    }
    return inputs, base, chosen.winner, decision


def results(
    store: RunStore,
    data: Data,
    inputs: AnalysisInputContract,
    base: str,
    selected: str,
    decision: dict[str, object],
) -> dict[str, object]:
    membership = {
        key: group
        for key, group in groups(data.active["images"]).items()
        if data.active["images"][key]["partition"] != "holdout"
    }
    ids = set(membership)
    truth = annotation_truth([row for row in data.rows if row["image_id"] in ids])
    reviewed = json.loads((ROOT / "review-eda.json").read_bytes())
    metadata = json.loads(
        checked_bytes(ROOT / "outputs/p2-review/dicom.json", reviewed["input_sha256"]["dicom"])
    )["train"]
    computed: dict[str, object] = {}
    comparisons = {}
    parent = str(decision["p4_winner"])
    augmented = next(
        run for run in inputs["input_runs"] if store.record(run).params["recipe"] == "E05"
    )
    for run in inputs["input_runs"]:
        pred = read_predictions(store.artifact_path(run, "oof.json"))
        fold, pooled = oof_scores(data, pred)
        events = traces(pred, truth)
        computed[run] = {
            "pooled": pooled,
            "folds": fold,
            "exact_union_sensitivity": score_predictions(data, pred, ids, exact=True),
            "diagnostics": diagnostics(pred, events, truth, metadata),
            "budget": json.loads(store.artifact_path(run, "budget.json").read_bytes()),
        }
        if run in (base, selected, parent, augmented):
            comparisons[run] = events

    def matched(events: dict[int, list[Event]]) -> set[tuple[int, str, int | None]]:
        return {
            (label, event.image, event.match)
            for label in range(14)
            for event in events[label]
            if event.tp
        }

    old, new = matched(comparisons[parent]), matched(comparisons[augmented])
    fp_before = sum(not ev.tp for label in range(14) for ev in comparisons[parent][label])
    fp_after = sum(not ev.tp for label in range(14) for ev in comparisons[augmented][label])
    return {
        "runs": computed,
        "adoption": decision,
        "e05_vs_its_checkpoint": {
            "gained_truth_matches": len(new - old),
            "lost_truth_matches": len(old - new),
            "net_finding_fp": fp_after - fp_before,
        },
        "paired_selected_minus_baseline": paired_bootstrap(
            comparisons[base], comparisons[selected], truth, membership
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    for key in ("annotations", "split", "archive", "weights", "manifest"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--attempt", default="")
    parser.add_argument("--analysis-id", default="p7_oof")
    args = parser.parse_args()
    data = Data.read(args.annotations, args.split, args.archive, args.weights)
    store = RunStore(ROOT)
    inputs, base, chosen, decision = resolve(
        store, data, "-" + args.attempt if args.attempt else "", args.analysis_id
    )

    def recompute() -> dict[str, object]:
        return results(store, data, inputs, base, chosen, decision)

    if args.action == "write":
        write_analysis(args.manifest, inputs, recompute)
    else:
        report = verify_analysis(args.manifest, inputs, store, ROOT.parents[1], recompute)
        print(report.level, report.verified_checks)


if __name__ == "__main__":
    main()
