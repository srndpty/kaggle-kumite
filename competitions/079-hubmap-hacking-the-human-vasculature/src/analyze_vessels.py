"""保存 OOF から血管サイズ別の偽陽性・偽陰性を集計する。"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from experiment import OOF, ROOT, assessor, audit_input, read_oof
from metric import Detection, rank_matches
from tiles import Tile, rasterize

from kumite.contracts import AnalysisManifest, write_analysis_bundle
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_cv_run, verify_export
from kumite.runs import RunStore

AREA_CUTOFFS = (100, 500)


def area_bin(mask: np.ndarray) -> int:
    area = np.count_nonzero(mask)
    return int(np.searchsorted(AREA_CUTOFFS, area, side="right"))


def summarize(
    tiles: list[Tile],
    predictions: dict[str, list[Detection]],
) -> dict[str, list[int]]:
    truth_counts = [0] * 3
    true_positives = [0] * 3
    false_positives = [0] * 3
    for tile in tiles:
        truth = rasterize(tile)
        for target in truth:
            truth_counts[area_bin(target)] += 1
        detections = sorted(predictions[tile.id], key=lambda detection: -detection.confidence)
        matches = rank_matches({tile.id: truth}, {tile.id: detections})
        for detection, (_, hit) in zip(detections, matches, strict=True):
            if hit:
                target = max(
                    truth,
                    key=lambda mask: (
                        np.count_nonzero(mask & detection.mask)
                        / np.count_nonzero(mask | detection.mask)
                    ),
                )
                true_positives[area_bin(target)] += 1
            else:
                false_positives[area_bin(detection.mask)] += 1
    return {
        "positives": truth_counts,
        "true_positives": true_positives,
        "false_negatives": [n - tp for n, tp in zip(truth_counts, true_positives, strict=True)],
        "false_positives": false_positives,
    }


def analyze(
    run_ids: list[str], target: Path, *, export_id: str | None, late_csv: Path | None
) -> None:
    store = RunStore(ROOT)
    tiles, data_hash, split_hash = audit_input()
    valid = [tile for tile in tiles if tile.dataset == 1]
    assess = assessor(tiles, data_hash, split_hash)
    inputs = {}
    results: dict[str, object] = {}
    for run_id in run_ids:
        record = verify_cv_run(store, run_id, assess)
        inputs[run_id] = {OOF: record.artifacts[OOF]}
        predictions = read_oof(store.artifact_path(run_id, OOF), valid)
        results[run_id] = {
            "pooled_ap": record.oof_score,
            "fold_ap": record.fold_scores,
            "by_area": summarize(valid, predictions),
        }
    external_outputs: dict[str, str] = {}
    if export_id is not None and late_csv is not None:
        exported = verify_export(RunStore(ROOT / "outputs" / "exports"), export_id)
        inputs[f"export:{export_id}"] = {
            name: exported.artifacts[name]
            for name in ("export_evidence.json", "submission.py", "vessels.pt")
        }
        if "training.json" in exported.artifacts:
            inputs[f"export:{export_id}"]["training.json"] = exported.artifacts["training.json"]
        with late_csv.open(newline="", encoding="utf-8") as stream:
            (row,) = csv.DictReader(stream)
        public, private = float(row["publicScore"]), float(row["privateScore"])
        if (
            row["status"] != "SubmissionStatus.COMPLETE"
            or row["description"] != f"Kumite 079 {export_id} final"
            or row["fileName"] != "submission.csv"
            or not all(math.isfinite(score) and 0 <= score <= 1 for score in (public, private))
        ):
            raise ValueError("Late Submission の採点結果が不正です")
        results["late_submission"] = {
            "run_id": export_id,
            "description": row["description"],
            "date": row["date"],
            "public_ap": public,
            "private_ap": private,
        }
        external_outputs[late_csv.resolve().relative_to(ROOT).as_posix()] = file_sha256(late_csv)
    paths = [
        Path(__file__).with_name(f"{module}.py")
        for module in ("analyze_vessels", "experiment", "tiles", "metric")
    ]
    manifest = AnalysisManifest(
        analysis_id="079-final" if export_id is not None else "079-vessel-size",
        competition_id="079",
        input_runs=inputs,
        code_files={path.relative_to(ROOT).as_posix(): file_sha256(path) for path in paths},
        parameters={
            "area_cutoffs_px": AREA_CUTOFFS,
            "data_sha256": data_hash,
            "split_sha256": split_hash,
        },
        results=results,
        external_outputs=external_outputs,
    )
    write_analysis_bundle(target, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis.json")
    parser.add_argument("--export-id")
    parser.add_argument("--late-csv", type=Path)
    args = parser.parse_args()
    if (args.export_id is None) != (args.late_csv is None):
        parser.error("--export-id と --late-csv を両方指定してください")
    analyze(args.run_ids, args.output, export_id=args.export_id, late_csv=args.late_csv)
