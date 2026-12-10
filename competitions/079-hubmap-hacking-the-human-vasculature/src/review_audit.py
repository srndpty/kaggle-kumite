"""既存の学習・採点記録と独立採点の照合結果を保存する。"""

import argparse
import json
from pathlib import Path

import numpy as np
from experiment import DATA, OOF, ROOT, audit_input, receipt_file, verified_p4_parent
from matplotlib.path import Path as PolygonPath
from metric import Detection, average_precision, decode_bitmap, rank_matches
from review_metric import reference_ap
from tiles import SIZE, VALID_SLIDES, audit_tile_images, rasterize

from kumite.provenance import file_sha256
from kumite.quality_gates import verify_export
from kumite.runs import RunStore


def audit(output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    tiles, data_hash, split_hash = audit_input()
    uniqueness = audit_tile_images(DATA, tiles)
    store = RunStore(ROOT)
    parent, receipt_sha = verified_p4_parent(store, tiles, data_hash, split_hash)
    selected = [
        tile
        for slide in VALID_SLIDES
        for tile in [row for row in tiles if row.dataset == 1 and row.slide == slide][:4]
    ]
    truth = {tile.id: rasterize(tile) for tile in selected}
    comparisons = {}
    for run in store.records():
        rows = {
            row["id"]: row
            for row in json.loads(store.artifact_path(run.run_id, OOF).read_text(encoding="utf-8"))
        }
        predicted = {
            tile.id: [
                Detection(score, decode_bitmap(encoded, (SIZE, SIZE)))
                for score, encoded in rows[tile.id]["masks"]
            ]
            for tile in selected
        }
        production = average_precision(
            rank_matches(truth, predicted), sum(map(len, truth.values()))
        )
        reference = reference_ap(truth, predicted)
        comparisons[run.run_id] = {
            "local_ap": production,
            "reference_ap": reference,
            "oof_sha256": run.artifacts[OOF],
        }
    grid = np.indices((SIZE, SIZE))
    points = np.column_stack((grid[1].ravel() + 0.5, grid[0].ravel() + 0.5))
    pixel_differences = []
    for tile in selected:
        for rings, original in zip(tile.vessels, truth[tile.id], strict=True):
            outer, *holes = rings
            centered = PolygonPath(outer).contains_points(points)
            for hole in holes:
                centered &= ~PolygonPath(hole).contains_points(points)
            pixel_differences.append(int(np.count_nonzero(original.ravel() != centered)))

    export_store = RunStore(ROOT / "outputs" / "exports")
    verified = verify_export(export_store, "F01")
    training = json.loads(
        export_store.artifact_path("F01", "training.json").read_text(encoding="utf-8")
    )
    picked = json.loads(
        export_store.artifact_path("F01", "selection.json").read_text(encoding="utf-8")
    )["winner"]
    if training["checkpoint_sha256"] != verified.artifacts["vessels.pt"] or (
        training["optimizer_steps"] != 817
        or training["eligible_tiles"] != len(tiles)
        or picked != "S00"
    ):
        raise ValueError("F01 の歴史的学習証跡が一致しません")
    report = {
        "data_sha256": data_hash,
        "split_sha256": split_hash,
        "uniqueness": uniqueness,
        "reference": {"tile_ids": [tile.id for tile in selected], "runs": comparisons},
        "raster_diagnostic": {
            "polygons": len(pixel_differences),
            "different_polygons": sum(n > 0 for n in pixel_differences),
            "max_different_pixels": max(pixel_differences),
        },
        "p4_to_p6": {
            "p4_receipt_sha256": receipt_sha,
            "p4_winner": parent,
            "p4_cv_evidence_sha256": store.record(parent).artifacts["cv_evidence.json"],
            "p6_receipt_sha256": file_sha256(receipt_file("p6")),
            "baseline_recipe": store.record("S00").params["recipe"],
            "challenger_recipe": store.record("S01").params["recipe"],
        },
        "F01": {
            "selected_cv_run": picked,
            "cv_optimizer_steps": verified.params["steps"],
            "recorded_training": training,
            "batch_size_from_historical_source": 2,
            "unique_seen_tiles_observed": None,
            "sample_draws_observed": None,
            "export_evidence_sha256": verified.artifacts["export_evidence.json"],
        },
        "code_sha256": {
            name: file_sha256(Path(__file__).with_name(name + ".py"))
            for name in ("review_audit", "review_metric", "metric", "tiles", "experiment")
        },
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.output)
