"""高密度の辺サンプリングと全 validation 比較による分割の対照監査。"""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
from audit import Metadata
from contrail_data import SIZE, checked_bytes
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@cache
def reference_projection(wkt: str) -> Transformer:
    return Transformer.from_crs(wkt, "OGC:CRS84", always_xy=True)


def dense_bounds(row: Metadata) -> np.ndarray:
    samples = np.linspace(-0.5, SIZE - 0.5, 1025)
    ends = samples[[0, -1]]
    x = np.r_[samples, samples, np.repeat(ends, len(samples))]
    y = np.r_[np.repeat(ends, len(samples)), samples, samples]
    x = row["col_min"] + x * row["col_size"]
    y = row["row_min"] + y * row["row_size"]
    lon, lat = reference_projection(row["projection_wkt"]).transform(x, y, errcheck=True)
    return np.array([min(lon), min(lat), max(lon), max(lat)])


def intersect(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    return (np.minimum(box[2:], boxes[:, 2:]) > np.maximum(box[:2], boxes[:, :2])).all(axis=1)


def check(data: Path, manifest: dict) -> dict[str, object]:
    train: list[Metadata] = json.loads(
        checked_bytes(data / "train_metadata.json", manifest["metadata"]["train"])
    )
    valid: list[Metadata] = json.loads(
        checked_bytes(data / "validation_metadata.json", manifest["metadata"]["validation"])
    )
    keys = [row["record_id"] for row in valid]
    boxes = np.stack([dense_bounds(row) for row in valid])
    times = np.asarray([row["timestamp"] for row in valid])
    offsets = np.arange(8) * 600
    observations = times[:, None] + offsets

    def matches(time: float, box: np.ndarray) -> np.ndarray:
        shared = np.isin(observations, time + offsets).any(axis=1)
        return shared & intersect(box, boxes)

    adjacency = np.stack([matches(time, box) for time, box in zip(times, boxes, strict=True)])
    components, labels = connected_components(csr_matrix(adjacency), directed=False)
    reference_pairs = {
        (int(label), manifest["validation_groups"][key])
        for key, label in zip(keys, labels, strict=True)
    }
    exact, approximate, off_grid = set(), set(), []
    for row in train:
        time, key = row["timestamp"], row["record_id"]
        box = dense_bounds(row)
        if matches(time, box).any():
            exact.add(key)
        if time % 600:
            off_grid.append(time)
            if matches(round(time / 600) * 600, box).any():
                approximate.add(key)
    return {
        "reference_exact_overlap": len(exact),
        "reference_overlap_diff": sorted(exact ^ set(manifest["overlap_ids"])),
        "reference_with_nearest_slot_diff": sorted(
            (exact | approximate) ^ set(manifest["overlap_ids"])
        ),
        "retained_exact_overlap": sorted(exact & manifest["train"].keys()),
        "retained_nearest_slot_overlap": sorted(approximate & manifest["train"].keys()),
        "train_off_grid": len(off_grid),
        "train_off_grid_max_delta_seconds": max(
            (abs(t - round(t / 600) * 600) for t in off_grid), default=0
        ),
        "validation_off_grid": int(np.count_nonzero(times % 600)),
        "reference_groups": components,
        "groups_match": len(reference_pairs)
        == components
        == len(set(manifest["validation_groups"].values())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.data, json.loads(args.manifest.read_bytes())), indent=2))


if __name__ == "__main__":
    main()
