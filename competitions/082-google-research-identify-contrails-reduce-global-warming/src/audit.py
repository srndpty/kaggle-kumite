"""固定検証集合を守るために、公式撮影範囲と入力ファイルを監査する。"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyproj
from contrail_data import BANDS, HARD, SIZE, VOTES, band_frames, label, spectral
from pyproj import Transformer

Box = tuple[float, float, float, float]
FRAME_SECONDS = 600
FRAME_COUNT = 8
DENSIFY = 21
SPLIT_VERSION = "official-v2"


def audit_contract() -> dict[str, object]:
    return {
        "files": {
            name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("audit.py", "contrail_data.py")
        },
        "numpy": np.__version__,
        "pyproj": pyproj.__version__,
        "proj": pyproj.proj_version_str,
        "settings": {
            "frame_seconds": FRAME_SECONDS,
            "frame_count": FRAME_COUNT,
            "densify": DENSIFY,
            "crs": "EPSG:4326",
            "tile_size": SIZE,
            "time_rule": "exact and nearest slot for off-grid train timestamps",
        },
    }


class Metadata(TypedDict):
    record_id: str
    projection_wkt: str
    row_min: float
    row_size: float
    col_min: float
    col_size: float
    timestamp: float


@cache
def projection(wkt: str) -> Transformer:
    return Transformer.from_crs(wkt, "EPSG:4326", always_xy=True)


def footprint(row: Metadata) -> Box:
    x = row["col_min"]
    y = row["row_min"]
    width = row["col_size"]
    height = row["row_size"]
    xs = sorted((x - width / 2, x + (SIZE - 0.5) * width))
    ys = sorted((y - height / 2, y + (SIZE - 0.5) * height))
    if not np.isfinite((x, y, width, height)).all() or width == 0 or height == 0:
        raise ValueError("Invalid pixel grid")
    west, south, east, north = projection(row["projection_wkt"]).transform_bounds(
        xs[0], ys[0], xs[1], ys[1], densify_pts=DENSIFY, errcheck=True
    )
    if not np.isfinite((west, south, east, north)).all() or east < west:
        raise ValueError("Invalid geographic bounds")
    return west, south, east, north


def overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def nearby(timestamp: int, index: dict[int, list[tuple[str, Box]]]):
    # 両方の8フレーム窓に共通の観測時刻が存在する候補。
    for step in range(1 - FRAME_COUNT, FRAME_COUNT):
        yield from index.get(timestamp + step * FRAME_SECONDS, [])


def metadata(data: Path, split: str):
    payload = (data / f"{split}_metadata.json").read_bytes()
    rows: list[Metadata] = json.loads(payload)
    if any(
        not np.isfinite(row["timestamp"]) or int(row["timestamp"]) != row["timestamp"]
        for row in rows
    ):
        raise ValueError(f"Expected integral Unix seconds: {split}")
    scenes = {row["record_id"]: (int(row["timestamp"]), footprint(row)) for row in rows}
    ids = {path.name for path in (data / split).iterdir() if path.is_dir()}
    if ids != scenes.keys() or len(rows) != len(scenes):
        raise ValueError(f"Invalid metadata coverage: {split}")
    return scenes, sha256(payload).hexdigest()


def inspect_record(directory: Path, train: bool):
    fingerprints = {}
    frames = []
    for name in BANDS:
        payload = (directory / name).read_bytes()
        fingerprints[name] = sha256(payload).hexdigest()
        frames.append(band_frames(payload))
    payload = (directory / HARD).read_bytes()
    fingerprints[HARD] = sha256(payload).hexdigest()
    hard = label(payload)
    votes_match = False
    moments = []
    if train:
        votes_path = directory / VOTES
        if votes_path.is_file():
            payload = votes_path.read_bytes()
            fingerprints[VOTES] = sha256(payload).hexdigest()
            votes_match = np.array_equal(label(payload, soft=True) > 0.5, hard)
        bands = np.stack(frames, axis=-1)
        for differences in (False, True):
            values = spectral(bands, differences).astype(np.float64)
            moments.append(
                np.stack((values.mean(axis=(0, 1, 2)), (values**2).mean(axis=(0, 1, 2))))
            )
    return fingerprints, int(hard.sum()), votes_match, moments


def spatial_split(
    train: dict[str, tuple[int, Box]], valid: dict[str, tuple[int, Box]]
) -> tuple[set[str], dict[str, str]]:
    if any(time % FRAME_SECONDS for time, _ in valid.values()):
        raise ValueError("Expected validation on the 10-minute UTC grid")
    index: dict[int, list[tuple[str, Box]]] = defaultdict(list)
    groups: dict[str, str] = {}

    def root(key: str) -> str:
        while groups[key] != key:
            key = groups[key]
        return key

    for key, (time, box) in sorted(valid.items()):
        groups[key] = key
        for other, bounds in nearby(time, index):
            if overlap(box, bounds):
                groups[root(other)] = root(key)
        index[time].append((key, box))
    excluded_overlap = {
        key
        for key, (time, box) in train.items()
        if any(
            overlap(box, bounds)
            for candidate_time in {time, round(time / FRAME_SECONDS) * FRAME_SECONDS}
            for _, bounds in nearby(candidate_time, index)
        )
    }
    return excluded_overlap, {key: root(key) for key in valid}


def build(data: Path) -> dict[str, object]:
    provenance = audit_contract()
    train, train_meta = metadata(data, "train")
    valid, valid_meta = metadata(data, "validation")
    excluded_overlap, groups = spatial_split(train, valid)
    train_hashes = {}
    valid_hashes = {}
    areas = {"train": [], "excluded": [], "validation": []}
    normalizers = np.zeros((2, 2, 3))
    soft_ready = True
    duplicates: set[str] = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        valid_keys = sorted(valid)
        for key, (hashes, area, _, _) in zip(
            valid_keys,
            pool.map(lambda key: inspect_record(data / "validation" / key, False), valid_keys),
            strict=True,
        ):
            valid_hashes[key] = hashes
            areas["validation"].append(area)
        valid_signatures = {tuple(item[name] for name in BANDS) for item in valid_hashes.values()}
        train_keys = sorted(train)
        for number, (key, (hashes, area, votes_match, moments)) in enumerate(
            zip(
                train_keys,
                pool.map(lambda key: inspect_record(data / "train" / key, True), train_keys),
                strict=True,
            ),
            1,
        ):
            if number % 2500 == 0:
                print(f"Audited {number} / {len(train_keys)} training records", flush=True)
            if key in valid or tuple(hashes[name] for name in BANDS) in valid_signatures:
                duplicates.add(key)
            if key in excluded_overlap or key in duplicates:
                areas["excluded"].append(area)
                continue
            train_hashes[key] = hashes
            areas["train"].append(area)
            soft_ready &= votes_match
            normalizers += np.asarray(moments)
    if not train_hashes or not valid_hashes:
        raise ValueError("Empty retained train or validation")
    normalizers /= len(train_hashes)
    means = normalizers[:, 0]
    deviations = np.sqrt(normalizers[:, 1] - means**2)
    if not np.isfinite(deviations).all() or (deviations <= 0).any():
        raise ValueError("Invalid training normalization")
    summary = {
        split: {
            "records": len(values),
            "empty": values.count(0),
            "positive_pixels": sum(values),
            "positive_area_median": float(np.median([value for value in values if value]))
            if any(values)
            else None,
        }
        for split, values in areas.items()
    }
    if audit_contract() != provenance:
        raise ValueError("Audit sources changed during manifest generation")
    return {
        "split_version": SPLIT_VERSION,
        "audit": provenance,
        "metadata": {"train": train_meta, "validation": valid_meta},
        "train": train_hashes,
        "validation": valid_hashes,
        "validation_groups": groups,
        "off_grid_count": {
            split: sum(time % FRAME_SECONDS != 0 for time, _ in scenes.values())
            for split, scenes in (("train", train), ("validation", valid))
        },
        "normalization": np.stack((means, deviations), axis=1).tolist(),
        "soft_ready": soft_ready,
        "summary": summary,
        "overlap_ids": sorted(excluded_overlap),
        "duplicate_ids": sorted(duplicates),
        "time_range": {
            split: [
                min(time for time, _ in scenes.values()),
                max(time for time, _ in scenes.values()),
            ]
            for split, scenes in (("train", train), ("validation", valid))
        },
        "geographic_bounds": {
            split: [
                min(box[0] for _, box in scenes.values()),
                min(box[1] for _, box in scenes.values()),
                max(box[2] for _, box in scenes.values()),
                max(box[3] for _, box in scenes.values()),
            ]
            for split, scenes in (("train", train), ("validation", valid))
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build(args.data)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
    print(result["summary"], "soft_ready", result["soft_ready"])


if __name__ == "__main__":
    main()
