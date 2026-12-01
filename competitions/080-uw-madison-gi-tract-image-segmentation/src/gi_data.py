"""MRI スライスの索引、RLE、患者単位の検証分割。"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import GroupKFold

CLASSES = ("large_bowel", "small_bowel", "stomach")
SCAN = re.compile(r"slice_(\d+)_(\d+)_(\d+)_[\d.]+_[\d.]+\.png")
VISIT = re.compile(r"(case\d+)_day\d+")


@dataclass(frozen=True)
class Slice:
    path: Path
    patient: str
    visit: str
    number: int
    height: int
    width: int

    @property
    def key(self) -> str:
        return f"{self.visit}_slice_{self.number:04d}"


def index_scans(root: Path) -> dict[str, Slice]:
    scans: dict[str, Slice] = {}
    for path in sorted(root.glob("case*/case*_day*/scans/*.png")):
        visit = path.parents[1].name
        visit_match = VISIT.fullmatch(visit)
        scan_match = SCAN.fullmatch(path.name)
        if visit_match is None or scan_match is None or visit_match[1] != path.parents[2].name:
            raise ValueError(f"不正な画像ファイル名: {path}")
        number, width, height = map(int, scan_match.groups())
        scan = Slice(path, visit_match[1], visit, number, height, width)
        if scan.key in scans or min(height, width) < 1:
            raise ValueError(f"重複 ID または不正な画像寸法: {path}")
        scans[scan.key] = scan
    if not scans:
        raise ValueError(f"画像がありません: {root}")
    return scans


def checked_bytes(path: Path, digest: str) -> bytes:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return payload


def neighbors(scan: Slice, scans: dict[str, Slice]) -> tuple[Slice, Slice, Slice]:
    previous = scans.get(f"{scan.visit}_slice_{scan.number - 1:04d}", scan)
    following = scans.get(f"{scan.visit}_slice_{scan.number + 1:04d}", scan)
    return previous, scan, following


def suppress_isolated_masks(
    masks: dict[tuple[str, str], str], scans: dict[str, Slice]
) -> dict[tuple[str, str], str]:
    result = {}
    for (key, region), mask in masks.items():
        scan = scans[key]
        neighbor_keys = (f"{scan.visit}_slice_{scan.number + offset:04d}" for offset in (-1, 1))
        result[key, region] = (
            mask if any(masks.get((other, region)) for other in neighbor_keys) else ""
        )
    return result


def decode_rle(encoded: str, height: int, width: int) -> NDArray[np.bool_]:
    tokens = [int(token) for token in encoded.split()]
    if len(tokens) % 2:
        raise ValueError("RLE の開始位置と長さが対応していません")
    mask = np.zeros(height * width, dtype=np.bool_)
    previous_end = 0
    for start, length in zip(tokens[::2], tokens[1::2], strict=True):
        end = start - 1 + length
        if start - 1 < previous_end or length < 1 or end > mask.size:
            raise ValueError("RLE の区間が重複しているか画像範囲外です")
        mask[start - 1 : end] = True
        previous_end = end
    return mask.reshape(height, width)


def encode_rle(mask: NDArray[np.bool_]) -> str:
    transitions = np.flatnonzero(np.diff(mask.ravel(), prepend=False, append=False))
    return " ".join(
        f"{start + 1} {end - start}"
        for start, end in zip(transitions[::2], transitions[1::2], strict=True)
    )


def load_labels(payload: bytes, scans: dict[str, Slice]) -> dict[tuple[str, str], str]:
    labels: dict[tuple[str, str], str] = {}
    with StringIO(payload.decode("utf-8"), newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["id"], row["class"])
            if key in labels or key[0] not in scans or key[1] not in CLASSES:
                raise ValueError(f"ラベルの重複または未知のキー: {key}")
            labels[key] = row["segmentation"]
    if len(labels) != len(scans) * len(CLASSES):
        raise ValueError("画像とクラスの組にラベルの欠落があります")
    return labels


def patient_groups(scans: dict[str, Slice], image_hashes: dict[str, str]) -> dict[str, str]:
    parents = {scan.patient: scan.patient for scan in scans.values()}

    def representative(patient: str) -> str:
        while parents[patient] != patient:
            patient = parents[patient]
        return patient

    owners: dict[str, str] = {}
    for key, scan in scans.items():
        owner = owners.setdefault(image_hashes[key], scan.patient)
        parents[representative(scan.patient)] = representative(owner)
    return {patient: representative(patient) for patient in parents}


def split_patients(scans: dict[str, Slice], image_hashes: dict[str, str]) -> dict[str, int]:
    representatives = patient_groups(scans, image_hashes)
    keys = sorted(scans)
    groups = [representatives[scans[key].patient] for key in keys]
    return {
        keys[index]: fold
        for fold, (_, validation) in enumerate(GroupKFold(n_splits=4).split(keys, groups=groups))
        for index in validation
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scans = index_scans(args.data / "train")
    csv_bytes = (args.data / "train.csv").read_bytes()
    labels = load_labels(csv_bytes, scans)
    image_hashes = {
        key: hashlib.sha256(scan.path.read_bytes()).hexdigest() for key, scan in scans.items()
    }
    folds = split_patients(scans, image_hashes)
    print(f"患者 {len({scan.patient for scan in scans.values()})} 人、画像 {len(scans)} 枚")
    print("画像寸法", Counter((scan.height, scan.width) for scan in scans.values()))
    for region in CLASSES:
        areas = [
            int(decode_rle(labels[key, region], scan.height, scan.width).sum())
            for key, scan in scans.items()
        ]
        positive = [area for area in areas if area]
        print(region, "陽性率", len(positive) / len(areas), "陽性面積中央値", np.median(positive))
    slice_numbers: dict[str, list[int]] = {}
    for scan in scans.values():
        slice_numbers.setdefault(scan.visit, []).append(scan.number)
    print(
        "欠番のある撮像日数", sum(max(ns) - min(ns) + 1 != len(ns) for ns in slice_numbers.values())
    )
    print("fold ごとの画像数", Counter(folds.values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "split_version": "v1",
        "labels_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "image_sha256": image_hashes,
        "folds": folds,
    }
    args.output.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
