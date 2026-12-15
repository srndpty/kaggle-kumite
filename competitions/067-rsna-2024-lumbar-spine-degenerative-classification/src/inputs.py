"""#067 の正本入力の監査。CSV・DICOM のハッシュ、シリーズ一覧、座標注釈、検証分割を固定する。

P2 で確定した `data_hash`・`split_hash` は `p2-audit.json` に保存し、学習の入口で照合する。
"""

import csv
import hashlib
import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from dicom_io import KINDS, header_row
from folds import SPLIT_VERSION, assign_folds, check_study_disjoint
from labels import GROUP_MASKS, GROUPS, LEVELS, Labels, read_labels

from kumite.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AUDIT_FILE = ROOT / "p2-audit.json"
CSV_FILES = ("train.csv", "train_series_descriptions.csv", "train_label_coordinates.csv")
COORD_CONDITIONS = {
    "Spinal Canal Stenosis": "spinal_canal_stenosis",
    "Left Neural Foraminal Narrowing": "left_neural_foraminal_narrowing",
    "Right Neural Foraminal Narrowing": "right_neural_foraminal_narrowing",
    "Left Subarticular Stenosis": "left_subarticular_stenosis",
    "Right Subarticular Stenosis": "right_subarticular_stenosis",
}
COORD_LEVELS = {level.upper().replace("_", "/"): level for level in LEVELS}

SeriesTable = dict[int, dict[str, list[int]]]


@dataclass(frozen=True)
class Coordinate:
    study: int
    series: int
    instance: int
    condition: str
    level: str
    x: float
    y: float


@dataclass(frozen=True)
class Inputs:
    labels: Labels
    series: SeriesTable
    coordinates: tuple[Coordinate, ...]
    # (study, series) → 元画像の InstanceNumber → (rows, cols)
    instances: dict[tuple[int, int], dict[int, tuple[int, int]]]
    folds: np.ndarray
    data_hash: str
    split_hash: str
    image_hashes: dict[str, str]


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_series_table(path: Path) -> SeriesTable:
    """study → シリーズ種別 → series_id（昇順）。同一行の重複と種別の矛盾を拒否する。"""
    seen: dict[tuple[int, int], str] = {}
    table: SeriesTable = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["study_id"]), int(row["series_id"]))
            kind = row["series_description"]
            if kind not in KINDS:
                raise ValueError(f"未知のシリーズ種別です: {kind}")
            if key in seen:
                raise ValueError(
                    f"シリーズ一覧に重複または種別の矛盾があります: {key} {seen[key]} / {kind}"
                )
            seen[key] = kind
            table.setdefault(key[0], {}).setdefault(kind, []).append(key[1])
    return {study: {k: sorted(v) for k, v in kinds.items()} for study, kinds in table.items()}


def read_coordinates(path: Path) -> tuple[Coordinate, ...]:
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows.append(
                Coordinate(
                    int(row["study_id"]),
                    int(row["series_id"]),
                    int(row["instance_number"]),
                    COORD_CONDITIONS[row["condition"]],
                    COORD_LEVELS[row["level"]],
                    float(row["x"]),
                    float(row["y"]),
                )
            )
    return tuple(rows)


def scan_headers(images: Path, series: SeriesTable) -> dict[tuple[int, int], np.ndarray]:
    """全 DICOM のヘッダー（画素なし）を読み、シリーズごとの geometry 行を返す。"""
    keys = [
        (study, sid) for study, kinds in series.items() for ids in kinds.values() for sid in ids
    ]

    def read(key: tuple[int, int]) -> np.ndarray:
        files = sorted((images / str(key[0]) / str(key[1])).glob("*.dcm"))
        if not files:
            raise ValueError(f"DICOM がありません: {key}")
        return np.stack([header_row(pydicom.dcmread(p, stop_before_pixels=True)) for p in files])

    with ThreadPoolExecutor(16) as pool:
        return dict(zip(keys, pool.map(read, keys), strict=True))


def check_coordinates(
    coordinates: Iterable[Coordinate], instances: dict[tuple[int, int], dict[int, tuple[int, int]]]
) -> dict[str, int]:
    """座標の参照先（study・series・instance）と、有限性・画像範囲を検査する。"""
    count = 0
    for c in coordinates:
        key = (c.study, c.series)
        if key not in instances:
            raise ValueError(f"座標がシリーズ一覧にない series を参照しています: {key}")
        if c.instance not in instances[key]:
            raise ValueError(f"座標が存在しない instance を参照しています: {key} {c.instance}")
        rows, cols = instances[key][c.instance]
        if not (np.isfinite(c.x) and np.isfinite(c.y)):
            raise ValueError(f"座標が有限ではありません: {c}")
        if not (0 <= c.x <= cols and 0 <= c.y <= rows):
            raise ValueError(f"座標が画像範囲外です: {c} ({cols}x{rows})")
        count += 1
    return {"coordinates": count}


def image_hashes(root: Path) -> dict[str, str]:
    files = sorted(root.rglob("*.dcm"))
    with ThreadPoolExecutor(8) as pool:
        digests = list(pool.map(file_sha256, files))
    return {p.relative_to(root).as_posix(): d for p, d in zip(files, digests, strict=True)}


def fold_diagnostics(inputs: Inputs) -> list[dict[str, object]]:
    """fold 別の any_severe_spinal 陽性数・条件群別分布・欠損・シリーズ構成（P3 前の確認用）。"""
    report = []
    grades = inputs.labels.grades
    for fold in sorted(set(inputs.folds.tolist())):
        rows = inputs.folds == fold
        g = grades[rows]
        studies = [s for s, r in zip(inputs.labels.study_ids, rows, strict=True) if r]
        spinal = g[:, GROUP_MASKS["spinal"]]
        entry: dict[str, object] = {
            "fold": fold,
            "studies": int(rows.sum()),
            "any_severe_spinal": int((spinal == 2).any(axis=1).sum()),
        }
        for group in GROUPS:
            block = g[:, GROUP_MASKS[group]]
            entry[group] = [int((block == k).sum()) for k in (0, 1, 2)]
            entry[f"{group}_missing"] = int((block == -1).sum())
        for kind in KINDS:
            entry[f"absent:{kind}"] = sum(kind not in inputs.series[s] for s in studies)
        entry["multi_axial"] = sum(len(inputs.series[s].get("Axial T2", [])) > 1 for s in studies)
        report.append(entry)
    return report


def audit_input(*, verify_against_p2: bool = True) -> Inputs:
    labels = read_labels(DATA / "train.csv")
    series = read_series_table(DATA / "train_series_descriptions.csv")
    if set(series) != set(labels.study_ids):
        raise ValueError("train.csv とシリーズ一覧の study 集合が一致しません")
    hashes = image_hashes(DATA / "train_images")
    on_disk = {tuple(map(int, name.split("/")[:2])) for name in hashes}
    listed = {(s, i) for s, kinds in series.items() for ids in kinds.values() for i in ids}
    if on_disk != listed:
        raise ValueError("DICOM のディレクトリとシリーズ一覧が一致しません")
    headers = scan_headers(DATA / "train_images", series)
    instances = {
        key: {int(r[0]): (int(r[12]), int(r[13])) for r in rows} for key, rows in headers.items()
    }
    for key, rows in headers.items():
        if len(instances[key]) != len(rows):
            raise ValueError(f"InstanceNumber が重複しています: {key}")
    coordinates = read_coordinates(DATA / "train_label_coordinates.csv")
    check_coordinates(coordinates, instances)
    data_hash = fingerprint(
        {"csv": {name: file_sha256(DATA / name) for name in CSV_FILES}, "images": hashes}
    )
    folds = assign_folds(labels)
    check_study_disjoint(labels.study_ids, folds)
    split_hash = fingerprint([labels.study_ids, folds.tolist(), SPLIT_VERSION])
    if verify_against_p2:
        fixed = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
        if (fixed["data_hash"], fixed["split_hash"]) != (data_hash, split_hash):
            raise ValueError("P2 で固定した data_hash / split_hash と一致しません")
    return Inputs(labels, series, coordinates, instances, folds, data_hash, split_hash, hashes)


def audit_summary(inputs: Inputs) -> dict[str, object]:
    slice_counts = {
        kind: sorted(
            len(inputs.instances[(s, i)])
            for s, kinds in inputs.series.items()
            for i in kinds.get(kind, [])
        )
        for kind in KINDS
    }
    return {
        "data_hash": inputs.data_hash,
        "split_hash": inputs.split_hash,
        "split_version": SPLIT_VERSION,
        "studies": len(inputs.labels.study_ids),
        "series": sum(len(ids) for kinds in inputs.series.values() for ids in kinds.values()),
        "dicom_files": len(inputs.image_hashes),
        "instance_manifest_sha256": fingerprint(
            sorted([k[0], k[1], sorted(v.items())] for k, v in inputs.instances.items())
        ),
        "slices": {
            kind: {"series": len(c), "total": sum(c), "min": c[0], "max": c[-1]}
            for kind, c in slice_counts.items()
        },
        **check_coordinates(inputs.coordinates, inputs.instances),
        "folds": fold_diagnostics(inputs),
    }


# P2 レビュー時点（2026-12-14）に `experiment.py audit` が出力した値。
P2_REVIEWED = (
    "d9b8b6a40b2c4e1dafa78224eab44ff1ec7133bd83b666241ff69598e9d3c5fe",
    "7c59320833064cb5eebb81ed0d4e71ddc918fe3d73dbe7ba29536d4322425670",
)


def main() -> None:
    """`p2-audit.json` を書き出す。P2 レビュー時点のハッシュと一致しなければ拒否する。"""
    inputs = audit_input(verify_against_p2=False)
    if (inputs.data_hash, inputs.split_hash) != P2_REVIEWED:
        raise ValueError("P2 レビュー時点の data_hash / split_hash と一致しません")
    AUDIT_FILE.write_bytes((json.dumps(audit_summary(inputs), indent=2) + "\n").encode())  # LF 固定
    print(AUDIT_FILE)


if __name__ == "__main__":
    main()
