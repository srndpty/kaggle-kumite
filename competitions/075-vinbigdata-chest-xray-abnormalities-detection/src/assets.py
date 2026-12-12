"""Read only bytes authenticated by the registered local asset observations."""

import csv
import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import NotRequired, TypedDict, cast
from zipfile import ZipFile, is_zipfile

from metric import Truth, annotation_truth

from kumite.contracts import PinnedAsset
from kumite.provenance import checked_bytes

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "registration.json"


class Image(TypedDict):
    sha256: str
    pixels: str
    patient: str
    partition: str


class Split(TypedDict):
    split_version: str
    annotations_sha256: str
    images: dict[str, Image]


class Registration(TypedDict):
    split_version: str
    split_sha256: str
    annotations_sha256: str
    sample_sha256: str
    test_dicom_sha256: NotRequired[str]
    pixel_range_exceptions: NotRequired[list[str]]


def registration() -> Registration:
    return cast(Registration, json.loads(REGISTRATION.read_text(encoding="utf-8")))


def annotation_asset(expected: Registration) -> PinnedAsset:
    return PinnedAsset(
        name="vinbigdata_csv",
        source_url="https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data",
        revision="2026-12-12-kaggle-cli",
        files={
            "train.csv": expected["annotations_sha256"],
            "sample_submission.csv": expected["sample_sha256"],
        },
        hash_origin="local_observed",
    )


def annotation_rows(payload: bytes) -> list[dict[str, str]]:
    stream = io.BytesIO(payload)
    if is_zipfile(stream):
        with ZipFile(stream) as archive:
            payload = archive.read("train.csv")
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline="")))


def load_active(
    annotations: Path, split: Path, expected: Registration
) -> tuple[Split, list[dict[str, str]]]:
    bundle = cast(Split, json.loads(checked_bytes(split, expected["split_sha256"])))
    digest = annotation_asset(expected).files["train.csv"]
    if (
        bundle["split_version"] != expected["split_version"]
        or bundle["annotations_sha256"] != digest
    ):
        raise ValueError("registered split and annotations differ")
    return bundle, annotation_rows(checked_bytes(annotations, digest))


def dicom_bytes(
    archive: ZipFile, image_id: str, expected: Image | str, *, test: bool = False
) -> bytes:
    directory = "test" if test else "train"
    payload = archive.read(f"{directory}/{image_id}.dicom")
    digest = expected if isinstance(expected, str) else expected["sha256"]
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"DICOM fingerprint mismatch: {image_id}")
    return payload


def partition_ids(bundle: Split, partition: str) -> tuple[set[str], set[str]]:
    if partition not in {"0", "1", "2", "holdout"}:
        raise ValueError("unknown active partition")
    train = {
        key
        for key, image in bundle["images"].items()
        if image["partition"] not in {partition, "holdout"}
    }
    assessment = {key for key, image in bundle["images"].items() if image["partition"] == partition}
    if not train or not assessment:
        raise ValueError("empty active partition")
    return train, assessment


def fold_targets(
    bundle: Split, raw_annotations: list[dict[str, str]], partition: str, *, merge_training: bool
) -> tuple[Truth, Truth]:
    train, assessment = partition_ids(bundle, partition)
    train_rows = [row for row in raw_annotations if row["image_id"] in train]
    assess_rows = [row for row in raw_annotations if row["image_id"] in assessment]
    return annotation_truth(train_rows, exact=not merge_training), annotation_truth(assess_rows)


def load_test_digests(sample: Path, inventory: Path, expected: Registration) -> dict[str, str]:
    raw = checked_bytes(sample, annotation_asset(expected).files["sample_submission.csv"])
    sample_ids = [row["image_id"] for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))]
    digest = expected.get("test_dicom_sha256")
    if digest is None:
        raise ValueError("official test inventory is not registered")
    document = cast(Mapping[str, str], json.loads(checked_bytes(inventory, digest)))
    if len(sample_ids) != len(set(sample_ids)) or set(sample_ids) != set(document):
        raise ValueError("test inventory differs from registered sample")
    return {key: document[key] for key in sample_ids}
