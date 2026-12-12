"""Resolve registered data and compute the common assessment from saved predictions."""

import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict, cast

import pydicom
import torch
from assets import ROOT, Split, load_active, registration
from metric import Detection, mean_average_precision
from postprocess import Candidate
from prepare import SOURCE, verify

from kumite.contracts import canonical_sha256
from kumite.provenance import checked_bytes


class Prediction(TypedDict):
    width: int
    height: int
    candidates: list[Candidate]


@dataclass(frozen=True)
class Data:
    annotations: Path
    split: Path
    archive: Path
    weights: Path
    active: Split
    rows: list[dict[str, str]]
    dimensions: dict[str, tuple[int, int]]
    data_hash: str
    population: str

    @classmethod
    def read(cls, annotations: Path, split: Path, archive: Path, weights: Path) -> "Data":
        expected = registration()
        bundle, rows = load_active(annotations, split, expected)
        verify(bundle["images"], {row["image_id"] for row in rows})
        reviewed = json.loads((ROOT / "review-eda.json").read_bytes())
        inventory = json.loads(
            checked_bytes(ROOT / "outputs/p2-review/dicom.json", reviewed["input_sha256"]["dicom"])
        )["train"]
        if set(inventory) != set(bundle["images"]) or not archive.is_file():
            raise ValueError("registered DICOM coverage differs")
        dimensions = {key: (int(row["cols"]), int(row["rows"])) for key, row in inventory.items()}
        identities = {key: record["sha256"] for key, record in bundle["images"].items()}
        fingerprint = canonical_sha256(
            {"annotations": expected["annotations_sha256"], "dicom": identities}
        )
        population = canonical_sha256(
            {
                "split": expected["split_sha256"],
                "metric": METRIC,
                "annotations": expected["annotations_sha256"],
            }
        )
        return cls(
            annotations, split, archive, weights, bundle, rows, dimensions, fingerprint, population
        )


METRIC = "reader-linkage-proxy-v2"
EXECUTION_FILES = (
    *SOURCE.files,
    "review-eda.json",
    "src/detector.py",
    "src/training_data.py",
    "src/inference.py",
    "src/runtime.py",
    "src/cv.py",
    "src/stages.py",
)


def software() -> dict[str, object]:
    from pydicom.pixels.decoders.base import get_decoder
    from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless

    return {
        "python": platform.python_version(),
        "torch": version("torch"),
        "torchvision": version("torchvision"),
        "pydicom": pydicom.__version__,
        "pillow": version("pillow"),
        "numpy": version("numpy"),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "pydicom_native": [str(ImplicitVRLittleEndian), str(ExplicitVRLittleEndian)],
        "jpeg2000_lossless": {
            "uid": str(JPEG2000Lossless),
            "plugin_priority": list(get_decoder(JPEG2000Lossless).available_plugins),
        },
        "registered_transfer_syntax_counts": {
            "train": {
                "1.2.840.10008.1.2": 8965,
                "1.2.840.10008.1.2.4.90": 5299,
                "1.2.840.10008.1.2.1": 736,
            },
            "test": {
                "1.2.840.10008.1.2": 1966,
                "1.2.840.10008.1.2.4.90": 1033,
                "1.2.840.10008.1.2.1": 1,
            },
        },
        "pixel_range_exceptions": registration().get("pixel_range_exceptions", []),
    }


def read_predictions(path: Path) -> dict[str, Prediction]:
    return cast(dict[str, Prediction], json.loads(path.read_bytes()))


def score_predictions(
    data: Data,
    predictions: dict[str, Prediction],
    ids: set[str],
    *,
    exact: bool = False,
) -> float:
    from metric import annotation_truth

    if set(predictions) != ids:
        raise ValueError("saved predictions differ from the scoring image IDs")
    detections: dict[int, list[Detection]] = {}
    for key, prediction in predictions.items():
        if (prediction["width"], prediction["height"]) != data.dimensions[key]:
            raise ValueError("prediction geometry differs from authenticated DICOM")
        for label, confidence, coordinates in prediction["candidates"]:
            x0, y0, x1, y1 = coordinates
            detections.setdefault(label, []).append((key, confidence, (x0, y0, x1, y1)))
    truth = annotation_truth([row for row in data.rows if row["image_id"] in ids], exact=exact)
    return mean_average_precision(
        detections, truth, dimensions={key: data.dimensions[key] for key in ids}
    )


def oof_scores(data: Data, predictions: dict[str, Prediction]) -> tuple[list[float], float]:
    groups = [
        {key for key, image in data.active["images"].items() if image["partition"] == str(fold)}
        for fold in range(3)
    ]
    pooled = score_predictions(data, predictions, set.union(*groups))
    return [
        score_predictions(data, {key: predictions[key] for key in ids}, ids) for ids in groups
    ], pooled
