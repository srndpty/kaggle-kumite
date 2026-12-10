"""Kaggle SDK の採点行と、公開済み F01 の出所を照合する。"""

import argparse
import csv
import json
from pathlib import Path

from experiment import ROOT

from kumite.provenance import file_sha256
from kumite.quality_gates import verify_export
from kumite.runs import RunStore


def verify_submission(remote: Path, output: Path) -> None:
    store = RunStore(ROOT / "outputs" / "exports")
    record = verify_export(store, "F01")
    sdk = json.loads((remote / "sdk.json").read_text(encoding="utf-8"))
    kernel = json.loads((remote / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata = json.loads(
        store.artifact_path("F01", "kernel-metadata.json").read_text(encoding="utf-8")
    )
    dataset = json.loads((remote / "dataset-metadata.json").read_text(encoding="utf-8"))
    if isinstance(dataset, str):
        dataset = json.loads(dataset)
    receipt = ROOT / "outputs" / "late-F01.csv"
    with receipt.open(newline="", encoding="utf-8") as stream:
        (row,) = csv.DictReader(stream)
    remote_script = file_sha256(remote / kernel["code_file"])
    isolated_sample = file_sha256(remote / "isolated.csv")
    if (
        kernel["id"] != metadata["id"]
        or kernel["dataset_sources"] != metadata["dataset_sources"]
        or kernel["dataset_sources"] != [f"{dataset['ownerUser']}/{dataset['datasetSlug']}"]
        or sdk["dataset_id"] != dataset["datasetId"]
        or remote_script != record.artifacts["submission.py"]
        or isolated_sample != record.artifacts["submission.csv"]
        or sdk["submission_id"] <= 0
        or sdk["description"] != row["description"]
        or sdk["status"] != row["status"]
        or float(sdk["public_score"]) != float(row["publicScore"])
        or float(sdk["private_score"]) != float(row["privateScore"])
    ):
        raise ValueError("Kaggle の採点票、Notebook、Dataset と F01 の証跡が一致しません")
    document = {
        "export_id": "F01",
        "export_evidence_sha256": record.artifacts["export_evidence.json"],
        "weights_sha256": record.artifacts["vessels.pt"],
        "submission_script_sha256": remote_script,
        "isolated_sample_sha256": isolated_sample,
        "score_receipt_sha256": file_sha256(receipt),
        "sdk_response_sha256": file_sha256(remote / "sdk.json"),
        "verifier_sha256": file_sha256(Path(__file__)),
        "submission_id": sdk["submission_id"],
        "scores": {"public": float(sdk["public_score"]), "private": float(sdk["private_score"])},
        "kernel_id": kernel["id"],
        "kernel_numeric_id": kernel["id_no"],
        "version_from_submission_command": 1,
        "kernel_version_returned_by_scoring_api": None,
        "dataset_id": sdk["dataset_id"],
        "dataset_current_version": sdk["dataset_current_version"],
        "dataset_version_returned_by_scoring_api": None,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_submission(args.remote, args.output)
