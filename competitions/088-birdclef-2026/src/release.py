"""選定済み重みを保ったまま、提出 Notebook の入力検査を更新する。"""

import csv
import json
from hashlib import sha256
from io import StringIO

from audit_history import check
from submission import preview_ids, write
from train import COMP, ROOT

from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import verify_export
from kumite.runs import RunStore


def main() -> None:
    proof = check()
    out = COMP / "outputs"
    exports = RunStore(out / "exports")
    exported = verify_export(exports, "final-088")
    cv = RunStore(COMP)
    receipt = (COMP / "selection-final.json").read_bytes()
    original_selection = checked_bytes(
        exports.artifact_path("final-088", "selection.json"), exported.artifacts["selection.json"]
    )
    if json.loads(receipt) != json.loads(original_selection):
        raise ValueError("Historical selection differs from its export")
    winner = json.loads(receipt)["winner"]
    record = cv.record(winner)
    if winner != "E03-final" or exported.params != record.params:
        raise ValueError("Unexpected historical export contract")
    manifest = json.loads(
        checked_bytes(cv.artifact_path(winner, "inputs.json"), record.artifacts["inputs.json"])
    )
    sample = checked_bytes(ROOT / "sample_submission.csv", manifest["sample_submission.csv"])
    species = next(csv.reader(StringIO(sample.decode("utf-8-sig"))))[1:]
    weight = "birdclef088-weights.pt"
    digest = exported.artifacts[weight]
    payload = checked_bytes(exports.artifact_path("final-088", weight), digest)
    path = out / "review-export"
    path.mkdir(exist_ok=False)
    (path / weight).write_bytes(payload)
    write(path, species, "shion5", preview=preview_ids(sample), weights_hash=digest)
    files = ("submit.ipynb", "kernel-metadata.json", weight)
    evidence = {
        "training_audit": proof,
        "original_export": "final-088",
        "original_export_evidence": exported.artifacts["export_evidence.json"],
        "selection_sha256": sha256(receipt).hexdigest(),
        "winner": winner,
        "files": {name: file_sha256(path / name) for name in files},
    }
    (path / "review-export.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
