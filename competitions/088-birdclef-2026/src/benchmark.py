"""選定済み Notebook の CPU 推論時間と、学習録音への適合度を測る。"""

import csv
import json
import os
import platform
from importlib.metadata import version
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from dataset import WINDOW, audio, crop, rows
from evaluation import validate_scores
from model import build, predict
from train import COMP, ROOT

from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import verify_export
from kumite.runs import RunStore


def run() -> dict[str, object]:
    output = COMP / "outputs"
    exports = RunStore(output / "exports")
    record = verify_export(exports, "final-088")
    checkpoint = exports.artifact_path(record.run_id, "birdclef088-weights.pt")
    payload = checked_bytes(checkpoint, record.artifacts[checkpoint.name])
    review = output / "review-export"
    release = json.loads((review / "review-export.json").read_text(encoding="utf-8"))
    if release["original_export_evidence"] != record.artifacts["export_evidence.json"]:
        raise ValueError("Reviewed Notebook is detached from its training export")
    notebook = review / "submit.ipynb"
    source = "".join(
        json.loads(checked_bytes(notebook, release["files"][notebook.name]))["cells"][0]["source"]
    )
    receipt = COMP / "selection-final.json"
    selection = json.loads(checked_bytes(receipt, release["selection_sha256"]))
    winner = RunStore(COMP)
    inputs = winner.artifact_path(selection["winner"], "inputs.json")
    manifest = json.loads(
        checked_bytes(inputs, winner.record(selection["winner"]).artifacts["inputs.json"])
    )
    sample = checked_bytes(ROOT / "sample_submission.csv", manifest["sample_submission.csv"])
    species = next(csv.reader(StringIO(sample.decode("utf-8-sig"))))[1:]
    with TemporaryDirectory(dir=output, prefix="cpu-benchmark-") as temp:
        root = Path(temp)
        mount = root / "birdclef-2026"
        test = mount / "test_soundscapes"
        test.mkdir(parents=True)
        (mount / "sample_submission.csv").write_bytes(sample)
        (root / checkpoint.name).write_bytes(payload)
        recordings = sorted(file for file in manifest if file.startswith("train_soundscapes/"))
        source_hashes = {file: manifest[file] for file in recordings}
        if not recordings:
            raise ValueError("Missing benchmark audio")
        verified = {
            file: checked_bytes(ROOT / file, digest) for file, digest in source_hashes.items()
        }
        for i in range(600):
            (test / f"BC2026_Test_{i:04d}_S99_20250101_000000.ogg").write_bytes(
                verified[recordings[i % len(recordings)]]
            )
        cwd = Path.cwd()
        try:
            os.chdir(root)
            started = perf_counter()
            exec(source.replace('Path("/kaggle/input")', f"Path({str(root)!r})"), {})
            elapsed = perf_counter() - started
        finally:
            os.chdir(cwd)
        with (root / "submission.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != ["row_id", *species]:
                raise ValueError("Incorrect submission header")
            result_rows = list(reader)
        expected = [
            f"{path.stem}_{end}" for path in sorted(test.glob("*.ogg")) for end in range(5, 61, 5)
        ]
        if [row[0] for row in result_rows] != expected:
            raise ValueError("Incorrect submission row IDs")
        validate_scores(
            (7200, len(species)), np.asarray([row[1:] for row in result_rows], dtype=np.float32)
        )

    focal_files: dict[str, tuple[int, str]] = {}
    metadata = list(rows(checked_bytes(ROOT / "train.csv", manifest["train.csv"])))
    for i, row in enumerate(metadata):
        focal_files.setdefault(row["primary_label"], (i, f"train_audio/{row['filename']}"))
    p = record.params
    rng = np.random.default_rng(p["seed"])
    used = {
        int(i)
        for _ in range(p["steps"])
        for i in rng.integers(len(metadata), size=p["windows"] // 4)[:3]
    }
    subsets = {kind: {"recordings": 0, "top1": 0, "top5": 0} for kind in ("sampled", "not_sampled")}
    torch.set_num_threads(4)
    device = torch.device("cpu")
    net = build(len(species)).eval()
    net.load_state_dict(torch.load(BytesIO(payload), map_location=device, weights_only=True))
    columns = {code: i for i, code in enumerate(species)}
    for label, (index, file) in focal_files.items():
        wave = audio(checked_bytes(ROOT / file, manifest[file]))
        starts = np.linspace(0, max(0, len(wave) - WINDOW), 4, dtype=np.int64)
        scores = predict(net, np.stack([crop(wave, int(start)) for start in starts]), device)
        order = np.argsort(-scores.max(axis=0), kind="stable")
        subset = subsets["sampled" if index in used else "not_sampled"]
        subset["recordings"] += 1
        subset["top1"] += int(order[0] == columns[label])
        subset["top5"] += int(columns[label] in order[:5])
    return {
        "recordings": 600,
        "rows": len(result_rows),
        "cpu_threads": 4,
        "cpu_seconds": elapsed,
        "focal_recordings": len(focal_files),
        "focal_subsets": subsets,
        "historical_unique_focal": len(used),
        "archive": {
            "original_export_evidence": record.artifacts["export_evidence.json"],
            "review_release_sha256": file_sha256(review / "review-export.json"),
            "notebook_sha256": release["files"][notebook.name],
            "selection_sha256": release["selection_sha256"],
        },
        "audio_sha256": source_hashes,
        "environment": {
            "cpu": platform.processor(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "soundfile": version("soundfile"),
            "librosa": version("librosa"),
        },
        "timed_scope": "Notebook execution including checkpoint load, OGG decode and CSV write; excludes fixture creation and validation",
    }


if __name__ == "__main__":
    result = run()
    path = COMP / "outputs" / "cpu-benchmark.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
