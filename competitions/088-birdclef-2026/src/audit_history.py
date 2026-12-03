"""過去の E03 CV と final-088 の学習経路を固定入力で照合する。"""

import json
import subprocess
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch
from dataset import RATE, Window
from train import COMP

from kumite.paths import REPO_ROOT
from kumite.provenance import checked_bytes
from kumite.quality_gates import verify_export
from kumite.runs import RunStore

MODEL = "competitions/088-birdclef-2026/src/model.py"
FILES = (MODEL, "competitions/088-birdclef-2026/src/dataset.py", "src/kumite/audio.py", "uv.lock")


def archived(commit: str, evidence: bytes) -> tuple[dict[str, str], bytes]:
    hashes = json.loads(json.loads(evidence)["source"])["files"]
    model = b""
    for file in FILES:
        blob = subprocess.check_output(["git", "show", f"{commit}:{file}"], cwd=REPO_ROOT)
        if hashes[file] not in {
            sha256(blob).hexdigest(),
            sha256(blob.replace(b"\n", b"\r\n")).hexdigest(),
        }:
            raise ValueError(f"Archived source differs from evidence: {commit}:{file}")
        if file == MODEL:
            model = blob
    return {file: hashes[file] for file in FILES}, model


def check() -> dict[str, object]:
    store = RunStore(COMP)
    cv = store.record("E03")
    exports = RunStore(COMP / "outputs" / "exports")
    final = verify_export(exports, "final-088")
    for key, value in cv.params.items():
        if final.params.get(key) != value:
            raise ValueError(f"Historical training setting differs: {key}")
    if cv.params["head_tail"] is not False or final.params.get("frequency_mask", False):
        raise ValueError("Historical augmentation settings differ")
    a, m1 = archived(
        "fca3dbd",
        checked_bytes(
            store.artifact_path("E03", "cv_evidence.json"), cv.artifacts["cv_evidence.json"]
        ),
    )
    b, m2 = archived(
        "db5b2ef",
        checked_bytes(
            exports.artifact_path("final-088", "export_evidence.json"),
            final.artifacts["export_evidence.json"],
        ),
    )
    if any(a[key] != b[key] for key in FILES if key != MODEL):
        raise ValueError("Historical data or audio source differs")
    historical = []
    torch.set_num_threads(2)
    signal = np.sin(np.arange(6 * RATE, dtype=np.float32) / 73)
    paths = [Path("focal-a"), Path("focal-b")]
    data = SimpleNamespace(
        focal=paths,
        species=["a", "b"],
        focal_targets=np.eye(2, dtype=np.float32),
        targets=np.array([[True, True]]),
        windows=[Window(Path("sound"), 0, 5, frozenset({"a", "b"}))],
        read=lambda path: signal if path == paths[0] else signal[::-1].copy(),
    )
    for blob in (m1, m2):
        scope: dict[str, object] = {}
        exec(compile(blob.decode("utf-8"), MODEL, "exec"), scope)
        fit = cast(Callable[..., tuple[torch.nn.Module, list[float]]], scope["fit"])
        net, losses = fit(
            data, np.array([0]), mil=True, strong=True, device=torch.device("cpu"), steps=2
        )
        historical.append((net.state_dict(), losses))
    first, second = historical
    if first[1] != second[1] or not all(torch.equal(v, second[0][k]) for k, v in first[0].items()):
        raise ValueError("Historical E03 updates diverge")
    return {
        "cv_source": a,
        "export_source": b,
        "cv_commit": "fca3dbd",
        "export_commit": "db5b2ef",
        "identical_cpu_updates": 2,
        "cv_evidence": cv.artifacts["cv_evidence.json"],
        "export_evidence": final.artifacts["export_evidence.json"],
    }


if __name__ == "__main__":
    proof = check()
    path = COMP / "outputs" / "historical-training-audit.json"
    path.write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(path)
