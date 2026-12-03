"""確定済み export から、非公開 Kaggle Dataset と Notebook の入力を作る。"""

import argparse
import json
import re
import tempfile
from pathlib import Path

from embeddings import ENCODER_FILES

from kumite.provenance import checked_bytes
from kumite.quality_gates import verify_export
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
SLUG = "jigsaw-multilingual-toxic-comment-classification"


def stage(run: str, owner: str, destination: Path) -> None:
    if destination.exists() or re.fullmatch(r"[a-z0-9_-]+", owner) is None:
        raise ValueError("Invalid Kaggle owner or staging destination")
    store = RunStore(COMP / "outputs" / "exports")
    record = verify_export(store, run)
    manifest_name = "jigsaw043-package.json"
    payload = checked_bytes(
        store.artifact_path(run, manifest_name), record.artifacts[manifest_name]
    )
    manifest = json.loads(payload)
    if manifest["files"]["model.joblib"] != record.artifacts["model.joblib"]:
        raise ValueError("Packaged head differs from final export")
    dataset_id = f"{owner}/kumite-043-final-model"
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        target = Path(folder) / "ready"
        dataset = target / "dataset"
        notebook = target / "notebook"
        dataset.mkdir(parents=True)
        notebook.mkdir()
        (dataset / manifest_name).write_bytes(payload)
        for name, digest in manifest["files"].items():
            if name == "model.joblib":
                source = store.artifact_path(run, name)
            elif name in ENCODER_FILES:
                source = COMP / "data" / "encoder" / name
            else:
                raise ValueError(f"Unexpected package member {name}")
            output = dataset / name
            output.parent.mkdir(exist_ok=True)
            output.write_bytes(checked_bytes(source, digest))
        (dataset / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "id": dataset_id,
                    "title": "Kumite 043 Final Model",
                    "licenses": [{"name": "other"}],
                }
            ),
            encoding="utf-8",
        )
        (notebook / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": f"{owner}/kumite-043-final",
                    "title": "Kumite 043 Final",
                    "code_file": "kaggle_predict.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_internet": False,
                    "competition_sources": [SLUG],
                    "dataset_sources": [dataset_id],
                    "kernel_sources": [],
                }
            ),
            encoding="utf-8",
        )
        code = COMP / "notebooks" / "kaggle_predict.py"
        seal_name = "export_evidence.json"
        seal = json.loads(
            checked_bytes(store.artifact_path(run, seal_name), record.artifacts[seal_name])
        )
        files = json.loads(seal["source"])["files"]
        digest = files[
            next(name for name in files if name.endswith("/notebooks/kaggle_predict.py"))
        ]
        (notebook / code.name).write_bytes(checked_bytes(code, digest))
        target.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("owner")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.run, args.owner, args.destination)
