"""監査済み export の提出用バンドルを作る。"""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from experiment import COMP, REPO, load_plan, recipe_for
from finalize import EXPORT_STORE, MODEL, execute

from kumite.kaggle_notebook import write_cpu_notebook
from kumite.provenance import file_sha256

SLUG = "vesuvius-challenge-ink-detection"


def build(plan_path: Path, receipt: Path, output: Path, owner: str) -> None:
    directory = execute(plan_path, receipt, verify_only=True)
    run = EXPORT_STORE.record(directory.name)
    weights = directory / MODEL
    if file_sha256(weights) != run.artifacts[MODEL]:
        raise ValueError("公開重みが export 証跡と一致しません")
    selected = json.loads(receipt.read_bytes())["winner"]
    recipe = recipe_for(selected, load_plan(plan_path))
    dataset = output / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(weights, dataset / MODEL)
    with ZipFile(dataset / "runtime.zip", "w") as archive:
        for name in ("submission.py", "ink_model.py", "ink.py", "fragments.py"):
            archive.write(COMP / "src" / name, name)
        for name in ("unet.py", "rle.py"):
            archive.write(REPO / "src" / "kumite" / name, f"kumite/{name}")
    dataset_id = f"{owner}/kumite-vesuvius-099-final-assets"
    (dataset / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "Kumite Vesuvius 099 Final Assets",
                "id": dataset_id,
                "licenses": [{"name": "other"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    runtime_hash = file_sha256(dataset / "runtime.zip")
    source = f"""from pathlib import Path
import sys
from zipfile import ZipFile
import hashlib

weights, = Path('/kaggle/input').rglob('{MODEL}')
with weights.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == '{run.artifacts[MODEL]}'
package = Path('/tmp/vesuvius099')
runtime = weights.with_name('runtime.zip')
with runtime.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == '{runtime_hash}'
with ZipFile(runtime) as archive:
    archive.extractall(package)
sys.path.insert(0, str(package))
from submission import predict_submission, restored
from ink_model import Recipe

recipe = Recipe(**{asdict(recipe)!r})
model = restored(weights, recipe, 'cuda')
predict_submission(model, Path('/kaggle/input/competitions/{SLUG}'), Path('/kaggle/working/submission.csv'), recipe)
"""
    notebook = output / "notebook"
    write_cpu_notebook(
        notebook,
        source,
        kernel_id=f"{owner}/kumite-vesuvius-099-final",
        title="Kumite Vesuvius 099 Final",
        competition=SLUG,
    )
    path = notebook / "kernel-metadata.json"
    metadata = json.loads(path.read_bytes())
    metadata["dataset_sources"] = [dataset_id]
    metadata["enable_gpu"] = True
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("owner")
    args = parser.parse_args()
    build(args.plan, args.receipt, args.output, args.owner)


if __name__ == "__main__":
    main()
