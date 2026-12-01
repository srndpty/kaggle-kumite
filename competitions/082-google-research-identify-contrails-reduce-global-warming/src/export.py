"""選定済みモデルを Kaggle 提出用 Notebook とチェックポイントにする。"""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from contrail_data import SIZE, checked_bytes
from dummy import SLUG
from train import (
    DATA,
    REPO,
    ROOT,
    WEIGHTS,
    add_contract_arguments,
    contract_assessor,
    load_manifest,
    plan_contract,
    source,
)

from kumite.experiments import ExperimentRecord
from kumite.kaggle_notebook import write_cpu_notebook
from kumite.quality_gates import publish_export
from kumite.rle import decode, encode
from kumite.runs import RunStore

FIELDS = ["record_id", "encoded_pixels"]


def template_keys(sample: Path) -> list[str]:
    with sample.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Invalid template columns")
        keys = [row["record_id"] for row in reader]
    ids = {path.name for path in (sample.parent / "test").iterdir() if path.is_dir()}
    if not keys or len(keys) != len(set(keys)) or set(keys) != ids:
        raise ValueError("Invalid test ID coverage")
    return keys


def write_submission(path: Path, keys: list[str], predictions: list[np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(
            (key, encode(pred, order="F") or "-")
            for key, pred in zip(keys, predictions, strict=True)
        )
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Invalid submission columns")
        for key, prediction, row in zip(keys, predictions, reader, strict=True):
            if row["record_id"] != key or not np.array_equal(
                decode(
                    "" if row["encoded_pixels"] == "-" else row["encoded_pixels"],
                    (SIZE, SIZE),
                    order="F",
                ),
                prediction,
            ):
                raise ValueError("Submission does not match inference")


NOTEBOOK = """\
import sys
import types
from io import BytesIO
from pathlib import Path

import torch
from torch.nn import functional as F

for name, code in MODULES.items():
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(code, name + ".py", "exec"), module.__dict__)

from contrail_data import SIZE, checked_bytes, features, load_bands
from contrail_model import Settings, UNet, probability

samples = [p / SLUG / "sample_submission.csv" for p in (INPUT, INPUT / "competitions")]
samples = [p for p in samples if p.is_file()]
if len(samples) != 1:
    raise ValueError("Expected one official sample CSV")
sample = samples[0]
keys = template_keys(sample)
preview = tuple(keys) == PREVIEW_IDS
validation_root = sample.parent / "validation"
if preview and not all((validation_root / key).is_dir() for key in keys):
    raise ValueError("Preview IDs without matching validation tiles")
matches = [INPUT / MODEL_SLUG / "model.pt", *INPUT.glob(f"datasets/*/{MODEL_SLUG}/model.pt"),
           *INPUT.glob(f"*/{MODEL_SLUG}/model.pt")]
matches = [path for path in matches if path.is_file()]
if len(matches) != 1:
    raise ValueError("Missing or ambiguous checkpoint")
payload = checked_bytes(matches[0], MODEL_HASH)
torch.set_num_threads(4)
model = UNet().eval()
model.load_state_dict(torch.load(BytesIO(payload), map_location="cpu", weights_only=True))
config = Settings(**CONFIG)
predictions = []
with torch.inference_mode():
    for key in keys:
        bands = load_bands(sample.parent / "test" / key)
        x = features(bands, NORM, context=config.context, differences=config.differences)
        pred = probability(model, torch.from_numpy(x)[None], config)
        if config.size != SIZE:
            pred = F.interpolate(pred, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        predictions.append((pred[0, 0] >= config.threshold).numpy())
write_submission(OUTPUT, keys, predictions)
"""


def notebook_source(
    directory: Path, params: dict[str, object], model_slug: str, preview: tuple[str, ...]
) -> str:
    modules = {
        name: (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        for name in ("contrail_data", "contrail_model")
    }
    rle = (REPO / "src/kumite/rle.py").read_text(encoding="utf-8")
    import inspect

    helpers = inspect.getsource(template_keys) + "\n" + inspect.getsource(write_submission)
    digest = sha256((directory / WEIGHTS).read_bytes()).hexdigest()
    return (
        "from pathlib import Path\nimport csv\n"
        "INPUT = Path('/kaggle/input')\nOUTPUT = Path('/kaggle/working/submission.csv')\n"
        f"SLUG = {SLUG!r}\nFIELDS = {FIELDS!r}\nMODULES = {modules!r}\n"
        f"CONFIG = {params['model']!r}\nNORM = {params['normalization']!r}\n"
        f"MODEL_SLUG = {model_slug!r}\nMODEL_HASH = {digest!r}\nPREVIEW_IDS = {preview!r}\n"
        "SIZE = 256\n" + rle + "\n" + helpers + "\n" + NOTEBOOK
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("export_id")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    add_contract_arguments(parser)
    args = parser.parse_args()
    store = RunStore(ROOT)
    manifest, digest = load_manifest(args.manifest, require_current=True)
    plan, expected = plan_contract(args.plan, manifest, digest, args.p4_plan, args.p4_receipt)
    winner = json.loads(args.receipt.read_text(encoding="utf-8"))["winner"]
    if winner not in plan.candidates:
        raise ValueError("Winner is not in the registered plan")
    params = {
        key: value for key, value in store.record(winner).params.items() if key != "environment"
    }
    model_slug = f"kumite-082-{args.export_id.lower()}-weights"
    dataset_id = f"{args.owner}/{model_slug}"
    notebook_id = f"{args.owner}/kumite-082-final"
    preview = tuple(template_keys(DATA / "sample_submission.csv"))
    metadata = {"id": dataset_id, "title": "Kumite 082 checkpoint", "licenses": [{"name": "other"}]}

    def write(path: Path, record: ExperimentRecord) -> None:
        (path / WEIGHTS).write_bytes(
            checked_bytes(store.artifact_path(record.run_id, WEIGHTS), record.artifacts[WEIGHTS])
        )
        write_cpu_notebook(
            path,
            notebook_source(path, params, model_slug, preview),
            kernel_id=notebook_id,
            title="Kumite 082 Final",
            competition=SLUG,
        )
        kernel = path / "kernel-metadata.json"
        settings = json.loads(kernel.read_text(encoding="utf-8"))
        settings["dataset_sources"] = [dataset_id]
        kernel.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        (path / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    def validate(path: Path) -> None:
        code = notebook_source(path, params, model_slug, preview)
        cells = json.loads((path / "submit.ipynb").read_text(encoding="utf-8"))["cells"]
        settings = json.loads((path / "kernel-metadata.json").read_text(encoding="utf-8"))
        if (
            len(cells) != 1
            or "".join(cells[0]["source"]) != code
            or settings["id"] != notebook_id
            or settings["dataset_sources"] != [dataset_id]
            or settings["competition_sources"] != [SLUG]
            or settings["code_file"] != "submit.ipynb"
            or settings["is_private"] is not True
            or settings["enable_internet"] is not False
            or json.loads((path / "dataset-metadata.json").read_text(encoding="utf-8")) != metadata
        ):
            raise ValueError("Invalid export metadata or notebook")
        compile(code, "submit.ipynb", "exec")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=contract_assessor(manifest, digest, expected),
            source=source(params),
            write=write,
            validate_outputs=validate,
            required_outputs=(
                WEIGHTS,
                "submit.ipynb",
                "kernel-metadata.json",
                "dataset-metadata.json",
            ),
            export_files=(
                Path(__file__).relative_to(REPO).as_posix(),
                (ROOT / "src/dummy.py").relative_to(REPO).as_posix(),
            ),
        )
    )


if __name__ == "__main__":
    main()
