"""チェックポイントとハッシュを照合する Kaggle Notebook を出力する。"""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

from gi_metric import assess_masks
from gi_model import Settings
from train import CHECKPOINTS, OOF, PLAN, REPO, ROOT, dataset, load_plan, source

from kumite.experiments import ExperimentRecord
from kumite.kaggle_notebook import write_cpu_notebook
from kumite.provenance import file_sha256
from kumite.quality_gates import publish_export
from kumite.runs import RunStore

SLUG = "uw-madison-gi-tract-image-segmentation"
NOTEBOOK = """\
import csv
import hashlib
import sys
import types
from pathlib import Path

import torch

for name, code in MODULES.items():
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(code, name + ".py", "exec"), module.__dict__)

from gi_data import CLASSES, decode_rle, encode_rle, index_scans, suppress_isolated_masks
from gi_model import Settings, UNet, input_image, resize_prediction

torch.set_num_threads(4)
samples = [p for p in INPUT.rglob("sample_submission.csv") if SLUG in p.parts]
if len(samples) != 1:
    raise ValueError("Expected one official sample_submission.csv")
root = samples[0].parent
with samples[0].open(newline="", encoding="utf-8") as stream:
    keys = [(row["id"], row["class"]) for row in csv.DictReader(stream)]
if keys:
    scans = index_scans(root / "test")
    if set(keys) != {(key, region) for key in scans for region in CLASSES}:
        raise ValueError("Test scans and submission keys differ")
else:
    scans = index_scans(root / "train")
    keys = [(key, region) for key in sorted(scans)[:2] for region in CLASSES]
if len(keys) != len(set(keys)):
    raise ValueError("Duplicate submission keys")
config = Settings(**CONFIG)
nets = []
for name, digest in WEIGHTS.items():
    paths = [path for path in INPUT.rglob(name) if MODEL_SLUG in path.parts]
    if len(paths) != 1 or hashlib.sha256(paths[0].read_bytes()).hexdigest() != digest:
        raise ValueError(f"Missing, ambiguous or corrupted checkpoint: {name}")
    net = UNet()
    net.load_state_dict(torch.load(paths[0], map_location="cpu", weights_only=True))
    nets.append(net.eval())
predictions = {}
with torch.inference_mode():
    for key in dict.fromkeys(key for key, _ in keys):
        scan = scans[key]
        images = input_image(scan, scans, config)[None]
        probability = torch.stack([net(images)[0].sigmoid() for net in nets]).mean(0)
        masks = resize_prediction(probability, scan) >= config.threshold
        for region, mask in zip(CLASSES, masks, strict=True):
            predictions[key, region] = encode_rle(mask.numpy())
if config.suppress_isolated:
    predictions = suppress_isolated_masks(predictions, scans)
with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(("id", "class", "predicted"))
    writer.writerows((key, region, predictions[key, region]) for key, region in keys)
with OUTPUT.open(newline="", encoding="utf-8") as stream:
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["id", "class", "predicted"]:
        raise ValueError("Invalid submission columns")
    for (key, region), row in zip(keys, reader, strict=True):
        if (row["id"], row["class"]) != (key, region):
            raise ValueError("Invalid submission order")
        decode_rle(row["predicted"], scans[key].height, scans[key].width)
"""


def notebook_source(directory: Path, config: Settings, model_slug: str) -> str:
    modules = {
        name: (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        for name in ("gi_data", "gi_model")
    }
    weights = {name: file_sha256(directory / name) for name in CHECKPOINTS}
    return (
        "from pathlib import Path\n"
        "INPUT = Path('/kaggle/input')\nOUTPUT = Path('/kaggle/working/submission.csv')\n"
        f"SLUG = {SLUG!r}\nMODULES = {modules!r}\nCONFIG = {asdict(config)!r}\n"
        f"MODEL_SLUG = {model_slug!r}\nWEIGHTS = {weights!r}\n" + NOTEBOOK
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("export_id")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--receipt", type=Path, default=ROOT / "outputs/selection.json")
    args = parser.parse_args()
    store = RunStore(ROOT)
    plan = load_plan(args.plan)
    scans, labels, folds, manifest_hash = dataset()

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash) != (manifest_hash, manifest_hash):
            raise ValueError("OOF に対応するデータと分割が一致しません")
        return assess_masks(
            scans, folds, labels, json.loads(artifact(OOF).read_text(encoding="utf-8"))
        )

    winner_id = json.loads(args.receipt.read_text(encoding="utf-8"))["winner"]
    if winner_id not in plan.candidates:
        raise ValueError("選定記録の勝者が事前計画にありません")
    config = Settings(**store.record(winner_id).params)
    model_slug = f"kumite-080-{args.export_id.lower()}-weights"
    dataset_id = f"{args.owner}/{model_slug}"
    dataset_metadata = {
        "id": dataset_id,
        "title": "Kumite 080 CV checkpoints",
        "licenses": [{"name": "other"}],
    }
    notebook = {
        "kernel_id": f"{args.owner}/kumite-080-final",
        "title": "Kumite 080 Final",
        "competition": SLUG,
    }

    def write(directory: Path, winner: ExperimentRecord) -> None:
        for name in CHECKPOINTS:
            copyfile(store.artifact_path(winner.run_id, name), directory / name)
        code = notebook_source(directory, config, model_slug)
        write_cpu_notebook(directory, code, **notebook)
        metadata_path = directory / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["dataset_sources"] = [dataset_id]
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (directory / "dataset-metadata.json").write_text(
            json.dumps(dataset_metadata, indent=2), encoding="utf-8"
        )

    def validate(directory: Path) -> None:
        code = notebook_source(directory, config, model_slug)
        ipynb = json.loads((directory / "submit.ipynb").read_text(encoding="utf-8"))
        metadata = json.loads((directory / "kernel-metadata.json").read_text(encoding="utf-8"))
        uploaded_data = json.loads(
            (directory / "dataset-metadata.json").read_text(encoding="utf-8")
        )
        if (
            len(ipynb["cells"]) != 1
            or ipynb["cells"][0]["cell_type"] != "code"
            or "".join(ipynb["cells"][0]["source"]) != code
            or (directory / "submit.ipynb").stat().st_size >= 1_000_000
            or metadata["id"] != notebook["kernel_id"]
            or metadata["code_file"] != "submit.ipynb"
            or metadata["competition_sources"] != [SLUG]
            or metadata["dataset_sources"] != [dataset_id]
            or metadata["is_private"] is not True
            or metadata["enable_internet"] is not False
            or uploaded_data != dataset_metadata
        ):
            raise ValueError("提出 Notebook または Dataset 設定が不正です")
        compile(code, "submit.ipynb", "exec")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=source(config),
            write=write,
            required_outputs=(
                *CHECKPOINTS,
                "submit.ipynb",
                "kernel-metadata.json",
                "dataset-metadata.json",
            ),
            validate_outputs=validate,
            export_files=(Path(__file__).relative_to(REPO).as_posix(),),
        )
    )


if __name__ == "__main__":
    main()
