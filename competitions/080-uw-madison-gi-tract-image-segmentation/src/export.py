"""選定済み fold モデルを自己完結した提出 Notebook にまとめる。"""

import argparse
import json
from base64 import b64encode
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

from gi_metric import assess_masks
from gi_model import Settings
from train import CHECKPOINTS, OOF, PLAN, REPO, ROOT, dataset, load_plan, source

from kumite.experiments import ExperimentRecord
from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook
from kumite.quality_gates import publish_export
from kumite.runs import RunStore

SLUG = "uw-madison-gi-tract-image-segmentation"
NOTEBOOK = """\
import base64
import csv
import io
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
for checkpoint in WEIGHTS:
    net = UNet()
    net.load_state_dict(torch.load(io.BytesIO(base64.b64decode(checkpoint)), weights_only=True))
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


def notebook_source(directory: Path, config: Settings) -> str:
    modules = {
        name: (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        for name in ("gi_data", "gi_model")
    }
    weights = [b64encode((directory / name).read_bytes()).decode("ascii") for name in CHECKPOINTS]
    return (
        "from pathlib import Path\n"
        "INPUT = Path('/kaggle/input')\nOUTPUT = Path('/kaggle/working/submission.csv')\n"
        f"SLUG = {SLUG!r}\nMODULES = {modules!r}\nCONFIG = {asdict(config)!r}\n"
        f"WEIGHTS = {weights!r}\n" + NOTEBOOK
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
    notebook = {
        "kernel_id": f"{args.owner}/kumite-080-final",
        "title": "Kumite 080 Final",
        "competition": SLUG,
    }

    def write(directory: Path, winner: ExperimentRecord) -> None:
        for name in CHECKPOINTS:
            copyfile(store.artifact_path(winner.run_id, name), directory / name)
        write_cpu_notebook(directory, notebook_source(directory, config), **notebook)

    def validate(directory: Path) -> None:
        validate_cpu_notebook(directory, notebook_source(directory, config), **notebook)

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=source(config),
            write=write,
            required_outputs=(*CHECKPOINTS, "submit.ipynb", "kernel-metadata.json"),
            validate_outputs=validate,
            export_files=(Path(__file__).relative_to(REPO).as_posix(),),
        )
    )


if __name__ == "__main__":
    main()
