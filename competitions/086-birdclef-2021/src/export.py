"""採点疎通用と、選定済み重みを使うオフライン推論 Notebook を作る。"""

import argparse
import inspect
import json
from collections.abc import Callable
from pathlib import Path

import evaluation
import geography
import model
import numpy as np
import train
from train import COMP, Dataset, load_plan, source

from kumite import audio
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import SelectionPlan, SourceSpec, publish_export, verify_selection
from kumite.runs import RunStore

NOTEBOOK = "birdclef-2021.ipynb"


def inference_code() -> str:
    modules = [
        inspect.getsource(audio),
        inspect.getsource(evaluation).replace(
            '"""BirdCLEF 2021 の５秒窓評価と場所をまたぐ閾値決定。"""', ""
        ),
        inspect.getsource(model)
        .replace("from kumite.audio import Features, SmallCNN", "")
        .replace("from kumite.provenance import checked_bytes", ""),
    ]
    return "\n".join(
        [
            "import csv\nimport hashlib\nfrom io import StringIO\nfrom pathlib import Path\nfrom collections.abc import Iterator, Mapping\nfrom dataclasses import dataclass",
            inspect.getsource(checked_bytes),
            *modules,
            inspect.getsource(geography.apply_prior),
            *(
                inspect.getsource(function)
                for function in (
                    train.Window,
                    train.rows,
                    train.load_windows,
                    train.recording_paths,
                    train.predict_windows,
                )
            ),
        ]
    )


def notebook_code(
    *,
    threshold: float | None = None,
    smooth: bool = False,
    preview_ids: tuple[str, ...] = (),
    hashes: tuple[str, str] = ("", ""),
    site_weights: dict[str, list[float]] | None = None,
) -> list[str]:
    common = """import csv
from pathlib import Path

roots = sorted(path for path in Path("/kaggle/input").glob("**/birdclef-2021")
               if (path / "test.csv").is_file())
if len(roots) != 1:
    raise ValueError(f"Expected one BirdCLEF competition mount, found {roots}")
data = roots[0]
from io import StringIO
test_bytes = (data / "test.csv").read_bytes()
ids = [row["row_id"] for row in csv.DictReader(StringIO(test_bytes.decode("utf-8-sig"), newline=""))]
if not ids or len(ids) != len(set(ids)):
    raise ValueError("Invalid test row IDs")
"""
    output = """
if len(ids) != len(labels) or any(not label for label in labels):
    raise ValueError("Invalid submission rows")
with Path("submission.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(("row_id", "birds"))
    writer.writerows(zip(ids, labels, strict=True))
"""
    if threshold is None:
        return [common + '\nlabels = ["nocall"] * len(ids)\n' + output]
    adjustment = (
        f"scores = apply_prior(scores, [window.site for window in windows], {site_weights!r})"
        if site_weights is not None
        else ""
    )
    return [
        inference_code(),
        common
        + f"""
import json

weights = sorted(Path("/kaggle/input").rglob("birdclef086-weights.pt"))
if len(weights) != 1:
    raise ValueError("Attach the single gated model package")
species_file = weights[0].with_name("species.json")
model_digest, species_digest = {hashes!r}
model_bytes = checked_bytes(weights[0], model_digest)
species = json.loads(checked_bytes(species_file, species_digest))
device = torch.device("cpu")
net = build_model(len(species))
net.load_state_dict(torch.load(BytesIO(model_bytes), map_location=device, weights_only=True))
net.eval()
windows = load_windows(data / "test.csv", labeled=False, payload=test_bytes)
recordings = recording_paths(data / "test_soundscapes")
if not recordings and tuple(ids) == {preview_ids!r}:
    # Kaggle の公開プレビューには音声がなく、隠し採点時には実録音が渡る。
    labels = ["nocall"] * len(ids)
else:
    torch.set_num_threads(4)
    scores = predict_windows(net, windows, recordings, device, smooth={smooth})
    {adjustment}
    labels = [" ".join(sorted(codes)) for codes in decode(scores, species, {threshold})]
"""
        + output,
    ]


def write_notebook(path: Path, code: list[str]) -> None:
    cells: list[dict[str, object]] = []
    for index, block in enumerate(code):
        compile(block, str(path), "exec")
        cells.append(
            {
                "cell_type": "code",
                "id": f"code-{index}",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": block.splitlines(keepends=True),
            }
        )
    payload = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def export_selection(
    export_id: str,
    receipt: Path,
    *,
    data: Dataset | None = None,
    plan: SelectionPlan | None = None,
    final_source: Callable[[ExperimentRecord], SourceSpec] | None = None,
) -> Path:
    dataset = Dataset() if data is None else data
    store = RunStore(COMP)
    selected_plan = load_plan() if plan is None else plan
    selection = verify_selection(store, selected_plan, receipt, dataset.assess)
    winner = store.record(selection.winner)
    spec = (
        source(winner.run_id, str(winner.params["device"]), settings=winner.params)
        if final_source is None
        else final_source(winner)
    )

    preview = tuple(row["row_id"] for row in train.rows(train.DATA / "sample_submission.csv"))

    def code(path: Path, selected: ExperimentRecord) -> list[str]:
        oof = np.load(store.artifact_path(selected.run_id, "oof.npy"), allow_pickle=False)
        threshold = evaluation.fit_threshold(oof, dataset.species, dataset.truth)
        return notebook_code(
            threshold=threshold,
            smooth=selected.run_id.removesuffix("-final") == "E03",
            preview_ids=preview,
            hashes=(
                file_sha256(path / "birdclef086-weights.pt"),
                file_sha256(path / "species.json"),
            ),
            site_weights=selected.params.get("site_weights"),
        )

    def write(path: Path, selected: ExperimentRecord) -> None:
        (path / "birdclef086-weights.pt").write_bytes(
            checked_bytes(
                store.artifact_path(selected.run_id, "weights.pt"), selected.artifacts["weights.pt"]
            )
        )
        (path / "species.json").write_text(json.dumps(dataset.species) + "\n", encoding="utf-8")
        write_notebook(path / NOTEBOOK, code(path, selected))

    def validate(path: Path) -> None:
        if json.loads((path / "species.json").read_text(encoding="utf-8")) != dataset.species:
            raise ValueError("Species columns differ")
        notebook = json.loads((path / NOTEBOOK).read_text(encoding="utf-8"))
        sources = ["".join(cell["source"]) for cell in notebook["cells"]]
        if notebook["nbformat"] != 4 or sources != code(path, winner):
            raise ValueError("Invalid notebook layout")
        for block in sources:
            compile(block, NOTEBOOK, "exec")

    return publish_export(
        store,
        export_id,
        plan=selected_plan,
        receipt=receipt,
        assess=dataset.assess,
        source=spec,
        write=write,
        required_outputs=(NOTEBOOK, "species.json", "birdclef086-weights.pt"),
        validate_outputs=validate,
        export_files=tuple(name for name in export_source_files() if name not in spec.files),
    )


def export_source_files() -> tuple[str, ...]:
    return tuple(
        Path(path).resolve().relative_to(REPO_ROOT).as_posix()
        for path in (__file__, geography.__file__)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    dummy = commands.add_parser("dummy")
    dummy.add_argument("notebook", type=Path)
    export = commands.add_parser("export")
    export.add_argument("run_id")
    export.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.action == "dummy":
        write_notebook(args.notebook, notebook_code())
    else:
        print(export_selection(args.run_id, args.receipt))


if __name__ == "__main__":
    main()
