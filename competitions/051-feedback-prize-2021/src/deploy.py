"""確定済み候補を全量学習し、オフラインの Kaggle Notebook を公開する。"""

import argparse
import csv
import io
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from corpus import COMP, RAW, read_corpus, splits
from run import assessor, require_training_contract, source, training_contract
from sequence import SPAN_FIELDS, featurize, fit, test_paths

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.quality_gates import SelectionPlan, publish_export, verify_selection
from kumite.runs import RunStore

SLUG = "feedback-prize-2021"
MODEL_FILE = "feedback-writing-model.npz"


def notebook_source(variant: str, model_hash: str) -> str:
    core = Path(__file__).with_name("sequence.py").read_text(encoding="utf-8")
    return (
        core
        + f"""
import json
import sys
from hashlib import sha256

import scipy
import sklearn

MODEL_HASH = {model_hash!r}
MODEL_FILE = {MODEL_FILE!r}
VARIANT = {variant!r}


def generate(test_dir: Path, model: Path, output: Path) -> None:
    paths = test_paths((test_dir.parent / "sample_submission.csv").read_bytes(), test_dir)
    payload = model.read_bytes()
    if sha256(payload).hexdigest() != MODEL_HASH:
        raise ValueError("モデルの指紋が一致しません")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        coef, intercept = data["coef"], data["intercept"]
    if (coef.shape != (N_TAGS, DIM) or intercept.shape != (N_TAGS,)
            or not np.isfinite(coef).all() or not np.isfinite(intercept).all()):
        raise ValueError("モデルの形状または有限性が不正です")
    empty, predictions = 0, 0
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SPAN_FIELDS)
        for path in paths:
            text = path.read_text(encoding="utf-8")
            if not text.split():
                empty += 1
                continue
            matrix = featurize([text], VARIANT)
            spans = infer_spans(matrix @ coef.T + intercept, VARIANT)
            predictions += len(spans)
            for kind, start, stop in spans:
                writer.writerow((path.stem, CLASSES[kind], " ".join(map(str, range(start, stop)))))

    output.with_name("runtime.json").write_text(json.dumps({{
        "python": sys.version.split()[0], "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "essays": len(paths), "empty_essays": empty, "predicted_spans": predictions,
    }}), encoding="utf-8")


if __name__ == "__main__":
    matches = list(Path("/kaggle/input").rglob("sample_submission.csv"))
    if len(matches) != 1:
        raise ValueError("公式データルートを一意に特定できません")
    models = list(Path("/kaggle/input").rglob(MODEL_FILE))
    if len(models) != 1:
        raise ValueError("モデルを一意に特定できません")
    generate(matches[0].parent / "test", models[0], Path("/kaggle/working/submission.csv"))
"""
    )


def validate_csv(payload: str, test_dir: Path) -> None:
    lengths = {
        path.stem: len(path.read_text(encoding="utf-8").split()) for path in test_dir.glob("*.txt")
    }
    reader = csv.DictReader(io.StringIO(payload))
    if tuple(reader.fieldnames or ()) != SPAN_FIELDS or not lengths:
        raise ValueError("提出列または公式テスト本文が不正です")
    previous = ("", 0)
    from sequence import CLASSES

    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("提出行の列数が不正です")
        key = row["id"]
        words = [int(word) for word in row["predictionstring"].split()]
        if (
            key not in lengths
            or row["class"] not in CLASSES
            or not words
            or not 0 <= words[0] <= words[-1] < lengths[key]
            or words != list(range(words[0], words[-1] + 1))
            or (key, words[0]) < previous
        ):
            raise ValueError("提出の作文 ID・クラス・区間が不正です")
        previous = key, words[-1] + 1


def public_inputs(root: Path) -> tuple[str, str]:
    sample = (root / "sample_submission.csv").read_bytes()
    paths = test_paths(sample, root / "test")
    digest = sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    return sha256(sample).hexdigest(), digest.hexdigest()


def unpack_notebook(path: Path) -> str:
    notebook = json.loads(path.read_bytes())
    (cell,) = notebook["cells"]
    if notebook["nbformat"] != 4 or cell["cell_type"] != "code":
        raise ValueError("Notebook の構成が不正です")
    return "".join(cell["source"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--export-id", required=True)
    parser.add_argument("--kernel", required=True, help="Kaggle owner/kernel-slug")
    parser.add_argument("--dataset", required=True, help="Kaggle owner/dataset-slug")
    args = parser.parse_args()
    raw_plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    plan = SelectionPlan(tuple(raw_plan["candidates"]), raw_plan["tolerance"])
    essays, identity, _ = read_corpus()
    folds = splits(essays)
    assess = assessor(essays, identity, folds)
    store = RunStore(COMP)
    selection = verify_selection(store, plan, args.receipt, assess)
    variant = selection.winner.split("-")[0]
    contract = training_contract(identity, folds)
    require_training_contract(store.record(selection.winner), contract)
    sample_hash, test_hash = public_inputs(RAW)

    def write(out: Path, winner: ExperimentRecord) -> None:
        require_training_contract(winner, training_contract(identity, folds))
        starts = np.r_[0, np.cumsum([len(essay.labels) for essay in essays])]
        labels = np.concatenate([essay.labels for essay in essays])
        matrix = featurize([essay.text for essay in essays], variant)
        model = fit(matrix, starts, labels, np.arange(len(essays)))
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer, coef=np.asarray(model.coef_), intercept=np.asarray(model.intercept_)
        )
        parameters = buffer.getvalue()
        model_hash = sha256(parameters).hexdigest()
        (out / MODEL_FILE).write_bytes(parameters)
        script = notebook_source(variant, model_hash)
        notebook = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
            },
            "cells": [
                {
                    "id": "predict",
                    "cell_type": "code",
                    "metadata": {},
                    "execution_count": None,
                    "outputs": [],
                    "source": script.splitlines(keepends=True),
                }
            ],
        }
        (out / "submission.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
        (out / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": args.kernel,
                    "title": "Kumite Feedback Writing " + args.export_id,
                    "code_file": "submission.ipynb",
                    "language": "python",
                    "kernel_type": "notebook",
                    "is_private": True,
                    "enable_gpu": False,
                    "enable_internet": False,
                    "competition_sources": [SLUG],
                    "dataset_sources": [args.dataset],
                    "kernel_sources": [],
                }
            ),
            encoding="utf-8",
        )
        (out / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "id": args.dataset,
                    "title": "Kumite Feedback Writing " + args.export_id,
                    "licenses": [{"name": "other"}],
                }
            ),
            encoding="utf-8",
        )
        (out / "inputs.json").write_text(
            json.dumps(
                {
                    "data": identity,
                    "sample": sample_hash,
                    "public_test": test_hash,
                    "model": sha256(parameters).hexdigest(),
                    "run_id": winner.run_id,
                }
            ),
            encoding="utf-8",
        )
        namespace: dict[str, object] = {"__name__": "local_notebook"}
        exec(compile(script, "submission.ipynb", "exec"), namespace)
        generate = namespace["generate"]
        if not callable(generate):
            raise ValueError("Notebook の推論関数が不正です")
        generate(RAW / "test", out / MODEL_FILE, out / "public-test.csv")

    def validate(out: Path) -> None:
        require_training_contract(
            store.record(selection.winner), training_contract(identity, folds)
        )
        script = unpack_notebook(out / "submission.ipynb")
        compile(script, "submission.ipynb", "exec")
        validate_csv((out / "public-test.csv").read_text(encoding="utf-8"), RAW / "test")
        if read_corpus()[1] != identity or public_inputs(RAW) != (sample_hash, test_hash):
            raise ValueError("全量学習中に公式入力が変わりました")
        metadata = json.loads((out / "kernel-metadata.json").read_bytes())
        if metadata["enable_internet"] or metadata["competition_sources"] != [SLUG]:
            raise ValueError("Notebook のデータ境界が不正です")

    print(
        publish_export(
            store,
            args.export_id,
            plan=plan,
            receipt=args.receipt,
            assess=assess,
            source=source(variant),
            write=write,
            validate_outputs=validate,
            required_outputs=(
                "submission.ipynb",
                "kernel-metadata.json",
                "inputs.json",
                "public-test.csv",
                "runtime.json",
                "dataset-metadata.json",
                MODEL_FILE,
            ),
            export_files=(Path(__file__).relative_to(REPO_ROOT).as_posix(),),
        )
    )


if __name__ == "__main__":
    main()
