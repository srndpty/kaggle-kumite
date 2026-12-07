"""提出 Notebook がオフラインで読む非公開 Dataset（distilgpt2 の重みと公式2課題の CSV）を組む。"""

import argparse
import json
import shutil
from pathlib import Path

from data import CORPUS_NAME, verify_training_files
from export import asset_dataset
from features import NLL_FILES, NLL_REVISION, verify_model_dir
from train import COMP, MANIFEST, MODEL_DIR

ATTRIBUTION = f"""distilgpt2 (huggingface.co/distilbert/distilgpt2, revision {NLL_REVISION}),
Apache License 2.0. https://www.apache.org/licenses/LICENSE-2.0

{CORPUS_NAME}: rows of the DAIGT v2 train dataset for the two official prompts,
taken from huggingface.co/datasets/Yunij/kaggle-comp-daigt
(revision 8460dd337298f84efc22339f6da7f3c0137e5fbb).
"""


def stage(output: Path, owner: str) -> None:
    verify_model_dir(MODEL_DIR)
    verify_training_files(COMP / "data", MANIFEST)
    corpus = COMP / "data" / "external" / CORPUS_NAME
    output.mkdir(parents=True)
    for name in NLL_FILES:
        shutil.copyfile(MODEL_DIR / name, output / name)
    shutil.copyfile(corpus, output / CORPUS_NAME)
    (output / "ATTRIBUTION.txt").write_text(ATTRIBUTION, encoding="utf-8")
    metadata = {
        "title": "Kumite 056 frozen distilgpt2 and DAIGT subset",
        "id": asset_dataset(owner),
        "licenses": [{"name": "other"}],
    }
    (output / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage(args.output, args.owner)
    print(args.output)


if __name__ == "__main__":
    main()
