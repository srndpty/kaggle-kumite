"""固定された推論資産で Kaggle の隠しテストを採点する。"""

import argparse
import importlib
import json
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--sample", type=Path)
    args = parser.parse_args()
    kaggle = Path("/kaggle/input")

    def locate(name: str) -> Path:
        matches = list(kaggle.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Expected one Kaggle input: {name}")
        return matches[0]

    with ExitStack() as stack:
        assets = args.assets
        if assets is None:
            archive = locate("science-assets.zip")
            assets = Path(stack.enter_context(TemporaryDirectory(dir="/kaggle/working")))
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(assets)
        sys.path.insert(0, str(assets))
        science = importlib.import_module("science")
        recipe = science.Recipe(**json.loads((assets / "science-assets.json").read_bytes()))
        test = args.test or locate("test.csv")
        sample = args.sample or test.with_name("sample_submission.csv")
        rows = science.questions(test, labelled=False)
        index = json.loads((assets / "index.json").read_bytes())
        values, _ = science.Reader(assets).infer(rows, index, recipe)
        science.submission(Path("submission.csv"), sample, rows, values)


if __name__ == "__main__":
    main()
