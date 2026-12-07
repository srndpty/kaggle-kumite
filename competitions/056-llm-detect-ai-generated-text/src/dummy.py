"""採点疎通用に、全行 0.5 の Notebook を書く。選定候補には入れない。"""

import argparse
import json
from pathlib import Path

from model import SLUG

from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook

CODE = """from pathlib import Path

import pandas as pd

found = sorted(Path("/kaggle/input").rglob("test_essays.csv"))
if len(found) != 1:
    raise ValueError(f"test_essays.csv を1件に特定できません: {found}")
test = pd.read_csv(found[0])
out = pd.DataFrame({"id": test["id"], "generated": 0.5})
out.to_csv("/kaggle/working/submission.csv", index=False)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernel = f"{args.owner}/kumite-daigt-p0"
    write_cpu_notebook(
        args.output, CODE, kernel_id=kernel, title=kernel.split("/")[1], competition=SLUG
    )
    validate_cpu_notebook(
        args.output, CODE, kernel_id=kernel, title=kernel.split("/")[1], competition=SLUG
    )
    meta = json.loads((args.output / "kernel-metadata.json").read_text(encoding="utf-8"))
    if "dataset_sources" in meta:
        raise ValueError("ダミー提出は外部データを使いません")
    print(args.output)


if __name__ == "__main__":
    main()
