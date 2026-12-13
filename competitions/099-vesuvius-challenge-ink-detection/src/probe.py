"""定数陽性で Kaggle Code Competition の採点経路を確認する。"""

import argparse
import csv
import inspect
from pathlib import Path

import numpy as np
from PIL import Image

from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook
from kumite.rle import encode

COMPETITION = "vesuvius-challenge-ink-detection"
TITLE = "Kumite Vesuvius 099 P0"


def write_probe(data: Path, output: Path) -> None:
    with (data / "sample_submission.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Id", "Predicted"])
        for row in rows:
            fragment = row["Id"]
            with Image.open(data / "test" / fragment / "mask.png") as image:
                mask = np.asarray(image) != 0
            writer.writerow([fragment, encode(mask, order="C")])


def write_notebook(output: Path, kernel_id: str) -> None:
    imports = (
        "import csv\nfrom pathlib import Path\nfrom typing import Literal\n"
        "import numpy as np\nfrom PIL import Image\n\n"
    )
    source = (
        imports
        + inspect.getsource(encode)
        + "\n"
        + inspect.getsource(write_probe)
        + f"\nwrite_probe(Path('/kaggle/input/competitions/{COMPETITION}'), "
        "Path('/kaggle/working/submission.csv'))\n"
    )
    write_cpu_notebook(output, source, kernel_id=kernel_id, title=TITLE, competition=COMPETITION)
    validate_cpu_notebook(output, source, kernel_id=kernel_id, title=TITLE, competition=COMPETITION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("data", type=Path)
    replay.add_argument("output", type=Path)
    notebook = commands.add_parser("notebook")
    notebook.add_argument("output", type=Path)
    notebook.add_argument("kernel_id")
    args = parser.parse_args()
    if args.command == "replay":
        write_probe(args.data, args.output)
    else:
        write_notebook(args.output, args.kernel_id)


if __name__ == "__main__":
    main()
