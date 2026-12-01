"""Kaggle の採点疎通を確認する非公開 Notebook を作る。"""

import argparse
from pathlib import Path

from kumite.kaggle_notebook import write_cpu_notebook

SLUG = "google-research-identify-contrails-reduce-global-warming"
CODE = """\
import csv
from pathlib import Path

root = Path("/kaggle/input")
slug = "google-research-identify-contrails-reduce-global-warming"
paths = [p / slug / "sample_submission.csv" for p in (root, root / "competitions")]
paths = [p for p in paths if p.is_file()]
if len(paths) != 1:
    raise ValueError("Expected exactly one official sample CSV")
with paths[0].open(newline="") as stream:
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["record_id", "encoded_pixels"]:
        raise ValueError("Invalid template schema")
    keys = [row["record_id"] for row in reader]
test_ids = {p.name for p in (paths[0].parent / "test").iterdir() if p.is_dir()}
if not keys or len(set(keys)) != len(keys) or set(keys) != test_ids:
    raise ValueError("Test IDs do not match the template")
with Path("/kaggle/working/submission.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["record_id", "encoded_pixels"])
    writer.writerows((key, "-") for key in keys)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_cpu_notebook(
        args.output,
        CODE,
        kernel_id=f"{args.owner}/kumite-082-dummy",
        title="Kumite 082 Dummy",
        competition=SLUG,
    )


if __name__ == "__main__":
    main()
