"""採点疎通用の非公開 Kaggle Notebook を生成する。"""

import argparse
from pathlib import Path

from kumite.kaggle_notebook import write_cpu_notebook

SLUG = "uw-madison-gi-tract-image-segmentation"
SOURCE = """\
import csv
from pathlib import Path

root = Path("/kaggle/input")
samples = sorted(root.rglob("sample_submission.csv"))
samples = [path for path in samples if "uw-madison-gi-tract-image-segmentation" in path.parts]
if len(samples) != 1:
    raise ValueError(f"Expected one competition sample submission: {samples}")
with samples[0].open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
if not rows:
    # 公開の実行確認用データでは公式テストがマウントされない。
    with (samples[0].parent / "train.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))[:3]
keys = [(row["id"], row["class"]) for row in rows]
if not keys or len(keys) != len(set(keys)):
    raise ValueError("Empty or duplicate submission keys")
with Path("/kaggle/working/submission.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(("id", "class", "predicted"))
    writer.writerows((image_id, region, "") for image_id, region in keys)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_cpu_notebook(
        args.output,
        SOURCE,
        kernel_id=f"{args.owner}/kumite-080-dummy",
        title="Kumite 080 Dummy",
        competition=SLUG,
    )


if __name__ == "__main__":
    main()
