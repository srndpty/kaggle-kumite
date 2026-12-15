"""P0: 学習データの部位別事前分布を全テスト行に出す採点疎通用 Notebook を書き出す。

選定候補には入れない。`uv run python p0_dummy.py <Kaggleユーザー名> <出力先>` の後、
`kaggle kernels push -p <出力先>` で実行し、完了した版を提出する。
"""

import argparse
from pathlib import Path

from kumite.kaggle_notebook import validate_cpu_notebook, write_cpu_notebook

SLUG = "rsna-2024-lumbar-spine-degenerative-classification"

SOURCE = f'''import csv
from pathlib import Path

roots = [
    parent / "{SLUG}"
    for parent in (Path("/kaggle/input"), Path("/kaggle/input/competitions"))
    if (parent / "{SLUG}" / "train.csv").is_file()
]
if len(roots) != 1:
    raise FileNotFoundError(f"コンペデータの位置を一意に決められません: {{roots}}")
root = roots[0]
levels = ["normal_mild", "moderate", "severe"]
names = {{"Normal/Mild": 0, "Moderate": 1, "Severe": 2}}
with (root / "train.csv").open(newline="") as stream:
    reader = csv.DictReader(stream)
    locations = [name for name in reader.fieldnames if name != "study_id"]
    counts = {{location: [0, 0, 0] for location in locations}}
    for row in reader:
        for location in locations:
            if row[location]:
                counts[location][names[row[location]]] += 1
priors = {{location: [c / sum(count) for c in count] for location, count in counts.items()}}
with (root / "test_series_descriptions.csv").open(newline="") as stream:
    studies = sorted({{row["study_id"] for row in csv.DictReader(stream)}})
rows = sorted((f"{{study}}_{{location}}", priors[location]) for study in studies for location in locations)
with open("submission.csv", "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["row_id", *levels])
    for row_id, prior in rows:
        writer.writerow([row_id, *prior])
print(len(rows), "rows")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    options = {
        "kernel_id": f"{args.owner}/kumite-067-p0-dummy",
        "title": "kumite-067-p0-dummy",
        "competition": SLUG,
    }
    write_cpu_notebook(args.output, SOURCE, **options)
    validate_cpu_notebook(args.output, SOURCE, **options)


if __name__ == "__main__":
    main()
