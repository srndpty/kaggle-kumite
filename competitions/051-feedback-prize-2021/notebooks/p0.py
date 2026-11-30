import csv
from pathlib import Path

output = Path("/kaggle/working/submission.csv")
matches = list(Path("/kaggle/input").rglob("sample_submission.csv"))
assert len(matches) == 1
test = matches[0].parent / "test"
paths = sorted(test.glob("*.txt"))
assert paths
with output.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("id", "class", "predictionstring"))
    for path in paths:
        if path.read_text(encoding="utf-8").split():
            writer.writerow((path.stem, "Claim", "0"))
