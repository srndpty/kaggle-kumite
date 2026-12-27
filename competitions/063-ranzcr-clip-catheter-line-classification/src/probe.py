"""P0 の採点確認用。画像・学習ラベル・外部データを読み込まない。"""

import argparse
from pathlib import Path

from kumite.kaggle_notebook import NotebookSpec, validate_notebook, write_notebook

SLUG = "ranzcr-clip-catheter-line-classification"
KERNEL = "kumite-ranzcr-063-probe"
SOURCE = f"""from pathlib import Path
import pandas as pd

slug={SLUG!r}
paths=[base / slug / "sample_submission.csv" for base in (Path("/kaggle/input"),Path("/kaggle/input/competitions"))]
sample=pd.read_csv(next(path for path in paths if path.is_file()))
key="StudyInstanceUID"
if sample.empty or sample.shape[1]!=12 or sample.columns[0]!=key or sample[key].isna().any() or not sample[key].is_unique:
    raise ValueError("invalid submission schema")
for label in sample.columns[1:]:
    sample[label]=0.5
sample.to_csv("submission.csv",index=False)
print(sample.shape)
"""


def build(owner: str, output: Path) -> None:
    spec = NotebookSpec(
        kernel_id=f"{owner}/{KERNEL}", title="Kumite RANZCR 063 Probe", competition_sources=(SLUG,)
    )
    write_notebook(output, SOURCE, spec)
    validate_notebook(output, SOURCE, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("owner")
    args = parser.parse_args()
    build(args.owner, Path(__file__).resolve().parents[1] / "outputs" / "probe")
