"""公式評価を確認する固定 seed の CPU Notebook を生成する。"""

import argparse
from pathlib import Path

from kumite.kaggle_notebook import write_cpu_notebook

SLUG = "jigsaw-toxic-severity-rating"
SOURCE = """from pathlib import Path

import numpy as np
import pandas as pd

slug = 'jigsaw-toxic-severity-rating'
root, = (path.parent for path in Path('/kaggle/input').rglob('sample_submission.csv')
         if path.parent.name == slug)
sample = pd.read_csv(root / 'sample_submission.csv')
test = pd.read_csv(root / 'comments_to_score.csv')
if (list(sample.columns) != ['comment_id', 'score'] or not sample.comment_id.is_unique
        or not test.comment_id.is_unique or set(sample.comment_id) != set(test.comment_id)):
    raise ValueError('Invalid submission IDs or columns')
sample['score'] = np.random.default_rng(42).random(len(sample))
sample.to_csv('/kaggle/working/submission.csv', index=False)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_cpu_notebook(
        args.output,
        SOURCE,
        kernel_id=f"{args.owner}/kumite-jigsaw-severity-p0",
        title="Kumite Jigsaw Severity P0",
        competition=SLUG,
    )


if __name__ == "__main__":
    main()
