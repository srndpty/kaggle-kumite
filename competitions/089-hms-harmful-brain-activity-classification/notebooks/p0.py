"""Kaggle 採点疎通用の一様予測。"""

from pathlib import Path

import pandas as pd

matches = list(Path("/kaggle/input").rglob("sample_submission.csv"))
assert len(matches) == 1
submission = pd.read_csv(matches[0])
assert list(submission.columns) == [
    "eeg_id",
    "seizure_vote",
    "lpd_vote",
    "gpd_vote",
    "lrda_vote",
    "grda_vote",
    "other_vote",
]
submission[submission.columns[1:]] = 1 / 6
submission.to_csv("/kaggle/working/submission.csv", index=False)
