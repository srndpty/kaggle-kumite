"""Mercari P0 専用。配布されたテストの ID 順に定数を出力する。"""

from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path("/kaggle/input")
    (path,) = root.rglob("test_stg2.tsv.zip")
    ids = pd.read_csv(path, sep="\t", usecols=["test_id"])
    sample = pd.read_csv(path.with_name("sample_submission_stg2.csv.zip"))
    if (
        len(ids) != 3_460_725
        or not ids.test_id.is_unique
        or ids.test_id.isna().any()
        or list(sample) != ["test_id", "price"]
        or not ids.test_id.equals(sample.test_id)
    ):
        raise ValueError("Stage 2 の件数または ID 順が不正")
    print(path.name, len(ids))
    ids["price"] = 15.0
    ids.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    main()
