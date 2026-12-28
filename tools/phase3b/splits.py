"""正解ラベルがない5件でも保存された行の役割は照合できる。"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from kumite.catalog import load_catalog
from kumite.crossfit import folds_to_splits, split_roles
from kumite.provenance import array_sha256
from kumite.runs import RunStore


def main():
    names = {
        2: "folds.csv",
        4: "folds.csv",
        10: "split_roles.npy",
        26: "split.npy",
        70: "folds.npy",
    }
    with Path(sys.argv[1]).open("x") as dest:
        for c in load_catalog(Path("catalog/kaggle100_catalog.csv")):
            n = c.number
            if n not in names:
                continue
            store = RunStore(Path("competitions") / c.dir_name)
            for r in store.records():
                if names[n] not in r.artifacts:
                    continue
                p = store.artifact_path(r.run_id, names[n])
                a = pd.read_csv(p).fold.to_numpy(np.int32) if p.suffix == ".csv" else np.load(p)
                if a.ndim == 1:
                    s = folds_to_splits(a)
                    if n == 4:
                        s = s[: len(r.fold_scores)]
                    roles = split_roles(len(a), s)
                    digest = array_sha256(roles == 2 if n == 4 else a)
                else:
                    roles = split_roles(
                        a.shape[1],
                        [(np.flatnonzero(row == 1), np.flatnonzero(row == 2)) for row in a],
                    )
                    if not np.array_equal(a, roles):
                        raise ValueError("役割不一致")
                    digest = array_sha256(a)
                if n == 70:
                    groups = np.load(store.artifact_path(r.run_id, "groups.npy"))
                    if len(groups) != len(a) or any(
                        np.intersect1d(groups[k == 1], groups[k == 2]).size for k in roles
                    ):
                        raise ValueError("群重複")
                print(
                    json.dumps(
                        dict(number=n, run=r.run_id, folds=len(roles), match=digest == r.split_hash)
                    ),
                    file=dest,
                    flush=True,
                )


if __name__ == "__main__":
    main()
