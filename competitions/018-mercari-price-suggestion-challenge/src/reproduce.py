"""P6 選定外。1位の非ゼロ値の二値化だけを E00 に移す。"""

import argparse
from typing import Any

import numpy as np
import pandas as pd
from design import PLAN
from diagnostics import build
from experiment import run
from portable import unit
from scipy.sparse import csr_matrix

from kumite.quality_gates import SelectionPlan

EXTENSION = "unsigned_bucket_presence"
STUDY = SelectionPlan(
    ("P60",), 0.0, {**dict(PLAN.configuration or {}), "control": "E00", "extension": EXTENSION}
)


def presence(
    rows: pd.DataFrame, folds: np.ndarray, cfg: dict[str, Any]
) -> tuple[csr_matrix, dict[str, Any]]:
    if cfg["hash"] != [65536, False] or cfg["extension"] != EXTENSION:
        raise ValueError("対照は E00")
    x, stats = build(rows, folds, cfg)
    # 正値だけなので最初の正規化は非ゼロ位置を変えない。二値化して再び単位長にする。
    if not np.all(x.data > 0):
        raise ValueError("符号なしの正値を想定")
    x.data.fill(1.0)
    x = unit(x)
    expected = 1 / np.sqrt(np.repeat(np.diff(x.indptr), np.diff(x.indptr)))
    np.testing.assert_allclose(x.data, expected, rtol=1e-6)
    stats["diagnostics_stage"] = "before_presence"
    return x, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", default="")
    run(
        "P60",
        parser.parse_args().attempt,
        other=STUDY,
        extra=("src/reproduce.py",),
        extension=EXTENSION,
        builder=presence,
    )
