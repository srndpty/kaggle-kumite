"""生予測の後処理と、2 つの生予測の平均。clip は負値を 0 にする。round はその後に整数へ丸める（0.5 は偶数側）。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

KINDS = ("clip", "round")


def combine_raw(raws: Sequence[np.ndarray]) -> np.ndarray:
    """生予測の log1p 空間の平均（負値は 0 として扱う）。1 つだけなら、そのまま返す。"""
    if len(raws) == 1:
        return raws[0]
    logs = [np.log1p(np.maximum(r, 0.0).astype(np.float64)) for r in raws]
    return np.expm1(np.mean(logs, axis=0)).astype(np.float32)


def apply_postprocess(raw: np.ndarray, kind: str) -> np.ndarray:
    if kind not in KINDS:
        raise ValueError(f"未知の後処理です: {kind!r}")
    out = np.maximum(raw, 0.0)
    return np.rint(out) if kind == "round" else out
