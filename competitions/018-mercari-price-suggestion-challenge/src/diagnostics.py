"""選定に使わない、ハッシュ空間の幾何と語彙の衝突診断。"""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
from portable import documents, hashed, unit
from scipy.sparse import csr_matrix


def build(
    rows: pd.DataFrame, folds: np.ndarray, cfg: dict[str, Any]
) -> tuple[csr_matrix, dict[str, Any]]:
    counts = np.empty(len(rows), dtype=np.int32)
    seen: dict[str, int] = {}
    sample: list[set[str]] = []

    def stream() -> Iterator[list[str]]:
        for i, doc in enumerate(documents(rows)):
            counts[i] = len(doc)
            bit = 1 << int(folds[i])
            for word in doc:
                seen[word] = seen.get(word, 0) | bit
            if i < 256:
                sample.append(set(doc))
            yield doc

    x = hashed(stream(), cfg)
    if len(x.indptr) != len(rows) + 1 or x.dtype != np.float32 or not x.has_canonical_format:
        raise ValueError("CSR 変換不正")
    # FeatureHasher は相殺されたゼロも格納する。絶対値和の減少で部分相殺も数える。
    occupied = np.diff(x.indptr)
    l1 = np.asarray(abs(x).sum(axis=1)).ravel()
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1), dtype=np.float64).ravel())
    change = norm - np.sqrt(counts)
    stats: dict[str, Any] = {
        "rows": len(rows),
        "tokens": int(counts.sum()),
        "collision_rows": int(np.sum(occupied < counts)),
        "lost_slots": int(np.sum(counts - occupied)),
        "cancelled_tokens": int(np.sum(counts - l1)),
        "cancelled_rows": int(np.sum(l1 < counts)),
        "norm_delta": float(change.mean()),
        "norm_abs_delta": float(abs(change).mean()),
    }
    vocab = hashed(([w] for w in seen), cfg)
    bits = np.fromiter(seen.values(), dtype=np.int64)
    per_fold = []
    for k in np.unique(folds):
        keys = vocab.indices[bits != (1 << int(k))]
        per_fold.append([len(keys), len(np.unique(keys))])
    stats["vocabulary"] = per_fold
    m = len(sample)
    i, j = np.triu_indices(m, 1)
    gold = np.array([len(sample[a] & sample[b]) for a, b in zip(i, j, strict=True)])

    def dot(z: csr_matrix) -> np.ndarray:
        return (z[:m] @ z[:m].T).toarray()[i, j]

    stats["raw_dot_mae"] = float(np.mean(abs(dot(x) - gold)))
    x = unit(x)
    stats["unit_dot_mae"] = float(np.mean(abs(dot(x) - gold / np.sqrt(counts[i] * counts[j]))))
    return x, stats
