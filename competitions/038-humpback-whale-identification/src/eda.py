"""P1 の集計。`analysis/p1-eda.json` に書く。実行: `uv run python <コンペ>/src/eda.py`"""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
from data import COMPETITION_DIR, Dataset, load_dataset
from split import BURST, SAME_PHOTO, similar_pairs


def pair_kind(data: Dataset, i: int, j: int) -> str:
    n = len(data.label)
    if i >= n or j >= n:
        return "test_test" if i >= n and j >= n else "train_test"
    a, b = int(data.label[i]), int(data.label[j])
    if a == b:
        return "new_new" if a == data.n_ids else "same_id"
    return "known_new" if data.n_ids in (a, b) else "different_id"


def exact_duplicates(data: Dataset) -> dict[str, int]:
    """原本の SHA-256 が同じ組の数。"""
    n = len(data.label)
    train, test = (Counter(part.tolist()) for part in (data.sha[:n], data.sha[n:]))
    return {
        "train_train": sum(math.comb(c, 2) for c in train.values()),
        "train_test": sum(c * test[s] for s, c in train.items()),
        "test_test": sum(math.comb(c, 2) for c in test.values()),
    }


def summarize(data: Dataset) -> dict[str, object]:
    n = len(data.label)
    counts = np.bincount(data.label, minlength=data.n_ids + 1)
    per_id = counts[:-1]
    pairs = similar_pairs(data.phash, data.thumb)
    kinds = [pair_kind(data, int(i), int(j)) for i, j in pairs[:, :2]]

    def tally(limit: tuple[int, float]) -> dict[str, int]:
        hit = (pairs[:, 2] <= limit[0]) & (pairs[:, 3] >= limit[1])
        names = [k for k, h in zip(kinds, hit, strict=True) if h]
        return {k: names.count(k) for k in sorted(set(names))}

    aspect = data.size[:, 0] / data.size[:, 1]
    return {
        "data_hash": data.data_hash,
        "train_rows": n,
        "test_rows": len(data.test_names),
        "ids": data.n_ids,
        "new_whale_rows": int(counts[-1]),
        "ids_by_image_count": {
            "1": int((per_id == 1).sum()),
            "2": int((per_id == 2).sum()),
            "3-4": int(((per_id >= 3) & (per_id <= 4)).sum()),
            "5-9": int(((per_id >= 5) & (per_id <= 9)).sum()),
            "10+": int((per_id >= 10).sum()),
        },
        "rows_of_ids_with_2_or_more": int(per_id[per_id >= 2].sum()),
        "max_images_per_id": int(per_id.max()),
        "gray_share": {
            "new_whale": round(float(data.gray[:n][data.label == data.n_ids].mean()), 4),
            "known": round(float(data.gray[:n][data.label < data.n_ids].mean()), 4),
            "test": round(float(data.gray[n:].mean()), 4),
        },
        "aspect_quantiles_0_5_50_95_100": {
            part: [round(float(q), 3) for q in np.quantile(a, [0, 0.05, 0.5, 0.95, 1])]
            for part, a in (("train", aspect[:n]), ("test", aspect[n:]))
        },
        "exact_duplicate_pairs": exact_duplicates(data),
        "same_photo_pairs": tally(SAME_PHOTO),
        "burst_threshold_pairs": tally(BURST),
    }


def main() -> None:
    out = COMPETITION_DIR / "analysis" / "p1-eda.json"
    out.parent.mkdir(exist_ok=True)
    text = json.dumps(summarize(load_dataset()), ensure_ascii=False, indent=1) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
