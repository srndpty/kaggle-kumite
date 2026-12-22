"""P1 の集計。キャッシュを（なければ）作り、`analysis/p1-eda.json` に書く。モデルは使わない。

test について見るのは、点列・国・重複だけ（test のラベルは公開されていない）。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from data import Dataset, Drawings, load_dataset

OUT = Path(__file__).resolve().parents[1] / "analysis" / "p1-eda.json"
PERCENTILES = (1, 25, 50, 75, 90, 95, 99, 99.9, 100)


def percentiles(values: np.ndarray) -> dict[str, float]:
    return {f"p{p}": round(float(np.percentile(values, p)), 2) for p in PERCENTILES}


def stroke_counts(drawings: Drawings) -> np.ndarray:
    return np.add.reduceat(drawings.points[:, 2], drawings.offsets[:-1], dtype=np.int64)


def share_top(country: np.ndarray, names: tuple[str, ...], top: int = 8) -> dict[str, float]:
    counts = np.bincount(country[country >= 0], minlength=len(names))
    best = np.argsort(-counts)[:top]
    return {names[i]: round(float(counts[i] / len(country)), 4) for i in best}


def duplicates(data: Dataset) -> dict[str, object]:
    """同じ絵（点列が完全に一致）の件数と、同じ絵に違うラベルが付いている件数。"""
    order = np.argsort(data.digest, kind="stable")
    digest, label = data.digest[order], data.label[order]
    start = np.concatenate([[0], np.flatnonzero(digest[1:] != digest[:-1]) + 1])
    size = np.diff(np.append(start, len(digest)))
    mixed = np.minimum.reduceat(label, start) != np.maximum.reduceat(label, start)
    in_dup = np.bincount(label, weights=np.repeat(size > 1, size), minlength=len(data.classes))
    share = in_dup / np.bincount(data.label, minlength=len(data.classes))
    worst = np.argsort(-share)[:8]
    seen = np.isin(data.test_digest, data.digest)
    return {
        "rows_in_duplicate_groups": int(size[size > 1].sum()),
        "duplicate_groups": int((size > 1).sum()),
        "largest_group": int(size.max()),
        "groups_with_conflicting_labels": int(mixed.sum()),
        "rows_with_conflicting_labels": int(size[mixed].sum()),
        "top_classes_by_duplicate_share": {
            data.classes[i]: round(float(share[i]), 4) for i in worst
        },
        "test_rows_seen_in_train": int(seen.sum()),
        "train_rows_seen_in_test": int(np.isin(data.digest, data.test_digest).sum()),
        "test_rows_duplicated_within_test": int(
            len(data.test_digest) - len(np.unique(data.test_digest))
        ),
    }


def summarize(data: Dataset) -> dict[str, object]:
    rows = np.bincount(data.label, minlength=len(data.classes))
    good = np.bincount(data.label, weights=data.recognized, minlength=len(data.classes)) / rows
    by_rows, by_good = np.argsort(rows), np.argsort(good)
    strokes, points = stroke_counts(data.train), np.diff(data.train.offsets)
    test_strokes, test_points = stroke_counts(data.test), np.diff(data.test.offsets)
    ok = data.recognized
    groups = {
        "train_recognized": (points[ok], strokes[ok], data.country[ok]),
        "train_unrecognized": (points[~ok], strokes[~ok], data.country[~ok]),
        "test": (test_points, test_strokes, data.test_country),
    }
    day = data.timestamp // 86_400
    return {
        "data_hash": data.data_hash,
        "train_rows": len(data.label),
        "train_points": len(data.train.points),
        "test_rows": len(data.test),
        "classes": len(data.classes),
        "rows_per_class": {
            "min": {data.classes[i]: int(rows[i]) for i in by_rows[:5]},
            "median": float(np.median(rows)),
            "max": {data.classes[i]: int(rows[i]) for i in by_rows[-5:]},
        },
        "recognized_share": {
            "all": round(float(ok.mean()), 5),
            "lowest": {data.classes[i]: round(float(good[i]), 4) for i in by_good[:8]},
            "highest": {data.classes[i]: round(float(good[i]), 4) for i in by_good[-5:]},
        },
        "period": [
            datetime.fromtimestamp(int(t), UTC).isoformat()
            for t in (data.timestamp.min(), data.timestamp.max())
        ],
        "days": len(np.unique(day)),
        "groups": {
            name: {
                "points": percentiles(p),
                "points_mean": round(float(p.mean()), 2),
                "strokes": percentiles(s),
                "strokes_mean": round(float(s.mean()), 2),
                "country_top": share_top(c, data.countries),
            }
            for name, (p, s, c) in groups.items()
        },
        "duplicates": duplicates(data),
    }


def main() -> None:
    result = summarize(load_dataset(build=True))
    OUT.parent.mkdir(exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=1) + "\n"
    if OUT.exists() and OUT.read_text(encoding="utf-8") != text:
        raise FileExistsError(
            f"{OUT.name} が既にあり、内容が違います（記録済みの集計は上書きしない）"
        )
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
