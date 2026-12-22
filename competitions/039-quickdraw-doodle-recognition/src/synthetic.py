"""テスト用の合成データ。4 種類の図形（横線・縦線・四角・三角）を、位置と大きさを変えて作る。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from kumite.provenance import file_sha256

N_CLASSES = 4
_SHAPES = (
    ([0, 1], [0.5, 0.5]),
    ([0.5, 0.5], [0, 1]),
    ([0, 1, 1, 0, 0], [0, 0, 1, 1, 0]),
    ([0, 0.5, 1, 0], [1, 0, 1, 1]),
)


def make_texts(per_class: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    for shape in _SHAPES:
        for _ in range(per_class):
            size, ox, oy = rng.integers(120, 200), rng.integers(0, 50), rng.integers(0, 50)
            strokes = [
                [
                    (np.array(a) * size + o).astype(int).tolist()
                    for a, o in zip(shape, (ox, oy), strict=True)
                ]
            ]
            tail = rng.integers(0, 256, 2).tolist()  # 図形とは無関係の点を 1 つ足す
            strokes.append([[tail[0]], [tail[1]]])
            texts.append(json.dumps(strokes))
    return texts, np.repeat(np.arange(N_CLASSES), per_class)


def write_competition(root: Path, per_class: int, test_per_class: int) -> None:
    """data/ と source_files.json を、本物と同じ形で作る。"""
    data = root / "data"
    (data / "train_simplified").mkdir(parents=True)
    texts, label = make_texts(per_class, seed=1)
    for c in range(N_CLASSES):
        name = f"class {c}"
        with (data / "train_simplified" / f"{name}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow(("countrycode", "drawing", "key_id", "recognized", "timestamp", "word"))
            for i in np.flatnonzero(label == c).tolist():
                stamp = f"2017-01-{1 + i % 28:02d} 01:02:03.{i:06d}"
                country = "" if i % 50 == 0 else ("JP", "US")[i % 2]
                writer.writerow((country, texts[i], 1000 + i, str(i % 10 != 0), stamp, name))
    test, _ = make_texts(test_per_class, seed=2)
    with (data / "test_simplified.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("key_id", "countrycode", "drawing"))
        writer.writerows((9000 + i, "FR", t) for i, t in enumerate(test))
    with (data / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("key_id", "word"))
        writer.writerows((9000 + i, "class_0 class_1 class_2") for i in range(len(test)))
    files = {
        p.relative_to(data).as_posix(): {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
        for p in sorted(data.rglob("*.csv"))
    }
    (root / "source_files.json").write_text(json.dumps({"files": files}), encoding="utf-8")
