"""公式 CSV と JPEG の監査、患者単位分割と事前診断の固定。"""

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from design import (
    FOLDS,
    LABELS,
    PATIENT,
    ROOT,
    UID,
    make_folds,
    patient_groups,
    positive_weights,
    validate_split,
    validate_table,
)
from PIL import Image

from kumite.contracts import canonical_sha256
from kumite.provenance import file_sha256


def decode(content: bytes, uid: str) -> Image.Image:
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format != "JPEG":
                raise ValueError("JPEG 以外のファイル")
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"JPEG 復号失敗: {uid}") from exc


def inspect_images(folder: Path, ids: list[str]) -> tuple[dict[str, Any], list[str]]:
    paths = {p.stem: p for p in folder.glob("*.jpg")}
    if set(ids) != set(paths):
        raise ValueError(f"{folder.name} の画像と CSV が不一致")

    def inspect(uid: str) -> tuple[tuple[int, int], str]:
        content = paths[uid].read_bytes()
        with decode(content, uid) as image:
            return image.size, hashlib.sha256(content).hexdigest()

    with ThreadPoolExecutor(12) as pool:
        dimensions, digests = zip(*pool.map(inspect, ids), strict=True)
    hashes = list(digests)
    width, height = np.array(dimensions).T
    summary = {
        name: np.percentile(values, [0, 25, 50, 75, 100]).tolist()
        for name, values in (("width", width), ("height", height), ("ratio", width / height))
    }
    return {
        "n": len(ids),
        "fully_decoded_rgb": len(hashes),
        "dimensions": summary,
        "hash": canonical_sha256(list(zip(ids, hashes, strict=True))),
        "duplicates": len(ids) - len(set(hashes)),
    }, hashes


def summarize(frame: pd.DataFrame, folds: np.ndarray, hashes: list[str]) -> dict[str, Any]:
    validate_table(frame, training=True)
    y = frame[list(LABELS)].to_numpy(np.int64)
    patients = frame[PATIENT].astype(str).to_numpy()
    digest = validate_split(patients, y, folds)
    groups: dict[str, int] = {}
    for key, fold in zip(hashes, folds, strict=True):
        if groups.setdefault(key, int(fold)) != fold:
            raise ValueError("同一画像が複数 fold に混入")
    counts = y.sum(axis=0)
    n_patients = Counter(patients)
    repeated = {h for h, n in Counter(hashes).items() if n > 1}
    indices: dict[str, list[int]] = {h: [] for h in repeated}
    for i, h in enumerate(hashes):
        if h in repeated:
            indices[h].append(i)
    return {
        "independent_groups": len(set(patient_groups(patients.tolist(), hashes))),
        "repeated_images": len(repeated),
        "cross_patient_images": sum(len(set(patients[ix])) > 1 for ix in indices.values()),
        "discordant_images": sum(len(np.unique(y[ix], axis=0)) > 1 for ix in indices.values()),
        "patient_count": len(n_patients),
        "images_per_patient": {str(k): n for k, n in sorted(Counter(n_patients.values()).items())},
        "labels": list(LABELS),
        "positive": counts.tolist(),
        "positive_patients": [len(set(patients[col == 1])) for col in y.T],
        "multiple_labels": int((y.sum(axis=1) > 1).sum()),
        "cooccurrence": (y.T @ y).tolist(),
        "rare": [LABELS[i] for i in np.argsort(counts, kind="stable")[:3]],
        "split_sha256": digest,
        "ordered_rows_sha256": canonical_sha256(
            list(zip(frame[UID].tolist(), patients.tolist(), folds.tolist(), strict=True))
        ),
        "folds": [
            {
                "fold": k,
                "patients": len(set(patients[folds == k])),
                "n": int((folds == k).sum()),
                "positive": y[folds == k].sum(axis=0).tolist(),
                "positive_patients": [len(set(patients[(folds == k) & (col == 1)])) for col in y.T],
                "positive_weights": positive_weights(y, folds, k).tolist(),
            }
            for k in range(FOLDS)
        ],
    }


def audit(data: Path) -> dict[str, Any]:
    train = pd.read_csv(data / "train.csv", dtype={UID: str, PATIENT: str})
    sample = pd.read_csv(data / "sample_submission.csv", dtype={UID: str})
    validate_table(sample, training=False)
    if set(train[UID]) & set(sample[UID]):
        raise ValueError("学習・公開テストの ID 重複")
    tr, h = inspect_images(data / "train", train[UID].tolist())
    folds = make_folds(train, h)
    te, q = inspect_images(data / "test", sample[UID].tolist())
    if set(h) & set(q):
        raise ValueError("学習・公開テストの同一画像")
    return {
        "csv": {name: file_sha256(data / name) for name in ("train.csv", "sample_submission.csv")},
        "train": tr,
        "test": te,
        **summarize(train, folds, h),
    }


if __name__ == "__main__":
    path = ROOT / "audit-r2.json"
    content = json.dumps(audit(ROOT / "data"), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("既存の監査結果と不一致")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(content)
