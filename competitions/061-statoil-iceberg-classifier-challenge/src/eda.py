"""全件の分布・重複・行同一性と fold を監査する。"""

import json

import numpy as np
import pandas as pd
from design import AUDIT, K, make_folds, split_hash
from groups import SCREEN, THRESHOLD, components, pairs
from inputs import RAW, SAMPLE, TARGET, Images, file_hashes, read_images, validate_submission

from kumite.provenance import file_sha256


def stats(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(values.min()),
        "mean": float(values.mean(dtype=np.float64)),
        "std": float(values.std(dtype=np.float64)),
        "max": float(values.max()),
    }


def profile(data: Images) -> dict[str, object]:
    known = data.angles[np.isfinite(data.angles)]
    b1, b2 = data.bands[:, 0], data.bands[:, 1]
    out: dict[str, object] = {
        "identity": data.identity(),
        "rows": len(data.ids),
        "band_1": stats(b1),
        "band_2": stats(b2),
        "difference": stats(b1 - b2),
        "same_bands": int(np.all(b1 == b2, axis=(1, 2)).sum()),
        "band_1_below_band_2_mean": int((b1.mean(axis=(1, 2)) < b2.mean(axis=(1, 2))).sum()),
        "missing_angle": int(np.isnan(data.angles).sum()),
        "angle": stats(known),
        "median_angle": float(np.median(known)),
    }
    if data.labels is not None:
        out["positive"] = int(data.labels.sum())
        out["missing_positive"] = int(data.labels[np.isnan(data.angles)].sum())
        out["observed_angle_by_class"] = {
            str(k): stats(data.angles[(data.labels == k) & np.isfinite(data.angles)])
            for k in (0, 1)
        }
    return out


def audit_inputs() -> dict[str, object]:
    files = file_hashes()
    train = read_images(training=True)
    y = train.labels
    assert y is not None
    exact, near = pairs(train.bands)
    edges = exact | near
    groups = components(len(y), edges)
    folds = make_folds(train, edges)
    test = read_images(training=False)
    if np.intersect1d(train.ids, test.ids).size:
        raise ValueError("学習・テスト ID が重複")
    sample = pd.read_csv(RAW / SAMPLE, dtype={"id": str}, keep_default_na=False)
    validate_submission(sample, test.ids)
    if not sample[TARGET].eq(0.5).all():
        raise ValueError("定数提出と異なる")
    # 全件の重複は分割確定後の補助診断だけに使う。
    all_exact, all_near = pairs(np.concatenate([train.bands, test.bands]))
    n = len(y)
    if exact != {(i, j) for i, j in all_exact if j < n} or near != {
        (i, j) for i, j in all_near if j < n
    }:
        raise ValueError("学習内画像対が不一致")
    ids = np.concatenate([train.ids, test.ids])
    summary = []
    for k in range(K):
        v = folds == k
        missing = np.isnan(train.angles)
        known = train.angles[(~v) & (~missing)]
        outside = (train.angles < known.min()) | (train.angles > known.max())
        summary.append(
            {
                "valid": int(v.sum()),
                "positive": int(y[v].sum()),
                "missing": int((v & missing).sum()),
                "outside_angle": int((v & outside).sum()),
                "groups": len(np.unique(groups[v])),
            }
        )
    outside_test = (test.angles < np.nanmin(train.angles)) | (test.angles > np.nanmax(train.angles))
    return {
        "files": files,
        "train": profile(train),
        "test": profile(test),
        "screen": SCREEN,
        "threshold": THRESHOLD,
        "train_exact": sorted(exact),
        "train_near": sorted(near),
        "exact_pairs": ids[[list(p) for p in sorted(all_exact)]].tolist() if all_exact else [],
        "near_pairs": ids[[list(p) for p in sorted(all_near)]].tolist() if all_near else [],
        "near_train_test": sum(i < n <= j for i, j in all_near),
        "near_test_test": sum(i >= n for i, _ in all_near),
        "test_outside_train_angle": int(outside_test.sum()),
        "folds": summary,
        "split_sha256": split_hash(train, edges, folds),
    }


if __name__ == "__main__":
    text = json.dumps(audit_inputs(), indent=2, allow_nan=False) + "\n"
    if AUDIT.exists():
        if json.loads(AUDIT.read_text(encoding="utf-8")) != json.loads(text):
            raise ValueError("既存監査と不一致")
    else:
        AUDIT.write_text(text, encoding="utf-8", newline="\n")
    print(file_sha256(AUDIT))
