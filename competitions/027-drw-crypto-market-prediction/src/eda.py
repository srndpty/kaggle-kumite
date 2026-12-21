"""P1 の EDA。README に載せる数値をこのスクリプトの出力から転記する。

uv run python competitions/027-drw-crypto-market-prediction/src/eda.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from data import FEATURES, load_dataset
from split import build_splits, verify_time_order_with_embargo


def lag_autocorr(v: np.ndarray, lag: int) -> float:
    return float(np.corrcoef(v[:-lag], v[lag:])[0, 1])


def column_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = x - x.mean(0)
    yc = y - y.mean()
    denom = np.sqrt((xc**2).sum(0) * (yc @ yc))
    return np.divide(xc.T @ yc, denom, out=np.zeros(x.shape[1]), where=denom > 0)


def main() -> None:
    data = load_dataset()
    x, y, time, x_test = data.x, data.y, data.time, data.x_test
    out: dict[str, object] = {"data_hash": data.data_hash, "file_hashes": data.file_hashes}

    steps = time.diff().dropna().value_counts()
    out["time"] = {
        "start": str(time.iloc[0]),
        "end": str(time.iloc[-1]),
        "rows": len(time),
        "one_minute_steps_share": float(steps[pd.Timedelta(minutes=1)] / steps.sum()),
        "max_gap_minutes": float(time.diff().max() / pd.Timedelta(minutes=1)),
    }
    out["label"] = {
        "mean": float(y.mean()),
        "std": float(y.std()),
        "quantiles_0.1_1_50_99_99.9": np.percentile(y, [0.1, 1, 50, 99, 99.9]).round(3).tolist(),
        "autocorr": {lag: round(lag_autocorr(y, lag), 3) for lag in (1, 15, 60, 120, 240, 480)},
    }
    month = time.dt.strftime("%Y-%m").to_numpy()
    out["monthly"] = {
        m: {
            "rows": int((month == m).sum()),
            "label_mean": round(float(y[month == m].mean()), 4),
            "label_std": round(float(y[month == m].std()), 4),
        }
        for m in np.unique(month)
    }

    # test の行順: 隣り合う行の特徴量の相関（40 列おき）
    cols = range(0, len(FEATURES), 40)
    out["adjacent_row_corr_median"] = {
        "train": float(np.median([lag_autocorr(x[:, j], 1) for j in cols])),
        "test": float(np.median([lag_autocorr(x_test[:, j], 1) for j in cols])),
    }

    std = x.std(0)
    _, first = np.unique(x, axis=1, return_index=True)
    out["columns"] = {
        "constant": [FEATURES[j] for j in np.flatnonzero(std == 0)],
        "n_unique_columns": len(first),
        "duplicated": [FEATURES[j] for j in sorted(set(range(len(FEATURES))) - set(first))],
    }

    # train 全体と test の平均の差（train の標準偏差で割る）
    shift = np.abs(x_test.mean(0) - x.mean(0)) / np.where(std > 0, std, 1.0)
    order = np.argsort(-shift)
    out["test_mean_shift"] = {
        "quantiles_50_90_99": np.percentile(shift, [50, 90, 99]).round(3).tolist(),
        "n_over_0.5": int((shift > 0.5).sum()),
        "top10": {FEATURES[j]: round(float(shift[j]), 2) for j in order[:10]},
    }
    # 前半 6 か月と後半 6 か月の差（train の中でのドリフト）
    half = (time < pd.Timestamp("2023-09-01")).to_numpy()
    half_shift = np.abs(x[~half].mean(0) - x[half].mean(0)) / np.where(std > 0, std, 1.0)
    out["train_half_shift"] = {
        "quantiles_50_90_99": np.percentile(half_shift, [50, 90, 99]).round(3).tolist(),
        "n_over_0.5": int((half_shift > 0.5).sum()),
        "corr_with_test_shift": round(float(np.corrcoef(half_shift, shift)[0, 1]), 3),
    }

    corr = column_corr(x, y)
    order = np.argsort(-np.abs(corr))
    out["label_corr"] = {
        "top10": {FEATURES[j]: round(float(corr[j]), 3) for j in order[:10]},
        "market_features": {FEATURES[j]: round(float(corr[j]), 3) for j in range(5)},
        "abs_quantiles_50_90_99": np.percentile(np.abs(corr), [50, 90, 99]).round(4).tolist(),
    }
    # 単変量相関の時期による安定性: 前半と後半で符号が一致する割合（|corr|>0.02 の列）
    c1, c2 = column_corr(x[half], y[half]), column_corr(x[~half], y[~half])
    strong = (np.abs(c1) > 0.02) | (np.abs(c2) > 0.02)
    out["label_corr_stability"] = {
        "n_strong": int(strong.sum()),
        "sign_agreement": round(float((np.sign(c1[strong]) == np.sign(c2[strong])).mean()), 3),
        "corr_of_corrs": round(float(np.corrcoef(c1, c2)[0, 1]), 3),
    }

    out["splits"] = verify_time_order_with_embargo(time, build_splits(time))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
