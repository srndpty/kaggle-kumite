"""P1 の EDA。README に載せる数値をこのスクリプトの出力から転記する。

    uv run python competitions/028-web-traffic-time-series-forecasting/src/eda.py --write p1-eda-r2
    ... --audit p1-eda-r2     # 保存した集計を再計算して照合（読み取り専用）

保存先は `analysis/<ID>.json`。既存の ID には書かない。コードを変えて集計し直すときは新しい ID を使う。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from data import EXPECTED_SHA256, HORIZON_DAYS, Series, data_hash, load_train, load_train_1
from features import page_parts
from metric import pooled_smape

from kumite.provenance import file_sha256

SRC_DIR = Path(__file__).resolve().parent
CODE_FILES = ("data.py", "eda.py", "features.py", "metric.py")


def missing_pattern(v: np.ndarray) -> dict[str, float]:
    """NaN が「先頭に連続する（記事が未作成・計測前）」か「途中にある」か。"""
    nan = np.isnan(v)
    observed = ~nan
    first_obs = np.where(observed.any(1), observed.argmax(1), v.shape[1])
    leading = np.arange(v.shape[1])[None, :] < first_obs[:, None]
    return {
        "nan_share": round(float(nan.mean()), 4),
        "leading_nan_share_of_nan": round(float((nan & leading).sum() / max(nan.sum(), 1)), 4),
        "all_nan_pages": int((~observed.any(1)).sum()),
        "pages_with_any_nan": int(nan.any(1).sum()),
    }


def weekday_profile(s: Series, last_days: int = 364) -> dict[str, float]:
    """直近 last_days 日の log1p を記事ごとに中心化し、曜日ごとの平均（全記事）。"""
    x = np.log1p(s.values[:, -last_days:])
    x = x[~np.isnan(x).all(1)]
    x = x - np.nanmean(x, axis=1, keepdims=True)
    wd = s.days[-last_days:].day_of_week
    names = ["月", "火", "水", "木", "金", "土", "日"]
    return {names[d]: round(float(np.nanmean(x[:, wd == d])), 4) for d in range(7)}


def lag_correlation(s: Series, lag: int, span: int = 365) -> float:
    """直近 span 日について、log1p の x[t] と x[t-lag] の相関の記事別中央値（欠損の無い記事のみ）。"""
    x = np.log1p(s.values[:, -(span + lag) :])
    ok = ~np.isnan(x).any(1)
    a, b = x[ok, lag:], x[ok, :-lag]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    denom = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    valid = denom > 0
    return round(float(np.median((a * b).sum(1)[valid] / denom[valid])), 4)


def spikiness(s: Series, span: int = 365) -> dict[str, float]:
    """直近 span 日の max / median の分布（median > 0 の記事）。"""
    x = s.values[:, -span:]
    x = x[~np.isnan(x).all(1)]
    med = np.nanmedian(x, axis=1)
    mx = np.nanmax(x, axis=1)
    ok = med > 0
    ratio = mx[ok] / med[ok]
    return {
        "ratio_median": round(float(np.median(ratio)), 2),
        "share_ratio_gt_10": round(float((ratio > 10).mean()), 4),
        "share_ratio_gt_100": round(float((ratio > 100).mean()), 4),
    }


def compute() -> dict[str, object]:
    s = load_train()
    s1 = load_train_1()
    v = s.values
    tail = v[:, -HORIZON_DAYS:]
    observed = v[~np.isnan(v)]
    parts = [page_parts(p) for p in s.pages]
    same_pages = bool(np.array_equal(s1.pages, s.pages))
    overlap = v[:, : s1.values.shape[1]]
    return {
        "data_hash": data_hash(),  # CV 用の識別子（train_1 を含まない）
        "input_files": {name: EXPECTED_SHA256[name] for name in ("train_1.csv", "train_2.csv")},
        "code_files": {name: file_sha256(SRC_DIR / name) for name in CODE_FILES},
        "pages": len(s.pages),
        "days": [str(s.days[0].date()), str(s.days[-1].date()), len(s.days)],
        "missing": missing_pattern(v),
        "zero_share_observed": round(float((observed == 0).mean()), 4),
        "visits_quantiles_observed": {
            q: float(np.quantile(observed, float(q))) for q in ("0.1", "0.5", "0.9", "0.99")
        },
        "visits_max": float(observed.max()),
        "last62": {
            "nan_share": round(float(np.isnan(tail).mean()), 4),
            "zero_share_observed": round(float((tail[~np.isnan(tail)] == 0).mean()), 4),
            "smape_all_zero_pred": round(pooled_smape(tail, np.zeros_like(tail)), 4),
        },
        "project": dict(Counter(p for p, _, _ in parts).most_common()),
        "access": dict(Counter(a for _, a, _ in parts).most_common()),
        "agent": dict(Counter(g for _, _, g in parts).most_common()),
        "train_1": {
            "same_pages_and_order": same_pages,
            "overlap_equal_with_nan": bool(
                same_pages and np.array_equal(overlap, s1.values, equal_nan=True)
            ),
            "overlap_cells_differ": int(
                (~((overlap == s1.values) | (np.isnan(overlap) & np.isnan(s1.values)))).sum()
            )
            if same_pages
            else None,
        },
        "weekday_log1p_centered": weekday_profile(s),
        "lag_correlation_log1p": {str(k): lag_correlation(s, k) for k in (1, 7, 364, 365)},
        "spikiness_last365": spikiness(s),
        "season_window_vs_year_before": {
            "median_log1p_2016_09_13_to_11_13": round(
                float(
                    np.nanmedian(
                        np.log1p(v[:, s.days.get_loc(pd.Timestamp("2016-09-13")) :][:, :62])
                    )
                ),
                4,
            ),
            "median_log1p_last62": round(float(np.nanmedian(np.log1p(tail))), 4),
        },
    }


def write_record(path: Path, out: Mapping[str, object]) -> None:
    """新しい記録を書く。既存のファイルがあれば FileExistsError（内容は変えない）。"""
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def audit_record(path: Path, out: Mapping[str, object]) -> None:
    """保存した記録を再計算した集計と照合する。入力・コード・結果のどれが違っても止める。"""
    saved = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(k for k in saved.keys() | out.keys() if saved.get(k) != out.get(k))
    if changed:
        raise ValueError(f"{path.name}: 再計算した集計と違う項目があります: {changed}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", metavar="ANALYSIS_ID")
    group.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    path = SRC_DIR.parent / "analysis" / f"{args.write or args.audit}.json"
    if args.write:
        if path.exists():  # 集計の前に止める
            raise FileExistsError(f"既存の集計は上書きしません: {path}")
        write_record(path, compute())
        print(path.read_text(encoding="utf-8"))
    else:
        audit_record(path, compute())
        print(f"audited: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
