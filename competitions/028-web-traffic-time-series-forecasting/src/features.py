"""履歴だけから作る特徴量。閲覧数の配列は (記事, 日) で、末尾の列が入力の末尾。

どの関数も、受け取った配列の外（入力の末尾より後）を参照できない。末尾より後の列番号は例外にし、
先頭より前の列番号は NaN にする（負の添字で末尾の値を読まない）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_WINDOW = 56
LEVEL_WINDOWS = (7, 14, 28, 112, 224)
MULTI_WINDOWS = (7, 14, 28, 56, 112, 224)
YEAR_LAG = 364  # 曜日が揃う 1 年前
WEEKDAY_RATIO_RANGE = (0.5, 2.0)

PROJECTS = (
    "commons.wikimedia.org",
    "de.wikipedia.org",
    "en.wikipedia.org",
    "es.wikipedia.org",
    "fr.wikipedia.org",
    "ja.wikipedia.org",
    "ru.wikipedia.org",
    "www.mediawiki.org",
    "zh.wikipedia.org",
)
ACCESSES = ("all-access", "desktop", "mobile-web")
AGENTS = ("all-agents", "spider")

PAGE_FEATURES = (
    "base",
    *(f"level_{w}" for w in LEVEL_WINDOWS),
    "std_56",
    "max_56",
    "min_56",
    "zero_share_56",
    "nan_share_56",
    "project",
    "access",
    "agent",
)
DAY_FEATURES = ("weekday_level", "horizon", "weekday")
YEAR_FEATURES = ("year_shift", "year_level")
CATEGORICAL = ("project", "access", "agent", "weekday")


def feature_names(year_ago: bool) -> tuple[str, ...]:
    return (*PAGE_FEATURES, *DAY_FEATURES, *(YEAR_FEATURES if year_ago else ()))


def page_parts(page: str) -> tuple[str, str, str]:
    """`Page` 末尾の「_<project>_<access>_<agent>」を分ける。記事名自体も `_` を含む。"""
    _, project, access, agent = page.rsplit("_", 3)
    return project, access, agent


def page_codes(pages: np.ndarray) -> np.ndarray:
    """記事名だけから決まる (n, 3) の種別番号（project・access・agent）。未知の種別は ValueError。"""
    parts = [page_parts(p) for p in pages]
    return np.array(
        [(PROJECTS.index(p), ACCESSES.index(a), AGENTS.index(g)) for p, a, g in parts],
        dtype=np.int64,
    ).reshape(len(pages), 3)


def nanmedian_last(x: np.ndarray) -> np.ndarray:
    """最後の軸の中央値（NaN を除く。全 NaN は NaN）。`np.nanmedian` と同じ値を整列で速く求める。"""
    s = np.sort(x, axis=-1)  # NaN は末尾に並ぶ
    n = (~np.isnan(s)).sum(-1)
    lo = np.maximum((n - 1) // 2, 0)
    hi = np.minimum(n // 2, x.shape[-1] - 1)
    a = np.take_along_axis(s, lo[..., None], -1)[..., 0]
    b = np.take_along_axis(s, hi[..., None], -1)[..., 0]
    return np.where(n > 0, (a + b) / 2, np.nan)


def take_days(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """列番号 idx の値。先頭より前（負の番号）は NaN、入力の末尾より後は ValueError。"""
    if idx.max() >= values.shape[1]:
        raise ValueError("入力の末尾より後の日を参照しています")
    out = values[:, np.maximum(idx, 0)]
    out[:, idx < 0] = np.nan
    return out


def window_median(values: np.ndarray, window: int) -> np.ndarray:
    """末尾 window 日の中央値（履歴が短ければ、ある分だけ）。"""
    return nanmedian_last(values[:, -window:])


def base_level(values: np.ndarray) -> np.ndarray:
    """直近 56 日の中央値。全 NaN の記事は 0。"""
    return np.nan_to_num(window_median(values, BASE_WINDOW), nan=0.0)


def horizon_steps(input_last: pd.Timestamp, horizon: pd.DatetimeIndex) -> np.ndarray:
    """予測日が入力の末尾から何日先か（1 以上）。"""
    steps = np.asarray((horizon - input_last).days, dtype=np.int64)
    if steps.min() < 1:
        raise ValueError("予測日が入力の末尾以前にあります")
    return steps


def weekday_medians(values: np.ndarray, last_day: pd.Timestamp) -> np.ndarray:
    """(n, 7) 直近 56 日の曜日別中央値（月曜 = 0）。その曜日がすべて NaN なら NaN。"""
    blocks = values[:, -BASE_WINDOW:].reshape(len(values), BASE_WINDOW // 7, 7)
    first_weekday = (last_day.weekday() + 1) % 7  # 56 日前の日は末尾の翌日と同じ曜日
    med = nanmedian_last(blocks.transpose(0, 2, 1))
    out = np.empty_like(med)
    out[:, (first_weekday + np.arange(7)) % 7] = med
    return out


def weekday_ratio(values: np.ndarray, last_day: pd.Timestamp) -> np.ndarray:
    """(n, 7) 曜日別中央値 / 56 日の中央値を [0.5, 2] に収めた比。

    56 日の中央値が 0 の記事と、その曜日がすべて NaN のセルは 1（補正しない）。
    """
    base = base_level(values)
    med = weekday_medians(values, last_day)
    ratio = np.ones_like(med)
    ok = (base > 0)[:, None] & ~np.isnan(med)
    ratio[ok] = (med / np.where(base > 0, base, 1.0)[:, None])[ok]
    return np.clip(ratio, *WEEKDAY_RATIO_RANGE)


def year_ago_features(values: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, h) の 2 つ。前年同期の週の水準を、前年の「直近 56 日」と今年の「直近 56 日」から見た差。

    予測日の 364 日前を中心とする 7 日の log1p 中央値を使う。履歴が足りない日は NaN。
    """
    end = values.shape[1]
    centers = end - 1 + steps - YEAR_LAG
    week = centers[:, None] + np.arange(-3, 4)[None, :]
    cells = take_days(values, week.reshape(-1)).reshape(len(values), len(steps), 7)
    level = np.log1p(nanmedian_last(cells))
    past = take_days(values, np.arange(end - YEAR_LAG - BASE_WINDOW, end - YEAR_LAG))
    past_level = np.log1p(nanmedian_last(past))
    return level - past_level[:, None], level - np.log1p(base_level(values))[:, None]


def build_matrix(
    values: np.ndarray,
    last_day: pd.Timestamp,
    horizon: pd.DatetimeIndex,
    codes: np.ndarray,
    year_ago: bool,
    select: np.ndarray | None = None,
) -> np.ndarray:
    """(記事 × 予測日) の行の特徴行列（float32）。select は (n, h) の真偽で、選んだ行だけを返す。"""
    n = len(values)
    steps = horizon_steps(last_day, horizon)
    keep = np.ones((n, len(steps)), dtype=bool) if select is None else select
    row, col = np.nonzero(keep)
    base = np.log1p(base_level(values))
    recent = np.log1p(values[:, -BASE_WINDOW:])
    observed = ~np.isnan(recent)
    count = observed.sum(1)
    safe = np.maximum(count, 1)
    filled = np.where(observed, recent, 0.0)
    mean = filled.sum(1) / safe
    var = (np.where(observed, recent - mean[:, None], 0.0) ** 2).sum(1) / safe
    empty = count == 0
    page: list[np.ndarray] = [
        base,
        *(np.log1p(window_median(values, w)) - base for w in LEVEL_WINDOWS),
        np.where(empty, np.nan, np.sqrt(var)),
        np.where(empty, np.nan, np.where(observed, recent, -np.inf).max(1) - base),
        np.where(empty, np.nan, np.where(observed, recent, np.inf).min(1) - base),
        np.where(empty, np.nan, (observed & (recent == 0)).sum(1) / safe),
        1.0 - count / recent.shape[1],
        codes[:, 0],
        codes[:, 1],
        codes[:, 2],
    ]
    names = feature_names(year_ago)
    x = np.empty((len(row), len(names)), dtype=np.float32)
    for j, column in enumerate(page):
        x[:, j] = column[row]
    j = len(page)
    weekdays = np.asarray(horizon.day_of_week, dtype=np.int64)
    wd_level = np.log1p(weekday_medians(values, last_day)) - base[:, None]
    x[:, j] = wd_level[row, weekdays[col]]
    x[:, j + 1] = steps[col]
    x[:, j + 2] = weekdays[col]
    if year_ago:
        for i, block in enumerate(year_ago_features(values, steps)):
            x[:, j + 3 + i] = block[row, col]
    return x
