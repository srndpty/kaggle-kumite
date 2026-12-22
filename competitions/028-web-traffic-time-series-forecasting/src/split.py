"""#028 の検証分割（README の P2 で確定）。

test は「入力の末尾 2017-09-10 → 2 日空き → 2017-09-13〜11-13 の 62 日」を全記事について予測する。
CV の 1 fold は 1 つの予測起点で、同じ関係（入力の末尾・2 日の空き・62 日の予測窓）を train_2 の中に作る。

- 直近 4 起点: train_2 の末尾から 64 日（空き 2 + 予測 62）ずつ遡った窓（`kumite.timesplit.windows`）。
  各窓の先頭 2 日を空きにし、残り 62 日を検証する。
- 前年同季節 1 起点: test のちょうど 1 年前（入力の末尾 2016-09-10、検証 2016-09-13〜11-13）。
  test の季節（9〜11 月）を含む唯一の fold。

各 fold の予測は、その起点の入力の末尾までの値だけから作る（`forecast_origin` がその唯一の入口）。
同じ記事の過去を学習に使うのは時系列予測として正規で、記事単位の分割はしない。

GBDT などの学習するモデルは、起点の入力期間の中をさらに内側の起点に分ける（`build_inner`）。
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from data import (
    GAP_DAYS,
    HORIZON_DAYS,
    TEST_FIRST_DAY,
    TEST_LAST_DAY,
    TRAIN_FIRST_DAY,
    TRAIN_LAST_DAY,
    Series,
)

from kumite.provenance import array_sha256
from kumite.timesplit import windows

SPLIT_VERSION = "origin-recent4x64-season2016-v1"
N_RECENT = 4
SEASON_INPUT_LAST_DAY = pd.Timestamp("2016-09-10")


@dataclass(frozen=True)
class Origin:
    """予測起点。入力は input_last 以前、予測は valid_first〜valid_last（両端を含む）。"""

    name: str
    input_last: pd.Timestamp
    valid_first: pd.Timestamp
    valid_last: pd.Timestamp

    def valid_days(self) -> pd.DatetimeIndex:
        return pd.date_range(self.valid_first, self.valid_last, freq="D")


@dataclass(frozen=True)
class History:
    """予測器の生成関数に渡す唯一の入力。起点の入力の末尾以前の値と、閲覧数を含まない記事名。"""

    values: np.ndarray  # (n, t) float64。NaN は未計測
    days: pd.DatetimeIndex  # (t,)
    pages: np.ndarray  # (n,) object


class Fitted(Protocol):
    """履歴だけから作った予測器。"""

    def predict(self, horizon: pd.DatetimeIndex) -> np.ndarray:
        """(n, h) の生予測。"""
        ...

    def fingerprint(self) -> dict[str, str]:
        """予測に使う状態（統計量・学習行列・モデル）のハッシュ。"""
        ...


Factory = Callable[[History], Fitted]
# 生予測がこの値を超えたら、逆変換の暴走とみなして止める（観測された最大の閲覧数は 6.7e7）
RAW_UPPER_BOUND = 1e10

INNER_BLOCK_DAYS = GAP_DAYS + HORIZON_DAYS
N_INNER_FIT = 4
INNER_STRIDE_DAYS = 32
MIN_HISTORY_DAYS = 112


@dataclass(frozen=True)
class InnerPlan:
    """1 つの外側の起点の中の、学習・early stopping・再学習に使う内側の起点。"""

    fit: tuple[Origin, ...]  # 木の数を決めるための学習例
    stop: Origin  # early stopping（最も新しい内側の起点）
    refit: tuple[Origin, ...]  # 木の数を固定した再学習の学習例


def make_origin(name: str, input_last: pd.Timestamp) -> Origin:
    first = input_last + pd.Timedelta(days=GAP_DAYS + 1)
    return Origin(name, input_last, first, first + pd.Timedelta(days=HORIZON_DAYS - 1))


def build_origins() -> list[Origin]:
    """CV の起点（古い順）。最後の 2 日の空きを含む 64 日窓を末尾から並べる。"""
    season = make_origin("season2016", SEASON_INPUT_LAST_DAY)
    recent = [
        make_origin(f"recent{k}", start - pd.Timedelta(days=1))
        for k, (start, _) in enumerate(windows(TRAIN_LAST_DAY, GAP_DAYS + HORIZON_DAYS, N_RECENT))
    ]
    return [season, *recent]


def forecast_test_origin() -> Origin:
    origin = make_origin("test", TRAIN_LAST_DAY)
    if (origin.valid_first, origin.valid_last) != (TEST_FIRST_DAY, TEST_LAST_DAY):
        raise ValueError("test の起点が公式の予測期間と一致しません")
    return origin


def split_hash(origins: list[Origin]) -> str:
    text = json.dumps(
        [
            [o.name, str(o.input_last.date()), str(o.valid_first.date()), str(o.valid_last.date())]
            for o in origins
        ]
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def history_view(series: Series, origin: Origin) -> History:
    """起点の入力期間（input_last 以前）の写し。予測器の生成関数に渡してよいのはこれだけ。"""
    end = series.day_index(origin.input_last) + 1
    return History(series.values[:, :end].copy(), series.days[:end], series.pages)


def target_view(series: Series, origin: Origin) -> np.ndarray:
    """起点の検証窓の正解（NaN は未計測で採点しない）。"""
    a = series.day_index(origin.valid_first)
    b = series.day_index(origin.valid_last) + 1
    return series.values[:, a:b]


def block_splits(n_pages: int, n_origins: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """期間ブロック × 記事の行の分割。起点 k は、前のブロックすべてを履歴に持ちブロック k+1 を検証する。"""
    return [
        (np.arange((k + 1) * n_pages), np.arange((k + 1) * n_pages, (k + 2) * n_pages))
        for k in range(n_origins)
    ]


def stacked_target(series: Series, origins: Sequence[Origin]) -> np.ndarray:
    """OOF と同じ行配置の正解。先頭のブロック（最初の起点の入力期間）は検証しないので NaN。"""
    history = np.full((len(series.pages), HORIZON_DAYS), np.nan)
    return np.concatenate([history, *(target_view(series, o) for o in origins)])


def check_raw_prediction(pred: np.ndarray, shape: tuple[int, int], label: str) -> None:
    """後処理の前の生予測の検査（形・有限性・暴走していないこと）。負値は後処理で 0 にする。"""
    if pred.shape != shape:
        raise ValueError(f"{label}: 予測の形状 {pred.shape} が想定 {shape} と違います")
    if not np.isfinite(pred).all():
        raise ValueError(f"{label}: 予測に NaN/Inf があります")
    if (pred < -1).any() or (pred > RAW_UPPER_BOUND).any():
        raise ValueError(f"{label}: 予測が想定の範囲 [-1, {RAW_UPPER_BOUND:.0e}] の外です")


def forecast_origin(series: Series, origin: Origin, factory: Factory) -> tuple[np.ndarray, Fitted]:
    """予測の唯一の入口。入力期間の写しだけから予測器を作り、生予測を検査して返す。"""
    fitted = factory(history_view(series, origin))
    horizon = origin.valid_days()
    pred = np.asarray(fitted.predict(horizon), dtype=np.float64)
    check_raw_prediction(pred, (len(series.pages), len(horizon)), origin.name)
    return pred, fitted


def build_inner(outer_last: pd.Timestamp) -> InnerPlan:
    """外側の入力の末尾 L から決まる内側の起点（全 fold・test で同じ規則）。

    - stop: 入力の末尾 L−64。予測窓は L−61〜L
    - fit: 入力の末尾 L−128 から 32 日おきに 4 個。最も新しい予測窓の末尾が stop の入力の末尾 L−64
    - refit: 入力の末尾 L−64 から 32 日おきに 4 個（fit を 64 日ずらしたもの）
    """

    def origins(prefix: str, newest: int) -> tuple[Origin, ...]:
        return tuple(
            make_origin(
                f"{prefix}{k}", outer_last - pd.Timedelta(days=newest + k * INNER_STRIDE_DAYS)
            )
            for k in range(N_INNER_FIT)
        )

    return InnerPlan(
        fit=origins("fit", 2 * INNER_BLOCK_DAYS),
        stop=make_origin("stop", outer_last - pd.Timedelta(days=INNER_BLOCK_DAYS)),
        refit=origins("refit", INNER_BLOCK_DAYS),
    )


def verify_inner(plan: InnerPlan, outer_last: pd.Timestamp) -> dict[str, object]:
    """不変条件 `inner_target_separation`。学習に使う内側の起点そのものを検査する。

    - 正規の規則（`build_inner`）と完全に一致する
    - すべての目的日付が外側の入力の末尾以前にある
    - fit の目的日付がすべて stop の入力の末尾以前にあり、stop の目的日付と重ならない
    - どの起点も MIN_HISTORY_DAYS 日以上の履歴を持つ
    """
    for o in (*plan.fit, plan.stop, *plan.refit):
        if o.valid_last > outer_last:
            raise ValueError(f"{o.name}: 目的日付が外側の入力の末尾を越えます")
        if (o.input_last - TRAIN_FIRST_DAY).days + 1 < MIN_HISTORY_DAYS:
            raise ValueError(f"{o.name}: 履歴が {MIN_HISTORY_DAYS} 日に足りません")
    stop_days = set(plan.stop.valid_days())
    for o in plan.fit:
        if o.valid_last > plan.stop.input_last or stop_days & set(o.valid_days()):
            raise ValueError(
                f"{o.name}: 学習の目的日付が early stopping の予測窓と分離していません"
            )
    if plan != build_inner(outer_last):
        raise ValueError("内側の起点が正規の規則と一致しません")

    def spans(origins: tuple[Origin, ...]) -> list[list[str]]:
        return [
            [str(o.input_last.date()), str(o.valid_first.date()), str(o.valid_last.date())]
            for o in origins
        ]

    return {
        "outer_input_last": str(outer_last.date()),
        "fit": spans(plan.fit),
        "stop": spans((plan.stop,))[0],
        "refit": spans(plan.refit),
        "min_history_days": min(
            (o.input_last - TRAIN_FIRST_DAY).days + 1 for o in (*plan.fit, *plan.refit)
        ),
    }


def verify_origins(origins: list[Origin], series_last_day: pd.Timestamp) -> dict[str, object]:
    """不変条件 `split_time_order_with_gap`。学習に使う起点そのものを検査する。

    - 正規の起点（`build_origins`）と完全に一致する
    - 各起点で、入力の末尾と検証窓の先頭の間がちょうど GAP_DAYS 日、検証窓がちょうど HORIZON_DAYS 日
    - 検証窓が train_2 の範囲に収まり、起点どうしの検証窓が重ならない
    - 前年同季節の起点が、test の予測期間のちょうど 1 年前（日付が同じ月日）
    監査用の要約を返す。
    """
    if origins != build_origins():
        raise ValueError("起点が正規の分割と一致しません")
    for o in origins:
        if (o.valid_first - o.input_last).days != GAP_DAYS + 1:
            raise ValueError(f"{o.name}: 入力の末尾と検証窓の間が {GAP_DAYS} 日ではありません")
        if len(o.valid_days()) != HORIZON_DAYS:
            raise ValueError(f"{o.name}: 検証窓が {HORIZON_DAYS} 日ではありません")
        if o.valid_last > series_last_day:
            raise ValueError(f"{o.name}: 検証窓が train の末尾を越えます")
    spans = sorted((o.valid_first, o.valid_last) for o in origins)
    for (_, prev_last), (next_first, _) in itertools.pairwise(spans):
        if next_first <= prev_last:
            raise ValueError("起点どうしの検証窓が重なります")
    season, test = origins[0], forecast_test_origin()
    if (
        season.valid_first + pd.DateOffset(years=1),
        season.valid_last + pd.DateOffset(years=1),
    ) != (
        test.valid_first,
        test.valid_last,
    ):
        raise ValueError("前年同季節の起点が test の 1 年前になっていません")
    return {
        "split_version": SPLIT_VERSION,
        "split_hash": split_hash(origins),
        "origins": [
            {
                "name": o.name,
                "input_last": str(o.input_last.date()),
                "valid": [str(o.valid_first.date()), str(o.valid_last.date())],
            }
            for o in origins
        ],
    }


def break_future(series: Series, origin: Origin, seed: int = 0) -> Series:
    """起点の入力の末尾より後の値をすべて乱数の閲覧数と NaN に置き換えた Series。"""
    cut = series.day_index(origin.input_last) + 1
    rng = np.random.default_rng(seed)
    broken = series.values.copy()
    tail = rng.integers(0, 10**7, size=broken[:, cut:].shape).astype(np.float64)
    tail[rng.random(tail.shape) < 0.1] = np.nan
    broken[:, cut:] = tail
    return Series(pages=series.pages, days=series.days, values=broken)


# Series から、状態の構築・学習・予測までをやり直し、観測したもののハッシュを返す関数
Observe = Callable[[Series, Origin], dict[str, str]]


def observe_forecast(series: Series, origin: Origin, factory: Factory) -> dict[str, str]:
    """本番の入口を通し、予測器の状態と予測のハッシュを取る。"""
    pred, fitted = forecast_origin(series, origin, factory)
    return {**fitted.fingerprint(), "prediction": array_sha256(pred)}


def check_future_independence(
    series: Series, origin: Origin, observe: Observe, seed: int = 0
) -> dict[str, object]:
    """不変条件 `feature_future_independence`。

    起点の入力の末尾より後の値をすべて壊した Series から、予測器の生成・特徴量・学習・予測を
    **最初からやり直し**、状態と予測のハッシュが元と完全に一致することを確かめる。`observe` には
    Series を受け取って予測器を作るところからの処理を渡す。作成済みの予測器を使い回すと、
    全期間から作った状態のリークを見逃す。
    """
    mutated_days = int(series.values.shape[1] - series.day_index(origin.input_last) - 1)
    if mutated_days == 0:
        raise ValueError(f"{origin.name}: 壊す未来の値がありません")
    base = observe(series, origin)
    again = observe(break_future(series, origin, seed), origin)
    changed = sorted(k for k in base.keys() | again.keys() if base.get(k) != again.get(k))
    if changed:
        raise ValueError(
            f"{origin.name}: 入力の末尾より後の値を変えると状態か予測が変わります: {changed}"
        )
    return {"origin": origin.name, "mutated_days": mutated_days, "observed": base}
