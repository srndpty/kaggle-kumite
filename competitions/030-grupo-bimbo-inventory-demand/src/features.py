"""学習例と外側検証・提出で共用する起点固定の履歴集計。"""

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl
from design import KEYS, PAIR, TARGET, WEEK

ExtraFeature = Callable[[pl.DataFrame, pl.DataFrame, int], pl.DataFrame]


@dataclass(frozen=True)
class HistoryTrace:
    origin: int
    history_max_week: int | None
    history_rows: int
    query_min_week: int
    query_max_week: int

    def validate(self) -> None:
        if self.history_rows == 0:
            if self.history_max_week is not None:
                raise ValueError("空履歴の最大週が不正")
        elif self.history_max_week is None or self.history_max_week > self.origin:
            raise ValueError("履歴に予測期間が混入")
        if not self.origin < self.query_min_week <= self.query_max_week <= self.origin + 2:
            raise ValueError("予測週が範囲外")


def features(
    hist: pl.DataFrame,
    query: pl.DataFrame,
    origin: int,
    *,
    pair: bool,
    product: bool,
    extra: ExtraFeature | None = None,
) -> tuple[pl.DataFrame, HistoryTrace]:
    """履歴は呼び出し側で切り出す。ここで再抽出すると境界違反を隠してしまう。"""
    if query.is_empty() or query[WEEK].null_count():
        raise ValueError("予測週が範囲外")
    uses_history = pair or product or extra is not None
    if uses_history and (
        hist.is_empty()
        or hist[WEEK].null_count()
        or hist[TARGET].null_count()
        or not hist[TARGET].is_finite().all()
        or (hist[TARGET] < 0).any()
    ):
        raise ValueError("履歴の週または需要が不正")
    weeks = query[WEEK].to_numpy()
    trace = HistoryTrace(
        origin,
        int(hist[WEEK].to_numpy().max()) if uses_history else None,
        len(hist) if uses_history else 0,
        int(weeks.min()),
        int(weeks.max()),
    )
    trace.validate()
    out = query.select(*KEYS, (pl.col(WEEK) - origin).alias("horizon"))
    if pair:
        last = hist.group_by(PAIR).agg(
            pl.col(TARGET).filter(pl.col(WEEK) == pl.col(WEEK).max()).mean().alias("last_demand")
        )
        out = out.join(last, on=PAIR, how="left", validate="m:1", maintain_order="left")
    if product:
        means = hist.group_by(PAIR[1]).agg(
            pl.col(TARGET).cast(pl.Float64).log1p().mean().alias("product_mean_log")
        )
        out = out.join(means, on=PAIR[1], how="left", validate="m:1", maintain_order="left")
    if extra is not None:
        out = extra(out, hist, origin)
    return out, trace


def training_block(
    train: pl.DataFrame,
    outer_origin: int,
    origin: int,
    *,
    pair: bool,
    product: bool,
    extra: ExtraFeature | None = None,
) -> tuple[pl.DataFrame, pl.Series, HistoryTrace]:
    """内側の各起点から外側学習期間内に収まる horizon だけ生成する。"""
    if not 3 <= origin < outer_origin:
        raise ValueError("内側起点が範囲外")
    query = train.filter(pl.col(WEEK).is_between(origin + 1, min(origin + 2, outer_origin)))
    past = train.filter(pl.col(WEEK) <= origin)
    x, trace = features(past, query, origin, pair=pair, product=product, extra=extra)
    return x, query[TARGET], trace
