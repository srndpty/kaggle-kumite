"""再聴取の入力と、学習行だけから作る特徴量。"""

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

PAIR = ("msno", "song_id")
ROUTE = ("source_system_tab", "source_screen_name", "source_type")
CATEGORIES = (*ROUTE, "language")
BASE = (*CATEGORIES, "song_length", "genre_count")
TARGET = "target"
SEED = 42


def attach_songs(events: pl.DataFrame, songs: pl.DataFrame) -> pl.DataFrame:
    return events.join(songs, on="song_id", how="left", validate="m:1", maintain_order="left")


def load_events(data: Path, name: str) -> pl.DataFrame:
    songs = (
        pl.scan_csv(data / "songs.csv", schema_overrides={"genre_ids": pl.String})
        .select(
            "song_id",
            "song_length",
            "artist_name",
            pl.col("language").cast(pl.String),
            pl.col("genre_ids").str.split("|").list.len().alias("genre_count"),
        )
        .collect()
    )
    events = pl.read_csv(data / f"{name}.csv")
    if any(events[key].null_count() for key in PAIR):
        raise ValueError("ユーザー・楽曲キーに欠損があります")
    return attach_songs(events, songs)


def make_splits(events: pl.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = events[TARGET].to_numpy()
    pair = events.select(*PAIR)
    if pair.n_unique() == events.height:
        return list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(labels, labels))
    groups = pair.select(pl.struct(*PAIR).rank("dense")).to_series().to_numpy()
    return list(
        StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(labels, labels, groups)
    )


def event_keys(events: pl.DataFrame, context: tuple[str, ...]) -> pl.DataFrame:
    return events.select(*PAIR, *(pl.col(c).fill_null("").alias(c) for c in context))


def add_count(
    events: pl.DataFrame,
    sample: pl.DataFrame,
    keys: tuple[str, ...],
    name: str,
    *,
    exclude_pair: bool,
) -> pl.DataFrame:
    counts = sample.group_by(*keys).len(name=name)
    result = events.join(counts, on=list(keys), how="left", maintain_order="left").with_columns(
        pl.col(name).fill_null(0)
    )
    if exclude_pair:
        group = list(dict.fromkeys((*keys, *PAIR)))
        own = sample.group_by(group).len(name="_own")
        result = (
            result.join(own, on=group, how="left", maintain_order="left")
            .with_columns(pl.col(name) - pl.col("_own").fill_null(0))
            .drop("_own")
        )
    return result


class FoldFeatures:
    def __init__(self, train: pl.DataFrame, trial: str):
        self.codes = {
            name: sorted(train[name].drop_nulls().unique().to_list()) for name in CATEGORIES
        }
        self.context = {"E03": ROUTE, "E04": ("artist_name",)}.get(trial, ())
        self.sample = event_keys(train, self.context)
        self.trial = trial

    def transform(self, events: pl.DataFrame, *, training: bool = False) -> pl.DataFrame:
        encoded = events.select(*BASE).with_columns(
            pl.when(pl.col(name).is_null())
            .then(pl.lit(0, dtype=pl.Int32))
            .otherwise(
                pl.col(name).replace_strict(
                    values, list(range(2, len(values) + 2)), default=1, return_dtype=pl.Int32
                )
            )
            .alias(name)
            for name, values in self.codes.items()
        )
        if self.trial == "E00":
            return encoded
        keys = event_keys(events, self.context)
        if self.trial == "E02":
            counts = add_count(keys, self.sample, ("song_id",), "song_count", exclude_pair=training)
            return encoded.hstack(counts.select("song_count"))
        counts = add_count(keys, self.sample, ("msno",), "user_count", exclude_pair=training)
        if self.trial == "E01":
            return encoded.hstack(counts.select("user_count"))
        ratio = add_count(
            counts, self.sample, ("msno", *self.context), "context_count", exclude_pair=training
        ).select(
            pl.when(
                (pl.col("user_count") > 0)
                & (events["artist_name"].is_not_null() if self.trial == "E04" else pl.lit(True))
            )
            .then(pl.col("context_count") / pl.col("user_count"))
            .alias("user_artist_share" if self.trial == "E04" else "user_route_share")
        )
        return encoded.hstack(ratio)
