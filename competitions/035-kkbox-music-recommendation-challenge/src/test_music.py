import numpy as np
import polars as pl
import pytest
from compare import WeightedAUC
from features import PAIR, ROUTE, TARGET, FoldFeatures, attach_songs, make_splits
from train import auc, validate_submission


def example() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "msno": ["u", "u", "u", "v", "w", "x", "y", "z"],
            "song_id": ["a", "a", "b", "a", "c", "d", "e", "f"],
            ROUTE[0]: ["a", "a", "b", None, "a", "a", "b", "b"],
            ROUTE[1]: ["p"] * 8,
            ROUTE[2]: ["q"] * 8,
            "language": ["1"] * 8,
            "artist_name": ["A", "A", "A", "A", None, "B", "B", "C"],
            "song_length": [80] * 8,
            "genre_count": [1] * 8,
            TARGET: [0, 0, 1, 0, 1, 0, 1, 1],
        }
    )


def test_pair_groups() -> None:
    events = example()
    splits = make_splits(events)
    for train, val in splits:
        assert set(events[train].select(*PAIR).rows()).isdisjoint(events[val].select(*PAIR).rows())
    np.testing.assert_array_equal(np.sort(np.concatenate([val for _, val in splits])), np.arange(8))


def test_fold_counts_exclude_whole_pair() -> None:
    events = example()
    for trial, name, expected in (
        ("E01", "user_count", [1, 1, 2, 0]),
        ("E02", "song_count", [1, 1, 0, 2]),
        ("E03", "user_route_share", [0.0, 0.0, 0.0, None]),
        ("E04", "user_artist_share", [1.0, 1.0, 1.0, None]),
    ):
        fit = FoldFeatures(events.head(4), trial)
        assert fit.transform(events.head(4), training=True)[name].to_list() == expected
        val = events.tail(4)
        x = fit.transform(val)
        assert x.equals(fit.transform(val.with_columns(1 - pl.col(TARGET))))
        assert x.equals(fit.transform(val.head(1)).vstack(fit.transform(val.tail(3))))
        assert x[name][0] == (None if trial in {"E03", "E04"} else 0)


def test_unknown_and_missing_categories() -> None:
    fit = FoldFeatures(example().head(1), "E00")
    assert fit.transform(example().slice(2, 2))[ROUTE[0]].to_list() == [1, 0]


def test_join_and_submission_order() -> None:
    events = example()
    songs = pl.DataFrame({"song_id": ["b", "a"], "other": [2, 1]})
    assert attach_songs(events, songs)["song_id"].equals(events["song_id"])
    with pytest.raises(pl.exceptions.ComputeError):
        attach_songs(events, songs.vstack(songs))
    sample = pl.DataFrame({"id": [1, 0], TARGET: [0.5, 1.0]})
    validate_submission(sample, sample)
    with pytest.raises(ValueError):
        validate_submission(sample.reverse(), sample)
    with pytest.raises(ValueError):
        validate_submission(sample.with_columns(pl.lit(float("nan")).alias(TARGET)), sample)


def test_auc_with_ties() -> None:
    assert auc(np.array([0, 1, 0, 1]), np.array([0.2, 0.4, 0.4, 0.8])) == 0.875


def test_weighted_auc_matches_explicit_user_resampling() -> None:
    labels = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.2, 0.4, 0.4, 0.8, 0.9])
    users = np.array([0, 0, 1, 1, 2])
    weights = np.array([2, 3, 0])
    rows = np.repeat(np.arange(len(labels)), weights[users])
    assert WeightedAUC(labels, scores, users).score(weights) == auc(labels[rows], scores[rows])
