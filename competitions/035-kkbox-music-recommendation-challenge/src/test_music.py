from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import train as training
from compare import WeightedAUC
from features import PAIR, ROUTE, TARGET, FoldFeatures, attach_songs, make_splits
from sklearn.metrics import roc_auc_score
from train import auc, validate_submission

from kumite.provenance import files_sha256
from kumite.quality_gates import SelectionPlan
from kumite.runs import RunStore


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


def test_inference_counts_for_known_keys_and_novel_pairs() -> None:
    events = example().head(4)
    query = (
        events.head(1)
        .vstack(events.head(1))
        .vstack(events.head(4))
        .with_columns(
            pl.Series("msno", ["u", "u", "new", "v", "u", "u"]),
            pl.Series("song_id", ["new", "new", "a", "b", "new", "a"]),
            pl.Series("artist_name", ["A", "B", "A", "A", None, "A"]),
        )
    )
    for trial, name, expected in (
        ("E01", "user_count", [3, 3, 0, 1, 3, 3]),
        ("E02", "song_count", [0, 0, 3, 1, 0, 3]),
        ("E04", "user_artist_share", [1.0, 0.0, None, 1.0, None, 1.0]),
    ):
        assert FoldFeatures(events, trial).transform(query)[name].to_list() == expected


def test_same_pair_exclusion_handles_different_routes() -> None:
    events = example().head(4).with_columns(pl.Series(ROUTE[0], ["a", "b", "b", None]))
    fit = FoldFeatures(events, "E03")
    assert fit.transform(events, training=True)["user_route_share"].to_list() == [0, 1, 0.5, None]
    assert fit.transform(events)["user_route_share"].to_list() == [1 / 3, 2 / 3, 2 / 3, 1]


@pytest.mark.parametrize("run_id", ["E00-", "E04-external", "E04"])
def test_rejects_unregistered_run_ids(run_id: str) -> None:
    with pytest.raises(ValueError, match="未知の run ID"):
        training.trial_for(run_id)


@pytest.mark.parametrize("params", [{}, {"trial": "E01"}])
def test_rejects_unmatched_saved_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, str]
) -> None:
    monkeypatch.setattr(RunStore, "record", lambda *_: SimpleNamespace(params=params))
    with pytest.raises(ValueError, match="保存済みの実験設定"):
        training.validate_candidates(RunStore(tmp_path), SelectionPlan(("E00",), 0.001))


def test_load_train_rejects_input_changed_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, songs = training.train_files(tmp_path)
    train.write_text("before", encoding="utf-8")
    songs.write_text("songs", encoding="utf-8")

    def replace_input(data: Path, name: str) -> pl.DataFrame:
        assert data == tmp_path and name == "train"
        train.write_text("after", encoding="utf-8")
        return example()

    monkeypatch.setattr(training, "load_events", replace_input)
    with pytest.raises(ValueError, match="入力が変更"):
        training.load_train(tmp_path)


def test_cv_does_not_publish_after_input_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = training.train_files(tmp_path)
    for path in paths:
        path.write_text("before", encoding="utf-8")
    digest = files_sha256(paths)
    events = example().with_columns(pl.Series("msno", [str(i) for i in range(8)]))

    def mutate_during_fit(_: pl.DataFrame, query: pl.DataFrame, __: str) -> np.ndarray:
        paths[0].write_text("after", encoding="utf-8")
        return np.full(query.height, 0.5)

    monkeypatch.setattr(training, "DATA", tmp_path)
    monkeypatch.setattr(training, "predict", mutate_during_fit)
    store = RunStore(tmp_path)
    with pytest.raises(ValueError, match="入力が変更"):
        training.cv(
            store,
            training.COMP / "selection-plan.json",
            SelectionPlan(("E00", "E01", "E02", "E03"), 0.001),
            events,
            digest,
            ["E00"],
        )
    store.ensure_new("E00")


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


@pytest.mark.parametrize(
    ("scores", "expected"), [([1, 1, 1, 1], 0.5), ([0, 0, 1, 1], 1.0), ([1, 1, 0, 0], 0.0)]
)
def test_weighted_auc_rank_boundaries(scores: list[int], expected: float) -> None:
    ranking = WeightedAUC(np.array([0, 0, 1, 1]), np.array(scores), np.array([0, 0, 1, 1]))
    assert ranking.score(np.array([2, 3])) == expected
    assert np.isnan(ranking.score(np.array([0, 3])))


def test_weighted_auc_matches_sklearn_for_random_weights() -> None:
    rng = np.random.default_rng(42)
    labels = np.tile([0, 1], 20)
    scores = rng.integers(0, 5, size=len(labels))
    users = np.repeat(np.arange(10), 4)
    ranking = WeightedAUC(labels, scores, users)
    for weights in rng.integers(1, 8, size=(20, 10)):
        assert ranking.score(weights) == pytest.approx(
            roc_auc_score(labels, scores, sample_weight=weights[users])
        )
