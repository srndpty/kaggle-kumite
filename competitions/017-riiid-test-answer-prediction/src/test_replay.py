import json

import numpy as np
import polars as pl
import pytest
from prepare import question_metadata, role_of
from replay import COLUMNS, Replay, offline

from kumite.checks import check_label_independence

PARTS = np.array([1, 2], np.int8)
TAGS = np.array([3, 4], np.int8)
COL = {name: i for i, name in enumerate(COLUMNS)}


def events(rows):
    return np.array(
        [[row, time, content, lecture, np.nan, np.nan] for row, time, content, lecture in rows],
        dtype=np.float64,
    )


def fixture():
    return events([(0, 0, 0, 0), (1, 0, 1, 0), (2, 5, 99, 1), (3, 8, 1, 0), (4, 0, 0, 0)])


def test_delayed_labels_and_interleaved_replay_agree():
    x = fixture()
    y = np.array([0, 1, -1, 1, 0], np.int8)
    users = np.array([1, 1, 1, 1, 2])
    groups = np.array([0, 0, 1, 2, 0])
    expected, final, _ = offline(x, users, groups, y, PARTS, TAGS)
    replay = Replay(PARTS, TAGS)
    previous = "[]"
    for idx in (np.array([0, 1, 4]), np.array([2]), np.array([3])):
        ids, actual = replay.step(x[idx], users[idx], groups[idx], previous)
        np.testing.assert_allclose(actual, expected[ids], equal_nan=True)
        previous = json.dumps(y[idx].tolist())
    assert expected[0, COL["answered"]] == expected[1, COL["answered"]] == 0
    assert expected[3, COL["lectures"]] == 1
    assert expected[3, COL["accuracy"]] == 0.5
    assert expected[3, COL["part_accuracy"]] == 1
    assert expected[3, COL["recent_accuracy"]] == 0.5
    assert final[0, 4] == 3


def test_current_container_labels_do_not_affect_its_features():
    x = fixture()
    users = np.array([1, 1, 1, 1, 2])
    groups = np.array([0, 0, 1, 2, 0])

    def current(y):
        output, _, _ = offline(x, users, groups, y, PARTS, TAGS)
        return [np.nan_to_num(output[:2])]

    check_label_independence(current, np.array([0, 1, -1, 1, 0]), np.array([1, 0, -1, 1, 0]))


@pytest.mark.parametrize("payload", ["[]", "[0, 2]", "[true, 0]", "[0, -1]", "{0: 1}"])
def test_invalid_previous_labels_leave_state_unchanged(payload):
    x = fixture()
    replay = Replay(PARTS, TAGS)
    replay.step(x[:2], np.array([1, 1]), np.array([0, 0]), "[]")
    with pytest.raises((ValueError, SyntaxError)):
        replay.step(x[3:4], np.array([1]), np.array([2]), payload)
    _, actual = replay.step(x[3:4], np.array([1]), np.array([2]), "[1, 0]")
    assert actual[0, COL["answered"]] == 2
    assert actual[0, COL["accuracy"]] == 0.5


def test_duplicate_rows_and_multiple_containers_are_rejected():
    x = fixture()
    replay = Replay(PARTS, TAGS)
    with pytest.raises(ValueError, match="Multiple containers"):
        replay.step(x[:2], np.array([1, 1]), np.array([0, 1]), "[]")
    replay.step(x[:2], np.array([1, 1]), np.array([0, 0]), "[]")
    with pytest.raises(ValueError, match="duplicate"):
        replay.step(x[:2], np.array([1, 1]), np.array([0, 0]), "[1, 0]")
    missing = x[3:4].copy()
    missing[0, 0] = np.nan
    with pytest.raises(ValueError, match="row_id"):
        replay.step(missing, np.array([1]), np.array([2]), "[1, 0]")


def test_user_partition_is_stable_and_disjoint():
    users = np.arange(1000, dtype=np.uint32)
    a = role_of(users)
    np.testing.assert_array_equal(a, role_of(users[::-1])[::-1])
    assert set(a) == {-1, 0, 1, 2}


@pytest.mark.parametrize("part", [0, 8, -2])
def test_invalid_metadata_is_rejected(part):
    with pytest.raises(ValueError, match="metadata"):
        Replay(np.array([part], np.int8), np.array([0], np.int8))


@pytest.mark.parametrize(
    "ids,parts", [([0, 0], [1, 2]), ([-1, 1], [1, 2]), ([0.5, 1.0], [1, 2]), ([0, 1], [1, 8])]
)
def test_preparation_rejects_invalid_question_lookup(ids, parts):
    with pytest.raises(ValueError, match="question_id or part"):
        question_metadata(pl.DataFrame({"question_id": ids, "part": parts, "tags": ["1", "2"]}))


def test_bad_timing_rejected_before_revealing_previous_batch():
    replay = Replay(PARTS, TAGS)
    replay.step(events([(0, 1000, 0, 0)]), np.array([1]), np.array([2]), "[]")
    for bad, container, message in [
        ([(1, 999, 0, 0)], 3, "monotonic"),
        ([(1, 1001, 0, 0), (2, 1000, 0, 0)], 3, "monotonic"),
        ([(1, 1001, 0, 0)], 2, "split"),
        ([(1, float("nan"), 0, 0)], 3, "timestamp"),
        ([(1, 1000.5, 0, 0)], 3, "timestamp"),
        ([(1, -1, 0, 0)], 3, "timestamp"),
    ]:
        with pytest.raises(ValueError, match=message):
            replay.step(
                events(bad), np.ones(len(bad), dtype=int), np.full(len(bad), container), "[1]"
            )
    _, values = replay.step(events([(1, 1000, 0, 0)]), np.array([1]), np.array([3]), "[1]")
    assert values[0, COL["answered"]] == 1
    assert values[0, COL["accuracy"]] == 1


@pytest.mark.parametrize(
    "counts,expected", [(0, np.nan), (19, 0), (20, 0), (21, 0.05), (39, 0.95), (40, 1), (41, 0.95)]
)
def test_recent_ring_survives_checkpoint(counts, expected):
    labels = np.array([*([0] * 20 + [1] * 20 + [0])[:counts], -1], np.int8)
    x = events([(i, i, 0, int(i == counts)) for i in range(counts + 1)])
    # The question pair around the wrap boundary shares one container.
    groups = np.arange(len(x))
    if counts >= 21:
        groups[20] = groups[19]
    _, state, rings = offline(x, np.ones(len(x), dtype=int), groups, labels, PARTS, TAGS)
    replay = Replay(PARTS, TAGS)
    replay.restore(state, rings, np.array([groups[-1]], np.uint16))
    _, actual = replay.step(events([(100, 100, 0, 0)]), np.array([1]), np.array([100]), "[]")
    np.testing.assert_allclose(actual[0, COL["recent_accuracy"]], expected, equal_nan=True)
    assert actual[0, COL["recent_answered"]] == min(counts, 20)
    with pytest.raises(ValueError, match="saved replay state"):
        Replay(PARTS, TAGS).restore(
            state, rings.astype(np.int64), np.array([groups[-1]], np.uint16)
        )


@pytest.mark.parametrize("seed", [4, 17, 38])
def test_random_batch_schedules_match_offline_with_warm_start(seed):
    rng = np.random.default_rng(seed)
    rows = []
    labels = []
    users = []
    groups = []
    by_user = {}
    prefix = []
    for user in range(19):
        by_user[user] = []
        for group in range(int(rng.integers(10, 19))):
            idx = []
            for _ in range(int(rng.integers(1, 4))):
                lecture = bool(rng.random() < 0.25)
                idx.append(len(rows))
                rows.append((len(rows), group * 100, int(rng.integers(2)), int(lecture)))
                labels.append(-1 if lecture else int(rng.integers(2)))
                users.append(user)
                groups.append(group)
            if group == 0 and user % 2 == 0:
                prefix.extend(idx)
            else:
                by_user[user].append(idx)
    x = events(rows)
    y = np.array(labels, np.int8)
    u, g = np.array(users), np.array(groups)
    reference, _, _ = offline(x, u, g, y, PARTS, TAGS)
    _, state, rings = offline(x[prefix], u[prefix], g[prefix], y[prefix], PARTS, TAGS)
    replay = Replay(PARTS, TAGS)
    replay.restore(state, rings, np.zeros(len(state), np.uint16))
    previous = "[]"
    found = []
    while any(by_user.values()):
        pending = [user for user, remaining in by_user.items() if remaining]
        selected = rng.choice(
            pending, size=int(rng.integers(1, min(len(pending), 6) + 1)), replace=False
        )
        idx = [i for user in selected for i in by_user[int(user)].pop(0)]
        ids, features = replay.step(x[idx], u[idx], g[idx], previous)
        np.testing.assert_array_equal(features, reference[ids])
        found.extend(ids.tolist())
        previous = json.dumps(y[idx].tolist())
    assert sorted(found) == sorted(set(np.flatnonzero(y >= 0)) - set(prefix))
