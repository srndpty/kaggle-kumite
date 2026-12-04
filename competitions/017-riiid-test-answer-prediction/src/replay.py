"""コンテナごとの観測と、確定済み正誤の更新。"""

import ast
from dataclasses import dataclass, field

import numpy as np
from numba import njit

COLUMNS = [
    "content_id",
    "part",
    "tags",
    "prior_elapsed",
    "prior_explanation",
    "questions",
    "lectures",
    "gap",
    "accuracy",
    "answered",
    "part_accuracy",
    "part_answered",
    "recent_accuracy",
    "recent_answered",
]
INPUTS = [
    "row_id",
    "timestamp",
    "content_id",
    "content_type_id",
    "prior_question_elapsed_time",
    "prior_question_had_explanation",
]
N_FEATURES = len(COLUMNS)


@njit
def features(events, parts, tags, state, ring, out):
    recent = min(state[3], 20)
    for i in range(len(events)):
        row = events[i]
        if row[3] != 0:
            continue
        question = int(row[2])
        part = parts[question]
        count = state[5 + part]
        out[i, 0] = question
        out[i, 1] = part
        out[i, 2] = tags[question]
        out[i, 3:5] = row[4:6]
        out[i, 5] = state[0]
        out[i, 6] = state[1]
        out[i, 7] = row[1] - state[2] if state[2] >= 0 else np.nan
        out[i, 8] = state[4] / state[3] if state[3] else np.nan
        out[i, 9] = state[3]
        out[i, 10] = state[13 + part] / count if count else np.nan
        out[i, 11] = count
        out[i, 12] = ring[:recent].sum() / recent if recent else np.nan
        out[i, 13] = recent


@njit
def observe(events, state):
    for row in events:
        state[int(row[3])] += 1
    state[2] = int(events[-1, 1])


@njit
def reveal(events, labels, parts, state, ring):
    for i in range(len(events)):
        row = events[i]
        label = labels[i]
        if row[3] == 0:
            part = parts[int(row[2])]
            ring[state[3] % 20] = label
            state[3] += 1
            state[4] += label
            state[5 + part] += 1
            state[13 + part] += label


@njit
def offline(events, users, containers, labels, parts, tags):
    """利用者が交差しないため、開示後の次コンテナまでユーザー単位に処理できる。"""
    result = np.full((len(events), N_FEATURES), np.nan, np.float32)
    end_user = 0
    # 終了状態は別パスで集計せず、最後のコンテナと同時に保存する。
    user_count = 0
    for i in range(len(users)):
        if i == 0 or users[i] != users[i - 1]:
            user_count += 1
    initial = np.empty((user_count, 22), np.int64)
    rings = np.empty((user_count, 20), np.int8)
    k = 0
    while end_user < len(events):
        start = end_user
        end_user += 1
        while end_user < len(events) and users[end_user] == users[start]:
            end_user += 1
        state = initial[k, 1:]
        state[:] = 0
        state[2] = -1
        initial[k, 0] = users[start]
        ring = rings[k]
        ring[:] = 0
        while start < end_user:
            end = start + 1
            while end < end_user and containers[end] == containers[start]:
                end += 1
            group = events[start:end]
            features(group, parts, tags, state, ring, result[start:end])
            observe(group, state)
            reveal(group, labels[start:end], parts, state, ring)
            start = end
        k += 1
    return result, initial, rings


def parse_labels(payload: str, types: np.ndarray) -> np.ndarray:
    values = ast.literal_eval(payload)
    if not isinstance(values, list) or len(values) != len(types):
        raise ValueError("Previous batch label count differs")
    if any(
        type(value) is not int or (value != -1 if lecture else value not in (0, 1))
        for value, lecture in zip(values, types, strict=True)
    ):
        raise ValueError("Invalid previous batch label")
    return np.array(values, dtype=np.int8)


def valid_keys(values: np.ndarray) -> bool:
    return bool(
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values < 2**53).all()
        and (values == np.floor(values)).all()
    )


@dataclass
class Replay:
    parts: np.ndarray
    tags: np.ndarray
    states: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    last_container: dict[int, int] = field(default_factory=dict)
    pending: tuple[np.ndarray, np.ndarray] | None = None
    seen: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        if (
            self.parts.ndim != 1
            or self.tags.shape != self.parts.shape
            or self.parts.dtype != np.int8
            or self.tags.dtype != np.int8
            or not np.isin(self.parts, [-1, *range(1, 8)]).all()
            or (self.tags < 0).any()
        ):
            raise ValueError("Invalid question metadata")

    def restore(self, rows: np.ndarray, rings: np.ndarray, containers: np.ndarray) -> None:
        if (
            rows.ndim != 2
            or rows.shape[1] != 22
            or rows.dtype != np.int64
            or rings.shape != (len(rows), 20)
            or rings.dtype != np.int8
            or containers.shape != (len(rows),)
            or containers.dtype != np.uint16
            or not np.isin(rings, [0, 1]).all()
            or not valid_keys(rows[:, 0])
            or not valid_keys(rows[:, 3])
            or (rows < 0).any()
            or (rows[:, 5] > rows[:, 4]).any()
            or len(np.unique(rows[:, 0])) != len(rows)
            or any(int(row[0]) in self.states for row in rows)
        ):
            raise ValueError("Invalid saved replay state")
        for row, ring, container in zip(rows, rings, containers, strict=True):
            user = int(row[0])
            self.states[user] = row[1:].copy(), ring.copy()
            self.last_container[user] = int(container)

    def step(
        self, events: np.ndarray, users: np.ndarray, containers: np.ndarray, previous: str
    ) -> tuple[np.ndarray, np.ndarray]:
        if (
            events.ndim != 2
            or events.shape[1] != len(INPUTS)
            or not len(events)
            or users.shape != (len(events),)
            or containers.shape != (len(events),)
            or not valid_keys(users)
            or not valid_keys(containers)
        ):
            raise ValueError("Batch rows and keys differ")
        ids = events[:, 0]
        if (
            not valid_keys(ids)
            or len(set(ids)) != len(ids)
            or any(int(key) in self.seen for key in ids)
        ):
            raise ValueError("Invalid or duplicate row_id")
        if len(np.unique(users)) > 1000:
            raise ValueError("Too many users in a batch")
        groups = {int(user): np.flatnonzero(users == user) for user in np.unique(users)}
        if any(len(np.unique(containers[idx])) != 1 for idx in groups.values()):
            raise ValueError("Multiple containers for a user in a batch")
        if not valid_keys(events[:, 1]):
            raise ValueError("Invalid timestamp")
        for user, idx in groups.items():
            ts = events[idx, 1]
            if (ts[1:] < ts[:-1]).any() or (
                user in self.states and ts[0] < self.states[user][0][2]
            ):
                raise ValueError("User timestamps are not monotonic")
            if self.last_container.get(user) == int(containers[idx[0]]):
                raise ValueError("Container split across batches")
        question = events[:, 3] == 0
        content = events[question, 2]
        if (
            not np.isin(events[:, 3], [0, 1]).all()
            or not np.isfinite(content).all()
            or (content != content.astype(np.int64)).any()
            or (content < 0).any()
            or (content >= len(self.parts)).any()
            or not np.isin(self.parts[content.astype(np.int64)], np.arange(1, 8)).all()
        ):
            raise ValueError("Unknown input content")
        if self.pending is None:
            parse_labels(previous, np.empty(0))
        else:
            old, old_users = self.pending
            labels = parse_labels(previous, old[:, 3])
            for user in np.unique(old_users):
                mask = old_users == user
                state, ring = self.states[int(user)]
                reveal(old[mask], labels[mask], self.parts, state, ring)
        result = np.full((len(events), len(COLUMNS)), np.nan, np.float32)
        for user, idx in groups.items():
            if user not in self.states:
                state = np.zeros(21, np.int64)
                state[2] = -1
                self.states[user] = state, np.zeros(20, np.int8)
            state, ring = self.states[user]
            group = events[idx]
            out = result[idx]
            features(group, self.parts, self.tags, state, ring, out)
            result[idx] = out
            observe(group, state)
            self.last_container[user] = int(containers[idx[0]])
        self.pending = events.copy(), users.copy()
        self.seen.update(map(int, ids))
        return ids[question].astype(np.int64), result[question]
