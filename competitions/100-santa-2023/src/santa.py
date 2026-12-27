"""公式パズルの読み込み、手順の再生、短縮。"""

import ast
import csv
from collections.abc import Iterator
from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import islice, product
from pathlib import Path

import numpy as np

type State = bytes
type Moves = tuple[str, ...]
type Permutations = dict[str, np.ndarray[tuple[int], np.dtype[np.intp]]]


@dataclass(frozen=True)
class Puzzle:
    kind: str
    initial: State
    target: State
    wildcards: int


def read_rows(path: Path, columns: tuple[str, ...]) -> Iterator[dict[str, str]]:
    csv.field_size_limit(10_000_000)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != list(columns):
            raise ValueError(f"列順が不正: {path.name}")
        for values in reader:
            yield dict(zip(columns, values, strict=True))


def load_puzzles(data: Path) -> tuple[dict[int, Puzzle], dict[str, Permutations]]:
    moves_by_kind: dict[str, Permutations] = {}
    for row in read_rows(data / "puzzle_info.csv", ("puzzle_type", "allowed_moves")):
        if row["puzzle_type"] in moves_by_kind:
            raise ValueError("パズル種別の重複")
        raw: dict[str, list[int]] = ast.literal_eval(row["allowed_moves"])
        moves: Permutations = {}
        for name, indices in raw.items():
            if (
                not indices
                or any(type(i) is not int for i in indices)
                or sorted(indices) != list(range(len(indices)))
            ):
                raise ValueError(f"置換が不正: {name}")
            if not name or name.startswith("-") or "." in name:
                raise ValueError("操作名が不正")
            permutation = np.array(indices, dtype=np.intp)
            inverse = np.empty_like(permutation)
            inverse[permutation] = np.arange(len(indices), dtype=np.intp)
            permutation.setflags(write=False)
            inverse.setflags(write=False)
            moves[name] = permutation
            moves[f"-{name}"] = inverse
        moves_by_kind[row["puzzle_type"]] = moves

    puzzles: dict[int, Puzzle] = {}
    for row in read_rows(
        data / "puzzles.csv",
        ("id", "puzzle_type", "solution_state", "initial_state", "num_wildcards"),
    ):
        initial = row["initial_state"].split(";")
        target = row["solution_state"].split(";")
        moves = moves_by_kind[row["puzzle_type"]]
        if int(row["id"]) in puzzles:
            raise ValueError("問題 ID の重複")
        if (
            not moves
            or any(len(m) != len(initial) for m in moves.values())
            or len(initial) != len(target)
            or not 0 <= int(row["num_wildcards"]) <= len(initial)
        ):
            raise ValueError("状態長または許容不一致数が不正")
        labels = {label: index for index, label in enumerate(dict.fromkeys(initial + target))}
        puzzles[int(row["id"])] = Puzzle(
            row["puzzle_type"],
            np.array([labels[label] for label in initial], dtype="<u2").tobytes(),
            np.array([labels[label] for label in target], dtype="<u2").tobytes(),
            int(row["num_wildcards"]),
        )
    return puzzles, moves_by_kind


def read_submission(path: Path) -> dict[int, Moves]:
    solutions: dict[int, Moves] = {}
    for row in read_rows(path, ("id", "moves")):
        puzzle_id = int(row["id"])
        if puzzle_id in solutions:
            raise ValueError(f"重複 ID: {puzzle_id}")
        solutions[puzzle_id] = tuple(row["moves"].split(".")) if row["moves"] else ()
    return solutions


def write_submission(path: Path, solutions: dict[int, Moves]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("id", "moves"))
        writer.writerows((puzzle_id, ".".join(moves)) for puzzle_id, moves in solutions.items())


def apply(state: State, permutation: np.ndarray[tuple[int], np.dtype[np.intp]]) -> State:
    return np.frombuffer(state, dtype="<u2")[permutation].tobytes()


def solved(puzzle: Puzzle, state: State) -> bool:
    if not puzzle.wildcards:
        return state == puzzle.target
    differences = np.frombuffer(state, dtype="<u2") != np.frombuffer(puzzle.target, dtype="<u2")
    return int(np.count_nonzero(differences)) <= puzzle.wildcards


def states(initial: State, moves: Moves, permutations: Permutations) -> Iterator[State]:
    state = initial
    yield state
    for move in moves:
        if move not in permutations:
            raise ValueError(f"未知の操作: {move}")
        state = apply(state, permutations[move])
        yield state


def score(
    puzzles: dict[int, Puzzle],
    permutations: dict[str, Permutations],
    solutions: dict[int, Moves],
) -> int:
    if not puzzles or list(solutions) != list(puzzles):
        raise ValueError("提出の ID が公式データと一致しません")
    for puzzle_id, puzzle in puzzles.items():
        state = puzzle.initial
        for reached in states(state, solutions[puzzle_id], permutations[puzzle.kind]):
            state = reached
        if not solved(puzzle, state):
            raise ValueError(f"許容不一致数を超過: {puzzle_id}")
    return sum(map(len, solutions.values()))


def cancel_inverses(moves: Moves) -> Moves:
    result: list[str] = []
    for move in moves:
        inverse = move.removeprefix("-") if move.startswith("-") else f"-{move}"
        if result and result[-1] == inverse:
            result.pop()
        else:
            result.append(move)
    return tuple(result)


def first_solved(puzzle: Puzzle, moves: Moves, permutations: Permutations) -> Moves:
    for index, state in enumerate(states(puzzle.initial, moves, permutations)):
        if solved(puzzle, state):
            return moves[:index]
    return moves


def erase_loops(initial: State, moves: Moves, permutations: Permutations) -> Moves:
    def fingerprint(state: State) -> bytes:
        return blake2b(state, digest_size=16).digest()

    key = fingerprint(initial)
    positions = {key: 0}
    path = [key]
    result: list[str] = []
    checkpoints = {0: initial}
    replay = states(initial, moves, permutations)
    next(replay)
    for move, state in zip(moves, replay, strict=True):
        key = fingerprint(state)
        if key in positions:
            position = positions[key]
            checkpoint = position // 256 * 256
            reached = checkpoints[checkpoint]
            for previous in result[checkpoint:position]:
                reached = apply(reached, permutations[previous])
            if reached != state:
                raise RuntimeError("状態の指紋が衝突しました")
            for removed in path[position + 1 :]:
                del positions[removed]
            for index in range((position // 256 + 1) * 256, len(path), 256):
                del checkpoints[index]
            del path[position + 1 :]
            del result[position:]
        else:
            result.append(move)
            path.append(key)
            positions[key] = len(result)
            if len(result) % 256 == 0:
                checkpoints[len(result)] = state
    return tuple(result)


@dataclass
class Search:
    windows: int = 0
    exhausted: int = 0
    tested: list[int] = field(default_factory=lambda: [0] * 4)
    matches: list[int] = field(default_factory=lambda: [0] * 4)
    first: dict[str, int] = field(default_factory=dict)


def rewrite_windows(
    initial: State,
    moves: Moves,
    permutations: Permutations,
    *,
    max_windows: int = 100,
    max_candidates: int = 1_000,
    stats: Search | None = None,
) -> tuple[Moves, int]:

    stats = stats if stats is not None else Search()
    names = sorted(permutations)
    result = list(moves)
    exhausted = 0
    state = initial
    for index in range(max_windows):
        if index + 4 > len(result):
            break
        stats.windows += 1
        target = state
        for move in result[index : index + 4]:
            target = apply(target, permutations[move])
        candidates = (candidate for depth in range(4) for candidate in product(names, repeat=depth))
        for candidate in islice(candidates, max_candidates):
            stats.tested[len(candidate)] += 1
            if candidate:
                stats.first[candidate[0]] = stats.first.get(candidate[0], 0) + 1
            reached = state
            for move in candidate:
                reached = apply(reached, permutations[move])
            if reached == target:
                stats.matches[len(candidate)] += 1
                result[index : index + 4] = candidate
                break
        else:
            exhausted += int(next(candidates, None) is not None)
        if index < len(result):
            state = apply(state, permutations[result[index]])
    stats.exhausted += exhausted
    return tuple(result), exhausted
