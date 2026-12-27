"""P6 選定外追試。1位の wreath 向けビーム探索を小さい固定予算で試す。"""

import argparse
from typing import Any

import numpy as np
from audit import Problems
from protocol import development
from run import Solution, execute
from santa import Moves, Permutations, Puzzle, apply, solved

WIDTH = 64
LIMIT = 200


def beam(q: Puzzle, ops: Permutations, original: Moves) -> Moves:
    if solved(q, q.initial):
        return ()
    target = np.frombuffer(q.target, dtype="<u2")
    frontier: dict[bytes, Moves] = {q.initial: ()}
    seen = {q.initial}
    for _ in range(min(LIMIT, len(original) - 1)):
        candidates: dict[bytes, Moves] = {}
        for state, path in frontier.items():
            for name in sorted(ops):
                child = apply(state, ops[name])
                if child in seen or child in candidates:
                    continue
                seq = (*path, name)
                if solved(q, child):
                    return seq
                candidates[child] = seq
        if not candidates:
            break
        ranked = sorted(
            candidates, key=lambda s: int(np.count_nonzero(np.frombuffer(s, dtype="<u2") != target))
        )
        frontier = {s: candidates[s] for s in ranked[:WIDTH]}
        seen.update(frontier)
    return original


def reproduce(p: Problems) -> tuple[Solution, dict[str, Any]]:
    out = dict(p.sample)
    for i, q in p.puzzles.items():
        if p.family(i) == "wreath":
            out[i] = beam(q, p.legal[q.kind], p.sample[i])
    return out, dict(recipe="E06", origin={}, search={}, width=WIDTH, depth=LIMIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    execute(*development(), "E06", args.attempt, reproduce)
