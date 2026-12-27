"""問題別の改善量・重複・探索予算を集計する。"""

from collections import Counter
from statistics import median
from typing import Any

from audit import FAMILIES, Problems
from protocol import CANDIDATES, check_portfolio
from run import Solution


def breakdown(p: Problems, out: Solution) -> dict[str, Any]:
    ids = list(p.puzzles)
    sizes = {i: len(p.sample[i]) for i in ids}
    saving = {i: sizes[i] - len(out[i]) for i in ids}
    longest = max(ids, key=sizes.__getitem__)
    cut = median(sizes.values())

    def group(rows: list[int]) -> dict[str, Any]:
        total = sum(sizes[i] for i in rows)
        gain = sum(saving[i] for i in rows)
        return dict(
            n=len(rows),
            initial=total,
            moves=total - gain,
            saved=gain,
            improved=sum(saving[i] > 0 for i in rows),
            rate=gain / total if total else None,
        )

    result = group(ids)
    top = sorted(ids, key=saving.__getitem__, reverse=True)[:5]
    return dict(
        all=result,
        improved_fraction=result["improved"] / len(ids),
        median_rate=median(saving[i] / sizes[i] for i in ids),
        longest=longest,
        without_longest=group([i for i in ids if i != longest]),
        top5=top,
        top5_share=sum(saving[i] for i in top) / result["saved"] if result["saved"] else None,
        families={f: group([i for i in ids if p.family(i) == f]) for f in FAMILIES},
        positive=group([i for i in ids if p.puzzles[i].wildcards]),
        zero=group([i for i in ids if not p.puzzles[i].wildcards]),
        short=group([i for i in ids if sizes[i] <= cut]),
        long=group([i for i in ids if sizes[i] > cut]),
    )


def complement(
    p: Problems, solutions: dict[str, Solution], detail: dict[str, Any]
) -> dict[str, Any]:
    names = CANDIDATES[:-1]
    origin = {int(i): k for i, k in detail["origin"].items()}
    parents = {k: solutions[k] for k in names}
    check_portfolio(p, parents, solutions["E05"], origin)
    total = sum(map(len, solutions["E05"].values()))
    single = {k: sum(map(len, parents[k].values())) for k in names}
    effects = {}
    for k in names:
        diff = [
            min(len(parents[j][i]) for j in names if j != k) - len(solutions["E05"][i])
            for i in p.puzzles
        ]
        effects[k] = dict(
            chosen=list(origin.values()).count(k),
            unique=sum(d > 0 for d in diff),
            excluded=sum(diff),
        )
    return dict(
        best_single=min(single, key=single.__getitem__),
        gain=min(single.values()) - total,
        effects=effects,
        family={
            f: dict(Counter(k for i, k in origin.items() if p.family(i) == f)) for f in FAMILIES
        },
    )


def budget(p: Problems, parent: Solution, out: Solution, detail: dict[str, Any]) -> dict[str, Any]:
    result = {}
    if set(detail["search"]) != set(p.legal):
        raise ValueError("探索対象の過不足")
    for kind, stat in detail["search"].items():
        ids = [i for i, q in p.puzzles.items() if q.kind == kind]
        saved = sum(len(parent[i]) - len(out[i]) for i in ids)
        names = sorted(p.legal[kind])
        first = stat["first"]
        trials = sum(stat["tested"])
        if (
            saved != sum((4 - n) * x for n, x in enumerate(stat["matches"]))
            or stat["tested"][0] != stat["windows"]
            or sum(first.values()) + stat["windows"] != trials
            or trials > 1000 * stat["windows"]
            or stat["windows"] > 100 * len(ids)
            or not set(first) <= set(names)
        ):
            raise ValueError("探索診断の不一致")
        result[kind] = dict(
            n=len(ids),
            branches=len(names),
            saved=saved,
            windows=stat["windows"],
            exhausted=stat["exhausted"],
            tested=stat["tested"],
            matches=stat["matches"],
            first_seen=len(first),
            inverse_first=sum(v for k, v in first.items() if k.startswith("-")),
            trials=trials,
        )
    return result
