"""#100 の原本・旧基準・公式サンプルと、調整対象の固定。"""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from santa import Moves, Permutations, Puzzle, load_puzzles, read_submission, score

from kumite.contracts import canonical_sha256
from kumite.provenance import file_sha256, files_sha256
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("cube", "globe", "wreath")
SEED = 42
FILES = ("puzzles.csv", "puzzle_info.csv", "sample_submission.csv")


@dataclass(frozen=True)
class Problems:
    puzzles: dict[int, Puzzle]
    legal: dict[str, Permutations]
    sample: dict[int, Moves]

    def subset(self, ids: tuple[int, ...]) -> "Problems":
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("空または重複した問題集合")
        rows = {i: self.puzzles[i] for i in ids}
        return Problems(
            rows,
            {p.kind: self.legal[p.kind] for p in rows.values()},
            {i: self.sample[i] for i in ids},
        )

    def family(self, i: int) -> str:
        return self.puzzles[i].kind.split("_", 1)[0]


def identity(p: Problems) -> str:
    return canonical_sha256(
        {
            "rows": [
                [i, q.kind, q.initial.hex(), q.target.hex(), q.wildcards]
                for i, q in p.puzzles.items()
            ],
            "moves": {
                kind: {
                    name: sha256(perm.astype("<i8", copy=False).tobytes()).hexdigest()
                    for name, perm in ops.items()
                }
                for kind, ops in p.legal.items()
            },
            "sample": [
                [i, sha256(".".join(seq).encode()).hexdigest(), len(seq)]
                for i, seq in p.sample.items()
            ],
        }
    )


def coverage(b: int) -> dict[str, object]:
    counts = [b**n for n in range(4)]
    return dict(
        branches=b,
        theory=counts,
        reachable=[min(x, max(0, 1000 - sum(counts[:n]))) for n, x in enumerate(counts)],
    )


def boundaries(p: Problems) -> dict[str, Any]:
    dev, held = split(p)
    return dict(
        development=identity(p.subset(dev)),
        holdout=identity(p.subset(held)),
        full=identity(p),
        budget={k: coverage(len(v)) for k, v in p.legal.items()},
    )


def split(problems: Problems) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """各大分類を初期手数・ID順の約5問ずつに分け、各区間から1問を隔離。"""
    rng = np.random.default_rng(SEED)
    held: set[int] = set()
    for family in FAMILIES:
        ids = sorted(
            (i for i in problems.puzzles if problems.family(i) == family),
            key=lambda i: (len(problems.sample[i]), i),
        )
        for block in np.array_split(ids, round(len(ids) / 5)):
            held.add(int(rng.choice(block)))
    return tuple(i for i in problems.puzzles if i not in held), tuple(
        i for i in problems.puzzles if i in held
    )


def describe(problems: Problems, ids: tuple[int, ...]) -> dict[str, Any]:
    result = {}
    for group in ("all", *FAMILIES):
        selected = [i for i in ids if group == "all" or problems.family(i) == group]
        lengths = [len(problems.sample[i]) for i in selected]
        wild = [problems.puzzles[i].wildcards for i in selected]
        states = [len(problems.puzzles[i].initial) // 2 for i in selected]
        result[group] = dict(
            n=len(selected),
            initial_moves=sum(lengths),
            wildcard_positive=sum(v > 0 for v in wild),
            moves_min_median_max=[min(lengths), float(np.median(lengths)), max(lengths)],
            state_range=[min(states), max(states)],
            wildcard_range=[min(wild), max(wild)],
        )
    return result


def inputs(*, verify_legacy: bool = False) -> tuple[Problems, dict[str, Any]]:
    data = ROOT / "data"
    hashes = {name: file_sha256(data / name) for name in FILES}
    digest = files_sha256(data / name for name in FILES)
    evidence = ROOT / "p0-submissions.json"
    info = json.loads(evidence.read_text())
    sample = hashes[FILES[-1]]
    if (
        info["local_csv_sha256"] != sample
        or [s["ref"] for s in info["submissions"]] != [60529634, 58879679]
        or any(
            s["status"] != "ERROR" or s["total_bytes"] != (data / FILES[-1]).stat().st_size
            for s in info["submissions"]
        )
    ):
        raise ValueError("P0 提出記録が不一致")
    store = RunStore(ROOT)
    for run in ("E00", "E00-r2"):
        record = store.record(run)
        if record.data_hash != digest or record.artifacts["submission.csv"] != sample:
            raise ValueError(f"{run} の旧基準が不一致")
        if verify_legacy:
            store.artifact_path(run, "submission.csv")
    p = Problems(*load_puzzles(data), read_submission(data / FILES[-1]))
    if list(p.puzzles) != list(range(398)) or score(p.puzzles, p.legal, p.sample) != 1220590:
        raise ValueError("公式基準の再現失敗")
    dev, held = split(p)
    rows = [
        [i, v.kind, len(p.sample[i]), v.wildcards, "holdout" if i in held else "dev"]
        for i, v in p.puzzles.items()
    ]
    if len(held) != 80 or len(dev) != 318 or set(dev) & set(held):
        raise ValueError("分割異常")
    return p, dict(
        files=hashes,
        data_hash=digest,
        p0_sha256=file_sha256(evidence),
        kinds=len(p.legal),
        seed=SEED,
        split_hash=canonical_sha256(rows),
        holdout_ids=list(held),
        full=describe(p, tuple(p.puzzles)),
        development=describe(p, dev),
        holdout=describe(p, held),
    )


def seal(name: str, payload: dict[str, Any]) -> None:
    path = ROOT / name
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"{name} が保存記録と不一致")
        return
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


if __name__ == "__main__":
    full, audit = inputs(verify_legacy=True)
    seal("boundaries.json", boundaries(full))
    seal("audit.json", audit)
    for key in ("full", "development", "holdout"):
        print(key, audit[key]["all"])
