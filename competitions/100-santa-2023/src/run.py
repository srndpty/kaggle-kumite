"""開発集合の短縮・保存・再採点。"""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from audit import ROOT, Problems
from protocol import (
    CANDIDATES,
    VERSION,
    assess_development,
    check_identity,
    check_portfolio,
    development,
    rescore,
    source_spec,
)
from santa import (
    Moves,
    Search,
    cancel_inverses,
    erase_loops,
    first_solved,
    read_submission,
    rewrite_windows,
    score,
    write_submission,
)

from kumite.contracts import ArtifactContract, CheckRecorder, JsonSchema, TableSchema
from kumite.experiments import ExperimentRecord
from kumite.provenance import code_version, peak_memory_mb
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    write_selection,
)
from kumite.runs import RunStore

STORE = RunStore(ROOT)
CSV = "submission.csv"
DETAIL = "detail.json"
RECEIPT = ROOT / "selection.json"
type Solution = dict[int, Moves]


def table(p: Problems) -> TableSchema:
    return TableSchema(
        columns=("id", "moves"),
        id_column="id",
        expected_ids=list(map(str, p.puzzles)),
        expected_rows=len(p.puzzles),
    )


def schema(p: Problems) -> ArtifactContract:
    return ArtifactContract(
        rules={CSV: table(p), DETAIL: JsonSchema(required_keys=("recipe", "origin", "search"))},
        roles={CSV: "oof"},
    )


def contract(plan: SelectionPlan, name: str) -> ExecutionContract:
    cfg: dict[str, Any] = dict(plan.configuration or {})
    return ExecutionContract(str(cfg["data_hash"]), dict(recipe=name, **cfg))


def spec(plan: SelectionPlan, name: str) -> SourceSpec:
    return replace(source_spec(plan), execution=contract(plan, name))


def checked(
    rec: CheckRecorder, p: Problems, plan: SelectionPlan, scope: str, raw: Solution
) -> None:
    cfg: dict[str, Any] = dict(plan.configuration or {})

    def ensure(ok: bool) -> None:
        if not ok:
            raise ValueError("不変条件違反")

    def replay() -> None:
        score(p.puzzles, p.legal, raw)

    def before() -> None:
        rescore(p, raw)

    for name, fn in [
        ("development_holdout_isolation", lambda: check_identity(p, plan, scope)),
        ("puzzle_identity_and_order", lambda: ensure(list(raw) == list(p.puzzles))),
        ("legal_moves_and_wildcard_limit", replay),
        (
            "non_increasing_move_count",
            lambda: ensure(all(len(raw[i]) <= len(seq) for i, seq in p.sample.items())),
        ),
        ("pre_postprocess", before),
    ]:
        rec.run(
            name,
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": str(cfg["data_hash"])},
            check=fn,
        )


def solve(
    p: Problems, name: str, parents: dict[str, Solution], base: str
) -> tuple[Solution, dict[str, Any]]:
    out: Solution = {}
    stats: dict[str, Search] = {}
    origin: dict[int, str] = {}
    for i, q in p.puzzles.items():
        ops = p.legal[q.kind]
        seq = p.sample[i]
        if name == "E01":
            seq = cancel_inverses(seq)
        elif name == "E02":
            seq = first_solved(q, seq, ops)
        elif name == "E03":
            seq = erase_loops(q.initial, seq, ops)
        elif name == "E04":
            seq, _ = rewrite_windows(
                q.initial, parents[base][i], ops, stats=stats.setdefault(q.kind, Search())
            )
        elif name == "E05":
            origin[i] = min(CANDIDATES[:-1], key=lambda k: len(parents[k][i]))
            seq = parents[origin[i]][i]
        elif name != CANDIDATES[0]:
            raise ValueError(name)
        out[i] = seq
    if name == "E05":
        check_portfolio(p, parents, out, origin)
    return out, dict(
        recipe=name, parent=base, origin=origin, search={k: asdict(v) for k, v in stats.items()}
    )


def execute(
    p: Problems, plan: SelectionPlan, name: str, attempt: str = "", extra: Any = None
) -> None:
    plan_for_parents = plan
    run_id = name if not attempt else f"{name}-{attempt}"
    if attempt or extra:
        plan = replace(
            plan,
            candidates=(run_id,),
            configuration={**dict(plan.configuration or {}), "diagnostic": name},
        )
    cfg: dict[str, Any] = dict(plan.configuration or {})
    source = spec(plan, name)
    if extra:
        source = replace(
            source, files=(*source.files, f"competitions/{ROOT.name}/src/reproduce.py")
        )
    assess = assess_development(p, plan)
    deps = CANDIDATES[:-1] if name == "E05" else CANDIDATES[1:4] if name == "E04" else ()
    refs = {f"{k}/{CSV}": STORE.record(k).artifacts[CSV] for k in deps}
    expected = {k: contract(plan_for_parents, k) for k in deps}
    with reserve_cv(STORE, run_id, source, refs, plan, dependency_contracts=expected) as (
        reservation,
        before,
    ):
        start = time.perf_counter()
        rec = before.recorder
        assert rec is not None
        parents = {}
        for k in deps:
            verify_cv_run(
                STORE, k, assess, artifact_contract=schema(p), require_level="semantic_reverified"
            )
            parents[k] = read_submission(STORE.artifact_path(k, CSV))
        base = min(deps, key=lambda k: sum(map(len, parents[k].values()))) if name == "E04" else ""
        checked(rec, p, plan, "development", parents[base] if base else p.sample)
        if extra:
            out, detail = extra(p)
        else:
            out, detail = solve(p, name, parents, base)
        folds, total = rescore(p, out)

        def write(path: Path) -> None:
            write_submission(path / CSV, out)
            (path / DETAIL).write_text(json.dumps(detail, sort_keys=True))

        record = ExperimentRecord(
            competition_id=ROOT.name[4:],
            run_id=run_id,
            metric="total_moves",
            greater_is_better=False,
            data_version="official-v1",
            data_hash=cfg["data_hash"],
            split_version=VERSION,
            split_hash=cfg["split_hash"],
            seed=cfg["seed"],
            hypothesis=cfg["recipes"].get(name, "上位解法の着眼点の単独追試"),
            changed_one_thing=name,
            model="permutation",
            params={"recipe": name, "base": base},
            fold_scores=folds,
            oof_score=total,
            runtime_sec=time.perf_counter() - start,
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(ROOT.parents[1]),
            inputs=refs,
        )
        publish_gated_cv(
            STORE,
            reservation,
            record,
            write,
            source=source,
            before_training=before,
            assess=assess,
            artifact_contract=schema(p),
        )
        print(run_id, total, folds, record.runtime_sec, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", choices=(*CANDIDATES, "all", "select"))
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    p, plan = development()
    if args.recipe == "select":
        selected = select_runs(STORE, plan, assess_development(p, plan))
        write_selection(RECEIPT, selected)
        print(selected.winner, selected.scores)
    elif args.recipe:
        for recipe in CANDIDATES if args.recipe == "all" else (args.recipe,):
            execute(p, plan, recipe, args.attempt)
    else:
        source_spec(plan).snapshot()
        assess_development(p, plan)
        print(rescore(p, p.sample))
