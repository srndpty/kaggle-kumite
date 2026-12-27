"""短縮前の入力固定と、保存された操作列の再採点契約。"""

import json
from collections.abc import Mapping
from typing import Any

from audit import FAMILIES, ROOT, SEED, Problems, boundaries, identity, inputs, seal, split
from santa import Moves, read_submission, score

from kumite.contracts import parse_gate_policy_bytes
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import Artifact, AssessOOF, Scores, SelectionPlan, SourceSpec

CANDIDATES = ("E00-r3", "E01", "E02", "E03", "E04", "E05")
VERSION = "family-length-v1"


def plan_for(audit: dict[str, Any]) -> SelectionPlan:
    return SelectionPlan(
        CANDIDATES,
        tolerance=0.0,
        configuration={
            "metric": "total_moves",
            "greater_is_better": False,
            "seed": SEED,
            "split_version": VERSION,
            "split_hash": audit["split_hash"],
            "data_hash": audit["data_hash"],
            "audit_sha256": file_sha256(ROOT / "audit.json"),
            "boundaries_sha256": file_sha256(ROOT / "boundaries.json"),
            "diagnostics": [
                "type_depth_first_move_budget_hits_savings",
                "unique_min_leave_one_out_family_origins",
                "median_improved_without_longest_top5",
            ],
            "gate_sha256": file_sha256(ROOT / "quality-gates.toml"),
            "family_order": list(FAMILIES),
            "selection_scope": "development",
            "recipes": {
                "E00-r3": "official_sample",
                "E01": "cancel_inverses",
                "E02": "first_solved",
                "E03": "erase_loops",
                "E04": "rewrite_windows",
                "E05": "shortest_per_puzzle",
            },
            "E04": {
                "parent_priority": list(CANDIDATES[1:4]),
                "criterion": "minimum_development_moves",
                "max_windows": 100,
                "max_candidates": 1000,
                "window": 4,
                "replacement_lengths": [0, 1, 2, 3],
                "order": "lexicographic_per_length",
            },
            "E05": {
                "parents": list(CANDIDATES[:-1]),
                "tie": "parent_order",
                "require_all_valid": True,
            },
            "export": {
                "frozen_development_choice": True,
                "first_holdout_evaluation": True,
                "full_count": 398,
            },
        },
    )


def source_spec(plan: SelectionPlan) -> SourceSpec:
    shared = (
        "__init__",
        "checks",
        "contracts",
        "crossfit",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
    )
    local = (
        "src/run.py",
        "src/santa.py",
        "src/protocol.py",
        "src/audit.py",
        "quality-gates.toml",
        "p0-submissions.json",
        "audit.json",
        "boundaries.json",
        "selection-plan.json",
    )
    return SourceSpec(
        ROOT.parents[1],
        (
            "uv.lock",
            *(f"src/kumite/{m}.py" for m in shared),
            *(f"competitions/{ROOT.name}/{p}" for p in local),
        ),
        dict(plan.configuration or {}),
        import_roots=("src", f"competitions/{ROOT.name}/src"),
    )


def development() -> tuple[Problems, SelectionPlan]:
    for name in ("audit.json", "selection-plan.json", "boundaries.json"):
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)
    full, audit = inputs()
    seal("boundaries.json", boundaries(full))
    seal("audit.json", audit)
    policy = parse_gate_policy_bytes((ROOT / "quality-gates.toml").read_bytes())
    if (
        policy.version != 3
        or not policy.uses_holdout
        or policy.external_evaluation != "unavailable"
    ):
        raise ValueError("隔離評価契約が不正")
    plan = plan_for(audit)
    seal(
        "selection-plan.json",
        dict(
            candidates=list(plan.candidates),
            tolerance=plan.tolerance,
            configuration=plan.configuration,
        ),
    )
    dev, _ = split(full)
    return full.subset(dev), plan


def rescore(problems: Problems, solutions: dict[int, Moves]) -> Scores:
    total = score(problems.puzzles, problems.legal, solutions)
    counts: dict[str, int] = {name: 0 for name in FAMILIES}
    for i, moves in solutions.items():
        if len(moves) > len(problems.sample[i]):
            raise ValueError(f"初期解より長い: {i}")
        counts[problems.family(i)] += len(moves)
    return [float(counts[k]) for k in FAMILIES], float(total)


def check_identity(problems: Problems, plan: SelectionPlan, scope: str) -> None:
    path = ROOT / "boundaries.json"
    if (
        file_sha256(path) != dict(plan.configuration or {}).get("boundaries_sha256")
        or identity(problems) != json.loads(path.read_text())[scope]
    ):
        raise ValueError("問題内容が原本と不一致")


def assess_development(problems: Problems, plan: SelectionPlan) -> AssessOOF:
    cfg = dict(plan.configuration or {})
    audit = json.loads((ROOT / "audit.json").read_text())
    held = set(audit["holdout_ids"])
    expected = [i for i in range(audit["full"]["all"]["n"]) if i not in held]
    if (
        cfg.get("audit_sha256") != file_sha256(ROOT / "audit.json")
        or list(problems.puzzles) != expected
    ):
        raise ValueError("開発集合に隔離問題が混入、または監査不一致")

    check_identity(problems, plan, "development")

    def assess(artifact: Artifact, record: ExperimentRecord) -> Scores:
        check_identity(problems, plan, "development")
        if (
            record.data_hash != cfg["data_hash"]
            or record.split_hash != cfg["split_hash"]
            or record.split_version != VERSION
            or record.metric != "total_moves"
            or record.greater_is_better
        ):
            raise ValueError("入力・分割・指標が不一致")
        return rescore(problems, read_submission(artifact("submission.csv")))

    return assess


def check_portfolio(
    problems: Problems,
    parents: Mapping[str, dict[int, Moves]],
    chosen: dict[int, Moves],
    origin: dict[int, str],
) -> None:
    """E05 の採用元・同点規則と最短性を検査。親ファイルの照合は読み込み時にも行う。"""
    names = CANDIDATES[:-1]
    if set(parents) != set(names) or set(origin) != set(problems.puzzles):
        raise ValueError("候補または採用元の過不足")
    for name in names:
        rescore(problems, parents[name])
    rescore(problems, chosen)
    for i in problems.puzzles:
        best = min(names, key=lambda name: len(parents[name][i]))
        if origin[i] != best or chosen[i] != parents[best][i]:
            raise ValueError(f"最短解または採用元が不正: {i}")
