"""P6 の学習予約前に検証する選定連鎖と親 CV の契約。"""

from pathlib import Path

from experiment import COMP, DATA, STORE, CVData, load_plan, recipe_for, source_for
from fragments import cv_sources
from review_chain import verify_chain

from kumite.quality_gates import ExecutionContract, SelectionPlan


def prepare_dependencies(
    plan_path: Path,
    plan: SelectionPlan,
    run_id: str,
) -> tuple[CVData | None, dict[str, str], dict[str, ExecutionContract]]:
    config = plan.configuration or {}
    is_p6 = (
        plan_path.stem.startswith("p6")
        or bool({"control_recipe", "p4_selection_sha256"} & config.keys())
        or any(candidate.split("-", 1)[0] == "E04" for candidate in plan.candidates)
        or "p6" in run_id.split("-")[1:]
    )
    if not is_p6:
        return None, {}, {}
    if run_id not in plan.candidates:
        raise ValueError("P6 の run ID が学習前の選定計画にありません")
    p4_plan = COMP / "p4-plan.json"
    p4_receipt = COMP / "outputs/p4-selection.json"
    data = CVData(cv_sources(DATA, 0))
    winner, _ = verify_chain(data, p4_plan, p4_receipt, plan_path, store=STORE)
    control, challenger = plan.candidates
    parents = {winner.winner: (p4_plan, load_plan(p4_plan))}
    if run_id == challenger:
        parents[control] = (plan_path, plan)
    inputs: dict[str, str] = {}
    contracts: dict[str, ExecutionContract] = {}
    for parent, (parent_path, parent_plan) in parents.items():
        expected = source_for(recipe_for(parent, parent_plan), parent_path).execution
        if expected is None:
            raise ValueError(f"{parent}: 期待する CV 実行契約がありません")
        inputs.update(STORE.input_hashes(parent, "cv_evidence.json"))
        contracts[parent] = expected
    return data, inputs, contracts
