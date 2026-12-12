"""Compare two verified stage receipts without re-sealing previous CV runs."""

from pathlib import Path

from plan import TOLERANCE

from kumite.experiments import compare_runs
from kumite.quality_gates import AssessOOF, Selection, SelectionPlan, verify_selection
from kumite.runs import RunStore


def adopt_stage(
    store: RunStore,
    p4_plan: SelectionPlan,
    p4_receipt: Path,
    p6_plan: SelectionPlan,
    p6_receipt: Path,
    assess: AssessOOF,
) -> Selection:
    p4 = verify_selection(store, p4_plan, p4_receipt, assess)
    p6 = verify_selection(store, p6_plan, p6_receipt, assess)
    reference = store.record(p4.winner)
    if p4.plan.score_basis != "pooled" or p6.plan.score_basis != "pooled":
        raise ValueError("cross-stage adoption requires pooled OOF")
    scope = reference.params.get("evaluation_population")
    if not isinstance(scope, str) or not scope:
        raise ValueError("missing evaluation population")
    for run_id in p6.plan.candidates:
        challenger = store.record(run_id)
        compare_runs(reference, challenger)
        if challenger.params.get("evaluation_population") != scope:
            raise ValueError("different evaluation population")
        if not any(key.startswith(p4.winner + "/") for key in challenger.inputs):
            raise ValueError("P6 candidate is not anchored to the verified P4 winner")
    margin = p6.scores[p6.winner] - p4.scores[p4.winner]
    return p6 if margin > TOLERANCE else p4
