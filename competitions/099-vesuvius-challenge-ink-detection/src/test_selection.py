"""099 の選定境界を共通の選定入口で確認する。"""

from dataclasses import replace
from math import inf, nextafter

import pytest

from kumite import quality_gates
from kumite.experiments import ExperimentRecord
from kumite.quality_gates import SelectionPlan, select_runs, selection_plan_hash
from kumite.runs import RunStore


@pytest.mark.parametrize(
    ("scores", "order", "winner"),
    [
        ({"A": 0.0, "B": 0.002}, ("A", "B"), "A"),
        ({"A": 0.0, "B": nextafter(0.002, inf)}, ("A", "B"), "B"),
        ({"A": 0.002, "B": 0.002}, ("A", "B"), "A"),
        ({"A": 0.002, "B": 0.002}, ("B", "A"), "B"),
        ({"A": 0.0009, "B": 0.0019, "C": 0.003}, ("A", "B", "C"), "B"),
    ],
)
def test_first_eligible_candidate_uses_unrounded_mean_fold(
    tmp_path, monkeypatch, scores, order, winner
):
    plan = SelectionPlan(order, 0.002, configuration={"seed": 42}, score_basis="mean_fold")

    def verified(store, run_id, assess):
        fold_score = scores[run_id]
        record = ExperimentRecord(
            competition_id="099",
            run_id=run_id,
            metric="F0.5",
            greater_is_better=True,
            data_version="official-v1",
            data_hash="data",
            split_version="fragment-v1",
            split_hash="split",
            seed=42,
            hypothesis="fake",
            changed_one_thing="fake",
            model="fake",
            fold_scores=[fold_score, fold_score],
            oof_score=1 - fold_score,
            late_score=1 - fold_score,
            code_version="test",
            artifacts={"cv_evidence.json": run_id},
        )
        return record, ([fold_score, fold_score], 1 - fold_score), selection_plan_hash(plan), None

    monkeypatch.setattr(quality_gates, "_verify_cv_run", verified)
    assert select_runs(RunStore(tmp_path), plan, lambda *_: ([], 0.0)).winner == winner
    reordered = replace(plan, candidates=tuple(reversed(order)))
    with pytest.raises(ValueError, match="学習前の登録"):
        select_runs(RunStore(tmp_path), reordered, lambda *_: ([], 0.0))
