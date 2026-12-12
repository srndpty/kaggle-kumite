import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from stages import adopt_stage

from kumite.contracts import ArraySchema, ArtifactContract
from kumite.experiments import ExperimentRecord
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore


def assess(artifact: Callable[[str], Path], _record: ExperimentRecord) -> tuple[list[float], float]:
    scores = np.load(artifact("oof.npy"), allow_pickle=False)
    value = float(scores[0])
    return [value], value


def setup_store(root: Path) -> RunStore:
    (root / "quality-gates.toml").write_text(
        'version = 3\n[v3]\ntask_family = "tabular"\n'
        "uses_external_assets = false\nuses_pretrained_model = false\nuses_derived_cache = false\n"
        "has_postprocessing = false\nhas_dual_execution_path = false\nuses_holdout = false\n"
        'external_evaluation = "kaggle_late"\n',
        encoding="utf-8",
    )
    return RunStore(root)


def publish(
    store: RunStore,
    run: str,
    plan: SelectionPlan,
    score: float,
    *,
    parent: str | None = None,
    population: str = "same",
    split_hash: str = "a" * 64,
) -> None:
    execution = ExecutionContract("b" * 64, {"recipe": run})
    source = SourceSpec(
        store.competition_dir, ("quality-gates.toml",), {"recipe": run}, execution=execution
    )
    inputs = {}
    dependencies = {}
    if parent is not None:
        inputs[f"{parent}/oof.npy"] = store.record(parent).artifacts["oof.npy"]
        dependencies[parent] = ExecutionContract("b" * 64, {"recipe": parent})
    record = ExperimentRecord(
        competition_id="075-fixture",
        run_id=run,
        metric="fixture",
        greater_is_better=True,
        data_version="fixture",
        data_hash=execution.data_hash,
        split_version="v1",
        split_hash=split_hash,
        seed=75,
        hypothesis="fixture",
        changed_one_thing="fixture",
        model="fixture",
        params={"evaluation_population": population},
        fold_scores=[score],
        oof_score=score,
        code_version="fixture",
        inputs=inputs,
    )

    def write(path: Path) -> None:
        np.save(path / "oof.npy", np.array([score], dtype=np.float64))

    with reserve_cv(store, run, source, inputs, plan, dependency_contracts=dependencies) as (
        reservation,
        start,
    ):
        publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=ArtifactContract(rules={"oof.npy": ArraySchema((1,), "float64")}),
        )


def test_existing_p4_run_cannot_join_a_different_p6_plan(tmp_path: Path) -> None:
    store = setup_store(tmp_path)
    p4 = SelectionPlan(("E00",), configuration={"stage": "P4"})
    p6_mixed = SelectionPlan(("E00", "E04"), configuration={"stage": "P6"})
    publish(store, "E00", p4, 0.4)
    p4_path = tmp_path / "p4.json"
    write_selection(p4_path, select_runs(store, p4, assess))
    verified = verify_selection(store, p4, p4_path, assess)
    assert verified.winner == "E00"
    assert verified.verified_receipt is not None
    publish(store, "E04", p6_mixed, 0.5, parent="E00")
    with pytest.raises(ValueError, match=r"選定計画.*E00"):
        select_runs(store, p6_mixed, assess)
    with pytest.raises(ValueError, match=r"選定計画.*E00"):
        verify_selection(store, p6_mixed, p4_path, assess)


@pytest.mark.parametrize(
    ("scenario", "p6_value", "expected"),
    [
        ("win", 0.402, "E04"),
        ("loss", 0.39, "E00"),
        ("tie", 0.4005, "E00"),
        ("different_population", 0.45, None),
        ("different_split", 0.45, None),
        ("missing_dependency", 0.45, None),
        ("receipt_tamper", 0.45, None),
    ],
)
def test_verified_stage_adoption(
    tmp_path: Path, scenario: str, p6_value: float, expected: str | None
) -> None:
    store = setup_store(tmp_path)
    p4 = SelectionPlan(("E00",), configuration={"stage": "P4"})
    p6 = SelectionPlan(("E04", "E05"), configuration={"stage": "P6"})
    publish(store, "E00", p4, 0.4)
    pop = "other" if scenario == "different_population" else "same"
    split = "c" * 64 if scenario == "different_split" else "a" * 64
    parent = None if scenario == "missing_dependency" else "E00"
    publish(store, "E04", p6, p6_value, parent=parent, population=pop, split_hash=split)
    publish(store, "E05", p6, p6_value - 0.01, parent=parent, population=pop, split_hash=split)
    paths = [tmp_path / "p4.json", tmp_path / "p6.json"]
    for path, plan in zip(paths, (p4, p6), strict=True):
        write_selection(path, select_runs(store, plan, assess))
    if scenario == "receipt_tamper":
        receipt = json.loads(paths[1].read_text(encoding="utf-8"))
        assert receipt["winner"] == "E04"
        receipt["winner"] = "E05"
        paths[1].write_text(json.dumps(receipt), encoding="utf-8")
    if expected is None:
        with pytest.raises(ValueError):
            adopt_stage(store, p4, paths[0], p6, paths[1], assess)
    else:
        chosen = adopt_stage(store, p4, paths[0], p6, paths[1], assess)
        assert chosen.winner == expected and chosen.verified_receipt is not None
