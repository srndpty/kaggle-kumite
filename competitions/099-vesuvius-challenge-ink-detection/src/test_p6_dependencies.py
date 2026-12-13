"""README の学習入口における P6 予約前検査。"""

import json
from hashlib import sha256
from types import SimpleNamespace

import experiment
import p6_dependencies
import pytest
import review_chain

from kumite.quality_gates import ExecutionContract


@pytest.fixture
def p6_entry(tmp_path, monkeypatch):
    plan4 = tmp_path / "p4-plan.json"
    plan6 = tmp_path / "p6-plan.json"
    receipt = tmp_path / "outputs/p4-selection.json"
    receipt.parent.mkdir()
    receipt.write_bytes(b"approved p4")
    common = {
        "steps": 384,
        "batch_size": 8,
        "learning_rate": 0.001,
        "seed": 42,
        "split_version": "fragment-v1",
        "score_basis": "mean_fold",
        "tolerance": 0.002,
    }
    plan4.write_text(json.dumps({**common, "candidates": ["E01"]}))
    config = {
        **common,
        "candidates": ["E01-p6", "E04-p6"],
        "control_recipe": "E01",
        "p4_selection_sha256": sha256(receipt.read_bytes()).hexdigest(),
    }
    plan6.write_text(json.dumps(config))
    monkeypatch.setattr(p6_dependencies, "COMP", tmp_path)
    monkeypatch.setattr(p6_dependencies, "cv_sources", lambda *_: ())
    monkeypatch.setattr(p6_dependencies, "CVData", lambda *_: SimpleNamespace(assess=None))
    monkeypatch.setattr(review_chain, "verify_selection", lambda *_: SimpleNamespace(winner="E01"))
    return plan6, receipt, config


@pytest.mark.parametrize("issue", ["missing", "changed", "wrong_control"])
def test_invalid_p4_chain_never_reaches_cv_reservation(p6_entry, monkeypatch, issue):
    plan, receipt, config = p6_entry
    if issue == "missing":
        receipt.unlink()
    elif issue == "changed":
        receipt.write_bytes(b"unexpected")
    else:
        config["control_recipe"] = "E02"
        plan.write_text(json.dumps(config))
    monkeypatch.setattr(experiment, "reserve_cv", lambda *_a, **_kw: pytest.fail("CV を予約した"))
    with pytest.raises((ValueError, FileNotFoundError)):
        experiment.run_cv(plan, "E04-p6")


@pytest.mark.parametrize(
    ("run_id", "parents"), [("E01-p6", {"E01"}), ("E04-p6", {"E01", "E01-p6"})]
)
def test_cv_reservation_receives_expected_contracts(p6_entry, monkeypatch, run_id, parents):
    plan, _, _ = p6_entry
    expected = ExecutionContract("0" * 64, {"depth": 9, "flip": False})
    source = SimpleNamespace(execution=expected)
    monkeypatch.setattr(p6_dependencies, "source_for", lambda *_: source)
    monkeypatch.setattr(experiment, "source_for", lambda *_: source)
    monkeypatch.setattr(
        type(experiment.STORE),
        "input_hashes",
        lambda _, parent, name: {f"{parent}/{name}": "f" * 64},
    )

    class ObservedReservation(Exception):
        pass

    def reserve(_store, actual_run, _source, inputs, _plan, *, dependency_contracts):
        assert actual_run == run_id
        assert inputs == {f"{parent}/cv_evidence.json": "f" * 64 for parent in parents}
        assert dependency_contracts == dict.fromkeys(parents, expected)
        raise ObservedReservation

    monkeypatch.setattr(experiment, "reserve_cv", reserve)
    with pytest.raises(ObservedReservation):
        experiment.run_cv(plan, run_id)
