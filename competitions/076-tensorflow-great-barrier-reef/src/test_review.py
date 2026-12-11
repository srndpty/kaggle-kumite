from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import analyze_reef
import pytest
import torch
from export_reef import SAMPLE_DIGESTS, check_export_binding, checked_sample_inputs
from reef_model import Recipe, check_raw_rpn

from kumite.contracts import AnalysisManifest, write_analysis_bundle
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256


def record() -> ExperimentRecord:
    return ExperimentRecord(
        competition_id="076",
        run_id="E00",
        metric="f2",
        greater_is_better=True,
        data_version="fixture",
        data_hash="data",
        split_version="v1",
        split_hash="split",
        seed=42,
        hypothesis="fixture",
        changed_one_thing="none",
        model="fixture",
        params={"recipe": asdict(Recipe())},
        inputs={},
        fold_scores=[0.2],
        oof_score=0.2,
        runtime_sec=0.0,
        code_version="fixture",
    )


def test_export_rejects_a_different_selection_with_the_same_winner(tmp_path: Path) -> None:
    receipt = tmp_path / "current.json"
    saved = tmp_path / "exported.json"
    receipt.write_text('{"winner":"E00","scores":{"E00":0.2,"E01":0.1}}')
    saved.write_bytes(receipt.read_bytes())
    winner = record()
    inputs = {"cv:E00/oof.json": "digest"}
    exported = replace(winner, inputs=inputs)
    check_export_binding(receipt, saved, exported, winner, inputs, Recipe())
    saved.write_text('{"winner":"E00","scores":{"E00":0.2,"E01":0.15}}')
    with pytest.raises(ValueError, match="selection receipt"):
        check_export_binding(receipt, saved, exported, winner, inputs, Recipe())


@pytest.mark.parametrize("name", SAMPLE_DIGESTS)
def test_sample_inputs_reject_changed_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    for item in SAMPLE_DIGESTS:
        (tmp_path / item).write_bytes(b"original")
    monkeypatch.setattr(
        "export_reef.SAMPLE_DIGESTS",
        dict.fromkeys(SAMPLE_DIGESTS, sha256(b"original").hexdigest()),
    )
    assert checked_sample_inputs(tmp_path)[name] == b"original"
    (tmp_path / name).write_bytes(b"modified")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        checked_sample_inputs(tmp_path)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_rpn_rejects_nonfinite_values(value: float) -> None:
    head = torch.nn.Identity()
    finite = [torch.zeros(1)]
    check_raw_rpn(head, (), (finite, finite))
    with pytest.raises(ValueError, match="objectness"):
        check_raw_rpn(head, (), ([torch.tensor([value])], finite))
    with pytest.raises(ValueError, match="box deltas"):
        check_raw_rpn(head, (), (finite, [torch.tensor([value])]))


@pytest.mark.parametrize("mutation", [None, "results", "inputs", "parameters"])
def test_analysis_verification_recomputes_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str | None
) -> None:
    artifact = tmp_path / "oof.json"
    artifact.write_text("[]")
    digest = file_sha256(artifact)
    code = tmp_path / "source.py"
    code.write_text("# fixture")
    expected = AnalysisManifest(
        "fixture",
        "076",
        {"E00": {"oof.json": digest}},
        {"source.py": file_sha256(code)},
        {"threshold": 0.5},
        {"f2": 0.2},
    )

    class FixtureStore:
        def record(self, _run_id: str) -> ExperimentRecord:
            return replace(record(), artifacts={"oof.json": digest})

        def artifact_path(self, _run_id: str, _name: str) -> Path:
            return artifact

    monkeypatch.setattr(analyze_reef, "RunStore", lambda _: FixtureStore())
    wrong = {
        "results": replace(expected, results={"f2": 0.3}),
        "inputs": replace(expected, input_runs={"E00": {"oof.json": "0" * 64}}),
        "parameters": replace(expected, parameters={"threshold": 0.6}),
    }
    path = tmp_path / "manifest.json"
    write_analysis_bundle(path, expected if mutation is None else wrong[mutation])
    before = path.read_bytes()
    if mutation is None:
        analyze_reef.verify_manifest(path, expected, tmp_path)
    else:
        with pytest.raises(ValueError):
            analyze_reef.verify_manifest(path, expected, tmp_path)
    assert path.read_bytes() == before
