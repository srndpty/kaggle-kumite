import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from analysis075 import Event, paired_bootstrap
from export075 import compare_submission, replay_parity_inputs, write_submission
from metric import NO_FINDING, annotation_truth
from prepare import SOURCE
from review_gates import audit_holdout, verify_analysis, write_analysis
from runtime import EXECUTION_FILES, Prediction
from test_stages import assess, publish, setup_store

from kumite.contracts import (
    AnalysisInputContract,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    ReconcilerContract,
    TableSchema,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_export,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore


def captured_tree(path: Path) -> dict[str, str]:
    return {
        file.relative_to(path).as_posix(): file_sha256(file)
        for file in path.rglob("*")
        if file.is_file()
    }


def fixture_prediction() -> dict[str, Prediction]:
    return {"image": {"width": 20, "height": 20, "candidates": [(14, 0.8, NO_FINDING)]}}


def fixture_reconcile(directory: Path) -> Mapping[str, object]:
    compare_submission(directory / "submission.csv", fixture_prediction(), ("image",))
    return {"score": 1.0}


def test_actual_analysis_modes_use_independent_contract_and_keep_bytes(tmp_path: Path) -> None:
    cv = setup_store(tmp_path)
    plan = SelectionPlan(("E00", "E01"), configuration={"phase": "P4"})
    for run in plan.candidates:
        publish(cv, run, plan, 0.5)
    code = tmp_path / "aggregate.py"
    code.write_text("# identical results for both input runs\n", encoding="utf-8")

    def resolve(run: str) -> AnalysisInputContract:
        return {
            "analysis_id": "p7",
            "competition_id": "075",
            "input_runs": {
                run: {"oof.npy": cv.record(run).artifacts["oof.npy"]},
            },
            "code_files": {"aggregate.py": file_sha256(code)},
            "parameters": {},
            "external_outputs": {},
        }

    result = {"same": 0.5}
    original = resolve("E00")
    filename = tmp_path / "analysis.json"
    write_analysis(filename, original, lambda: result)
    protected = captured_tree(tmp_path)
    report = verify_analysis(filename, original, cv, tmp_path, lambda: result)
    assert report.level == "analysis_reproduced"
    assert captured_tree(tmp_path) == protected
    with pytest.raises(ValueError, match="入力契約"):
        verify_analysis(filename, resolve("E01"), cv, tmp_path, lambda: result)
    assert captured_tree(tmp_path) == protected
    with pytest.raises(FileExistsError):
        write_analysis(filename, original, lambda: result)


def test_actual_export_entry_checks_receipt_before_reconciler_and_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "selected").mkdir()
    (tmp_path / "other").mkdir()
    cv = setup_store(tmp_path / "selected")
    other = setup_store(tmp_path / "other")
    plan = SelectionPlan(("E00",), configuration={"scope": "final"})
    different = SelectionPlan(("E00",), configuration={"scope": "unrelated"})
    publish(cv, "E00", plan, 0.5)
    publish(other, "E00", different, 0.5)
    paths = [tmp_path / "p4.json", tmp_path / "other.json"]
    write_selection(paths[0], select_runs(cv, plan, assess))
    write_selection(paths[1], select_runs(other, different, assess))
    expected = fixture_prediction()
    source = SourceSpec(
        cv.competition_dir,
        ("quality-gates.toml",),
        {"recipe": "E00"},
        execution=ExecutionContract("b" * 64, {"recipe": "E00"}),
    )
    from dataclasses import replace

    fixture_source = replace(
        SOURCE,
        files=(
            *EXECUTION_FILES,
            "src/export075.py",
            "src/review_gates.py",
            "src/analysis075.py",
            "src/test_phase_d.py",
            "src/test_stages.py",
        ),
    )
    contract = ArtifactContract(
        rules={
            "submission.csv": TableSchema(
                ("image_id", "PredictionString"), id_column="image_id", expected_ids=("image",)
            ),
            "holdout-evidence.json": JsonSchema(required_keys=("score",)),
        },
        roles={"submission.csv": "submission", "holdout-evidence.json": "holdout_evidence"},
    )
    reconciler = ReconcilerContract("075_test_semantic_csv", fixture_source, fixture_reconcile)
    reconcilers = {"holdout-evidence.json": reconciler}
    events: list[str] = []
    invoke = ReconcilerContract.__call__

    def observed(self: ReconcilerContract, directory: Path) -> Mapping[str, object]:
        if self is reconciler:
            events.append("reconcile")
        return invoke(self, directory)

    monkeypatch.setattr(ReconcilerContract, "__call__", observed)

    def emit(path: Path, _winner: object, confidence: float) -> None:
        write_submission(path / "submission.csv", [("image", f"14 {confidence} 0 0 1 1")])
        (path / "holdout-evidence.json").write_text(json.dumps({"score": 1.0}), encoding="utf-8")

    def commit(run: str, confidence: float) -> None:
        publish_export(
            cv,
            run,
            plan=plan,
            receipt=paths[0],
            assess=assess,
            source=source,
            write=lambda path, winner: emit(path, winner, confidence),
            required_outputs=tuple(contract.rules),
            validate_outputs=lambda path: compare_submission(
                path / "submission.csv", expected, ("image",)
            ),
            artifact_contract=contract,
            reconcilers=reconcilers,
        )

    commit("final", 0.8)
    with pytest.raises(ValueError, match="predictions differ"):
        commit("wrong-csv", 0.6)
    exports = RunStore(cv.competition_dir / "outputs" / "exports")
    events.clear()
    protected = captured_tree(tmp_path)

    def score() -> float:
        events.append("score")
        return 1.0

    assert (
        audit_holdout(cv, exports, "final", plan, paths[0], assess, contract, reconcilers, score)
        == 1.0
    )
    assert events == ["reconcile", "score"]
    events.clear()
    with pytest.raises(ValueError):
        audit_holdout(
            other, exports, "final", different, paths[1], assess, contract, reconcilers, score
        )
    assert events == []
    assert captured_tree(tmp_path) == protected
    # Only the synthetic published fixture is altered. The swapped receipt is a
    # complete receipt issued by the public APIs, with the same winner.
    path = exports.runs_dir / "final"
    evidence, selection, log = (
        path / "export_evidence.json",
        path / "selection.json",
        exports.log_path,
    )
    original = {filename: filename.read_bytes() for filename in (evidence, selection, log)}
    try:
        other_bytes = paths[1].read_bytes()
        assert (
            json.loads(other_bytes)["winner"] == json.loads(original[selection])["winner"] == "E00"
        )
        selection.write_bytes(other_bytes)
        evidence_doc = json.loads(original[evidence])
        log_doc = json.loads(original[log])
        selection_hash = hashlib.sha256(other_bytes).hexdigest()
        evidence_doc["artifacts"]["selection.json"] = selection_hash
        log_doc["artifacts"]["selection.json"] = selection_hash
        evidence.write_text(json.dumps(evidence_doc), encoding="utf-8")
        log_doc["artifacts"]["export_evidence.json"] = file_sha256(evidence)
        log.write_text(json.dumps(log_doc) + "\n", encoding="utf-8")
        variant = captured_tree(tmp_path)
        with pytest.raises(ValueError, match="封印済み選定記録"):
            audit_holdout(
                cv, exports, "final", plan, paths[0], assess, contract, reconcilers, score
            )
        assert events == []
        assert captured_tree(tmp_path) == variant
    finally:
        for filename, content in original.items():
            filename.write_bytes(content)
    assert captured_tree(tmp_path) == protected


def test_bootstrap_rejects_draws_with_missing_classes() -> None:
    rows = [
        {
            "image_id": str(label),
            "class_id": str(label),
            "rad_id": "r",
            "x_min": "0",
            "x_max": "5",
            "y_min": "0",
            "y_max": "5",
        }
        for label in range(15)
    ]
    truth = annotation_truth(rows)
    events = {label: [Event(str(label), True, False, 0)] for label in range(15)}
    same_group = {str(label): "one" for label in range(15)}
    assert paired_bootstrap(events, events, truth, same_group, draws=3)["quantiles"] == [0, 0, 0]
    with pytest.raises(ValueError, match="complete-class"):
        paired_bootstrap(
            events,
            events,
            truth,
            {str(label): str(label) for label in range(15)},
            draws=2,
            maximum=1,
        )


def test_roi_capture_preserves_overlaps_and_rejects_nonfinite_decoded_boxes() -> None:
    import torch
    from detector import capture_roi_before_nms
    from torch import nn
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.roi_heads import RoIHeads

    class Backbone(nn.Sequential):
        out_channels = 4

    model = FasterRCNN(Backbone(nn.Conv2d(3, 4, 1)), num_classes=15, min_size=32, max_size=32)
    capture_roi_before_nms(model)
    heads = cast(RoIHeads, model.roi_heads)
    proposals = [torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])]
    logits = torch.zeros(2, 15)
    deltas = torch.zeros(2, 60)
    boxes, _, labels = heads.postprocess_detections(logits, deltas, proposals, [(32, 32)])
    assert len(boxes[0]) == 28
    assert (labels[0] == 1).sum().item() == 2
    deltas[0, 4] = float("nan")
    with pytest.raises(ValueError, match="ROI decoded boxes"):
        heads.postprocess_detections(logits, deltas, proposals, [(32, 32)])


def test_rpn_outputs_rejected_at_both_raw_boundaries() -> None:
    import detector
    import torch
    from torch import nn
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.rpn import RegionProposalNetwork

    class Backbone(nn.Sequential):
        out_channels = 4

    model = FasterRCNN(Backbone(nn.Conv2d(3, 4, 1)), num_classes=15, min_size=32, max_size=32)
    rpn = cast(RegionProposalNetwork, model.rpn)
    check_head = vars(detector)["_rpn_head"]
    with pytest.raises(ValueError, match="RPN objectness or deltas"):
        check_head(rpn.head, (), ([torch.tensor([float("inf")])], [torch.zeros(1, 4)]))

    guard_proposals = vars(detector)["_guard_rpn_decode"]
    guard_proposals(model)
    anchors = [torch.tensor([[0.0, 0.0, 10.0, 10.0]])]
    assert torch.isfinite(rpn.box_coder.decode(torch.zeros(1, 4), anchors)).all()
    with pytest.raises(ValueError, match="RPN decoded proposals"):
        rpn.box_coder.decode(torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]), anchors)


def test_export_reload_parity_uses_json_representation() -> None:
    predictions = fixture_prediction()
    saved = {
        "holdout": {
            "image": {
                "width": 20,
                "height": 20,
                "candidates": [
                    [14, 0.8, [0.0, 0.0, 1.0, 1.0]],
                ],
            }
        },
        "test": {},
    }
    replay = replay_parity_inputs(predictions, {})
    CheckRecorder().verify_parity(
        "replay",
        boundary="export_reload",
        left_label="saved",
        right_label="replayed",
        left=saved,
        right=replay,
        subject_hashes={"fixture": "0" * 64},
    )
    with pytest.raises(ValueError):
        CheckRecorder().verify_parity(
            "replay",
            boundary="export_reload",
            left_label="saved",
            right_label="replayed",
            left=saved,
            right=replay_parity_inputs({}, predictions),
            subject_hashes={"fixture": "0" * 64},
        )
