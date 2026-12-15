import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

import numpy as np
import pytest

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    AnalysisVerificationReport,
    ArraySchema,
    ArtifactContract,
    ArtifactRule,
    CheckRecorder,
    GatePolicy,
    JsonSchema,
    PinnedAsset,
    ReconcilerContract,
    ReconciliationPolicy,
    TableSchema,
    ValidatorContract,
    audit_analysis_bundle,
    verify_pinned_asset,
    write_analysis_bundle,
)
from kumite.crossfit import CrossFitResult, Split, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.experiments import ExperimentRecord, compare_runs
from kumite.provenance import array_sha256, checked_bytes, file_sha256
from kumite.quality_gates import (
    Artifact,
    ExecutionContract,
    Scores,
    SelectionPlan,
    SourceSpec,
    assert_no_policy_weakening,
    audit_cv_run,
    audit_export,
    audit_policy_transition,
    create_export_recorder,
    dense_oof,
    load_gate_policy,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    selection_plan_hash,
    verify_cv_run,
    verify_dependencies,
    verify_export,
    verify_parent_execution,
    verify_selection,
    write_selection,
)
from kumite.runs import QUALITY_GATE_MARKER, RunStore

Y = np.array([5.0, 5.0, 5.0])
SPLITS: list[Split] = [(np.array([0]), np.array([1])), (np.array([0, 1]), np.array([2]))]
ASSESS = dense_oof(
    Y,
    SPLITS,
    lambda y, pred: float(np.abs(y - pred).mean()),
    expected_shape=(3,),
    data_hash="train",
)


@pytest.fixture
def source(tmp_path: Path) -> SourceSpec:
    (tmp_path / "model.py").write_text("model", encoding="utf-8")
    return SourceSpec(tmp_path, ("model.py",), {"features": ["a"], "seed": 42})


def _record(
    run_id: str, error: float = 0.0, inputs: Mapping[str, str] | None = None
) -> ExperimentRecord:
    return ExperimentRecord(
        competition_id="test",
        run_id=run_id,
        metric="mae",
        greater_is_better=False,
        data_version="raw",
        data_hash="train",
        split_version="ts",
        split_hash=array_sha256(split_roles(len(Y), SPLITS)),
        seed=42,
        hypothesis="仮説",
        changed_one_thing="なし",
        model="test",
        code_version="test",
        fold_scores=[error, error],
        oof_score=error,
        inputs=dict(inputs or {}),
    )


def _publish(
    store: RunStore,
    source: SourceSpec,
    record: ExperimentRecord,
    oof: np.ndarray | None = None,
    *,
    plan: SelectionPlan | None = None,
) -> Path:
    if oof is None:
        oof = np.array([np.nan, 5 + record.oof_score, 5 + record.oof_score])
    with reserve_cv(store, record.run_id, source, record.inputs, plan) as (reservation, snapshot):
        return publish_gated_cv(
            store,
            reservation,
            record,
            lambda path: np.save(path / "oof.npy", oof),
            source=source,
            before_training=snapshot,
            assess=ASSESS,
        )


@pytest.mark.parametrize(
    ("oof", "message"),
    [
        ([0, 5, 5], "未検証行"),
        ([np.nan, np.nan, 5], "検証行"),
        ([np.nan, 5, np.inf], "検証行"),
        ([np.nan, 5], "OOF の形"),
        ([np.nan, 4, 6], "再計算値"),
    ],
)
def test_invalid_oof_prevents_publication(
    tmp_path: Path, source: SourceSpec, oof: list[float], message: str
) -> None:
    store = RunStore(tmp_path)
    with pytest.raises(ValueError, match=message):
        _publish(store, source, _record("E00"), np.array(oof))
    assert store.records() == []
    assert store.orphans() == []


@pytest.mark.parametrize(
    ("field", "message"), [("data_hash", "評価データ"), ("split_hash", "検証分割")]
)
def test_oof_requires_expected_evaluation_identity(
    tmp_path: Path, source: SourceSpec, field: str, message: str
) -> None:
    store = RunStore(tmp_path)
    with pytest.raises(ValueError, match=message):
        _publish(store, source, replace(_record("E00"), **{field: "wrong"}))
    assert store.records() == []


@pytest.mark.parametrize("change", ["missing", "changed", "rehashed"])
def test_selection_checks_even_losing_candidate(
    tmp_path: Path, source: SourceSpec, change: str
) -> None:
    store = RunStore(tmp_path)
    _publish(store, source, _record("E00"))
    path = _publish(store, source, _record("E01", 1.0)) / "oof.npy"
    plan = SelectionPlan(("E00", "E01"))
    assert select_runs(store, plan, ASSESS).winner == "E00"
    if change == "missing":
        path.unlink()
        with pytest.raises(FileNotFoundError):
            select_runs(store, plan, ASSESS)
    else:
        np.save(path, np.array([np.nan, 4.0, 4.0]))  # 同じ MAE
        if change == "rehashed":
            log = store.log_path.read_text(encoding="utf-8")
            old = store.record("E01").artifacts["oof.npy"]
            store.log_path.write_text(log.replace(old, file_sha256(path)), encoding="utf-8")
        with pytest.raises(ValueError, match=r"ハッシュ|証跡"):
            select_runs(store, plan, ASSESS)


def test_sealed_evidence_is_written_with_lf(tmp_path: Path, source: SourceSpec) -> None:
    # Windows のテキストモード既定（CRLF）で書くと、eol=lf の checkout で封印ハッシュが変わる
    store = RunStore(tmp_path)
    _publish(store, source, _record("E00"))
    _publish(store, source, _record("E01", 1.0))
    plan = SelectionPlan(("E00", "E01"))
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, ASSESS))
    evidence = store.artifact_path("E00", "cv_evidence.json")
    for path in (receipt, evidence):
        data = path.read_bytes()
        assert data.endswith(b"\n") and b"\r" not in data
    assert store.record("E00").artifacts["cv_evidence.json"] == file_sha256(evidence)
    assert verify_selection(store, plan, receipt, ASSESS).winner == "E00"


def test_selection_plan_hash_is_fixed_at_training_start(tmp_path: Path, source: SourceSpec) -> None:
    store = RunStore(tmp_path)
    plan = SelectionPlan(("E00", "E01"))
    _publish(store, source, _record("E00"), plan=plan)
    _publish(store, source, _record("E01", 1.0), plan=plan)
    assert select_runs(store, plan, ASSESS).winner == "E00"
    evidence = json.loads(
        store.artifact_path("E00", "cv_evidence.json").read_text(encoding="utf-8")
    )
    assert evidence["plan_hash"] == selection_plan_hash(plan)
    with pytest.raises(ValueError, match="一致しません"):
        select_runs(store, SelectionPlan(("E01", "E00")), ASSESS)
    with (
        pytest.raises(ValueError, match="含まれていません"),
        reserve_cv(store, "E02", source, {}, SelectionPlan(("E00",))),
    ):
        pass
    assert [record.run_id for record in store.records()] == ["E00", "E01"]
    assert store.orphans() == []


def test_legacy_run_cannot_enter_strict_selection(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    with store.reserve("E00") as reservation:
        store.publish(reservation, _record("E00"), lambda _: None)
    with pytest.raises(LookupError, match="cv_evidence"):
        verify_cv_run(store, "E00", ASSESS)


def test_enabled_store_requires_gate(tmp_path: Path, source: SourceSpec) -> None:
    (tmp_path / QUALITY_GATE_MARKER).touch()
    store = RunStore(tmp_path)
    with store.reserve("E00") as reservation, pytest.raises(ValueError, match="publish_gated_cv"):
        store.publish(reservation, _record("E00"), lambda _: pytest.fail("書き込んではいけない"))
    assert store.records() == []
    _publish(store, source, _record("E00"))
    assert verify_cv_run(store, "E00", ASSESS).oof_score == 0


def test_dependency_checks_transitive_bytes_and_declared_digest(
    tmp_path: Path, source: SourceSpec
) -> None:
    store = RunStore(tmp_path)
    parent = _publish(store, source, _record("E00"))
    inputs = store.input_hashes("E00", "oof.npy")
    with pytest.raises(ValueError, match="親の記録"):
        _publish(store, source, _record("bad", inputs={"E00/oof.npy": "wrong"}))
    with pytest.raises(ValueError, match="循環"):
        verify_dependencies(store, inputs, run_id="E00")
    _publish(store, source, _record("E01", inputs=inputs))
    child_inputs = store.input_hashes("E01", "oof.npy")
    original = store.log_path.read_bytes()
    entries = [json.loads(line) for line in original.splitlines()]
    entries[1]["inputs"] = {}
    store.log_path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="証跡"):
        verify_dependencies(store, child_inputs, run_id="E02")
    store.log_path.write_bytes(original)
    (parent / "oof.npy").unlink()
    with pytest.raises(FileNotFoundError), reserve_cv(store, "E02", source, child_inputs):
        pytest.fail("学習を開始してはいけない")


def test_training_source_change_prevents_publication(tmp_path: Path, source: SourceSpec) -> None:
    store = RunStore(tmp_path)
    with reserve_cv(store, "E00", source, {}) as (reservation, snapshot):
        (tmp_path / "model.py").write_text("changed", encoding="utf-8")
        with pytest.raises(ValueError, match="学習開始時"):
            publish_gated_cv(
                store,
                reservation,
                _record("E00"),
                lambda path: np.save(path / "oof.npy", np.array([np.nan, 5, 5])),
                source=source,
                before_training=snapshot,
                assess=ASSESS,
            )
    assert store.records() == []


@pytest.mark.parametrize(
    "mutation",
    [
        "winner",
        "candidates",
        "score",
        "source",
        "settings",
        "source_during",
        "output",
        "duplicate_id",
        "missing_id",
        "nan_prediction",
    ],
)
def test_export_rejects_invalid_evidence(tmp_path: Path, source: SourceSpec, mutation: str) -> None:
    store = RunStore(tmp_path)
    _publish(store, source, _record("E00", 1.0))
    _publish(store, source, _record("E01"))
    plan = SelectionPlan(("E00", "E01"), tolerance=1.0)
    receipt = tmp_path / "selection.json"
    selected = select_runs(store, plan, ASSESS)
    assert selected.winner == "E00"
    write_selection(receipt, selected)
    assert verify_selection(store, plan, receipt, ASSESS) == selected
    incomplete = tmp_path / "winner-only.json"
    incomplete.write_text(json.dumps({"winner": selected.winner}), encoding="utf-8")
    with pytest.raises(ValueError, match="選定記録"):
        verify_selection(store, plan, incomplete, ASSESS)

    if mutation in {"winner", "candidates", "score"}:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        if mutation == "winner":
            payload["winner"] = "E01"
        elif mutation == "candidates":
            payload["plan"]["candidates"].pop()
        else:
            payload["scores"]["E01"] = 2.0
        receipt.write_text(json.dumps(payload), encoding="utf-8")
    elif mutation == "source":
        (tmp_path / "model.py").write_text("changed", encoding="utf-8")
    elif mutation == "settings":
        source = replace(source, settings={"features": ["b"], "seed": 42})

    called: list[str] = []
    invalid_csv = {
        "duplicate_id": "id,target\n1,5\n1,6\n",
        "missing_id": "id,target\n1,5\n",
        "nan_prediction": "id,target\n1,5\n2,NaN\n",
    }

    def write(path: Path, winner: ExperimentRecord) -> None:
        called.append(winner.run_id)
        if mutation != "output":
            (path / "submission.csv").write_text(
                invalid_csv.get(mutation, "id,target\n1,5\n2,6\n"), encoding="utf-8"
            )
        if mutation == "source_during":
            (tmp_path / "model.py").write_text("changed", encoding="utf-8")

    def validate_outputs(path: Path) -> None:
        with (path / "submission.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["id", "target"]:
                raise ValueError("提出スキーマ")
            rows = list(reader)
        if [row["id"] for row in rows] != ["1", "2"]:
            raise ValueError("提出 ID")
        if not all(math.isfinite(float(row["target"])) for row in rows):
            raise ValueError("提出予測値")

    def export() -> Path:
        return publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=ASSESS,
            source=source,
            write=write,
            required_outputs=("submission.csv",),
            validate_outputs=validate_outputs,
        )

    original = store.log_path.read_bytes()
    with pytest.raises(ValueError, match=r"選定記録|ソースまたは設定|必須|提出 ID|提出予測値"):
        export()
    assert called == (["E00"] if mutation in {"output", "source_during", *invalid_csv} else [])
    export_store = RunStore(tmp_path / "outputs" / "exports")
    assert export_store.records() == []
    assert store.log_path.read_bytes() == original

    (tmp_path / "model.py").write_text("model", encoding="utf-8")
    source = replace(source, settings={"features": ["a"], "seed": 42})
    receipt.unlink()
    # 確定済みの選定記録がない export は、学習も公開もせず、記録も作らない
    writes = list(called)
    with pytest.raises(FileNotFoundError):
        export()
    assert called == writes and export_store.records() == [] and not receipt.exists()
    write_selection(receipt, selected)
    with pytest.raises(FileExistsError):
        write_selection(receipt, selected)
    if mutation in {"output", "source_during", *invalid_csv}:
        mutation = "restored"
    final = export()
    assert (final / "submission.csv").is_file()
    assert (final / "selection.json").read_bytes() == receipt.read_bytes()
    assert store.log_path.read_bytes() == original

    exported = verify_export(export_store, "final")
    assert exported.inputs == {
        f"cv:{candidate}/{name}": digest
        for candidate in plan.candidates
        for name, digest in store.record(candidate).artifacts.items()
    }
    assert exported.metric == "cv_reference:mae"
    assert exported.oof_score == store.record("E00").oof_score
    assert exported.late_score is None
    with pytest.raises(ValueError, match="評価条件"):
        compare_runs(store.record("E00"), exported)

    losing_oof = store.artifact_path("E01", "oof.npy")
    np.save(losing_oof, np.array([np.nan, 7.0, 7.0]))
    with pytest.raises(ValueError, match="ハッシュ"):
        verify_export(export_store, "final")
    losing_oof.unlink()
    with pytest.raises(FileNotFoundError):
        verify_export(export_store, "final")


def test_source_audit_checks_local_and_relative_imports(tmp_path: Path) -> None:
    src = tmp_path / "src"
    package = src / "model"
    package.mkdir(parents=True)
    (src / "train.py").write_text("from model import features\nimport numpy\n", encoding="utf-8")
    (package / "__init__.py").touch()
    (package / "features.py").write_text("from . import transforms\n", encoding="utf-8")
    (package / "transforms.py").touch()
    source = SourceSpec(
        tmp_path, ("src/train.py", "src/model/__init__.py"), {}, import_roots=("src",)
    )
    with pytest.raises(ValueError, match=r"未宣言.*features\.py"):
        source.snapshot()
    source = replace(source, files=(*source.files, "src/model/features.py"))
    with pytest.raises(ValueError, match=r"未宣言.*transforms\.py"):
        source.snapshot()
    source = replace(source, files=(*source.files, "src/model/transforms.py"))
    assert source.snapshot()


def test_custom_oof_can_verify_keyed_image_records(tmp_path: Path, source: SourceSpec) -> None:
    store = RunStore(tmp_path)
    expected = {"image-a", "image-b"}
    record = _record("image")

    def assess(artifact: Artifact, _: ExperimentRecord) -> Scores:
        rows = artifact("detections.txt").read_text(encoding="utf-8").splitlines()
        if len(rows) != len(expected) or set(rows) != expected:
            raise ValueError("画像 ID の欠落または重複")
        return [0.0, 0.0], 0.0

    for text in ("image-a\nimage-a\n", "image-a\nimage-b\n"):

        def write(path: Path, content: str = text) -> None:
            (path / "detections.txt").write_text(content, encoding="utf-8")

        with reserve_cv(store, "image", source, {}) as (reservation, snapshot):
            if text.count("image-a") == 2:
                with pytest.raises(ValueError, match="画像 ID"):
                    publish_gated_cv(
                        store,
                        reservation,
                        record,
                        write,
                        source=source,
                        before_training=snapshot,
                        assess=assess,
                    )
            else:
                publish_gated_cv(
                    store,
                    reservation,
                    record,
                    write,
                    source=source,
                    before_training=snapshot,
                    assess=assess,
                )
    assert verify_cv_run(store, "image", assess).run_id == "image"


def test_v2_seals_input_training_and_candidate_mapping(tmp_path: Path, source: SourceSpec) -> None:
    store = RunStore(tmp_path)
    (tmp_path / QUALITY_GATE_MARKER).write_text("version = 2\n", encoding="utf-8")
    digest = "a" * 64
    plan = SelectionPlan(("A",), configuration={"variants": {"A": "base"}})
    contract = ExecutionContract(digest, {"epochs": 3})
    with pytest.raises(ValueError, match="再学習契約"), reserve_cv(store, "A", source, {}, plan):
        pytest.fail("Missing contract was accepted")
    source = replace(source, execution=contract)
    with pytest.raises(ValueError, match="入力指紋"):
        _publish(store, source, _record("A"), plan=plan)

    record = replace(_record("A"), data_hash=digest)
    assess = dense_oof(
        Y, SPLITS, lambda y, p: float(np.abs(y - p).mean()), expected_shape=(3,), data_hash=digest
    )
    with reserve_cv(store, "A", source, {}, plan) as (reservation, snapshot):
        publish_gated_cv(
            store,
            reservation,
            record,
            lambda path: np.save(path / "oof.npy", [np.nan, 5.0, 5.0]),
            source=source,
            before_training=snapshot,
            assess=assess,
        )
    verify_parent_execution(store, "A", contract)
    with pytest.raises(ValueError, match="親 CV"):
        verify_parent_execution(store, "A", ExecutionContract(digest, {"epochs": 4}))
    mismatch = replace(plan, configuration={"variants": {"A": "different"}})
    with pytest.raises(ValueError, match="選定計画"):
        select_runs(store, mismatch, assess)
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, assess))
    with pytest.raises(ValueError, match="ソースまたは設定"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=assess,
            source=replace(source, execution=ExecutionContract(digest, {"epochs": 4})),
            write=lambda _path, _winner: pytest.fail(
                "Retraining started under a different contract"
            ),
            required_outputs=("submission.csv",),
            validate_outputs=lambda _: None,
        )


@pytest.mark.parametrize(
    ("basis", "greater", "tolerance", "winner"),
    [
        ("pooled", False, 0.0, "E01"),
        ("pooled", True, 0.0, "E00"),
        ("mean_fold", False, 0.0, "E00"),
        ("mean_fold", True, 0.0, "E01"),
        ("mean_fold", True, 0.5, "E00"),
        ("mean_fold", True, 0.499, "E01"),
    ],
)
def test_mean_fold_selection_reuses_verified_fold_scores(
    tmp_path: Path,
    source: SourceSpec,
    basis: Literal["pooled", "mean_fold"],
    greater: bool,
    tolerance: float,
    winner: str,
) -> None:
    store = RunStore(tmp_path)
    y = np.zeros(4)
    splits = [(np.array([0]), np.array([1])), (np.array([0]), np.array([2, 3]))]
    assess = dense_oof(
        y,
        splits,
        lambda actual, pred: float(np.abs(actual - pred).mean()),
        expected_shape=y.shape,
        data_hash="train",
    )
    plan = SelectionPlan(("E00", "E01"), tolerance=tolerance, score_basis=basis)
    if basis == "pooled" and tolerance == 0:
        assert (
            selection_plan_hash(plan)
            == hashlib.sha256(b'{"candidates": ["E00", "E01"], "tolerance": 0.0}').hexdigest()
        )
    for run, pred, fold_scores, pooled in (
        ("E00", [np.nan, 0, 3, 3], [0.0, 3.0], 2.0),
        ("E01", [np.nan, 3, 1, 1], [3.0, 1.0], 5.0 / 3),
    ):
        record = replace(
            _record(run),
            greater_is_better=greater,
            fold_scores=fold_scores,
            oof_score=pooled,
            split_hash=array_sha256(split_roles(len(y), splits)),
        )
        with reserve_cv(store, run, source, {}, plan) as (reservation, snapshot):
            publish_gated_cv(
                store,
                reservation,
                record,
                lambda path, pred=pred: np.save(path / "oof.npy", pred),
                source=source,
                before_training=snapshot,
                assess=assess,
            )
    assert select_runs(store, plan, assess).winner == winner
    wrong_basis = "mean_fold" if basis == "pooled" else "pooled"
    with pytest.raises(ValueError, match="登録"):
        select_runs(store, replace(plan, score_basis=wrong_basis), assess)


# ==============================================================================
# Quality Gate v3: 意味的正当性・証跡保証・本番公開経路の異常対照・v1/v2 互換
# ==============================================================================

V3_DATA_HASH = "b" * 64
V3_VALID_MASK = (split_roles(len(Y), SPLITS) == 2).any(axis=0)
V3_ASSESS = dense_oof(
    Y,
    SPLITS,
    lambda y, p: float(np.abs(y - p).mean()),
    expected_shape=(3,),
    data_hash=V3_DATA_HASH,
    expected_dtype="float64",
    value_range=(0.0, 10.0),
)


def _write_v3_marker(
    root: Path,
    *,
    uses_pretrained_model: bool = False,
    has_postprocessing: bool = False,
    has_dual_execution_path: bool = False,
    uses_holdout: bool = False,
    uses_external_assets: bool = False,
    uses_derived_cache: bool = False,
    external_evaluation: str = "kaggle_late",
    external_evaluation_reason: str = "",
    required_invariants: tuple[str, ...] = (),
    not_applicable: Mapping[str, str] | None = None,
) -> Path:
    lines = [
        "version = 3",
        "",
        "[v3]",
        'task_family = "tabular"',
        f"uses_external_assets = {str(uses_external_assets).lower()}",
        f"uses_pretrained_model = {str(uses_pretrained_model).lower()}",
        f"uses_derived_cache = {str(uses_derived_cache).lower()}",
        f"has_postprocessing = {str(has_postprocessing).lower()}",
        f"has_dual_execution_path = {str(has_dual_execution_path).lower()}",
        f"uses_holdout = {str(uses_holdout).lower()}",
        f'external_evaluation = "{external_evaluation}"',
    ]
    if external_evaluation_reason:
        lines.append(f'external_evaluation_reason = "{external_evaluation_reason}"')
    if required_invariants:
        items = ", ".join(f'"{name}"' for name in required_invariants)
        lines.append(f"required_invariants = [{items}]")
    if not_applicable:
        lines.append("")
        lines.append("[v3.not_applicable]")
        for key, reason in not_applicable.items():
            lines.append(f'{key} = "{reason}"')
    marker = root / QUALITY_GATE_MARKER
    marker.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return marker


def _v3_source(
    root: Path,
    *,
    training: Mapping[str, object] | None = None,
    code: str = "MODEL = 1\n",
    include_marker: bool = True,
) -> SourceSpec:
    (root / "model.py").write_text(code, encoding="utf-8")
    files = ("model.py", QUALITY_GATE_MARKER) if include_marker else ("model.py",)
    return SourceSpec(
        root,
        files,
        {"seed": 42},
        execution=ExecutionContract(V3_DATA_HASH, dict(training or {"recipe": "base"})),
    )


def _v3_record(
    run_id: str, error: float = 0.0, inputs: Mapping[str, str] | None = None
) -> ExperimentRecord:
    return replace(_record(run_id, error=error, inputs=inputs), data_hash=V3_DATA_HASH)


def _validate_named_artifact(path: Path) -> dict[str, str]:
    return {path.name: file_sha256(path)}


def _reconcile_holdout_zero(_directory: Path) -> dict[str, object]:
    return {"rows": 2, "score": 0.0}


def _reconcile_holdout_mismatch(_directory: Path) -> dict[str, object]:
    return {"rows": 2, "score": 0.5}


def _reconcile_metrics_zero(_directory: Path) -> dict[str, object]:
    return {"score": 0.0}


def _reconcile_metrics_empty(_directory: Path) -> dict[str, object]:
    return {}


def _reconcile_meta_ok(_directory: Path) -> dict[str, object]:
    return {"ok": True}


def _reconcile_holdout_score_only(_directory: Path) -> dict[str, object]:
    return {"score": 0.0}


def _reconcile_alt_eval(_directory: Path) -> dict[str, object]:
    return {"score": 0.0, "n": 1}


def _qg_contract_source() -> SourceSpec:
    return SourceSpec(Path(__file__).parent, (Path(__file__).name,), {})


def _cv_contract(*, include_unknown: bool = False) -> ArtifactContract:
    rules: dict[str, ArraySchema | JsonSchema] = {
        "oof.npy": ArraySchema(
            shape=(3,), dtype="float64", finite="masked", min_value=0.0, max_value=10.0
        )
    }
    if include_unknown:
        rules["unknown.npy"] = ArraySchema(shape=(3,), dtype="bool")
    return ArtifactContract(rules=rules)


def test_export_rejects_checks_recorded_only_on_cv(tmp_path: Path) -> None:
    _write_v3_marker(
        tmp_path,
        uses_pretrained_model=True,
        has_postprocessing=True,
        required_invariants=("row_count",),
    )
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"weights")
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        assert start.recorder is not None
        start.recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"weights": weights},
            check=lambda: {"ok": True},
        )
        start.recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": V3_DATA_HASH},
            check=lambda: {"finite": True},
        )
        start.recorder.run(
            "row_count",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={"data_hash": V3_DATA_HASH},
            check=lambda: {"rows": 3},
        )
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda path: np.save(path / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, V3_ASSESS))

    def _write_submission(path: Path, _winner: ExperimentRecord) -> None:
        (path / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="未実行"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=_write_submission,
            required_outputs=("submission.csv",),
            validate_outputs=lambda _: None,
            artifact_contract=ArtifactContract(
                rules={"submission.csv": TableSchema(columns=("id", "target"), id_column="id")},
                roles={"submission.csv": "submission"},
            ),
        )


def test_v3_end_to_end_cv_dependency_export_and_reverification_levels(tmp_path: Path) -> None:
    _write_v3_marker(
        tmp_path,
        uses_pretrained_model=True,
        has_postprocessing=True,
        has_dual_execution_path=True,
        uses_holdout=True,
    )
    model_dir = tmp_path / "pretrained"
    model_dir.mkdir()
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"pinned-safetensors")
    pinned = PinnedAsset(
        name="encoder",
        source_url="https://example.invalid/encoder",
        revision="rev1",
        files={"model.safetensors": file_sha256(weights)},
        hash_origin="upstream_pinned",
    )

    store = RunStore(tmp_path)
    contract_e00 = ExecutionContract(V3_DATA_HASH, {"recipe": "parent", "epochs": 2})
    source_e00 = _v3_source(tmp_path, training={"recipe": "parent", "epochs": 2})
    plan = SelectionPlan(
        ("E00", "E01"), configuration={"variants": {"E00": "parent", "E01": "child"}}
    )

    def _run_required_cv_checks(recorder: CheckRecorder) -> None:
        verify_pinned_asset(model_dir, pinned, recorder=recorder)
        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"weights": weights},
            check=lambda: {"tied": True},
        )
        raw_preds = np.array([5.0, 5.0], dtype=np.float64)
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": V3_DATA_HASH, "raw_preds": array_sha256(raw_preds)},
            check=lambda: {"finite": bool(np.isfinite(raw_preds).all())},
        )
        recorder.verify_parity(
            "execution_path_parity",
            boundary="feature_build",
            left_label="offline",
            left=raw_preds,
            right_label="online",
            right=raw_preds.copy(),
            subject_hashes={"data_hash": V3_DATA_HASH},
        )

    # 親 run E00 の公開
    with reserve_cv(store, "E00", source_e00, {}, plan) as (reservation, start):
        assert start.gate_version == 3 and start.recorder is not None
        _run_required_cv_checks(start.recorder)
        publish_gated_cv(
            store,
            reservation,
            _v3_record("E00", error=1.0),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 6.0, 6.0], dtype=np.float64)),
            source=source_e00,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )

    # 子 run E01 が E00 に依存（G302 契約照合付き）
    e00_inputs = store.input_hashes("E00", "oof.npy")
    source_e01 = _v3_source(tmp_path, training={"recipe": "child", "epochs": 2})
    with reserve_cv(
        store,
        "E01",
        source_e01,
        e00_inputs,
        plan,
        dependency_contracts={"E00": contract_e00},
    ) as (reservation, start):
        assert start.recorder is not None
        _run_required_cv_checks(start.recorder)
        publish_gated_cv(
            store,
            reservation,
            _v3_record("E01", error=0.0, inputs=e00_inputs),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source_e01,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )

    # 要求 D: 再検証の保証レベルを明示区別
    rep_identity = audit_cv_run(store, "E01", V3_ASSESS)
    assert rep_identity.gate_version == 3
    assert rep_identity.level == "sealed_identity"
    assert "artifact_schema_recheck" in rep_identity.unverified_aspects
    assert "reproduced_from_inputs" in rep_identity.unverified_aspects
    with pytest.raises(ValueError, match="semantic_reverified"):
        verify_cv_run(store, "E01", V3_ASSESS, require_level="semantic_reverified")

    rep_semantic = audit_cv_run(
        store,
        "E01",
        V3_ASSESS,
        artifact_contract=_cv_contract(),
        valid_masks={"oof.npy": V3_VALID_MASK},
        require_level="semantic_reverified",
    )
    assert rep_semantic.level == "semantic_reverified"
    assert "reproduced_from_inputs" in rep_semantic.unverified_aspects
    assert "not_reexecuted:model_load(invariant@model_load)" in rep_semantic.unverified_aspects
    assert (
        "not_reexecuted:pre_postprocess(invariant@pre_postprocess)"
        in rep_semantic.unverified_aspects
    )
    assert (
        "not_reexecuted:execution_path_parity(parity@feature_build)"
        in rep_semantic.unverified_aspects
    )

    # 選定と export（モデル + 提出 CSV + holdout 予測/証跡 + export_reload パリティ）
    selected = select_runs(store, plan, V3_ASSESS)
    assert selected.winner == "E01"
    receipt = tmp_path / "selection.json"
    write_selection(receipt, selected)

    model_validator = ValidatorContract(
        validator_id="joblib_v1",
        source=_qg_contract_source(),
        validate=_validate_named_artifact,
    )
    export_contract = ArtifactContract(
        rules={
            "model.joblib": model_validator,
            "submission.csv": TableSchema(
                columns=("id", "target"),
                id_column="id",
                expected_ids=("1", "2"),
                finite_numeric_columns=("target",),
                numeric_bounds={"target": (0.0, 10.0)},
            ),
            "holdout_pred.npy": ArraySchema((2,), "float64", min_value=0.0, max_value=10.0),
            "holdout.json": JsonSchema(required_keys=("rows", "score")),
        },
        roles={
            "model.joblib": "model",
            "submission.csv": "submission",
            "holdout_pred.npy": "holdout_prediction",
            "holdout.json": "holdout_evidence",
        },
    )
    expected_holdout: dict[str, object] = {"rows": 2, "score": 0.0}
    holdout_reconciler = ReconcilerContract(
        reconciler_id="holdout_v1",
        source=_qg_contract_source(),
        build_expected=_reconcile_holdout_zero,
    )

    def write_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        (out_dir / "model.joblib").write_bytes(b"serialized-model-v1")
        (out_dir / "submission.csv").write_text("id,target\n1,5.0\n2,5.0\n", encoding="utf-8")
        np.save(out_dir / "holdout_pred.npy", np.array([5.0, 5.0], dtype=np.float64))
        (out_dir / "holdout.json").write_text(json.dumps(expected_holdout), encoding="utf-8")

    def check_export(out_dir: Path, rec: CheckRecorder) -> None:
        saved_pred = np.array([5.0, 5.0], dtype=np.float64)
        reloaded_pred = np.array([5.0, 5.0], dtype=np.float64)

        def _check_loaded_weights() -> dict[str, int]:
            if weights.read_bytes() != b"pinned-safetensors":
                raise ValueError("事前学習の重みが export 時の原本と一致しません")
            if (out_dir / "model.joblib").read_bytes() != b"serialized-model-v1":
                raise ValueError("export のモデルが学習結果と一致しません")
            return {"bytes": weights.stat().st_size}

        rec.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"model.joblib": out_dir / "model.joblib"},
            check=_check_loaded_weights,
        )

        def _check_raw_predictions() -> dict[str, bool]:
            text = (out_dir / "submission.csv").read_text(encoding="utf-8")
            values = [float(line.split(",")[1]) for line in text.splitlines()[1:] if line]
            if not values or not all(math.isfinite(value) for value in values):
                raise ValueError("後処理前の予測が非有限です")
            return {"finite": True}

        rec.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": V3_DATA_HASH},
            check=_check_raw_predictions,
        )
        rec.verify_parity(
            "execution_path_parity",
            boundary="export_reload",
            left_label="saved",
            left=saved_pred,
            right_label="reloaded",
            right=reloaded_pred,
            subject_hashes={"data_hash": V3_DATA_HASH},
        )
        rec.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="saved",
            left=saved_pred,
            right_label="reloaded",
            right=reloaded_pred,
            subject_paths={
                "model.joblib": out_dir / "model.joblib",
                "submission.csv": out_dir / "submission.csv",
            },
        )

    final = publish_export(
        store,
        "final",
        plan=plan,
        receipt=receipt,
        assess=V3_ASSESS,
        source=source_e01,
        write=write_export,
        required_outputs=("model.joblib", "submission.csv", "holdout_pred.npy", "holdout.json"),
        validate_outputs=lambda _: None,
        check_outputs=check_export,
        artifact_contract=export_contract,
        reconcilers={"holdout.json": holdout_reconciler},
    )
    assert (final / "export_evidence.json").is_file()

    export_store = RunStore(tmp_path / "outputs" / "exports")
    exp_id_rep = audit_export(export_store, "final")
    assert exp_id_rep.gate_version == 3
    assert exp_id_rep.level == "sealed_identity"
    assert "artifact_schema_recheck" in exp_id_rep.unverified_aspects
    with pytest.raises(ValueError, match="semantic_reverified"):
        verify_export(export_store, "final", require_level="semantic_reverified")

    exp_sem_rep = audit_export(
        export_store,
        "final",
        artifact_contract=export_contract,
        reconcilers={"holdout.json": holdout_reconciler},
        require_level="semantic_reverified",
    )
    assert exp_sem_rep.level == "semantic_reverified"
    assert "reproduced_from_inputs" in exp_sem_rep.unverified_aspects
    assert "not_reexecuted:export_reload(parity@export_reload)" in exp_sem_rep.unverified_aspects


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        ("wrong_dtype_mask", "dtype"),
        ("wrong_dtype_oof", "dtype"),
        ("out_of_range", "最大値制約|上限"),
        ("undeclared_file", "未宣言の成果物"),
        ("nested_dir", "ネスト"),
    ],
)
def test_v3_publish_cv_rejects_schema_and_extra_artifact_violations(
    tmp_path: Path, mutation: str, pattern: str
) -> None:
    _write_v3_marker(tmp_path)
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})

    def write(out_dir: Path) -> None:
        oof = np.array([np.nan, 5.0, 5.0], dtype=np.float64)
        mask: np.ndarray = np.array([True, False, True], dtype=np.bool_)
        if mutation == "wrong_dtype_mask":
            mask = np.array([1, 0, 1], dtype=np.int64)
        elif mutation == "wrong_dtype_oof":
            oof = oof.astype(np.float32)
        elif mutation == "out_of_range":
            oof = np.array([np.nan, 15.0, 5.0], dtype=np.float64)
        np.save(out_dir / "oof.npy", oof)
        np.save(out_dir / "unknown.npy", mask)
        if mutation == "undeclared_file":
            (out_dir / "stray.txt").write_text("oops", encoding="utf-8")
        elif mutation == "nested_dir":
            sub = out_dir / "sub"
            sub.mkdir()
            (sub / "extra.txt").write_text("oops", encoding="utf-8")

    with (
        reserve_cv(store, "E00", source, {}, plan) as (reservation, start),
        pytest.raises(ValueError, match=pattern),
    ):
        publish_gated_cv(
            store,
            reservation,
            _v3_record("E00"),
            write,
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(include_unknown=True),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    assert store.records() == []
    assert store.orphans() == []


def test_v3_dependency_contract_rejects_missing_or_mismatched_parent_execution(
    tmp_path: Path,
) -> None:
    _write_v3_marker(tmp_path)
    store = RunStore(tmp_path)
    source_parent = _v3_source(tmp_path, training={"recipe": "parent", "lr": 0.1})
    plan = SelectionPlan(("E00", "E01"), configuration={"variants": {"E00": "p", "E01": "c"}})
    with reserve_cv(store, "E00", source_parent, {}, plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source_parent,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )

    inputs = store.input_hashes("E00", "oof.npy")
    source_child = _v3_source(tmp_path, training={"recipe": "child", "lr": 0.01})

    # dependency_contracts 未指定を拒否
    with (
        pytest.raises(ValueError, match="dependency_contracts"),
        reserve_cv(store, "E01", source_child, inputs, plan),
    ):
        pytest.fail("親の実行契約照合なしで学習を開始してはいけない")

    # ハッシュは正しいが親の実行契約が異なる場合を拒否
    wrong_parent_contract = ExecutionContract(V3_DATA_HASH, {"recipe": "parent", "lr": 0.99})
    with (
        pytest.raises(ValueError, match="親 CV E00"),
        reserve_cv(
            store,
            "E01",
            source_child,
            inputs,
            plan,
            dependency_contracts={"E00": wrong_parent_contract},
        ),
    ):
        pytest.fail("契約不一致の親 run を使って学習を開始してはいけない")
    assert [r.run_id for r in store.records()] == ["E00"]
    assert store.orphans() == []


def test_v3_recorder_persistent_failure_subject_binding_and_cross_run_reuse_rejection(
    tmp_path: Path,
) -> None:
    _write_v3_marker(
        tmp_path,
        uses_pretrained_model=True,
        has_postprocessing=True,
    )
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights-v1")
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00", "E01"), configuration={"variants": {"E00": "a", "E01": "b"}})

    def _try_publish(
        run_id: str,
        action: str,
        *,
        other_recorder: CheckRecorder | None = None,
    ) -> None:
        with reserve_cv(store, run_id, source, {}, plan) as (res, start):
            assert start.recorder is not None
            rec = start.recorder
            if action == "missing_required":
                pass  # 必須検査を未実行のまま公開要求
            elif action == "caught_failure":
                rec.run(
                    "model_load",
                    kind="invariant",
                    boundary="model_load",
                    subject_paths={"weights": weights},
                    check=lambda: {"ok": True},
                )
                with suppress(ValueError):
                    rec.run(
                        "pre_postprocess",
                        kind="invariant",
                        boundary="pre_postprocess",
                        subject_hashes={"data_hash": V3_DATA_HASH},
                        check=lambda: (_ for _ in ()).throw(ValueError("NaN before clip")),
                    )
            elif action == "overwrite_failed_check":
                rec.run(
                    "model_load",
                    kind="invariant",
                    boundary="model_load",
                    subject_paths={"weights": weights},
                    check=lambda: {"ok": True},
                )
                with suppress(ValueError):
                    rec.run(
                        "pre_postprocess",
                        kind="invariant",
                        boundary="pre_postprocess",
                        subject_hashes={"data_hash": V3_DATA_HASH},
                        check=lambda: (_ for _ in ()).throw(ValueError("NaN before clip")),
                    )
                with suppress(ValueError):
                    rec.run(
                        "pre_postprocess",
                        kind="invariant",
                        boundary="pre_postprocess",
                        subject_hashes={"data_hash": V3_DATA_HASH},
                        check=lambda: {"ok": True},
                    )
            elif action == "pre_postprocess_nan_before_clip":
                rec.run(
                    "model_load",
                    kind="invariant",
                    boundary="model_load",
                    subject_paths={"weights": weights},
                    check=lambda: {"ok": True},
                )
                raw_coords = np.array([0.1, np.nan, 0.9], dtype=np.float64)

                def _check_finite_before_clip() -> dict[str, object]:
                    if not bool(np.isfinite(raw_coords).all()):
                        raise ValueError("後処理前の座標に非有限値が含まれています")
                    return {"count": int(raw_coords.size)}

                rec.run(
                    "pre_postprocess",
                    kind="invariant",
                    boundary="pre_postprocess",
                    subject_hashes={"data_hash": V3_DATA_HASH},
                    check=_check_finite_before_clip,
                )
            elif action == "unrelated_subject":
                rec.run(
                    "model_load",
                    kind="invariant",
                    boundary="model_load",
                    subject_paths={"weights": weights},
                    check=lambda: {"ok": True},
                )
                rec.run(
                    "pre_postprocess",
                    kind="invariant",
                    boundary="pre_postprocess",
                    subject_hashes={"fake": "f" * 64},
                    check=lambda: {"ok": True},
                )
            elif action == "model_load_without_asset_binding":
                # data_hash だけで model_load を形式充足しようとする
                rec.run(
                    "model_load",
                    kind="invariant",
                    boundary="model_load",
                    subject_hashes={"data_hash": V3_DATA_HASH},
                    check=lambda: {"ok": True},
                )
                rec.run(
                    "pre_postprocess",
                    kind="invariant",
                    boundary="pre_postprocess",
                    subject_hashes={"data_hash": V3_DATA_HASH},
                    check=lambda: {"ok": True},
                )
            elif action == "post_check_mutation":
                rec.run(
                    "model_load",
                    kind="invariant",
                    boundary="model_load",
                    subject_paths={"weights": weights},
                    check=lambda: {"ok": True},
                )
                rec.run(
                    "pre_postprocess",
                    kind="invariant",
                    boundary="pre_postprocess",
                    subject_hashes={"data_hash": V3_DATA_HASH},
                    check=lambda: {"ok": True},
                )
                weights.write_bytes(b"replaced-after-check")
            elif action == "swap_recorder":
                assert other_recorder is not None
                start = replace(start, recorder=other_recorder)

            publish_gated_cv(
                store,
                res,
                _v3_record(run_id),
                lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
                source=source,
                before_training=start,
                assess=V3_ASSESS,
                artifact_contract=_cv_contract(),
                valid_masks={"oof.npy": V3_VALID_MASK},
            )

    with pytest.raises(ValueError, match="未実行"):
        _try_publish("E00", "missing_required")
    with pytest.raises(ValueError, match="失敗した検査"):
        _try_publish("E00", "caught_failure")
    with pytest.raises(ValueError, match="失敗した検査"):
        _try_publish("E00", "overwrite_failed_check")
    with pytest.raises(ValueError, match="後処理前の座標に非有限値"):
        _try_publish("E00", "pre_postprocess_nan_before_clip")
    with pytest.raises(ValueError, match="結び付いていません"):
        _try_publish("E00", "unrelated_subject")
    with pytest.raises(ValueError, match="検証済みモデル/資産ファイル"):
        _try_publish("E00", "model_load_without_asset_binding")
    with pytest.raises(ValueError, match="検査後に対象ファイルが変更"):
        _try_publish("E00", "post_check_mutation")
    weights.write_bytes(b"weights-v1")

    # 別 run の recorder 流用を拒否
    with reserve_cv(store, "E01", source, {}, plan) as (_, other_start):
        assert other_start.recorder is not None
        stolen_recorder = other_start.recorder
    with pytest.raises(ValueError, match="別 run または別予約"):
        _try_publish("E00", "swap_recorder", other_recorder=stolen_recorder)

    assert store.records() == []
    assert store.orphans() == []


def test_v3_export_rejects_holdout_mismatch_missing_reload_and_wrong_recorder(
    tmp_path: Path,
) -> None:
    _write_v3_marker(tmp_path, uses_holdout=True)
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, V3_ASSESS))

    export_contract = ArtifactContract(
        rules={
            "model.joblib": ValidatorContract(
                validator_id="joblib_v1",
                source=_qg_contract_source(),
                validate=_validate_named_artifact,
            ),
            "submission.csv": TableSchema(
                columns=("id", "target"),
                id_column="id",
                expected_ids=("1", "2"),
                finite_numeric_columns=("target",),
            ),
            "holdout_pred.npy": ArraySchema((2,), "float64"),
            "holdout.json": JsonSchema(required_keys=("rows", "score")),
        },
        roles={
            "model.joblib": "model",
            "submission.csv": "submission",
            "holdout_pred.npy": "holdout_prediction",
            "holdout.json": "holdout_evidence",
        },
    )
    expected_holdout: dict[str, object] = {"rows": 2, "score": 0.0}

    def write_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        (out_dir / "model.joblib").write_bytes(b"model-bytes")
        (out_dir / "submission.csv").write_text("id,target\n1,5.0\n2,5.0\n", encoding="utf-8")
        np.save(out_dir / "holdout_pred.npy", np.array([5.0, 5.0], dtype=np.float64))
        (out_dir / "holdout.json").write_text(json.dumps(expected_holdout), encoding="utf-8")

    def valid_reload(out_dir: Path, rec: CheckRecorder) -> None:
        rec.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="saved",
            left=np.array([5.0, 5.0]),
            right_label="reloaded",
            right=np.array([5.0, 5.0]),
            subject_paths={
                "model.joblib": out_dir / "model.joblib",
                "submission.csv": out_dir / "submission.csv",
            },
        )

    # 1. holdout.json の 1 キー不一致を拒否
    holdout_mismatch_rec = ReconcilerContract(
        reconciler_id="holdout_mismatch",
        source=_qg_contract_source(),
        build_expected=_reconcile_holdout_mismatch,
    )
    holdout_ok_rec = ReconcilerContract(
        reconciler_id="holdout_ok",
        source=_qg_contract_source(),
        build_expected=_reconcile_holdout_zero,
    )

    with pytest.raises(ValueError, match=r"不一致|許容差"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=("model.joblib", "submission.csv", "holdout.json"),
            validate_outputs=lambda _: None,
            check_outputs=valid_reload,
            artifact_contract=export_contract,
            reconcilers={"holdout.json": holdout_mismatch_rec},
        )

    # 2. export_reload 未実行を拒否
    with pytest.raises(ValueError, match="export_reload"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=("model.joblib", "submission.csv", "holdout.json"),
            validate_outputs=lambda _: None,
            artifact_contract=export_contract,
            reconcilers={"holdout.json": holdout_ok_rec},
        )

    # 3. export_reload を data_hash のみ（公開成果物に紐付けず）で形式充足しようとすると拒否
    def fake_reload(_out_dir: Path, rec: CheckRecorder) -> None:
        rec.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="saved",
            left=np.array([5.0, 5.0]),
            right_label="reloaded",
            right=np.array([5.0, 5.0]),
            subject_hashes={"data_hash": V3_DATA_HASH},
        )

    with pytest.raises(ValueError, match="公開成果物"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=("model.joblib", "submission.csv", "holdout.json"),
            validate_outputs=lambda _: None,
            check_outputs=fake_reload,
            artifact_contract=export_contract,
            reconcilers={"holdout.json": holdout_ok_rec},
        )

    # 4. export_reload パリティ違反（1 行改変）を拒否
    def failing_reload(out_dir: Path, rec: CheckRecorder) -> None:
        rec.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="saved",
            left=np.array([5.0, 5.0]),
            right_label="reloaded",
            right=np.array([5.0, 5.1]),
            subject_paths={
                "model.joblib": out_dir / "model.joblib",
                "submission.csv": out_dir / "submission.csv",
            },
        )

    with pytest.raises(ValueError, match="パリティ違反"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=("model.joblib", "submission.csv", "holdout.json"),
            validate_outputs=lambda _: None,
            check_outputs=failing_reload,
            artifact_contract=export_contract,
            reconcilers={"holdout.json": holdout_ok_rec},
        )

    # 5. 別 export run_id 用の recorder 流用を拒否
    wrong_rec = create_export_recorder(store, "other_export", source)
    with pytest.raises(ValueError, match="別 run"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=("model.joblib", "submission.csv", "holdout.json"),
            validate_outputs=lambda _: None,
            recorder=wrong_rec,
            check_outputs=valid_reload,
            artifact_contract=export_contract,
            reconcilers={"holdout.json": holdout_ok_rec},
        )

    export_store = RunStore(tmp_path / "outputs" / "exports")
    assert export_store.records() == []
    assert export_store.orphans() == []


def test_v3_policy_guards_static_imports_anti_downgrade_and_weakening(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    plan = SelectionPlan(("E00", "E01"), configuration={"variants": {"E00": "a", "E01": "b"}})

    # 構造的必須検査の not_applicable 免除を拒否
    _write_v3_marker(tmp_path, not_applicable={"artifact_schema": "skip"})
    with pytest.raises(ValueError, match="構造的に必須な検査"):
        load_gate_policy(store)

    # external_evaluation="unavailable" は理由と uses_holdout=true が必須
    _write_v3_marker(tmp_path, external_evaluation="unavailable", uses_holdout=False)
    with pytest.raises(ValueError, match="external_evaluation_reason"):
        load_gate_policy(store)
    _write_v3_marker(
        tmp_path,
        external_evaluation="unavailable",
        external_evaluation_reason="Kaggle API deprecated",
        uses_holdout=False,
    )
    with pytest.raises(ValueError, match="uses_holdout"):
        load_gate_policy(store)

    # quality-gates.toml が SourceSpec.files に無いと拒否
    _write_v3_marker(tmp_path)
    source_no_marker = _v3_source(tmp_path, include_marker=False)
    with (
        pytest.raises(ValueError, match=r"quality-gates\.toml"),
        reserve_cv(store, "E00", source_no_marker, {}, plan),
    ):
        pass

    # 要求 A: transformers import あり + uses_pretrained_model=false を拒否
    source_hf = _v3_source(tmp_path, code="import transformers\n")
    with (
        pytest.raises(ValueError, match="事前学習モデル関連ライブラリ"),
        reserve_cv(store, "E00", source_hf, {}, plan),
    ):
        pass

    # TYPE_CHECKING 内のみの import では誤拒否しない
    source_tc = _v3_source(
        tmp_path,
        code="from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import transformers\n",
    )
    with reserve_cv(store, "E00", source_tc, {}, plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source_tc,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )

    # 要求 F: v3 公開後に quality-gates.toml を v2 へ降格すると reserve / verify / select が拒否
    (tmp_path / QUALITY_GATE_MARKER).write_text("version = 2\n", encoding="utf-8")
    with (
        pytest.raises(ValueError, match="降格"),
        reserve_cv(store, "E01", source_tc, {}, plan),
    ):
        pass
    with pytest.raises(ValueError, match="降格"):
        verify_cv_run(store, "E00", V3_ASSESS)

    # ポリシー弱体化監査ヘルパ
    strict_policy = GatePolicy(
        version=3,
        uses_pretrained_model=True,
        has_postprocessing=True,
        required_invariants=("causal_order",),
    )
    weakened = GatePolicy(
        version=3,
        uses_pretrained_model=False,
        has_postprocessing=True,
        required_invariants=(),
        not_applicable={"pre_postprocess": "later"},
    )
    findings = audit_policy_transition(strict_policy, weakened)
    assert len(findings) == 3
    with pytest.raises(ValueError, match="弱体化"):
        assert_no_policy_weakening(strict_policy, weakened)
    with pytest.raises(ValueError, match="降格"):
        assert_no_policy_weakening(strict_policy, GatePolicy(version=2))


def test_v1_v2_compatibility_and_cross_version_dependency_rules(tmp_path: Path) -> None:
    # 1. v2 の親 run は従来フォーマットのまま（gate_version / assurance を含まない）
    comp = tmp_path / "comp"
    comp.mkdir()
    (comp / QUALITY_GATE_MARKER).write_text("version = 2\n", encoding="utf-8")
    store = RunStore(comp)
    v2_contract = ExecutionContract(V3_DATA_HASH, {"recipe": "v2_parent"})
    v2_source = _v3_source(comp, training={"recipe": "v2_parent"}, include_marker=False)
    v2_plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "v2_parent"}})
    with reserve_cv(store, "E00", v2_source, {}, v2_plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=v2_source,
            before_training=start,
            assess=V3_ASSESS,
        )
    v2_evidence = json.loads(
        store.artifact_path("E00", "cv_evidence.json").read_text(encoding="utf-8")
    )
    assert "gate_version" not in v2_evidence
    assert "assurance" not in v2_evidence

    # 2. v3 へアップグレード後、v2 親 run を依存契約照合つきで再利用できる
    _write_v3_marker(comp)
    v3_source = _v3_source(comp, training={"recipe": "v3_child"})
    v3_plan = SelectionPlan(("E01",), configuration={"variants": {"E01": "v3_child"}})
    with reserve_cv(
        store,
        "E01",
        v3_source,
        store.input_hashes("E00", "oof.npy"),
        v3_plan,
        dependency_contracts={"E00": v2_contract},
    ) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E01", inputs=store.input_hashes("E00", "oof.npy")),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=v3_source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    assert verify_cv_run(store, "E01", V3_ASSESS).run_id == "E01"

    # 3. 混在候補（v2 + v3）での v3 export は候補のバージョン不一致として拒否
    mixed_comp = tmp_path / "mixed_comp"
    mixed_comp.mkdir()
    (mixed_comp / QUALITY_GATE_MARKER).write_text("version = 2\n", encoding="utf-8")
    mixed_store = RunStore(mixed_comp)
    mixed_plan = SelectionPlan(
        ("E00", "E01"), configuration={"variants": {"E00": "v2", "E01": "v3"}}
    )
    src_m_v2 = _v3_source(mixed_comp, training={"recipe": "v2"}, include_marker=False)
    with reserve_cv(mixed_store, "E00", src_m_v2, {}, mixed_plan) as (res, start):
        publish_gated_cv(
            mixed_store,
            res,
            _v3_record("E00", error=1.0),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 6.0, 6.0], dtype=np.float64)),
            source=src_m_v2,
            before_training=start,
            assess=V3_ASSESS,
        )
    _write_v3_marker(mixed_comp)
    src_m_v3 = _v3_source(mixed_comp, training={"recipe": "v3"})
    with reserve_cv(mixed_store, "E01", src_m_v3, {}, mixed_plan) as (res, start):
        publish_gated_cv(
            mixed_store,
            res,
            _v3_record("E01", error=0.0),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=src_m_v3,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    mixed_receipt = mixed_comp / "selection.json"
    write_selection(mixed_receipt, select_runs(mixed_store, mixed_plan, V3_ASSESS))
    with pytest.raises(ValueError, match="全候補が v3 CV 証跡"):
        publish_export(
            mixed_store,
            "final",
            plan=mixed_plan,
            receipt=mixed_receipt,
            assess=V3_ASSESS,
            source=src_m_v3,
            write=lambda _p, _w: pytest.fail("混在候補で export を開始してはいけない"),
            required_outputs=("submission.csv",),
            validate_outputs=lambda _: None,
            artifact_contract=ArtifactContract(
                rules={"submission.csv": TableSchema(columns=("id", "target"))}
            ),
        )

    # 4. v1 親 run への v3 依存は実行契約欠落のため fail-closed 拒否
    comp_v1 = tmp_path / "comp_v1"
    comp_v1.mkdir()
    (comp_v1 / QUALITY_GATE_MARKER).write_text("version = 1\n", encoding="utf-8")
    store_v1 = RunStore(comp_v1)
    (comp_v1 / "model.py").write_text("X = 1\n", encoding="utf-8")
    src_v1 = SourceSpec(comp_v1, ("model.py",), {"seed": 42})
    with reserve_cv(store_v1, "E00", src_v1, {}) as (res, start):
        publish_gated_cv(
            store_v1,
            res,
            _record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=src_v1,
            before_training=start,
            assess=ASSESS,
        )
    _write_v3_marker(comp_v1)
    src_v3 = _v3_source(comp_v1)
    plan_v3 = SelectionPlan(("E01",), configuration={"variants": {"E01": "child"}})
    with (
        pytest.raises(ValueError, match="実行契約"),
        reserve_cv(
            store_v1,
            "E01",
            src_v3,
            store_v1.input_hashes("E00", "oof.npy"),
            plan_v3,
            dependency_contracts={"E00": v2_contract},
        ),
    ):
        pass


def test_v3_publish_cv_run_integration(tmp_path: Path) -> None:
    _write_v3_marker(tmp_path)
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})
    evaluation = Evaluation(
        competition_id="test",
        metric="mae",
        greater_is_better=False,
        score=lambda y, p: float(np.abs(y - p).mean()),
        data_hash=V3_DATA_HASH,
        split_version="ts",
        split_hash=array_sha256(split_roles(len(Y), SPLITS)),
        seed=42,
    )
    trial = Trial(
        hypothesis="h",
        changed_one_thing="c",
        model="m",
        data_version="v1",
    )
    result = CrossFitResult(
        oof=np.array([np.nan, 5.0, 5.0], dtype=np.float64),
        query=np.array([5.0, 5.0], dtype=np.float64),
        infos=[{"fold": 0}, {"fold": 1}],
    )
    contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema((3,), "float64", finite="masked", min_value=0.0, max_value=10.0),
            "test.npy": ArraySchema((2,), "float64", finite="all", min_value=0.0, max_value=10.0),
            "fold_info.json": JsonSchema(root_type="array", min_items=2, max_items=2),
        }
    )

    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        publish_cv_run(
            store,
            res,
            evaluation,
            trial,
            Y,
            SPLITS,
            result,
            0.1,
            lambda _: None,
            gate=(source, start, (3,)),
            artifact_contract=contract,
            oof_dtype="float64",
            oof_range=(0.0, 10.0),
        )
    assert verify_cv_run(store, "E00", V3_ASSESS).run_id == "E00"


def test_targeted_mutation_non_self_referential_permutation_adequacy() -> None:
    """G305 の異常対照の例: 内容依存モックにより逆写像の向き反転を必ず検出する。"""
    # 各選択肢の真のスコアを内容（テキスト）で決定（位置依存にしない）
    content_scores = {"opt_A": 1.0, "opt_B": 4.0, "opt_C": 2.0, "opt_D": 5.0, "opt_E": 3.0}
    options = ["opt_A", "opt_B", "opt_C", "opt_D", "opt_E"]
    expected = np.array([1.0, 4.0, 2.0, 5.0, 3.0], dtype=np.float64)

    def aggregate(inverse_sign: int) -> np.ndarray:
        accum = np.zeros(5, dtype=np.float64)
        for shift in range(5):
            rotated = options[shift:] + options[:shift]
            logits = np.array([content_scores[opt] for opt in rotated], dtype=np.float64)
            # 正しい逆写像は (pos + shift) % 5、誤った逆写像は (pos - shift) % 5
            restored = np.zeros(5, dtype=np.float64)
            for pos in range(5):
                restored[(pos + inverse_sign * shift) % 5] = logits[pos]
            accum += restored
        return accum / 5.0

    # 正常対照: 真の逆写像 (+1) は独立参照値と一致
    assert np.allclose(aggregate(+1), expected)
    # 異常対照: 向き反転 (-1) や変換省略 (0) は必ず検出される
    assert not np.allclose(aggregate(-1), expected)
    assert not np.allclose(aggregate(0), expected)


# --- Phase B.2: 実公開経路ネガティブ・ポジティブテスト（P1-1〜P1-4, P2-4, P2-6） ---


def test_p1_1_publish_paths_reject_wrong_kind_boundary_and_non_parity_checks(
    tmp_path: Path,
) -> None:
    _write_v3_marker(
        tmp_path,
        uses_pretrained_model=True,
        has_postprocessing=True,
        has_dual_execution_path=True,
    )
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"weights")
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})

    # 1. execution_path_parity を通常 run(..., kind="invariant") や run(..., kind="parity") で偽装不可
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        assert start.recorder is not None
        start.recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"weights": weights},
            check=lambda: {"ok": True},
        )
        start.recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": V3_DATA_HASH},
            check=lambda: {"ok": True},
        )
        with pytest.raises(ValueError, match=r"kind|verify_parity"):
            start.recorder.run(
                "execution_path_parity",
                kind="invariant",
                boundary="feature_build",
                subject_hashes={"data_hash": V3_DATA_HASH},
                check=lambda: {"fake": True},
            )
        # 例外を握りつぶして公開しても必ず拒否され、正式 run は公開されない
        with pytest.raises(ValueError, match="失敗した検査"):
            publish_gated_cv(
                store,
                res,
                _v3_record("E00"),
                lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
                source=source,
                before_training=start,
                assess=V3_ASSESS,
                artifact_contract=_cv_contract(),
                valid_masks={"oof.npy": V3_VALID_MASK},
            )
    assert store.records() == []

    # 2. 正しい検査で CV 公開 -> export で export_reload を通常 invariant や prepare 境界で偽装不可
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        assert start.recorder is not None
        start.recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"weights": weights},
            check=lambda: {"ok": True},
        )
        start.recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": V3_DATA_HASH},
            check=lambda: {"ok": True},
        )
        start.recorder.verify_parity(
            "execution_path_parity",
            boundary="feature_build",
            left_label="local",
            left=np.array([5.0, 5.0]),
            right_label="kaggle",
            right=np.array([5.0, 5.0]),
            subject_hashes={"data_hash": V3_DATA_HASH},
        )
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, V3_ASSESS))

    export_contract = ArtifactContract(
        rules={
            "model.joblib": ValidatorContract(
                validator_id="joblib_v1",
                source=_qg_contract_source(),
                validate=_validate_named_artifact,
            ),
            "submission.csv": TableSchema(columns=("id", "target"), id_column="id"),
        },
        roles={"model.joblib": "model", "submission.csv": "submission"},
    )

    def write_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        (out_dir / "model.joblib").write_bytes(b"m")
        (out_dir / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")

    # 2a. export_reload を通常 run(..., kind="invariant", boundary="prepare") で偽装 -> 拒否
    def spoof_invariant_reload(out_dir: Path, rec: CheckRecorder) -> None:
        rec.run(
            "export_reload",
            kind="invariant",
            boundary="prepare",
            subject_paths={
                "model.joblib": out_dir / "model.joblib",
                "submission.csv": out_dir / "submission.csv",
            },
            check=lambda: {"spoof": True},
        )

    with pytest.raises(ValueError, match="export_reload"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=("model.joblib", "submission.csv"),
            validate_outputs=lambda _: None,
            check_outputs=spoof_invariant_reload,
            artifact_contract=export_contract,
        )

    # 2b. export_reload を verify_parity(..., boundary="prepare") で境界不一致 -> 拒否
    def wrong_boundary_reload(out_dir: Path, rec: CheckRecorder) -> None:
        rec.verify_parity(
            "export_reload",
            boundary="prepare",
            left_label="a",
            left=np.array([5.0]),
            right_label="b",
            right=np.array([5.0]),
            subject_paths={
                "model.joblib": out_dir / "model.joblib",
                "submission.csv": out_dir / "submission.csv",
            },
        )

    with pytest.raises(ValueError, match="boundary"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=("model.joblib", "submission.csv"),
            validate_outputs=lambda _: None,
            check_outputs=wrong_boundary_reload,
            artifact_contract=export_contract,
        )
    assert RunStore(tmp_path / "outputs" / "exports").records() == []


def test_p1_2_reaudit_binds_published_contracts_and_separates_custom_audit(
    tmp_path: Path,
) -> None:
    _write_v3_marker(tmp_path, has_postprocessing=True)
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})

    custom_validator = ValidatorContract(
        validator_id="extra_v1",
        source=_qg_contract_source(),
        settings={"mode": "strict"},
        validate=_validate_named_artifact,
    )
    published_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema((3,), "float64", finite="masked", min_value=0.0, max_value=10.0),
            "extra.bin": custom_validator,
            "metrics.json": JsonSchema(required_keys=("score", "elapsed_sec")),
        }
    )
    published_policy = ReconciliationPolicy(
        tolerances={"score": 1e-9},
        unrecomputable=frozenset({"elapsed_sec"}),
    )
    published_reconciler = ReconcilerContract(
        reconciler_id="metrics_v1",
        source=_qg_contract_source(),
        build_expected=_reconcile_metrics_zero,
        policy=published_policy,
    )

    def _write_cv(p: Path) -> None:
        np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64))
        (p / "extra.bin").write_bytes(b"payload")
        (p / "metrics.json").write_text(
            json.dumps({"score": 0.0, "elapsed_sec": 1.25}), encoding="utf-8"
        )

    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        assert start.recorder is not None
        start.recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": V3_DATA_HASH},
            check=lambda: {"ok": True},
        )
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            _write_cv,
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=published_contract,
            reconcilers={"metrics.json": published_reconciler},
            valid_masks={"oof.npy": V3_VALID_MASK},
        )

    # 正常対照: 公開時と同一契約なら semantic_reverified 到達、未再実行項目も明示
    rep_ok = audit_cv_run(
        store,
        "E00",
        V3_ASSESS,
        artifact_contract=published_contract,
        reconcilers={"metrics.json": published_reconciler},
        valid_masks={"oof.npy": V3_VALID_MASK},
        require_level="semantic_reverified",
    )
    assert rep_ok.level == "semantic_reverified"
    assert "not_reexecuted:pre_postprocess(invariant@pre_postprocess)" in rep_ok.unverified_aspects

    # 異常対照 1: dtype 変更
    with pytest.raises(ValueError, match="ArtifactContract"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=ArtifactContract(
                rules={
                    **published_contract.rules,
                    "oof.npy": ArraySchema(
                        (3,), "float32", finite="masked", min_value=0.0, max_value=10.0
                    ),
                }
            ),
            reconcilers={"metrics.json": published_reconciler},
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )

    # 異常対照 2: shape 変更（(3,) -> (None,) への弱体化）
    with pytest.raises(ValueError, match="ArtifactContract"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=ArtifactContract(
                rules={
                    **published_contract.rules,
                    "oof.npy": ArraySchema(
                        (None,), "float64", finite="masked", min_value=0.0, max_value=10.0
                    ),
                }
            ),
            reconcilers={"metrics.json": published_reconciler},
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )

    # 異常対照 3: 値域制限変更（max_value=10.0 -> None）
    with pytest.raises(ValueError, match="ArtifactContract"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=ArtifactContract(
                rules={
                    **published_contract.rules,
                    "oof.npy": ArraySchema((3,), "float64", finite="masked", min_value=0.0),
                }
            ),
            reconcilers={"metrics.json": published_reconciler},
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )

    # 異常対照 4: 有限性モード変更（masked -> allow_nan）
    with pytest.raises(ValueError, match="ArtifactContract"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=ArtifactContract(
                rules={
                    **published_contract.rules,
                    "oof.npy": ArraySchema(
                        (3,), "float64", finite="allow_nan", min_value=0.0, max_value=10.0
                    ),
                }
            ),
            reconcilers={"metrics.json": published_reconciler},
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )

    # 異常対照 5: 数値許容差変更（1e-9 -> 1e-2）
    with pytest.raises(ValueError, match="ReconciliationPolicy"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=published_contract,
            reconcilers={
                "metrics.json": ReconcilerContract(
                    reconciler_id="metrics_v1",
                    source=_qg_contract_source(),
                    build_expected=_reconcile_metrics_zero,
                    policy=ReconciliationPolicy(
                        tolerances={"score": 1e-2},
                        unrecomputable=frozenset({"elapsed_sec"}),
                    ),
                )
            },
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )

    # 異常対照 6: unrecomputable 項目変更（score も免除に追加）
    with pytest.raises(ValueError, match="ReconciliationPolicy"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=published_contract,
            reconcilers={
                "metrics.json": ReconcilerContract(
                    reconciler_id="metrics_v1",
                    source=_qg_contract_source(),
                    build_expected=_reconcile_metrics_empty,
                    policy=ReconciliationPolicy(
                        tolerances={"score": 1e-9},
                        unrecomputable=frozenset({"elapsed_sec", "score"}),
                    ),
                )
            },
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )

    # 異常対照 7: カスタム validator 契約変更
    with pytest.raises(ValueError, match="ArtifactContract"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=ArtifactContract(
                rules={
                    **published_contract.rules,
                    "extra.bin": ValidatorContract(
                        validator_id="extra_v1",
                        source=_qg_contract_source(),
                        settings={"mode": "relaxed"},
                        validate=_validate_named_artifact,
                    ),
                }
            ),
            reconcilers={"metrics.json": published_reconciler},
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )

    # 異常対照 8: valid_mask 変更
    with pytest.raises(ValueError, match="valid_masks"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=published_contract,
            reconcilers={"metrics.json": published_reconciler},
            valid_masks={"oof.npy": np.array([True, True, True])},
            require_level="semantic_reverified",
        )

    # 別契約による追加監査（audit_mode="custom_audit"）は semantic_reverified と区別される
    weaker_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema((3,), "float64", finite="allow_nan"),
            "extra.bin": custom_validator,
            "metrics.json": JsonSchema(required_keys=("score",)),
        }
    )
    rep_custom = audit_cv_run(
        store,
        "E00",
        V3_ASSESS,
        artifact_contract=weaker_contract,
        audit_mode="custom_audit",
    )
    assert rep_custom.level == "custom_audited"
    assert "published_contract_reverification" in rep_custom.unverified_aspects
    with pytest.raises(ValueError, match="semantic_reverified"):
        audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=weaker_contract,
            audit_mode="custom_audit",
            require_level="semantic_reverified",
        )


def test_p1_3_reservation_to_publish_version_lock_export_policy_lock_and_low_level_bypass(
    tmp_path: Path,
) -> None:
    # 1. 最初の v3 予約後に version=2 へ変更 -> write 実行前にバージョン不一致で即拒否（フォールバックなし）
    comp1 = tmp_path / "comp1"
    comp1.mkdir()
    _write_v3_marker(comp1)
    store1 = RunStore(comp1)
    src1 = _v3_source(comp1)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})
    write_called: list[str] = []
    with reserve_cv(store1, "E00", src1, {}, plan) as (res, start):
        (comp1 / "quality-gates.toml").write_text("version = 2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="バージョン"):
            publish_gated_cv(
                store1,
                res,
                _v3_record("E00"),
                lambda p: write_called.append("ran") and None,
                source=src1,
                before_training=start,
                assess=V3_ASSESS,
                artifact_contract=_cv_contract(),
                valid_masks={"oof.npy": V3_VALID_MASK},
            )
    assert write_called == [] and store1.records() == []

    # 2. 最初の v3 予約後にマーカー削除 -> write 実行前に即拒否
    comp2 = tmp_path / "comp2"
    comp2.mkdir()
    _write_v3_marker(comp2)
    store2 = RunStore(comp2)
    src2 = _v3_source(comp2)
    with reserve_cv(store2, "E00", src2, {}, plan) as (res, start):
        (comp2 / "quality-gates.toml").unlink()
        with pytest.raises(ValueError, match="バージョン"):
            publish_gated_cv(
                store2,
                res,
                _v3_record("E00"),
                lambda p: write_called.append("ran2") and None,
                source=src2,
                before_training=start,
                assess=V3_ASSESS,
                artifact_contract=_cv_contract(),
                valid_masks={"oof.npy": V3_VALID_MASK},
            )
    assert write_called == [] and store2.records() == []

    # 3. v2 予約後に version=3 へ変更 -> write 実行前に即拒否
    comp3 = tmp_path / "comp3"
    comp3.mkdir()
    (comp3 / "quality-gates.toml").write_text("version = 2\n", encoding="utf-8")
    (comp3 / "train.py").write_text("x = 1\n", encoding="utf-8")
    store3 = RunStore(comp3)
    src3 = SourceSpec(
        comp3,
        ("train.py",),
        {"seed": 42},
        execution=ExecutionContract(V3_DATA_HASH, {"recipe": "v2"}),
    )
    with reserve_cv(store3, "E00", src3, {}, plan) as (res, start):
        _write_v3_marker(comp3)
        with pytest.raises(ValueError, match="バージョン"):
            publish_gated_cv(
                store3,
                res,
                _v3_record("E00"),
                lambda p: write_called.append("ran3") and None,
                source=src3,
                before_training=start,
                assess=V3_ASSESS,
            )
    assert write_called == [] and store3.records() == []

    # 4. 低レベル RunStore.publish による v3 CV / export 迂回を拒否
    comp4 = tmp_path / "comp4"
    comp4.mkdir()
    _write_v3_marker(comp4)
    store4 = RunStore(comp4)
    with store4.reserve("E00") as res, pytest.raises(ValueError, match="publish_gated_cv"):
        store4.publish(
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            seal=("cv_evidence.json", lambda _a: '{"fake": true}'),
        )
    assert store4.records() == []

    def _write_sub(p: Path) -> None:
        (p / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")

    export_store4 = RunStore(comp4 / "outputs" / "exports")
    with (
        export_store4.reserve("final") as exp_res,
        pytest.raises(ValueError, match="publish_export"),
    ):
        export_store4.publish(
            exp_res,
            _v3_record("final"),
            _write_sub,
            seal=("export_evidence.json", lambda _a: '{"fake": true}'),
        )
    assert export_store4.records() == []

    # 5. 正常な予約からの正常公開 + export 生成中のゲートポリシー変更拒否
    src4 = _v3_source(comp4)
    with reserve_cv(store4, "E00", src4, {}, plan) as (res, start):
        publish_gated_cv(
            store4,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=src4,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    assert len(store4.records()) == 1
    receipt4 = comp4 / "selection.json"
    write_selection(receipt4, select_runs(store4, plan, V3_ASSESS))

    def mutate_policy_during_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        (out_dir / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")
        _write_v3_marker(comp4, has_postprocessing=True)

    with pytest.raises(ValueError, match=r"quality-gates\.toml が変更"):
        publish_export(
            store4,
            "final",
            plan=plan,
            receipt=receipt4,
            assess=V3_ASSESS,
            source=src4,
            write=mutate_policy_during_export,
            required_outputs=("submission.csv",),
            validate_outputs=lambda _: None,
            artifact_contract=ArtifactContract(
                rules={"submission.csv": TableSchema(columns=("id", "target"), id_column="id")},
                roles={"submission.csv": "submission"},
            ),
        )
    assert export_store4.records() == []


def test_p1_4_holdout_requires_prediction_and_evidence_roles_and_reconciliation(
    tmp_path: Path,
) -> None:
    _write_v3_marker(
        tmp_path,
        uses_holdout=True,
        external_evaluation="unavailable",
        external_evaluation_reason="Late submission closed",
    )
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, V3_ASSESS))

    def _write_meta_only(d: Path, _w: ExperimentRecord) -> None:
        (d / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")
        (d / "meta.json").write_text('{"ok": true}', encoding="utf-8")

    def _write_evid_only(d: Path, _w: ExperimentRecord) -> None:
        (d / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")
        (d / "holdout.json").write_text('{"score": 0.0}', encoding="utf-8")

    def _write_pred_only(d: Path, _w: ExperimentRecord) -> None:
        (d / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")
        np.save(d / "holdout_pred.npy", np.array([5.0], dtype=np.float64))

    def _write_full_holdout(d: Path, _w: ExperimentRecord) -> None:
        (d / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")
        np.save(d / "holdout_pred.npy", np.array([5.0], dtype=np.float64))
        (d / "alt_eval.json").write_text('{"score": 0.0, "n": 1}', encoding="utf-8")

    # 1. ホールドアウト成果物が一切無く、無関係な meta.json だけを照合 -> 拒否
    with pytest.raises(ValueError, match="holdout_prediction"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=_write_meta_only,
            required_outputs=("submission.csv", "meta.json"),
            validate_outputs=lambda _: None,
            artifact_contract=ArtifactContract(
                rules={
                    "submission.csv": TableSchema(columns=("id", "target"), id_column="id"),
                    "meta.json": JsonSchema(required_keys=("ok",)),
                },
                roles={"submission.csv": "submission"},
            ),
            reconcilers={
                "meta.json": ReconcilerContract(
                    reconciler_id="meta_v1",
                    source=_qg_contract_source(),
                    build_expected=_reconcile_meta_ok,
                )
            },
        )

    # 2. holdout_evidence だけで holdout_prediction が存在しない -> 拒否
    with pytest.raises(ValueError, match="holdout_prediction"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=_write_evid_only,
            required_outputs=("submission.csv", "holdout.json"),
            validate_outputs=lambda _: None,
            artifact_contract=ArtifactContract(
                rules={
                    "submission.csv": TableSchema(columns=("id", "target"), id_column="id"),
                    "holdout.json": JsonSchema(required_keys=("score",)),
                },
                roles={"submission.csv": "submission", "holdout.json": "holdout_evidence"},
            ),
            reconcilers={
                "holdout.json": ReconcilerContract(
                    reconciler_id="holdout_score_v1",
                    source=_qg_contract_source(),
                    build_expected=_reconcile_holdout_score_only,
                )
            },
        )

    # 3. holdout_prediction だけで holdout_evidence が存在しない -> 拒否
    with pytest.raises(ValueError, match="holdout_evidence"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=_write_pred_only,
            required_outputs=("submission.csv", "holdout_pred.npy"),
            validate_outputs=lambda _: None,
            artifact_contract=ArtifactContract(
                rules={
                    "submission.csv": TableSchema(columns=("id", "target"), id_column="id"),
                    "holdout_pred.npy": ArraySchema((1,), "float64"),
                },
                roles={
                    "submission.csv": "submission",
                    "holdout_pred.npy": "holdout_prediction",
                },
            ),
        )
    assert RunStore(tmp_path / "outputs" / "exports").records() == []

    # 4. 正常対照: holdout_prediction + holdout_evidence + reconciler が揃えば公開成功
    final = publish_export(
        store,
        "final",
        plan=plan,
        receipt=receipt,
        assess=V3_ASSESS,
        source=source,
        write=_write_full_holdout,
        required_outputs=("submission.csv", "holdout_pred.npy", "alt_eval.json"),
        validate_outputs=lambda _: None,
        artifact_contract=ArtifactContract(
            rules={
                "submission.csv": TableSchema(columns=("id", "target"), id_column="id"),
                "holdout_pred.npy": ArraySchema((1,), "float64"),
                "alt_eval.json": JsonSchema(required_keys=("score", "n")),
            },
            roles={
                "submission.csv": "submission",
                "holdout_pred.npy": "holdout_prediction",
                "alt_eval.json": "holdout_evidence",
            },
        ),
        reconcilers={
            "alt_eval.json": ReconcilerContract(
                reconciler_id="alt_eval_v1",
                source=_qg_contract_source(),
                build_expected=_reconcile_alt_eval,
            )
        },
    )
    assert (final / "export_evidence.json").is_file()


@pytest.mark.parametrize("model_file", ["weights.npy", "model_state.json", "model.custom"])
def test_p2_4_explicit_model_role_forces_export_reload_for_any_format(
    tmp_path: Path, model_file: str
) -> None:
    _write_v3_marker(tmp_path)
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, V3_ASSESS))

    if model_file.endswith(".npy"):
        model_rule: ArtifactRule = ArraySchema((2,), "float64")
    elif model_file.endswith(".json"):
        model_rule = JsonSchema(required_keys=("coef",))
    else:
        model_rule = ValidatorContract(
            validator_id="custom_fmt",
            source=_qg_contract_source(),
            validate=_validate_named_artifact,
        )

    contract = ArtifactContract(
        rules={
            model_file: model_rule,
            "submission.csv": TableSchema(columns=("id", "target"), id_column="id"),
        },
        roles={model_file: "model", "submission.csv": "submission"},
    )

    def write_export(out_dir: Path, _w: ExperimentRecord) -> None:
        if model_file.endswith(".npy"):
            np.save(out_dir / model_file, np.array([1.0, 2.0], dtype=np.float64))
        elif model_file.endswith(".json"):
            (out_dir / model_file).write_text('{"coef": [1.0, 2.0]}', encoding="utf-8")
        else:
            (out_dir / model_file).write_bytes(b"custom-model-bytes")
        (out_dir / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")

    # 異常対照: 拡張子が .npy / .json / .custom でも role="model" があれば export_reload 必須
    with pytest.raises(ValueError, match="export_reload"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=write_export,
            required_outputs=(model_file, "submission.csv"),
            validate_outputs=lambda _: None,
            artifact_contract=contract,
        )
    assert RunStore(tmp_path / "outputs" / "exports").records() == []

    # 正常対照: export_reload を verify_parity で実施すれば公開成功
    def ok_reload(out_dir: Path, rec: CheckRecorder) -> None:
        rec.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="saved",
            left=np.array([5.0]),
            right_label="reloaded",
            right=np.array([5.0]),
            subject_paths={
                model_file: out_dir / model_file,
                "submission.csv": out_dir / "submission.csv",
            },
        )

    final = publish_export(
        store,
        "final",
        plan=plan,
        receipt=receipt,
        assess=V3_ASSESS,
        source=source,
        write=write_export,
        required_outputs=(model_file, "submission.csv"),
        validate_outputs=lambda _: None,
        check_outputs=ok_reload,
        artifact_contract=contract,
    )
    assert (final / "export_evidence.json").is_file()


def test_p2_6_not_applicable_rejects_contradiction_with_true_flags_and_unknown_ids(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path)

    # 1. uses_pretrained_model = true と not_applicable.model_load の矛盾を拒否
    (tmp_path / "quality-gates.toml").write_text(
        "version = 3\n"
        "[v3]\n"
        "uses_pretrained_model = true\n"
        "[v3.not_applicable]\n"
        'model_load = "skip"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="矛盾"):
        load_gate_policy(store)

    # 2. has_postprocessing = true と not_applicable.pre_postprocess の矛盾を拒否
    (tmp_path / "quality-gates.toml").write_text(
        "version = 3\n"
        "[v3]\n"
        "has_postprocessing = true\n"
        "[v3.not_applicable]\n"
        'pre_postprocess = "skip"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="矛盾"):
        load_gate_policy(store)

    # 3. 未知の検査 ID を拒否
    (tmp_path / "quality-gates.toml").write_text(
        'version = 3\n[v3]\n[v3.not_applicable]\nunknown_check_id = "bogus"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="未知の検査 ID"):
        load_gate_policy(store)

    # 4. 正常対照: uses_pretrained_model = false で理由付き model_load 適用除外は許可
    (tmp_path / "quality-gates.toml").write_text(
        "version = 3\n"
        "[v3]\n"
        "uses_pretrained_model = false\n"
        "[v3.not_applicable]\n"
        'model_load = "tokenizer utility only"\n',
        encoding="utf-8",
    )
    loaded = load_gate_policy(store)
    assert loaded is not None and loaded.not_applicable == {"model_load": "tokenizer utility only"}


# --- Phase B.3: 実公開経路・再監査・RunStore 低レベル防御テスト ---


_b3_mutator_hook: Callable[[], None] | None = None


def _b3_mutating_validator(path: Path) -> dict[str, str]:
    if _b3_mutator_hook is not None:
        _b3_mutator_hook()
    return {path.name: file_sha256(path)}


def _b3_mutating_reconciler(_directory: Path) -> dict[str, object]:
    if _b3_mutator_hook is not None:
        _b3_mutator_hook()
    return {"score": 0.0}


def _load_temp_qg_module(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(module_name, None)
    return mod


def test_b3_p1_1_formal_publish_and_reaudit_bind_effective_validator_and_reconciler_contracts(
    tmp_path: Path,
) -> None:
    _write_v3_marker(tmp_path)
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})

    (tmp_path / "val_helper.py").write_text("MULTIPLIER = 1\n", encoding="utf-8")
    val_mod_path = tmp_path / "custom_checks.py"
    val_mod_path.write_text(
        "from pathlib import Path\n"
        "import val_helper\n"
        "from kumite.provenance import file_sha256\n\n"
        "def check_extra_a(path: Path, min_bytes: int = 1) -> dict[str, str]:\n"
        "    assert path.stat().st_size >= min_bytes * val_helper.MULTIPLIER\n"
        "    return {path.name: file_sha256(path)}\n\n"
        "def check_extra_b(path: Path, min_bytes: int = 1) -> dict[str, str]:\n"
        "    assert path.stat().st_size >= min_bytes * val_helper.MULTIPLIER\n"
        "    return {path.name: file_sha256(path)}\n\n"
        "def build_metrics_a(_dir: Path, offset: float = 0.0) -> dict[str, object]:\n"
        "    return {'score': offset * val_helper.MULTIPLIER}\n\n"
        "def build_metrics_b(_dir: Path, offset: float = 0.0) -> dict[str, object]:\n"
        "    return {'score': offset * val_helper.MULTIPLIER}\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(tmp_path))
    try:
        mod = _load_temp_qg_module("b3_qg_custom_checks", val_mod_path)
        check_src = SourceSpec(tmp_path, ("custom_checks.py", "val_helper.py"), {"v": 1})

        # 異常対照: 未ラップの動的 lambda は v3 正式公開で拒否
        with (
            reserve_cv(store, "E00", source, {}, plan) as (res, start),
            pytest.raises(ValueError, match="ValidatorContract"),
        ):
            publish_gated_cv(
                store,
                res,
                _v3_record("E00"),
                lambda p: (
                    np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
                    (p / "extra.bin").write_bytes(b"ok"),
                )[0],
                source=source,
                before_training=start,
                assess=V3_ASSESS,
                artifact_contract=ArtifactContract(
                    rules={
                        "oof.npy": ArraySchema((3,), "float64", finite="masked"),
                        "extra.bin": lambda p: {"extra.bin": file_sha256(p)},
                    }
                ),
                valid_masks={"oof.npy": V3_VALID_MASK},
            )
        assert store.records() == []

        # 正常対照: ValidatorContract / ReconcilerContract による正式公開と published_contract 再監査
        vc_a = ValidatorContract(
            validator_id="extra_check",
            source=check_src,
            validate=mod.check_extra_a,
            settings={"strict": True},
        )
        rc_a = ReconcilerContract(
            reconciler_id="metrics_check",
            source=check_src,
            build_expected=mod.build_metrics_a,
            settings={"scale": 1},
        )
        contract_a = ArtifactContract(
            rules={
                "oof.npy": ArraySchema(
                    (3,), "float64", finite="masked", min_value=0.0, max_value=10.0
                ),
                "extra.bin": vc_a,
                "metrics.json": JsonSchema(required_keys=("score",)),
            }
        )

        def _write_cv(p: Path) -> None:
            np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64))
            (p / "extra.bin").write_bytes(b"payload")
            (p / "metrics.json").write_text('{"score": 0.0}', encoding="utf-8")

        with reserve_cv(store, "E00", source, {}, plan) as (res, start):
            publish_gated_cv(
                store,
                res,
                _v3_record("E00"),
                _write_cv,
                source=source,
                before_training=start,
                assess=V3_ASSESS,
                artifact_contract=contract_a,
                reconcilers={"metrics.json": rc_a},
                valid_masks={"oof.npy": V3_VALID_MASK},
            )

        ok_rep = audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=contract_a,
            reconcilers={"metrics.json": rc_a},
            valid_masks={"oof.npy": V3_VALID_MASK},
            require_level="semantic_reverified",
        )
        assert ok_rep.level == "semantic_reverified"

        # 異常対照 1: 同じ識別子・同じ SourceSpec で実際の検証器・再構築器だけ差し替えると published_contract 再監査で拒否
        vc_b = ValidatorContract(
            validator_id="extra_check",
            source=check_src,
            validate=mod.check_extra_b,
            settings={"strict": True},
        )
        with pytest.raises(ValueError, match="ArtifactContract"):
            audit_cv_run(
                store,
                "E00",
                V3_ASSESS,
                artifact_contract=ArtifactContract(rules={**contract_a.rules, "extra.bin": vc_b}),
                reconcilers={"metrics.json": rc_a},
                valid_masks={"oof.npy": V3_VALID_MASK},
                require_level="semantic_reverified",
            )
        rc_b = ReconcilerContract(
            reconciler_id="metrics_check",
            source=check_src,
            build_expected=mod.build_metrics_b,
            settings={"scale": 1},
        )
        with pytest.raises(ValueError, match=r"ReconciliationPolicy|reconciler"):
            audit_cv_run(
                store,
                "E00",
                V3_ASSESS,
                artifact_contract=contract_a,
                reconcilers={"metrics.json": rc_b},
                valid_masks={"oof.npy": V3_VALID_MASK},
                require_level="semantic_reverified",
            )

        # 異常対照 2: 依存ソース変更後の published_contract 再監査は拒否
        (tmp_path / "val_helper.py").write_text("MULTIPLIER = 2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="ArtifactContract"):
            audit_cv_run(
                store,
                "E00",
                V3_ASSESS,
                artifact_contract=contract_a,
                reconcilers={"metrics.json": rc_a},
                valid_masks={"oof.npy": V3_VALID_MASK},
                require_level="semantic_reverified",
            )
        (tmp_path / "val_helper.py").write_text("MULTIPLIER = 1\n", encoding="utf-8")

        # 動的 lambda は custom_audit でのみ使用でき、水準は custom_audited（semantic_reverified 不可）
        custom_rep = audit_cv_run(
            store,
            "E00",
            V3_ASSESS,
            artifact_contract=ArtifactContract(
                rules={
                    "oof.npy": ArraySchema((3,), "float64", finite="masked"),
                    "extra.bin": lambda p: {"extra.bin": file_sha256(p)},
                    "metrics.json": JsonSchema(required_keys=("score",)),
                }
            ),
            reconcilers={"metrics.json": lambda _: {"score": 0.0}},
            valid_masks={"oof.npy": V3_VALID_MASK},
            audit_mode="custom_audit",
        )
        assert custom_rep.level == "custom_audited"
        assert "published_contract_reverification" in custom_rep.unverified_aspects
    finally:
        sys.path.remove(str(tmp_path))


def test_b3_p1_2_cv_and_export_and_reaudit_reject_mid_execution_contract_mutations(
    tmp_path: Path,
) -> None:
    global _b3_mutator_hook
    _write_v3_marker(tmp_path)
    store = RunStore(tmp_path)
    source = _v3_source(tmp_path)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})

    def _run_cv_mutation(case_name: str) -> None:
        global _b3_mutator_hook
        v_settings: dict[str, object] = {"strict": True}
        r_settings: dict[str, object] = {"mode": "exact"}
        tolerances: dict[str, float] = {"score": 1e-9}
        policy = ReconciliationPolicy(tolerances=tolerances)
        vc = ValidatorContract(
            validator_id="mut_val",
            source=_qg_contract_source(),
            validate=_b3_mutating_validator,
            settings=v_settings,
        )
        rc = ReconcilerContract(
            reconciler_id="mut_rec",
            source=_qg_contract_source(),
            build_expected=_b3_mutating_reconciler,
            settings=r_settings,
            policy=policy,
        )
        rules: dict[str, ArtifactRule] = {
            "oof.npy": ArraySchema((3,), "float64", finite="masked", min_value=0.0, max_value=10.0),
            "extra.bin": vc,
            "metrics.json": JsonSchema(required_keys=("score",)),
        }
        roles: dict[
            str, Literal["model", "submission", "holdout_prediction", "holdout_evidence", "other"]
        ] = {
            "extra.bin": "other",
        }
        contract = ArtifactContract(rules=rules, roles=roles)
        mask = np.array([False, True, True], dtype=bool)
        masks: dict[str, np.ndarray[Any, Any]] = {"oof.npy": mask}
        reconcilers: dict[str, ReconcilerContract] = {"metrics.json": rc}

        def _mutate() -> None:
            if case_name == "rules_in_write":
                rules["oof.npy"] = ArraySchema((3,), "float64", finite="allow_nan")
            elif case_name == "roles_in_write":
                roles["extra.bin"] = "submission"
            elif case_name == "valid_mask_array_in_write":
                mask[0] = True
            elif case_name == "valid_masks_dict_in_write":
                masks["oof.npy"] = np.array([True, True, True], dtype=bool)
            elif case_name == "tolerances_in_validator":
                tolerances["score"] = 1.0
            elif case_name == "validator_settings_in_validator":
                v_settings["strict"] = False
            elif case_name == "reconciler_settings_in_reconciler":
                r_settings["mode"] = "relaxed"
            elif case_name == "reconcilers_dict_in_reconciler":
                reconcilers.pop("metrics.json", None)

        in_write = case_name.endswith("_in_write")
        _b3_mutator_hook = None if in_write else _mutate

        def _write(p: Path) -> None:
            if in_write:
                _mutate()
            np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64))
            (p / "extra.bin").write_bytes(b"payload")
            (p / "metrics.json").write_text('{"score": 0.0}', encoding="utf-8")

        try:
            with (
                reserve_cv(store, "E00", source, {}, plan) as (res, start),
                pytest.raises(ValueError, match="意味的契約"),
            ):
                publish_gated_cv(
                    store,
                    res,
                    _v3_record("E00"),
                    _write,
                    source=source,
                    before_training=start,
                    assess=V3_ASSESS,
                    artifact_contract=contract,
                    reconcilers=reconcilers,
                    valid_masks=masks,
                )
        finally:
            _b3_mutator_hook = None

    for case in (
        "rules_in_write",
        "roles_in_write",
        "valid_mask_array_in_write",
        "valid_masks_dict_in_write",
        "tolerances_in_validator",
        "validator_settings_in_validator",
        "reconciler_settings_in_reconciler",
        "reconcilers_dict_in_reconciler",
    ):
        _run_cv_mutation(case)

    assert store.records() == []
    assert store.orphans() == []

    # 正常対照: 変更なしなら CV 公開成功
    v_ok_settings: dict[str, object] = {"strict": True}
    r_ok_settings: dict[str, object] = {"mode": "exact"}
    ok_tolerances: dict[str, float] = {"score": 1e-9}
    ok_vc = ValidatorContract(
        validator_id="mut_val",
        source=_qg_contract_source(),
        validate=_b3_mutating_validator,
        settings=v_ok_settings,
    )
    ok_rc = ReconcilerContract(
        reconciler_id="mut_rec",
        source=_qg_contract_source(),
        build_expected=_b3_mutating_reconciler,
        settings=r_ok_settings,
        policy=ReconciliationPolicy(tolerances=ok_tolerances),
    )
    ok_contract = ArtifactContract(
        rules={
            "oof.npy": ArraySchema((3,), "float64", finite="masked", min_value=0.0, max_value=10.0),
            "extra.bin": ok_vc,
            "metrics.json": JsonSchema(required_keys=("score",)),
        }
    )
    ok_mask = np.array([False, True, True], dtype=bool)
    ok_reconcilers: dict[str, ReconcilerContract] = {"metrics.json": ok_rc}

    def _write_clean_cv(p: Path) -> None:
        np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64))
        (p / "extra.bin").write_bytes(b"payload")
        (p / "metrics.json").write_text('{"score": 0.0}', encoding="utf-8")

    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            _write_clean_cv,
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=ok_contract,
            reconcilers=ok_reconcilers,
            valid_masks={"oof.npy": ok_mask},
        )

    # published_contract 再監査の途中で契約が改変される異常対照（CV）
    def _mutate_cv_val_settings() -> None:
        v_ok_settings["strict"] = False

    def _clear_cv_reconcilers() -> None:
        ok_reconcilers.clear()

    try:
        _b3_mutator_hook = _mutate_cv_val_settings
        with pytest.raises(ValueError, match="ArtifactContract"):
            audit_cv_run(
                store,
                "E00",
                V3_ASSESS,
                artifact_contract=ok_contract,
                reconcilers=ok_reconcilers,
                valid_masks={"oof.npy": ok_mask},
                require_level="semantic_reverified",
            )
        v_ok_settings["strict"] = True

        _b3_mutator_hook = _clear_cv_reconcilers
        with pytest.raises(ValueError, match="reconcilers"):
            audit_cv_run(
                store,
                "E00",
                V3_ASSESS,
                artifact_contract=ok_contract,
                reconcilers=ok_reconcilers,
                valid_masks={"oof.npy": ok_mask},
                require_level="semantic_reverified",
            )
        ok_reconcilers["metrics.json"] = ok_rc
    finally:
        _b3_mutator_hook = None

    # export 公開経路での write 中 / validator 中の契約改変も拒否され未公開となること
    receipt = tmp_path / "selection.json"
    write_selection(receipt, select_runs(store, plan, V3_ASSESS))

    exp_v_settings: dict[str, object] = {"strict": True}
    exp_rules: dict[str, ArtifactRule] = {
        "submission.csv": TableSchema(columns=("id", "target"), id_column="id"),
        "extra.dat": ValidatorContract(
            validator_id="exp_val",
            source=_qg_contract_source(),
            validate=_b3_mutating_validator,
            settings=exp_v_settings,
        ),
        "metrics.json": JsonSchema(required_keys=("score",)),
    }
    exp_contract = ArtifactContract(rules=exp_rules, roles={"submission.csv": "submission"})
    exp_rc = ReconcilerContract(
        reconciler_id="exp_rec",
        source=_qg_contract_source(),
        build_expected=_b3_mutating_reconciler,
    )

    def _write_mutating_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        exp_v_settings["strict"] = False
        (out_dir / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")
        (out_dir / "extra.dat").write_bytes(b"ok")
        (out_dir / "metrics.json").write_text('{"score": 0.0}', encoding="utf-8")

    with pytest.raises(ValueError, match="意味的契約"):
        publish_export(
            store,
            "final",
            plan=plan,
            receipt=receipt,
            assess=V3_ASSESS,
            source=source,
            write=_write_mutating_export,
            required_outputs=("submission.csv", "extra.dat", "metrics.json"),
            validate_outputs=lambda _: None,
            artifact_contract=exp_contract,
            reconcilers={"metrics.json": exp_rc},
        )
    exp_v_settings["strict"] = True

    def _write_clean_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        (out_dir / "submission.csv").write_text("id,target\n1,5.0\n", encoding="utf-8")
        (out_dir / "extra.dat").write_bytes(b"ok")
        (out_dir / "metrics.json").write_text('{"score": 0.0}', encoding="utf-8")

    def _mutate_exp_val_settings() -> None:
        exp_v_settings["strict"] = False

    try:
        _b3_mutator_hook = _mutate_exp_val_settings
        with pytest.raises(ValueError, match="意味的契約"):
            publish_export(
                store,
                "final",
                plan=plan,
                receipt=receipt,
                assess=V3_ASSESS,
                source=source,
                write=_write_clean_export,
                required_outputs=("submission.csv", "extra.dat", "metrics.json"),
                validate_outputs=lambda _: None,
                artifact_contract=exp_contract,
                reconcilers={"metrics.json": exp_rc},
            )
    finally:
        _b3_mutator_hook = None
        exp_v_settings["strict"] = True

    export_store = RunStore(tmp_path / "outputs" / "exports")
    assert export_store.records() == []
    assert export_store.orphans() == []

    # 正常対照: 変更なしなら export 公開成功 + published_contract 再監査での途中改変を拒否
    publish_export(
        store,
        "final",
        plan=plan,
        receipt=receipt,
        assess=V3_ASSESS,
        source=source,
        write=_write_clean_export,
        required_outputs=("submission.csv", "extra.dat", "metrics.json"),
        validate_outputs=lambda _: None,
        artifact_contract=exp_contract,
        reconcilers={"metrics.json": exp_rc},
    )
    try:
        _b3_mutator_hook = _mutate_exp_val_settings
        with pytest.raises(ValueError, match="ArtifactContract"):
            audit_export(
                export_store,
                "final",
                artifact_contract=exp_contract,
                reconcilers={"metrics.json": exp_rc},
                require_level="semantic_reverified",
            )
    finally:
        _b3_mutator_hook = None
        exp_v_settings["strict"] = True


def test_b3_p2_2_v3_published_competition_blocks_low_level_after_marker_delete_and_preserves_v1_v2_v3(
    tmp_path: Path,
) -> None:
    # ケース 1 & 2: v3 コンペ
    v3_dir = tmp_path / "v3_comp"
    v3_dir.mkdir()
    marker = _write_v3_marker(v3_dir)
    store = RunStore(v3_dir)
    source = _v3_source(v3_dir)
    plan = SelectionPlan(("E00",), configuration={"variants": {"E00": "base"}})

    # ケース 1: マーカー存在時に低レベル reserve -> マーカー削除 -> 低レベル publish -> 拒否
    with store.reserve("E00") as res:
        marker.unlink()
        with pytest.raises(ValueError, match="publish_gated_cv"):
            store.publish(
                res,
                _v3_record("E00"),
                lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            )
    assert store.records() == []

    # 正常な v3 公開
    _write_v3_marker(v3_dir)
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        publish_gated_cv(
            store,
            res,
            _v3_record("E00"),
            lambda p: np.save(p / "oof.npy", np.array([np.nan, 5.0, 5.0], dtype=np.float64)),
            source=source,
            before_training=start,
            assess=V3_ASSESS,
            artifact_contract=_cv_contract(),
            valid_masks={"oof.npy": V3_VALID_MASK},
        )

    # ケース 2: v3 run 公開済みコンペでマーカーを削除し、低レベル reserve / publish -> 拒否
    marker.unlink()
    with pytest.raises(ValueError, match=r"quality-gates\.toml"), store.reserve("E01"):
        pass
    export_store = RunStore(v3_dir / "outputs" / "exports")
    with pytest.raises(ValueError, match=r"quality-gates\.toml"), export_store.reserve("final"):
        pass
    assert [r.run_id for r in store.records()] == ["E00"]

    # ケース 3: 正常な v1 / v2 公開経路が引き続き動作すること
    for ver in (1, 2):
        comp = tmp_path / f"v{ver}_comp"
        comp.mkdir()
        (comp / QUALITY_GATE_MARKER).write_text(f"version = {ver}\n", encoding="utf-8")
        (comp / "model.py").write_text("M = 1\n", encoding="utf-8")
        s = RunStore(comp)
        src = SourceSpec(
            comp,
            ("model.py",),
            {"ver": ver},
            execution=ExecutionContract(V3_DATA_HASH, {"recipe": "v2"}) if ver == 2 else None,
        )
        p = SelectionPlan(("E00",), configuration={"variants": {"E00": "a"}}) if ver == 2 else None
        rec = _v3_record("E00") if ver == 2 else _record("E00")
        assess_fn = V3_ASSESS if ver == 2 else ASSESS
        with reserve_cv(s, "E00", src, {}, p) as (r, st):
            publish_gated_cv(
                s,
                r,
                rec,
                lambda out: np.save(out / "oof.npy", np.array([np.nan, 5.0, 5.0])),
                source=src,
                before_training=st,
                assess=assess_fn,
            )
        assert [row.run_id for row in s.records()] == ["E00"]


# 実装ガイドの参照経路。公開済みの証跡は tmp_path の合成データに限る。
REFERENCE_ASSESS = dense_oof(
    Y,
    SPLITS,
    lambda y, p: float(np.abs(y - p).mean()),
    expected_shape=(3,),
    data_hash=array_sha256(Y),
)


def _reference_cv(
    root: Path, recipe: str, *, checkpoints: bool = False
) -> tuple[RunStore, SourceSpec, SelectionPlan, Path]:
    root.mkdir()
    _write_v3_marker(root, uses_holdout=True)
    source = replace(
        _v3_source(root, training={"recipe": recipe}),
        execution=ExecutionContract(array_sha256(Y), {"recipe": recipe}),
    )
    store = RunStore(root)
    plan = SelectionPlan(("E00", "E01"), configuration={"recipe": recipe})
    cv_contract = _cv_contract()
    if checkpoints:
        cv_contract = ArtifactContract(
            rules={
                **cv_contract.rules,
                "checkpoint.json": JsonSchema(required_keys=("scale",)),
                "alternate.json": JsonSchema(required_keys=("scale",)),
            }
        )

    def write_cv(path: Path) -> None:
        np.save(path / "oof.npy", np.array([np.nan, 5.0, 5.0]))
        if checkpoints:
            (path / "checkpoint.json").write_text('{"scale": 1, "epoch": 1}', encoding="utf-8")
            (path / "alternate.json").write_text('{"scale": 1, "epoch": 2}', encoding="utf-8")

    for run_id in plan.candidates:
        with reserve_cv(store, run_id, source, {}, plan) as (reservation, start):
            publish_gated_cv(
                store,
                reservation,
                replace(_v3_record(run_id), data_hash=array_sha256(Y)),
                write_cv,
                source=source,
                before_training=start,
                assess=REFERENCE_ASSESS,
                artifact_contract=cv_contract,
                valid_masks={"oof.npy": V3_VALID_MASK},
            )
    receipt = root / "selection.json"
    write_selection(receipt, select_runs(store, plan, REFERENCE_ASSESS))
    return store, source, plan, receipt


def _protected_tree(root: Path) -> dict[Path, bytes | None]:
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.mark.parametrize(
    ("pilot", "mutation"),
    [
        ("organ", "checkpoint"),
        ("organ", "run"),
        ("organ", "data_hash"),
        ("organ", "split_hash"),
        ("organ", "omit_code"),
        ("organ", "swap_code"),
        ("organ", "omit_output"),
        ("organ", "results"),
        ("audio", "parameters"),
        ("audio", "asset"),
        ("audio", "missing_asset"),
        ("audio", "swap_output"),
        ("audio", "analysis_id"),
        ("audio", "competition_id"),
        ("audio", "partial_contract"),
        ("audio", "no_external_outputs"),
    ],
)
def test_reference_analysis_write_and_read_only_verify(
    tmp_path: Path, pilot: str, mutation: str
) -> None:
    root = tmp_path / pilot
    organ = pilot == "organ"
    store, _, plan, receipt = _reference_cv(root, pilot, checkpoints=organ)
    analysis = root / "analysis.json"
    code = root / "analysis.py"
    code.write_text(
        "AGGREGATE = 'count'\
",
        encoding="utf-8",
    )
    other_code = root / "other_analysis.py"
    other_code.write_text(
        "AGGREGATE = 'count'  # same result\
",
        encoding="utf-8",
    )
    asset = root / "threshold.txt"
    asset.write_bytes(b"0.5")
    other_asset = root / "other.txt"
    other_asset.write_bytes(b"0.50")
    asset_digest = file_sha256(asset)
    output_names = () if mutation == "no_external_outputs" else ("rows.txt", "summary.txt")
    for name in output_names:
        (root / name).write_text(name, encoding="utf-8")

    def resolve_inputs() -> AnalysisInputContract:
        winner = verify_selection(store, plan, receipt, REFERENCE_ASSESS).winner
        record = store.record(winner)
        split_hash = array_sha256(split_roles(len(Y), SPLITS))
        data_hash = array_sha256(Y)
        if (record.data_hash, record.split_hash) != (data_hash, split_hash):
            raise ValueError("分析対象のデータまたは分割が違います")
        parameters: dict[str, object] = {"data_hash": data_hash, "split_hash": split_hash}
        names = ("oof.npy", "checkpoint.json") if organ else ("oof.npy",)
        if not organ:
            parameters["threshold"] = float(checked_bytes(asset, asset_digest))
            parameters["asset"] = {asset.name: asset_digest}
        return {
            "analysis_id": "p7",
            "competition_id": pilot,
            "input_runs": {
                winner: {
                    key.split("/", 1)[1]: value
                    for key, value in store.input_hashes(winner, *names).items()
                }
            },
            "code_files": {
                "model.py": file_sha256(root / "model.py"),
                code.name: file_sha256(code),
            },
            "parameters": parameters,
            "external_outputs": {name: file_sha256(root / name) for name in output_names},
        }

    results_calls: list[str] = []

    def compute_results(inputs: AnalysisInputContract) -> Mapping[str, object]:
        results_calls.append("compute")
        winner = next(iter(inputs["input_runs"]))
        oof = store.load_array(winner, "oof.npy")
        if organ:
            checkpoint = store.artifact_path(winner, "checkpoint.json")
            scale = float(json.loads(checkpoint.read_bytes())["scale"])
            return {"positive": int(np.sum(oof[V3_VALID_MASK] * scale >= 0.5))}
        threshold = inputs["parameters"]["threshold"]
        assert isinstance(threshold, float)
        return {"positive": int(np.sum(oof[V3_VALID_MASK] >= threshold))}

    def write() -> None:
        if analysis.exists():
            raise FileExistsError(analysis)
        inputs = resolve_inputs()
        write_analysis_bundle(analysis, AnalysisManifest(**inputs, results=compute_results(inputs)))

    def verify() -> AnalysisVerificationReport:
        inputs = resolve_inputs()
        if mutation == "partial_contract" and results_calls == []:
            # 型検査を通らない呼出（動的入力）も実行時に拒否する。
            incomplete = dict(inputs)
            incomplete.pop("external_outputs")
            inputs = cast(AnalysisInputContract, incomplete)
        return audit_analysis_bundle(
            analysis,
            cv_store=store,
            repo_root=root,
            external_root=root,
            expected_inputs=inputs,
            recompute=lambda _: compute_results(inputs),
            require_level="analysis_reproduced",
        )

    write()
    before = _protected_tree(root)
    report = verify()
    assert results_calls == ["compute", "compute"]
    assert report.level == "analysis_reproduced"
    assert "expected_analysis_inputs" in report.verified_checks
    assert report.manifest.results == {"positive": 2}
    assert set(report.manifest.external_outputs) == set(output_names)
    assert ("external_outputs_hash" in report.verified_checks) == bool(output_names)
    assert ("external_outputs_recomputation" in report.unverified_aspects) == bool(output_names)
    assert _protected_tree(root) == before
    with pytest.raises(FileExistsError):
        write()
    assert _protected_tree(root) == before
    if mutation == "no_external_outputs":
        return

    saved = report.manifest
    winner = next(iter(saved.input_runs))
    inputs = saved.input_runs[winner]
    changed = saved
    if mutation in {"parameters", "data_hash", "split_hash", "asset"}:
        changed_parameters = dict(saved.parameters)
        if mutation == "parameters":
            changed_parameters["threshold"] = 0.4
        elif mutation == "asset":
            assert float(other_asset.read_bytes()) == float(asset.read_bytes())
            changed_parameters["asset"] = {other_asset.name: file_sha256(other_asset)}
        else:
            changed_parameters[mutation] = "0" * 64
        changed = replace(saved, parameters=changed_parameters)
    elif mutation == "run":
        assert np.array_equal(
            store.load_array("E00", "oof.npy"), store.load_array("E01", "oof.npy"), equal_nan=True
        )
        changed = replace(saved, input_runs={"E01": dict(inputs)})
    elif mutation == "checkpoint":
        original = store.artifact_path(winner, "checkpoint.json")
        alternate = store.artifact_path(winner, "alternate.json")
        assert (
            json.loads(original.read_bytes())["scale"]
            == json.loads(alternate.read_bytes())["scale"]
        )
        assert file_sha256(original) != file_sha256(alternate)
        changed = replace(
            saved,
            input_runs={
                winner: {"oof.npy": inputs["oof.npy"], "alternate.json": file_sha256(alternate)}
            },
        )
    elif mutation == "omit_code":
        changed = replace(saved, code_files={"model.py": saved.code_files["model.py"]})
    elif mutation == "swap_code":
        changed = replace(
            saved,
            code_files={
                "model.py": saved.code_files["model.py"],
                other_code.name: file_sha256(other_code),
            },
        )
    elif mutation == "omit_output":
        changed = replace(saved, external_outputs={"rows.txt": saved.external_outputs["rows.txt"]})
    elif mutation == "swap_output":
        alternate = root / "alternate-summary.txt"
        alternate.write_bytes((root / "summary.txt").read_bytes())
        changed = replace(
            saved,
            external_outputs={
                "rows.txt": saved.external_outputs["rows.txt"],
                alternate.name: file_sha256(alternate),
            },
        )
    elif mutation == "results":
        changed = replace(saved, results={"positive": 1})
    elif mutation == "analysis_id":
        changed = replace(saved, analysis_id="other-p7")
    elif mutation == "competition_id":
        changed = replace(saved, competition_id="other")
    elif mutation == "missing_asset":
        asset.unlink()

    if changed != saved:
        # 合成異常対照を、整合した結果ハッシュで保存する。
        write_analysis_bundle(analysis, changed)
    before = _protected_tree(root)
    results_calls.clear()
    if mutation == "missing_asset":
        with pytest.raises(FileNotFoundError):
            verify()
    else:
        # 同じファイルは従来水準では読める。期待契約を指定したときだけ結合を強制する。
        legacy = audit_analysis_bundle(analysis, cv_store=store, repo_root=root, external_root=root)
        assert legacy.level == "analysis_identity"
        assert "expected_analysis_inputs" not in legacy.verified_checks
        with pytest.raises(
            ValueError, match="positive" if mutation == "results" else "分析入力契約"
        ):
            verify()
    assert results_calls == (["compute"] if mutation == "results" else [])
    assert _protected_tree(root) == before


def _reference_holdout_evidence(directory: Path) -> dict[str, object]:
    with (directory / "submission.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # 独立した小型 fixture の期待予測。提出生成側と計算器を共有しない。
    expected = {"h1": 0.75}
    actual = {row["id"]: float(row["target"]) for row in rows}
    prediction = np.load(directory / "holdout.npy")
    if actual != expected or not np.array_equal(prediction, [expected["h1"]]):
        raise ValueError("提出予測が独立リプレイと違います")
    return {"score": float(np.abs(prediction - 1.0).mean())}


def _reference_rle_evidence(directory: Path) -> dict[str, object]:
    with (directory / "submission.csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    start, length = (int(value) for value in row["target"].split())
    mask = np.zeros(4, dtype=np.float64)
    mask[start - 1 : start - 1 + length] = 1
    prediction = np.load(directory / "holdout.npy")
    if (
        row["id"] != "h1"
        or not np.array_equal(mask, [1, 0, 0, 0])
        or not np.array_equal(mask, prediction)
    ):
        raise ValueError("提出予測が独立リプレイと違います")
    return {"score": float(np.abs(mask - np.array([1, 1, 0, 0])).mean())}


@pytest.mark.parametrize("pilot", ["reef", "organ"])
def test_reference_export_binds_selection_before_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pilot: str
) -> None:
    store, source, plan, receipt = _reference_cv(tmp_path / "publish", pilot)
    exports = RunStore(store.competition_dir / "outputs" / "exports")
    organ = pilot == "organ"
    pred = np.array([1.0, 0.0, 0.0, 0.0] if organ else [0.75])
    truth = np.array([1.0, 1.0, 0.0, 0.0] if organ else [1.0])
    valid_csv = "1 1" if organ else "0.75"
    wrong_csv = "2 1" if organ else "0.50"
    contract = ArtifactContract(
        rules={
            "submission.csv": TableSchema(
                ("id", "target"),
                id_column="id",
                expected_ids=("h1",),
                numeric_bounds={} if organ else {"target": (0.0, 1.0)},
            ),
            "holdout.npy": ArraySchema(pred.shape, "float64", min_value=0.0, max_value=1.0),
            "holdout.json": JsonSchema(required_keys=("score",)),
        },
        roles={
            "submission.csv": "submission",
            "holdout.npy": "holdout_prediction",
            "holdout.json": "holdout_evidence",
        },
    )
    reconcilers = {
        "holdout.json": ReconcilerContract(
            reconciler_id="holdout_reference",
            source=_qg_contract_source(),
            build_expected=_reference_rle_evidence if organ else _reference_holdout_evidence,
        )
    }
    events: list[str] = []
    reconcile = ReconcilerContract.__call__

    def observe_reconciler(self: ReconcilerContract, directory: Path) -> Mapping[str, object]:
        if self is reconcilers["holdout.json"]:
            events.append("reconcile")
        return reconcile(self, directory)

    # 契約が指す関数とその指紋を維持し、実際の呼出を観測する。
    monkeypatch.setattr(ReconcilerContract, "__call__", observe_reconciler)

    def publish(run_id: str, selection_path: Path, csv_value: str = valid_csv) -> Path:
        def write(stage: Path, winner: ExperimentRecord) -> None:
            assert winner.run_id == "E00"
            (stage / "submission.csv").write_text(f"id,target\nh1,{csv_value}\n", encoding="utf-8")
            np.save(stage / "holdout.npy", pred)
            score = float(np.abs(pred - truth).mean())
            events.append("generate_score")
            (stage / "holdout.json").write_text(json.dumps({"score": score}), encoding="utf-8")

        return publish_export(
            store,
            run_id,
            plan=plan,
            receipt=selection_path,
            assess=REFERENCE_ASSESS,
            source=source,
            write=write,
            validate_outputs=lambda _: None,
            required_outputs=("submission.csv", "holdout.npy", "holdout.json"),
            artifact_contract=contract,
            reconcilers=reconcilers,
        )

    incomplete = tmp_path / "winner-only.json"
    incomplete.write_text('{"winner":"E00"}', encoding="utf-8")
    with pytest.raises(ValueError, match="選定記録"):
        publish("invalid", incomplete)
    assert events == []
    publish("final", receipt)
    assert events == ["generate_score", "reconcile"]
    events.clear()
    with pytest.raises(ValueError, match="提出予測が独立リプレイと違います"):
        publish("wrong-prediction", receipt, wrong_csv)
    assert events == ["generate_score", "reconcile"]
    assert [record.run_id for record in exports.records()] == ["final"]

    assess_calls: list[str] = []

    def assess_cv(artifact: Artifact, record: ExperimentRecord) -> Scores:
        assess_calls.append(record.run_id)
        return REFERENCE_ASSESS(artifact, record)

    def score_published(current_receipt: Path) -> None:
        selected = verify_selection(store, plan, current_receipt, assess_cv)
        audit = audit_export(
            exports,
            "final",
            artifact_contract=contract,
            reconcilers=reconcilers,
            expected_selection=selected,
            require_level="semantic_reverified",
        )
        assert "expected_export_selection" in audit.verified_checks
        prediction = exports.load_array("final", "holdout.npy")
        assert float(np.abs(prediction - truth).mean()) == 0.25
        events.append("post_score")

    other, _, other_plan, other_receipt = _reference_cv(tmp_path / "other", "alternate")
    selected = verify_selection(store, plan, receipt, REFERENCE_ASSESS)
    alternative = verify_selection(other, other_plan, other_receipt, REFERENCE_ASSESS)
    assert alternative.winner == selected.winner == "E00"
    assert alternative.evidence.keys() == selected.evidence.keys()
    assert alternative.evidence["E00"] != selected.evidence["E00"]

    final = exports.runs_dir / "final"
    log_path = exports.log_path
    evidence_path = final / "export_evidence.json"

    @contextmanager
    def synthetic_export_variant(
        *, sealed_receipt: bytes | None = None, record_changes: Mapping[str, object] | None = None
    ) -> Generator[None]:
        # 公開済みの実証跡には触れず、合成 fixture の外側封印だけを独立に組み直す。
        files = [log_path, evidence_path, final / "selection.json"]
        original = {path: path.read_bytes() for path in files}
        log = json.loads(original[log_path])
        evidence = json.loads(original[evidence_path])
        try:
            if record_changes is not None:
                log.update(record_changes)
                evidence["record"].update(record_changes)
            if sealed_receipt is not None:
                files[-1].write_bytes(sealed_receipt)
                digest = hashlib.sha256(sealed_receipt).hexdigest()
                log["artifacts"]["selection.json"] = digest
                evidence["artifacts"]["selection.json"] = digest
            evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
            log["artifacts"]["export_evidence.json"] = file_sha256(evidence_path)
            log_path.write_text(
                json.dumps(log)
                + "\
",
                encoding="utf-8",
            )
            yield
        finally:
            for path, contents in original.items():
                path.write_bytes(contents)

    before = _protected_tree(tmp_path)
    events.clear()
    score_published(receipt)
    assert events == ["reconcile", "post_score"]
    assert assess_calls == list(plan.candidates)  # audit 側で OOF は再採点しない
    assert _protected_tree(tmp_path) == before
    events.clear()
    with pytest.raises(ValueError, match="選定記録"):
        score_published(incomplete)
    assert events == []

    for invalid_selection in (replace(selected), alternative):
        with pytest.raises(ValueError, match="verify_selection"):
            audit_export(
                exports, "final", expected_selection=invalid_selection, reconcilers=reconcilers
            )
        assert events == []
    with monkeypatch.context() as scope:
        # dataclass の不可変性は内部の辞書に及ばない。検証時スナップショットで拒否する。
        scope.setitem(selected.scores, "E00", 0.123)
        with pytest.raises(ValueError, match="verify_selection"):
            audit_export(exports, "final", expected_selection=selected, reconcilers=reconcilers)
    assert events == []

    candidate_inputs = exports.record("final").inputs
    missing = dict(candidate_inputs)
    missing.pop("cv:E00/cv_evidence.json")
    different = {**candidate_inputs, "cv:E00/cv_evidence.json": alternative.evidence["E00"]}
    with synthetic_export_variant(sealed_receipt=other_receipt.read_bytes()):
        mutated = _protected_tree(tmp_path)
        with pytest.raises(ValueError, match="封印済み選定記録"):
            score_published(receipt)
        assert events == []
        assert _protected_tree(tmp_path) == mutated
    variants: list[tuple[dict[str, object], str]] = [
        ({"inputs": different}, "依存成果物"),
        ({"inputs": missing}, "候補証跡"),
        ({"data_hash": "0" * 64}, "データまたは分割"),
        ({"split_hash": "0" * 64}, "データまたは分割"),
    ]
    for changes, message in variants:
        with synthetic_export_variant(record_changes=changes):
            mutated = _protected_tree(tmp_path)
            with pytest.raises(ValueError, match=message):
                score_published(receipt)
            assert events == []
            assert _protected_tree(tmp_path) == mutated
    assert _protected_tree(tmp_path) == before

    # 従来の封印監査では依存集合の欠落を発見できず、reconciler に到達する。
    with synthetic_export_variant(record_changes={"inputs": missing}):
        legacy = audit_export(
            exports,
            "final",
            artifact_contract=contract,
            reconcilers=reconcilers,
            require_level="semantic_reverified",
        )
        assert "expected_export_selection" not in legacy.verified_checks
        assert events == ["reconcile"]
    events.clear()

    for audit_contract, audit_reconcilers in ((None, reconcilers), (contract, None)):
        with pytest.raises(ValueError, match="意味契約が不足"):
            audit_export(
                exports,
                "final",
                expected_selection=selected,
                require_level="semantic_reverified",
                artifact_contract=audit_contract,
                reconcilers=audit_reconcilers,
            )
        assert events == []
    assert _protected_tree(tmp_path) == before

    def wrong_reconstructed_score(
        self: ReconcilerContract, directory: Path
    ) -> Mapping[str, object]:
        return {**observe_reconciler(self, directory), "score": 0.5}

    with monkeypatch.context() as scope:
        scope.setattr(ReconcilerContract, "__call__", wrong_reconstructed_score)
        with pytest.raises(ValueError, match="score"):
            score_published(receipt)
    assert events == ["reconcile"]
    assert _protected_tree(tmp_path) == before
    events.clear()

    exports.artifact_path("final", "submission.csv").write_text(
        "id,target\nh1,0.50\n", encoding="utf-8"
    )
    before = _protected_tree(tmp_path)
    with pytest.raises(ValueError, match="ハッシュ"):
        score_published(receipt)
    assert events == []
    assert _protected_tree(tmp_path) == before


def test_reference_uses_active_split_and_checked_input_bytes(tmp_path: Path) -> None:
    store, _, plan, receipt = _reference_cv(tmp_path / "competition", "base")
    active = [(np.array([0]), np.array([2])), (np.array([0, 2]), np.array([1]))]
    assert np.array_equal((split_roles(len(Y), active) == 2).any(axis=0), V3_VALID_MASK)
    active_assess = dense_oof(
        Y,
        active,
        lambda y, p: float(np.abs(y - p).mean()),
        expected_shape=(3,),
        data_hash=array_sha256(Y),
    )

    raw = tmp_path / "input.txt"
    raw.write_bytes(b"0.75")
    replacement = tmp_path / "replacement.txt"
    replacement.write_bytes(b"0.50")
    digest = file_sha256(raw)

    def infer(input_path: Path) -> float:
        # 検証と decode が同じバイト列を使用する。
        return float(checked_bytes(input_path, digest))

    before = _protected_tree(tmp_path)
    assert verify_selection(store, plan, receipt, REFERENCE_ASSESS).winner == "E00"
    with pytest.raises(ValueError, match="検証分割"):
        verify_selection(store, plan, receipt, active_assess)
    assert infer(raw) == 0.75
    with pytest.raises(ValueError, match="Input fingerprint mismatch"):
        infer(replacement)
    assert _protected_tree(tmp_path) == before
