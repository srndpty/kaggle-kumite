"""新規 run の公開・選定・export で、保存した証跡と意味的契約を検証する。"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import tomllib
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np

from kumite.crossfit import Split, split_roles
from kumite.experiments import ExperimentRecord, compare_runs
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, checked_bytes, code_version, file_sha256
from kumite.runs import (
    CV_EVIDENCE,
    QUALITY_GATE_MARKER,
    Reservation,
    RunStore,
    validate_run_id,
)
from kumite.source_audit import imported_top_level_modules, verify_local_imports

if TYPE_CHECKING:
    from kumite.contracts import (
        ArtifactContract,
        ArtifactRole,
        CheckRecorder,
        CheckRequirement,
        GatePolicy,
        ReconcilerCallable,
        ReconciliationPolicy,
        RecorderBinding,
    )


class _ContractsModule(Protocol):
    CheckRecorder: type[CheckRecorder]
    ReconciliationPolicy: type[ReconciliationPolicy]
    RecorderBinding: type[RecorderBinding]

    def canonical_sha256(self, value: object) -> str: ...

    def parse_gate_policy_bytes(self, raw_bytes: bytes) -> GatePolicy: ...

    def load_gate_policy(self, store: RunStore) -> GatePolicy | None: ...

    def audit_policy_transition(self, previous: GatePolicy, current: GatePolicy) -> list[str]: ...

    def assert_no_policy_weakening(self, previous: GatePolicy, current: GatePolicy) -> None: ...

    def required_cv_check_specs(self, policy: GatePolicy) -> dict[str, CheckRequirement]: ...

    def export_reload_requirement(self) -> CheckRequirement: ...

    def valid_masks_snapshot(
        self, valid_masks: Mapping[str, np.ndarray[Any, Any]] | None
    ) -> dict[str, str]: ...

    def resolve_reconciliation_policy(
        self,
        rel_name: str,
        reconciler: ReconcilerCallable,
        policies: Mapping[str, ReconciliationPolicy] | None,
    ) -> ReconciliationPolicy: ...

    def reconciler_contracts_snapshot(
        self,
        reconcilers: Mapping[str, ReconcilerCallable] | None,
        policies: Mapping[str, ReconciliationPolicy] | None = None,
    ) -> dict[str, str]: ...

    def validate_v3_assurance(
        self, run_id: str, evidence_name: str, assurance_obj: object
    ) -> dict[str, object]: ...

    def build_cv_assurance(
        self,
        *,
        policy: GatePolicy,
        policy_hash: str,
        dependency_contracts: Sequence[tuple[str, str]],
        checked_artifacts: Mapping[str, str],
        artifact_contract_sha256: str,
        valid_masks_sha256: Mapping[str, str],
        reconciled_artifacts: Mapping[str, str],
        reconciliation_contracts: Mapping[str, str],
        checks: list[dict[str, object]],
    ) -> dict[str, object]: ...

    def build_export_assurance(
        self,
        *,
        policy: GatePolicy,
        policy_hash: str,
        checked_artifacts: Mapping[str, str],
        artifact_contract_sha256: str,
        valid_masks_sha256: Mapping[str, str],
        reconciled_artifacts: Mapping[str, str],
        reconciliation_contracts: Mapping[str, str],
        checks: list[dict[str, object]],
    ) -> dict[str, object]: ...

    def reconcile_json_evidence(
        self,
        saved_path: Path,
        expected: Mapping[str, object],
        *,
        expected_sha256: str | None = None,
        policy: ReconciliationPolicy = ...,
    ) -> str: ...

    def validate_artifact_dir(
        self,
        directory: Path,
        contract: ArtifactContract,
        *,
        managed_files: frozenset[str] = ...,
        valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
        allow_nested: bool = True,
    ) -> dict[str, str]: ...


def _contracts() -> _ContractsModule:
    # 既存 v1/v2 コンペの SourceSpec.files には contracts.py が列挙されていないため、
    # v3 経路でのみ動的ロードして v1/v2 の静的 import 監査との非破壊互換を維持する。
    return cast(_ContractsModule, importlib.import_module("kumite.contracts"))


SELECTION = "selection.json"
EXPORT_EVIDENCE = "export_evidence.json"

_PRETRAINED_MODEL_IMPORTS: frozenset[str] = frozenset({"transformers", "timm", "safetensors"})
_MODEL_ARTIFACT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".joblib",
        ".pkl",
        ".pt",
        ".pth",
        ".onnx",
        ".safetensors",
        ".bin",
        ".lgb",
        ".xgb",
        ".cbm",
        ".model",
    }
)

GateVersion = Literal[0, 1, 2, 3]
AuditMode = Literal["published_contract", "custom_audit"]
VerificationLevel = Literal[
    "sealed_identity",
    "semantic_reverified",
    "custom_audited",
    "reproduced_from_inputs",
]
Artifact = Callable[[str], Path]
Scores = tuple[list[float], float]
AssessOOF = Callable[[Artifact, ExperimentRecord], Scores]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExecutionContract:
    """コンペ側で検証した入力と再学習条件を封印する。"""

    data_hash: str
    training: Mapping[str, object]

    def snapshot(self) -> dict[str, object]:
        if re.fullmatch(r"[0-9a-f]{64}", self.data_hash) is None or not self.training:
            raise ValueError("入力または再学習契約が不正です")
        return {"data_hash": self.data_hash, "training": dict(self.training)}


@dataclass(frozen=True)
class VerificationReport:
    """再検証で実際に確認できた保証レベルと未検証範囲を明示する報告。"""

    run_id: str
    gate_version: GateVersion
    record: ExperimentRecord
    level: VerificationLevel
    verified_checks: tuple[str, ...]
    unverified_aspects: tuple[str, ...]


def _read_policy_state(
    store: RunStore,
) -> tuple[GateVersion, GatePolicy | None, str | None]:
    """`quality-gates.toml` を単一読み込みし、バージョン・解析済みポリシー・同一バイト列の SHA-256 を返す。"""
    marker = store.competition_dir / QUALITY_GATE_MARKER
    if not marker.is_file():
        return 0, None, None
    raw_bytes = marker.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    raw_doc = tomllib.loads(raw_bytes.decode("utf-8"))
    version = raw_doc.get("version", 1)
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("未対応の Quality Gate バージョン")
    if version == 3:
        policy = _contracts().parse_gate_policy_bytes(raw_bytes)
        return 3, policy, digest
    return version, None, digest


def load_gate_policy(store: RunStore) -> GatePolicy | None:
    """`quality-gates.toml` を読み込み、バージョンと v3 契約宣言を検証する。"""
    return _contracts().load_gate_policy(store)


def gate_version(store: RunStore) -> GateVersion:
    """コンペの Quality Gate バージョンを返す（マーカー無しは 0）。"""
    version, _, _ = _read_policy_state(store)
    return version


def audit_policy_transition(previous: GatePolicy, current: GatePolicy) -> list[str]:
    """ポリシー変更における降格・契約弱体化を列挙する（CI・レビュー補助用）。"""
    return _contracts().audit_policy_transition(previous, current)


def assert_no_policy_weakening(previous: GatePolicy, current: GatePolicy) -> None:
    """ポリシーの降格または契約弱体化があれば `ValueError` を送出する。"""
    _contracts().assert_no_policy_weakening(previous, current)


def _assert_no_v3_downgrade(store: RunStore, current_version: GateVersion) -> None:
    """既に v3 証跡を持つコンペで、マーカー削除や旧バージョンへの降格を禁止する。"""
    if current_version >= 3:
        return
    for record in store.records():
        if CV_EVIDENCE not in record.artifacts:
            continue
        evidence = store.runs_dir / record.run_id / CV_EVIDENCE
        if not evidence.is_file():
            continue
        decoded: object = json.loads(evidence.read_text(encoding="utf-8"))
        if isinstance(decoded, dict) and cast(dict[str, object], decoded).get("gate_version") == 3:
            raise ValueError(
                f"run {record.run_id} が Quality Gate v3 で公開済みのため、"
                f"v{current_version} への降格またはフォールバックは禁止されています"
            )


def _requires_execution_contract(store: RunStore) -> bool:
    return gate_version(store) >= 2


def _require_execution(store: RunStore, source: SourceSpec) -> None:
    if _requires_execution_contract(store) and source.execution is None:
        raise ValueError("入力と再学習契約が必要です")


def _require_marker_in_source(store: RunStore, source: SourceSpec) -> Path:
    marker = (store.competition_dir / QUALITY_GATE_MARKER).resolve()
    root = source.root.resolve()
    if not marker.is_file():
        raise ValueError("Quality Gate v3 には quality-gates.toml が必要です")
    if not marker.is_relative_to(root):
        raise ValueError("quality-gates.toml が SourceSpec.root の配下にありません")
    rel = marker.relative_to(root).as_posix()
    if rel not in source.files:
        raise ValueError(f"Quality Gate v3 では {rel} を SourceSpec.files に含める必要があります")
    if (
        "src/kumite/quality_gates.py" in source.files
        and "src/kumite/contracts.py" not in source.files
    ):
        raise ValueError(
            "Quality Gate v3 で src/kumite/quality_gates.py を宣言する場合は "
            "src/kumite/contracts.py も SourceSpec.files に含める必要があります"
        )
    return marker


def _check_static_import_contradictions(policy: GatePolicy, source: SourceSpec) -> None:
    """静的 import と `[v3]` 特性宣言の明白な矛盾を補助的に検出する。

    注意: 動的 import、共通ヘルパー経由、別ライブラリ、subprocess 等は検出できないため、
    特定 import の不在をモデル不使用の証明とはしない。
    """
    imported = imported_top_level_modules(source.root.resolve(), source.files)
    hit = sorted(imported & _PRETRAINED_MODEL_IMPORTS)
    if hit and not policy.uses_pretrained_model and "model_load" not in policy.not_applicable:
        raise ValueError(
            f"事前学習モデル関連ライブラリ {hit} の import を検出しましたが、"
            "quality-gates.toml で uses_pretrained_model = true または "
            "[v3.not_applicable].model_load が宣言されていません"
        )


def _detect_export_reload_subjects(
    checked_artifacts: Mapping[str, str],
    required_outputs: tuple[str, ...],
    roles: Mapping[str, ArtifactRole],
) -> frozenset[str]:
    """役割宣言（主）と拡張子・ファイル名（補助矛盾検出）から export_reload の必須対象を特定する。"""
    model_files = {name for name, role in roles.items() if role == "model"} | {
        name for name in checked_artifacts if Path(name).suffix.lower() in _MODEL_ARTIFACT_SUFFIXES
    }
    submission_files = {name for name, role in roles.items() if role == "submission"} | {
        name
        for name in checked_artifacts
        if "submission" in Path(name).name.lower()
        or (Path(name).suffix.lower() == ".csv" and name in required_outputs)
    }
    holdout_pred_files = {name for name, role in roles.items() if role == "holdout_prediction"}
    prediction_outputs = submission_files or holdout_pred_files
    if model_files and prediction_outputs:
        return frozenset(model_files | prediction_outputs)
    return frozenset()


def _non_reexecuted_aspects(assurance: Mapping[str, object] | None) -> list[str]:
    """公開時にのみ実行され、再監査では再実行していない検査項目を列挙する。"""
    if assurance is None:
        return []
    checks_obj = assurance.get("checks")
    if not isinstance(checks_obj, list):
        return []
    aspects: list[str] = []
    for entry in cast(list[object], checks_obj):
        if not isinstance(entry, dict):
            continue
        item = cast(dict[str, object], entry)
        status = item.get("status")
        kind = item.get("kind")
        name = item.get("name")
        boundary = item.get("boundary")
        if (
            status == "passed"
            and kind in {"invariant", "parity", "asset"}
            and isinstance(name, str)
            and isinstance(boundary, str)
        ):
            aspects.append(f"not_reexecuted:{name}({kind}@{boundary})")
    return aspects


def _capture_v3_semantic_contracts(
    artifact_contract: ArtifactContract,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None,
    reconcilers: Mapping[str, ReconcilerCallable] | None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None,
) -> tuple[str, dict[str, str], dict[str, str]]:
    """v3 の意味的契約（ArtifactContract・valid_masks・reconcilers・ポリシー）の指紋一式を採取する。"""
    contracts = _contracts()
    _, artifact_contract_sha256 = artifact_contract.snapshot()
    valid_masks_sha256 = contracts.valid_masks_snapshot(valid_masks)
    reconciliation_contracts = contracts.reconciler_contracts_snapshot(
        reconcilers, reconciliation_policies
    )
    return artifact_contract_sha256, valid_masks_sha256, reconciliation_contracts


def _assert_v3_semantic_contracts_unchanged(
    expected: tuple[str, dict[str, str], dict[str, str]],
    *,
    artifact_contract: ArtifactContract,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None,
    reconcilers: Mapping[str, ReconcilerCallable] | None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None,
    stage: str,
) -> None:
    """公開処理・検証処理の途中で意味的契約が変更されていないことを再照合する。"""
    current = _capture_v3_semantic_contracts(
        artifact_contract, valid_masks, reconcilers, reconciliation_policies
    )
    if current != expected:
        raise ValueError(
            f"{stage} 中に意味的契約（ArtifactContract / valid_masks / reconcilers / ポリシー / 設定）が変更されました"
        )


def _verify_v3_contract_match(
    run_id: str,
    assurance: Mapping[str, object],
    *,
    artifact_contract: ArtifactContract | None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None,
    reconcilers: Mapping[str, ReconcilerCallable] | None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None,
) -> None:
    """再監査に渡された契約・追加入力・照合ポリシーが公開時に封印された契約と一致することを検証する。"""
    contracts = _contracts()
    if artifact_contract is not None:
        _, actual_contract_sha = artifact_contract.snapshot()
        sealed_contract_sha = assurance["artifact_contract_sha256"]
        if actual_contract_sha != sealed_contract_sha:
            raise ValueError(
                f"{run_id}: 再検証に使用した ArtifactContract が公開時の契約指紋と一致しません"
            )
        actual_masks = contracts.valid_masks_snapshot(valid_masks)
        sealed_masks = cast(dict[str, str], assurance["valid_masks_sha256"])
        if actual_masks != sealed_masks:
            raise ValueError(f"{run_id}: 再検証に使用した valid_masks が公開時の契約と一致しません")

    if reconcilers:
        sealed_rec_contracts = cast(dict[str, str], assurance["reconciliation_contracts"])
        actual_rec_contracts = contracts.reconciler_contracts_snapshot(
            reconcilers, reconciliation_policies
        )
        for rel_name, actual_sha in sorted(actual_rec_contracts.items()):
            sealed_sha = sealed_rec_contracts.get(rel_name)
            if sealed_sha is None:
                raise ValueError(
                    f"{run_id}: {rel_name!r} は公開時の reconciliation_contracts に含まれていません"
                )
            if actual_sha != sealed_sha:
                raise ValueError(
                    f"{run_id}: {rel_name!r} の reconciler または ReconciliationPolicy が公開時の契約と一致しません"
                )


@dataclass(frozen=True)
class SourceSpec:
    """CV と export で共有するファイルと実効設定。パスは root からの相対 POSIX 形式。"""

    root: Path
    files: tuple[str, ...]
    settings: Mapping[str, object]
    import_roots: tuple[str, ...] = (".",)
    execution: ExecutionContract | None = None

    def snapshot(self) -> str:
        if not self.files or len(set(self.files)) != len(self.files):
            raise ValueError("ソースファイルは重複なく 1 件以上必要です")
        hashes: dict[str, str] = {}
        root = self.root.resolve()
        for name in self.files:
            path = (root / name).resolve()
            if not path.is_relative_to(root) or path.relative_to(root).as_posix() != name:
                raise ValueError(f"ソースパスが root からの相対パスではありません: {name}")
            hashes[name] = file_sha256(path)
        verify_local_imports(root, set(hashes), self.import_roots)
        snapshot: dict[str, object] = {
            "version": 1,
            "files": hashes,
            "settings": dict(self.settings),
        }
        if self.import_roots != (".",):
            snapshot["import_roots"] = self.import_roots
        if self.execution is not None:
            snapshot["execution"] = self.execution.snapshot()
        return _json(snapshot)


def verify_dependencies(
    store: RunStore, inputs: Mapping[str, str], *, run_id: str | None = None
) -> None:
    """宣言された入力を、親の記録と実ファイル、その親の依存先まで照合する。"""
    active = {run_id} if run_id is not None else set[str]()
    verified: set[str] = set()
    strict = (store.competition_dir / QUALITY_GATE_MARKER).is_file()

    def visit(dependencies: Mapping[str, str]) -> None:
        for reference, digest in dependencies.items():
            parent, sep, name = reference.partition("/")
            validate_run_id(parent)
            if not sep or not name or name in {".", ".."} or any(c in name for c in "/\\:"):
                raise ValueError(f"依存成果物の参照が不正です: {reference}")
            if parent in active:
                raise ValueError(f"run の依存が循環しています: {reference}")
            record = store.record(parent)
            if record.artifacts.get(name) != digest:
                raise ValueError(f"依存成果物のハッシュが親の記録と一致しません: {reference}")
            store.artifact_path(parent, name)
            if parent not in verified:
                if strict or CV_EVIDENCE in record.artifacts:
                    _read_evidence(store, record)
                active.add(parent)
                visit(record.inputs)
                active.remove(parent)
                verified.add(parent)

    visit(inputs)


def _verify_scores(record: ExperimentRecord, actual: Scores) -> None:
    folds, overall = actual
    if not folds or len(folds) != len(record.fold_scores):
        raise ValueError(f"{record.run_id}: 再計算した fold 数が記録と一致しません")
    for expected, score in zip(
        [*record.fold_scores, record.oof_score], [*folds, overall], strict=True
    ):
        if not math.isfinite(score) or not math.isclose(expected, score, abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"{record.run_id}: OOF スコアの再計算値が記録と一致しません")


def _record_identity(record: ExperimentRecord) -> dict[str, object]:
    evidence = asdict(record)
    for name in ("created_at", "artifacts", "late_score", "conclusion", "next_experiment"):
        del evidence[name]
    return evidence


def _sealed_plan_hash(record: ExperimentRecord, payload: Mapping[str, object]) -> str | None:
    if "plan_hash" not in payload:
        return None
    plan_hash = payload["plan_hash"]
    if not isinstance(plan_hash, str) or len(plan_hash) != 64:
        raise ValueError(f"{record.run_id}: 選定計画のハッシュが不正です")
    if any(character not in "0123456789abcdef" for character in plan_hash):
        raise ValueError(f"{record.run_id}: 選定計画のハッシュが不正です")
    return plan_hash


def _validate_v3_assurance(
    record: ExperimentRecord, name: str, assurance_obj: object
) -> dict[str, object]:
    return _contracts().validate_v3_assurance(record.run_id, name, assurance_obj)


def _read_evidence_full(
    store: RunStore, record: ExperimentRecord, name: str = CV_EVIDENCE
) -> tuple[Path, str, str | None, GateVersion, dict[str, object] | None]:
    evidence = store.artifact_path(record.run_id, name)
    decoded: object = json.loads(checked_bytes(evidence, record.artifacts[name]))
    if not isinstance(decoded, dict):
        raise ValueError(f"{record.run_id}: {name} の形式が不正です")
    payload = cast(dict[str, object], decoded)
    manifest = {key: digest for key, digest in record.artifacts.items() if key != name}
    source = payload.get("source")
    if not manifest or not isinstance(source, str):
        raise ValueError(f"{record.run_id}: {name} の証跡と実験ログが一致しません")
    sealed_plan = _sealed_plan_hash(record, payload)
    document: dict[str, object] = {
        "source": source,
        "record": _record_identity(record),
        "artifacts": manifest,
    }
    if sealed_plan is not None:
        document["plan_hash"] = sealed_plan

    evidence_gate_version: GateVersion
    assurance: dict[str, object] | None = None
    if "gate_version" in payload:
        gv = payload["gate_version"]
        if gv != 3:
            raise ValueError(f"{record.run_id}: {name} の gate_version が不正です: {gv!r}")
        assurance = _validate_v3_assurance(record, name, payload.get("assurance"))
        document["gate_version"] = 3
        document["assurance"] = assurance
        evidence_gate_version = 3
    else:
        parsed_source: object = json.loads(source)
        has_execution = isinstance(parsed_source, dict) and "execution" in cast(
            dict[str, object], parsed_source
        )
        evidence_gate_version = 2 if has_execution else 1

    if _json(payload) != _json(document):
        raise ValueError(f"{record.run_id}: {name} の証跡と実験ログが一致しません")
    return evidence, source, sealed_plan, evidence_gate_version, assurance


def _read_evidence(
    store: RunStore, record: ExperimentRecord, name: str = CV_EVIDENCE
) -> tuple[Path, str, str | None]:
    evidence, source, sealed_plan, _, _ = _read_evidence_full(store, record, name)
    return evidence, source, sealed_plan


@dataclass(frozen=True)
class SelectionPlan:
    """事前に固定する候補の全件と同点判定。許容差内では候補順を優先する。"""

    candidates: tuple[str, ...]
    tolerance: float = 0.0
    configuration: Mapping[str, object] | None = None
    score_basis: Literal["pooled", "mean_fold"] = "pooled"


def _plan_document(plan: SelectionPlan) -> dict[str, object]:
    document: dict[str, object] = {
        "candidates": list(plan.candidates),
        "tolerance": float(plan.tolerance),
    }
    if plan.configuration is not None:
        document["configuration"] = dict(plan.configuration)
    if plan.score_basis != "pooled":
        document["score_basis"] = plan.score_basis
    return document


def _parent_execution_sha256(store: RunStore, parent: str) -> str:
    record = store.record(parent)
    _, source, _, parent_ver, _ = _read_evidence_full(store, record)
    if parent_ver < 2:
        raise ValueError(
            f"親 CV {parent} には実行契約（v2/v3）が封印されていません（v{parent_ver}）"
        )
    execution: object = json.loads(source).get("execution")
    if not isinstance(execution, dict):
        raise ValueError(f"親 CV {parent} の実行契約が不正です")
    return _contracts().canonical_sha256(cast(dict[str, object], execution))


def verify_parent_execution(store: RunStore, parent: str, expected: ExecutionContract) -> None:
    """検証済みの親 CV 証跡に同じ入力・学習契約が封印されていることを確かめる。"""
    record = store.record(parent)
    _, source, _ = _read_evidence(store, record)
    if _json(json.loads(source).get("execution")) != _json(expected.snapshot()):
        raise ValueError("親 CV の入力または学習契約が現在の契約と一致しません")


def _verify_sealed_dependency_contracts(
    store: RunStore, dependency_contracts: Mapping[str, str]
) -> None:
    for parent, expected_digest in sorted(dependency_contracts.items()):
        actual_digest = _parent_execution_sha256(store, parent)
        if actual_digest != expected_digest:
            raise ValueError(f"親 CV {parent} の実行契約ハッシュが封印された依存契約と一致しません")


def selection_plan_hash(plan: SelectionPlan) -> str:
    """候補の順序と許容差から、学習前に固定する SHA-256 を作る。"""
    if not plan.candidates or len(set(plan.candidates)) != len(plan.candidates):
        raise ValueError("選定候補は重複なく 1 件以上必要です")
    if not math.isfinite(plan.tolerance) or plan.tolerance < 0:
        raise ValueError("選定の許容差は有限の非負値が必要です")
    if plan.score_basis not in ("pooled", "mean_fold"):
        raise ValueError("選定指標が不正です")
    canonical = _json(_plan_document(plan))
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class CVStart:
    reservation: Reservation
    source: str
    inputs: tuple[tuple[str, str], ...]
    plan_hash: str | None = None
    gate_version: GateVersion = 0
    policy_hash: str | None = None
    dependency_contracts: tuple[tuple[str, str], ...] = ()
    recorder: CheckRecorder | None = None


@contextmanager
def reserve_cv(
    store: RunStore,
    run_id: str,
    source: SourceSpec,
    inputs: Mapping[str, str],
    plan: SelectionPlan | None = None,
    *,
    dependency_contracts: Mapping[str, ExecutionContract] | None = None,
) -> Generator[tuple[Reservation, CVStart]]:
    """学習前に ID を予約し、依存先と実行契約を検査してソースと設定を採取する。

    `plan` を渡すと、その候補・順序・許容差のハッシュを学習開始時に固定する。
    v3 コンペでは `quality-gates.toml` の封入、依存親 run 全件の実行契約照合、
    静的 import 矛盾検出、および run 固有の `CheckRecorder` 発行を自動強制する。
    """
    version, policy, policy_hash = _read_policy_state(store)
    _assert_no_v3_downgrade(store, version)
    _require_execution(store, source)
    if version >= 2 and (plan is None or plan.configuration is None):
        raise ValueError("実効設定を含む選定計画が必要です")
    plan_hash = None if plan is None else selection_plan_hash(plan)
    if plan is not None and run_id not in plan.candidates:
        raise ValueError("run ID が学習前の選定計画に含まれていません")

    if policy is not None and policy.version == 3:
        _require_marker_in_source(store, source)
        _check_static_import_contradictions(policy, source)

    with store.reserve(run_id) as reservation:
        verify_dependencies(store, inputs, run_id=run_id)
        dep_contract_hashes: tuple[tuple[str, str], ...] = ()
        if policy is not None and policy.version == 3:
            input_parents = {ref.partition("/")[0] for ref in inputs}
            contracts_map = dict(dependency_contracts or {})
            missing_parents = sorted(input_parents - set(contracts_map))
            if missing_parents:
                raise ValueError(
                    "Quality Gate v3 では inputs で参照する全親 run の dependency_contracts が必須です: "
                    + ", ".join(missing_parents)
                )
            contracts = _contracts()
            verified_deps: list[tuple[str, str]] = []
            for parent, expected_contract in sorted(contracts_map.items()):
                validate_run_id(parent)
                if parent == run_id:
                    raise ValueError(f"自分自身を依存契約に指定できません: {parent}")
                parent_digest = _parent_execution_sha256(store, parent)
                expected_digest = contracts.canonical_sha256(expected_contract.snapshot())
                if parent_digest != expected_digest:
                    raise ValueError(
                        f"親 CV {parent} の入力または学習契約が現在の契約と一致しません"
                    )
                verified_deps.append((parent, expected_digest))
            dep_contract_hashes = tuple(verified_deps)
            source_snapshot = source.snapshot()
            assert source.execution is not None
            assert policy_hash is not None
            binding = contracts.RecorderBinding(
                scope="cv",
                competition_dir=store.competition_dir.resolve().as_posix(),
                run_id=reservation.run_id,
                token=reservation.token,
                source_sha256=_sha256_text(source_snapshot),
                data_hash=source.execution.data_hash,
            )
            yield (
                reservation,
                CVStart(
                    reservation=reservation,
                    source=source_snapshot,
                    inputs=tuple(sorted(inputs.items())),
                    plan_hash=plan_hash,
                    gate_version=3,
                    policy_hash=policy_hash,
                    dependency_contracts=dep_contract_hashes,
                    recorder=contracts.CheckRecorder(binding),
                ),
            )
        else:
            if dependency_contracts:
                for parent, expected_contract in sorted(dependency_contracts.items()):
                    verify_parent_execution(store, parent, expected_contract)
            yield (
                reservation,
                CVStart(
                    reservation=reservation,
                    source=source.snapshot(),
                    inputs=tuple(sorted(inputs.items())),
                    plan_hash=plan_hash,
                    gate_version=version,
                    policy_hash=policy_hash,
                ),
            )


def publish_gated_cv(
    store: RunStore,
    reservation: Reservation,
    record: ExperimentRecord,
    write: Callable[[Path], None],
    *,
    source: SourceSpec,
    before_training: CVStart,
    assess: AssessOOF,
    artifact_contract: ArtifactContract | None = None,
    reconcilers: Mapping[str, ReconcilerCallable] | None = None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
) -> Path:
    """一時ディレクトリ内の成果物スキーマ・OOF・証跡・不変条件を検証し、合格した run だけを公開する。"""
    version, policy, current_policy_hash = _read_policy_state(store)
    _assert_no_v3_downgrade(store, version)

    # バージョン別分岐に入る前に予約時と公開時のゲートバージョンおよびポリシー一致を独立強制する
    if before_training.gate_version != version:
        raise ValueError(
            f"予約時の Quality Gate バージョン（v{before_training.gate_version}）と"
            f"公開時のバージョン（v{version}）が一致しません（旧経路へのフォールバック禁止）"
        )
    if before_training.policy_hash != current_policy_hash:
        raise ValueError("学習開始時から quality-gates.toml が変更されました")

    if before_training.reservation != reservation or before_training.inputs != tuple(
        sorted(record.inputs.items())
    ):
        raise ValueError("CV の予約または依存宣言が学習開始時と一致しません")
    _require_execution(store, source)
    if source.execution is not None and source.execution.data_hash != record.data_hash:
        raise ValueError("CV の入力指紋が学習契約と一致しません")
    verify_dependencies(store, record.inputs, run_id=record.run_id)

    is_v3 = version == 3
    artifact_contract_sha256 = ""
    valid_masks_sha256: dict[str, str] = {}
    reconciliation_contracts: dict[str, str] = {}
    if is_v3:
        assert policy is not None
        assert source.execution is not None
        _require_marker_in_source(store, source)
        if before_training.recorder is None or before_training.policy_hash is None:
            raise ValueError("Quality Gate v3 では reserve_cv(v3) で発行された CVStart が必要です")
        contracts = _contracts()
        expected_binding = contracts.RecorderBinding(
            scope="cv",
            competition_dir=store.competition_dir.resolve().as_posix(),
            run_id=reservation.run_id,
            token=reservation.token,
            source_sha256=_sha256_text(before_training.source),
            data_hash=source.execution.data_hash,
        )
        if before_training.recorder.binding != expected_binding:
            raise ValueError("別 run または別予約の CheckRecorder は使用できません")
        before_training.recorder.assert_clean()
        if artifact_contract is None:
            raise ValueError("Quality Gate v3 では artifact_contract の指定が必須です")
        if artifact_contract.allow_extra:
            raise ValueError("Quality Gate v3 では ArtifactContract(allow_extra=False) が必須です")
        (
            artifact_contract_sha256,
            valid_masks_sha256,
            reconciliation_contracts,
        ) = _capture_v3_semantic_contracts(
            artifact_contract, valid_masks, reconcilers, reconciliation_policies
        )
        _verify_sealed_dependency_contracts(store, dict(before_training.dependency_contracts))

    expected_semantic = (
        artifact_contract_sha256,
        valid_masks_sha256,
        reconciliation_contracts,
    )
    checked_artifacts: dict[str, str] = {}
    reconciled_artifacts: dict[str, str] = {}
    structural_entries: list[dict[str, object]] = []

    def checked_write(path: Path) -> None:
        write(path)
        artifacts = {item.name: item for item in path.iterdir()}
        if not artifacts:
            raise ValueError("CV 成果物がありません")

        if is_v3:
            assert policy is not None
            assert artifact_contract is not None
            assert before_training.recorder is not None
            assert source.execution is not None
            assert before_training.policy_hash is not None

            _assert_v3_semantic_contracts_unchanged(
                expected_semantic,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
                stage="CV 成果物生成",
            )
            contracts = _contracts()
            validated = contracts.validate_artifact_dir(
                path,
                artifact_contract,
                managed_files=frozenset({CV_EVIDENCE}),
                valid_masks=valid_masks,
                allow_nested=False,
            )
            checked_artifacts.clear()
            checked_artifacts.update(validated)

            _verify_scores(record, assess(artifacts.__getitem__, record))
            verify_dependencies(store, record.inputs, run_id=record.run_id)
            _verify_sealed_dependency_contracts(store, dict(before_training.dependency_contracts))

            reconciled_artifacts.clear()
            if reconcilers:
                for rel_name, build_expected in sorted(reconcilers.items()):
                    if rel_name not in checked_artifacts:
                        raise ValueError(
                            f"reconcilers の対象 {rel_name!r} が成果物に含まれていません"
                        )
                    eff_policy = contracts.resolve_reconciliation_policy(
                        rel_name, build_expected, reconciliation_policies
                    )
                    expected_doc = build_expected(path)
                    reconciled_digest = contracts.reconcile_json_evidence(
                        path / rel_name,
                        expected_doc,
                        expected_sha256=checked_artifacts[rel_name],
                        policy=eff_policy,
                    )
                    reconciled_artifacts[rel_name] = reconciled_digest

            _assert_v3_semantic_contracts_unchanged(
                expected_semantic,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
                stage="CV 検証・証跡照合",
            )

            required_specs = contracts.required_cv_check_specs(policy)
            passed_names = {
                name
                for name, verdict in before_training.recorder.verdicts.items()
                if verdict.status == "passed"
            }
            missing_checks = sorted(set(required_specs) - passed_names)
            if missing_checks:
                raise ValueError(
                    "必須の意味的不変条件・パリティ検査が未実行です: " + ", ".join(missing_checks)
                )

            authoritative = frozenset(
                {
                    source.execution.data_hash,
                    _sha256_text(before_training.source),
                    before_training.policy_hash,
                    *record.inputs.values(),
                }
            )
            before_training.recorder.verify_subject_bindings(
                authoritative_digests=authoritative,
                published_artifacts=checked_artifacts,
                required_specs=required_specs,
            )

            structural_entries.clear()
            structural_entries.append(
                {
                    "name": "artifact_schema",
                    "kind": "schema",
                    "boundary": "cv_publish",
                    "status": "passed",
                    "subject_hashes": dict(sorted(checked_artifacts.items())),
                    "details": {
                        "allow_extra": False,
                        "artifact_contract_sha256": artifact_contract_sha256,
                    },
                }
            )
            oof_subject = (
                {"oof.npy": checked_artifacts["oof.npy"]}
                if "oof.npy" in checked_artifacts
                else dict(sorted(checked_artifacts.items()))
            )
            structural_entries.append(
                {
                    "name": "oof_schema",
                    "kind": "schema",
                    "boundary": "cv_publish",
                    "status": "passed",
                    "subject_hashes": oof_subject,
                    "details": {"n_folds": len(record.fold_scores)},
                }
            )
            if before_training.dependency_contracts:
                structural_entries.append(
                    {
                        "name": "dependency_contract",
                        "kind": "dependency",
                        "boundary": "cv_publish",
                        "status": "passed",
                        "subject_hashes": dict(sorted(before_training.dependency_contracts)),
                        "details": {
                            "parents": [p for p, _ in before_training.dependency_contracts]
                        },
                    }
                )
            if reconciled_artifacts:
                structural_entries.append(
                    {
                        "name": "evidence_reconciliation",
                        "kind": "evidence",
                        "boundary": "cv_publish",
                        "status": "passed",
                        "subject_hashes": dict(sorted(reconciled_artifacts.items())),
                        "details": {"files": sorted(reconciled_artifacts)},
                    }
                )
        else:
            _verify_scores(record, assess(artifacts.__getitem__, record))
            verify_dependencies(store, record.inputs, run_id=record.run_id)

    def seal(artifacts: Mapping[str, str]) -> str:
        if source.snapshot() != before_training.source:
            raise ValueError("学習開始時からソースまたは設定が変わりました")
        seal_version, _, seal_policy_hash = _read_policy_state(store)
        if (
            seal_version != before_training.gate_version
            or seal_policy_hash != before_training.policy_hash
        ):
            raise ValueError("学習開始時から quality-gates.toml が変更されました")
        document: dict[str, object] = {
            "source": before_training.source,
            "record": _record_identity(record),
            "artifacts": dict(artifacts),
        }
        if before_training.plan_hash is not None:
            document["plan_hash"] = before_training.plan_hash
        if is_v3:
            assert policy is not None
            assert artifact_contract is not None
            assert before_training.recorder is not None
            assert before_training.policy_hash is not None
            if dict(artifacts) != checked_artifacts:
                raise ValueError("検証後に成果物一覧またはハッシュが変化しました")
            _assert_v3_semantic_contracts_unchanged(
                expected_semantic,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
                stage="CV 封印直前",
            )
            _require_marker_in_source(store, source)
            before_training.recorder.reverify_watched_paths()
            checks = [
                *structural_entries,
                *before_training.recorder.snapshot(not_applicable=policy.not_applicable),
            ]
            document["gate_version"] = 3
            document["assurance"] = _contracts().build_cv_assurance(
                policy=policy,
                policy_hash=before_training.policy_hash,
                dependency_contracts=before_training.dependency_contracts,
                checked_artifacts=checked_artifacts,
                artifact_contract_sha256=artifact_contract_sha256,
                valid_masks_sha256=valid_masks_sha256,
                reconciled_artifacts=reconciled_artifacts,
                reconciliation_contracts=reconciliation_contracts,
                checks=checks,
            )
        return _json(document) + "\n"

    return store.publish(
        reservation,
        record,
        checked_write,
        seal=(CV_EVIDENCE, seal),
    )


def audit_cv_run(
    store: RunStore,
    run_id: str,
    assess: AssessOOF,
    *,
    artifact_contract: ArtifactContract | None = None,
    reconcilers: Mapping[str, ReconcilerCallable] | None = None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
    audit_mode: AuditMode = "published_contract",
    require_level: Literal["sealed_identity", "semantic_reverified"] = "sealed_identity",
) -> VerificationReport:
    """CV run を再検証し、実際に確認できた保証レベルと未検証範囲を返す。

    `audit_mode="published_contract"`（既定）では公開時に封印された契約指紋との一致を強制する。
    `audit_mode="custom_audit"` は別契約による追加監査を実行し、`level="custom_audited"` として
    `semantic_reverified` と明確に区別する。
    """
    record, _, _, report = _verify_cv_run(
        store,
        run_id,
        assess,
        artifact_contract=artifact_contract,
        reconcilers=reconcilers,
        reconciliation_policies=reconciliation_policies,
        valid_masks=valid_masks,
        audit_mode=audit_mode,
        require_level=require_level,
    )
    assert report.record == record
    return report


def verify_cv_run(
    store: RunStore,
    run_id: str,
    assess: AssessOOF,
    *,
    artifact_contract: ArtifactContract | None = None,
    reconcilers: Mapping[str, ReconcilerCallable] | None = None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
    audit_mode: AuditMode = "published_contract",
    require_level: Literal["sealed_identity", "semantic_reverified"] = "sealed_identity",
) -> ExperimentRecord:
    """証跡・全成果物・依存先・再計算スコア（および任意の v3 意味契約）を照合する。"""
    record, _, _, _ = _verify_cv_run(
        store,
        run_id,
        assess,
        artifact_contract=artifact_contract,
        reconcilers=reconcilers,
        reconciliation_policies=reconciliation_policies,
        valid_masks=valid_masks,
        audit_mode=audit_mode,
        require_level=require_level,
    )
    return record


def _verify_cv_run(
    store: RunStore,
    run_id: str,
    assess: AssessOOF,
    *,
    artifact_contract: ArtifactContract | None = None,
    reconcilers: Mapping[str, ReconcilerCallable] | None = None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
    audit_mode: AuditMode = "published_contract",
    require_level: Literal["sealed_identity", "semantic_reverified"] = "sealed_identity",
) -> tuple[ExperimentRecord, Scores, str | None, VerificationReport]:
    if audit_mode not in ("published_contract", "custom_audit"):
        raise ValueError(f"未対応の audit_mode です: {audit_mode!r}")
    validate_run_id(run_id)
    record = store.record(run_id)
    evidence, _, sealed_plan, ev_version, assurance = _read_evidence_full(store, record)
    paths = {
        name: store.artifact_path(run_id, name) for name in record.artifacts if name != CV_EVIDENCE
    }
    if {item.name for item in evidence.parent.iterdir()} != set(record.artifacts):
        raise ValueError(f"{run_id}: 成果物の一覧が記録と一致しません")
    verify_dependencies(store, record.inputs, run_id=run_id)
    scores = assess(paths.__getitem__, record)
    _verify_scores(record, scores)

    verified_checks: list[str] = ["sealed_evidence", "dependencies", "oof_rescore"]
    unverified: list[str] = []

    if ev_version == 3 and assurance is not None:
        if gate_version(store) < 3:
            raise ValueError(
                f"{run_id}: v3 証跡の run に対して quality-gates.toml が旧バージョンへ降格しています"
            )
        dep_contracts_obj = assurance["dependency_contracts"]
        if not isinstance(dep_contracts_obj, dict):
            raise ValueError(f"{run_id}: 封印された dependency_contracts が不正です")
        dep_contracts = cast(dict[str, str], dep_contracts_obj)
        _verify_sealed_dependency_contracts(store, dep_contracts)
        if dep_contracts:
            verified_checks.append("dependency_contract")

        sealed_reconciled_obj = assurance["reconciled_artifacts"]
        sealed_reconciled = (
            set(cast(dict[str, str], sealed_reconciled_obj))
            if isinstance(sealed_reconciled_obj, dict)
            else set[str]()
        )
        if audit_mode == "published_contract":
            _verify_v3_contract_match(
                run_id,
                assurance,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
            )
    else:
        sealed_reconciled = set[str]()

    reconciler_keys_before = tuple(sorted(reconcilers)) if reconcilers else ()

    schema_checked = False
    if artifact_contract is not None:
        validated = _contracts().validate_artifact_dir(
            evidence.parent,
            artifact_contract,
            managed_files=frozenset({CV_EVIDENCE}),
            valid_masks=valid_masks,
            allow_nested=False,
        )
        expected_manifest = {k: v for k, v in record.artifacts.items() if k != CV_EVIDENCE}
        if validated != expected_manifest:
            raise ValueError(f"{run_id}: 再検証した成果物ハッシュが記録と一致しません")
        verified_checks.append("artifact_schema")
        schema_checked = True
    else:
        unverified.append("artifact_schema_recheck")

    reconciled_checked = not sealed_reconciled
    if reconcilers:
        contracts = _contracts()
        for rel_name, build_expected in sorted(reconcilers.items()):
            if rel_name not in record.artifacts:
                raise ValueError(f"{run_id}: reconcilers の対象 {rel_name!r} が成果物にありません")
            eff_policy = contracts.resolve_reconciliation_policy(
                rel_name, build_expected, reconciliation_policies
            )
            expected_doc = build_expected(evidence.parent)
            contracts.reconcile_json_evidence(
                evidence.parent / rel_name,
                expected_doc,
                expected_sha256=record.artifacts[rel_name],
                policy=eff_policy,
            )
        verified_checks.append("evidence_reconciliation")
        reconciled_checked = sealed_reconciled <= set(reconcilers)
    if not reconciled_checked:
        unverified.append("evidence_reconciliation_recheck")

    if ev_version == 3 and assurance is not None and audit_mode == "published_contract":
        reconciler_keys_after = tuple(sorted(reconcilers)) if reconcilers else ()
        if reconciler_keys_after != reconciler_keys_before:
            raise ValueError(f"{run_id}: 再監査の実行中に reconcilers の構成が変更されました")
        _verify_v3_contract_match(
            run_id,
            assurance,
            artifact_contract=artifact_contract,
            valid_masks=valid_masks,
            reconcilers=reconcilers,
            reconciliation_policies=reconciliation_policies,
        )

    unverified.extend(_non_reexecuted_aspects(assurance))
    unverified.append("reproduced_from_inputs")

    if audit_mode == "custom_audit":
        if schema_checked or reconcilers:
            verified_checks.append("custom_audit")
        unverified.append("published_contract_reverification")
        level: VerificationLevel = (
            "custom_audited" if (schema_checked or bool(reconcilers)) else "sealed_identity"
        )
    else:
        level = (
            "semantic_reverified" if (schema_checked and reconciled_checked) else "sealed_identity"
        )
    if require_level == "semantic_reverified" and level != "semantic_reverified":
        raise ValueError(
            f"{run_id}: semantic_reverified 水準の再検証が未達です（水準: {level}, 未検証: {', '.join(unverified)}）"
        )

    report = VerificationReport(
        run_id=run_id,
        gate_version=ev_version,
        record=record,
        level=level,
        verified_checks=tuple(verified_checks),
        unverified_aspects=tuple(unverified),
    )
    return record, scores, sealed_plan, report


def dense_oof(
    y: np.ndarray[Any, Any],
    splits: Sequence[Split],
    score: Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], float],
    *,
    expected_shape: tuple[int, ...],
    data_hash: str,
    capture_oof: Callable[[np.ndarray[Any, Any], ExperimentRecord], None] | None = None,
    expected_dtype: str | None = None,
    value_range: tuple[float | None, float | None] | None = None,
) -> AssessOOF:
    """行順の OOF 用。時系列分割では検証対象外の全要素が NaN であることを求める。"""
    roles = split_roles(len(y), splits)
    split_hash = array_sha256(roles)
    valid = (roles == 2).any(axis=0)
    folds = [idx.copy() for _, idx in splits]
    target_dtype = None if expected_dtype is None else np.dtype(expected_dtype)
    if value_range is not None:
        lo, hi = value_range
        if (lo is not None and not math.isfinite(lo)) or (hi is not None and not math.isfinite(hi)):
            raise ValueError("value_range には有限値が必要です")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("value_range の下限が上限を上回っています")

    def assess(artifact: Artifact, record: ExperimentRecord) -> Scores:
        if record.data_hash != data_hash:
            raise ValueError("評価データのハッシュが記録と一致しません")
        if record.split_hash != split_hash:
            raise ValueError("検証分割のハッシュが記録と一致しません")
        path = artifact("oof.npy")
        digest = record.artifacts.get("oof.npy")
        loaded: object = (
            np.load(path, allow_pickle=False)
            if digest is None
            else np.load(BytesIO(checked_bytes(path, digest)), allow_pickle=False)
        )
        if not isinstance(loaded, np.ndarray):
            raise ValueError("OOF が NumPy 配列ではありません")
        oof = cast(np.ndarray[Any, Any], loaded)
        if oof.shape != expected_shape or oof.ndim == 0 or len(oof) != len(y):
            raise ValueError("OOF の形が評価契約と一致しません")
        if target_dtype is not None and oof.dtype != target_dtype:
            raise ValueError(
                f"OOF の dtype が評価契約と一致しません（期待 {target_dtype}, 実際 {oof.dtype}）"
            )
        if not bool(np.isfinite(oof[valid]).all()) or not bool(np.isnan(oof[~valid]).all()):
            raise ValueError("OOF の検証行は有限値、未検証行は NaN が必要です")
        if value_range is not None:
            lo, hi = value_range
            if lo is not None and bool((oof[valid] < lo).any()):
                raise ValueError(f"OOF の検証行に下限 {lo} 未満の値があります")
            if hi is not None and bool((oof[valid] > hi).any()):
                raise ValueError(f"OOF の検証行に上限 {hi} 超過の値があります")
        if capture_oof is not None:
            capture_oof(oof, record)
        return [score(y[idx], oof[idx]) for idx in folds], score(y[valid], oof[valid])

    return assess


@dataclass(frozen=True)
class Selection:
    plan: SelectionPlan
    winner: str
    scores: dict[str, float]
    evidence: dict[str, str]
    # 永続化しない監査用の由来。コンストラクターからは指定できない。
    verified_receipt: tuple[Path, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )


def select_runs(store: RunStore, plan: SelectionPlan, assess: AssessOOF) -> Selection:
    expected_hash = selection_plan_hash(plan)
    verified = [_verify_cv_run(store, run_id, assess) for run_id in plan.candidates]
    mismatched = [
        record.run_id
        for record, _, sealed, _ in verified
        if (sealed is not None or plan.configuration is not None) and sealed != expected_hash
    ]
    if mismatched:
        raise ValueError("選定計画が学習前の登録と一致しません: " + ", ".join(mismatched))
    records = [record for record, _, _, _ in verified]
    for record in records[1:]:
        compare_runs(records[0], record)
    scores = {
        record.run_id: math.fsum(folds) / len(folds) if plan.score_basis == "mean_fold" else score
        for record, (folds, score), _, _ in verified
    }
    direction = 1 if records[0].greater_is_better else -1
    best = max(direction * value for value in scores.values())
    winner = next(
        run_id for run_id, value in scores.items() if best - direction * value <= plan.tolerance
    )
    evidence = {record.run_id: record.artifacts[CV_EVIDENCE] for record in records}
    return Selection(plan, winner, scores, evidence)


def _selection_document(selection: Selection) -> dict[str, object]:
    return {
        "plan": _plan_document(selection.plan),
        "winner": selection.winner,
        "scores": selection.scores,
        "evidence": selection.evidence,
    }


def verify_selection(
    store: RunStore, plan: SelectionPlan, receipt: Path, assess: AssessOOF
) -> Selection:
    """事前計画から再選定し、保存済み記録の候補・結果・証跡をまとめて照合する。"""
    expected = select_runs(store, plan, assess)
    snapshot = _json(_selection_document(expected))
    if _json(json.loads(receipt.read_text(encoding="utf-8"))) != snapshot:
        raise ValueError("選定記録が再計算結果と一致しません")
    object.__setattr__(expected, "verified_receipt", (store.competition_dir.resolve(), snapshot))
    return expected


def write_selection(path: Path, selection: Selection) -> None:
    """選定記録を作成する。既存の記録は上書きしない。

    SHA-256 を封印する証跡なので、OS によらず LF で書く（git の eol=lf checkout と一致させる）。
    """
    with path.open("x", encoding="utf-8", newline="\n") as receipt:
        receipt.write(_json(_selection_document(selection)) + "\n")


def _verify_export_dependencies(store: RunStore, inputs: Mapping[str, str]) -> None:
    """export Store の配置と cv: 名前空間から、同じコンペの CV Store を特定する。"""
    directory = store.competition_dir
    if (directory.parent.name, directory.name) != ("outputs", "exports"):
        raise ValueError("export Store はコンペの outputs/exports にある必要があります")
    if not inputs or any(not key.startswith("cv:") for key in inputs):
        raise ValueError("export の依存には cv: 名前空間が必要です")
    cv_store = RunStore(directory.parent.parent)
    cv_inputs = {key.removeprefix("cv:"): digest for key, digest in inputs.items()}
    verify_dependencies(cv_store, cv_inputs)
    candidates = sorted({ref.partition("/")[0] for ref in cv_inputs})
    for candidate in candidates:
        record = cv_store.record(candidate)
        if CV_EVIDENCE in record.artifacts:
            _, _, _, ev_ver, assurance = _read_evidence_full(cv_store, record)
            if ev_ver == 3 and assurance is not None:
                dep_obj = assurance["dependency_contracts"]
                if isinstance(dep_obj, dict):
                    _verify_sealed_dependency_contracts(cv_store, cast(dict[str, str], dep_obj))


def _verify_export_selection(
    store: RunStore, record: ExperimentRecord, expected: Selection
) -> None:
    cv_store = RunStore(store.competition_dir.parent.parent)
    snapshot = _json(_selection_document(expected))
    if expected.verified_receipt != (cv_store.competition_dir.resolve(), snapshot):
        raise ValueError(f"{record.run_id}: 同じ CV Store の verify_selection による選定が必要です")
    receipt = store.artifact_path(record.run_id, SELECTION)
    if _json(json.loads(checked_bytes(receipt, record.artifacts[SELECTION]))) != snapshot:
        raise ValueError(f"{record.run_id}: 封印済み選定記録が期待した選定と一致しません")
    winner = cv_store.record(expected.winner)
    if (record.data_hash, record.split_hash) != (winner.data_hash, winner.split_hash):
        raise ValueError(f"{record.run_id}: export のデータまたは分割が選定勝者と一致しません")
    for candidate, digest in expected.evidence.items():
        if record.inputs.get(f"cv:{candidate}/{CV_EVIDENCE}") != digest:
            raise ValueError(f"{record.run_id}: export の候補証跡が期待した選定と一致しません")


def create_export_recorder(
    store: RunStore,
    run_id: str,
    source: SourceSpec,
    *,
    export_files: tuple[str, ...] = (),
) -> CheckRecorder:
    """指定された export run に結合した `CheckRecorder` を発行する。"""
    validate_run_id(run_id)
    if source.execution is None:
        raise ValueError("export CheckRecorder の発行には ExecutionContract が必要です")
    export_source = replace(source, files=(*source.files, *export_files))
    export_snapshot = export_source.snapshot()
    contracts = _contracts()
    binding = contracts.RecorderBinding(
        scope="export",
        competition_dir=store.competition_dir.resolve().as_posix(),
        run_id=run_id,
        token="export",
        source_sha256=_sha256_text(export_snapshot),
        data_hash=source.execution.data_hash,
    )
    return contracts.CheckRecorder(binding)


def audit_export(
    store: RunStore,
    run_id: str,
    *,
    artifact_contract: ArtifactContract | None = None,
    reconcilers: Mapping[str, ReconcilerCallable] | None = None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
    audit_mode: AuditMode = "published_contract",
    require_level: Literal["sealed_identity", "semantic_reverified"] = "sealed_identity",
    expected_selection: Selection | None = None,
) -> VerificationReport:
    """公開済み export を再検証する。

    expected_selection は同じ CV Store で verify_selection が返した未変更の値。
    期待選定との結合は意味検査の前に照合し、候補 OOF の再採点は繰り返さない。
    """
    if audit_mode not in ("published_contract", "custom_audit"):
        raise ValueError(f"未対応の audit_mode です: {audit_mode!r}")
    record = store.record(run_id)
    evidence, _, _, ev_version, assurance = _read_evidence_full(store, record, EXPORT_EVIDENCE)
    if {item.name for item in evidence.parent.iterdir()} != set(record.artifacts):
        raise ValueError(f"{run_id}: 成果物の一覧が記録と一致しません")
    for name in record.artifacts.keys() - {EXPORT_EVIDENCE}:
        store.artifact_path(run_id, name)
    _verify_export_dependencies(store, record.inputs)

    verified_checks: list[str] = ["sealed_evidence", "export_dependencies"]
    if expected_selection is not None:
        _verify_export_selection(store, record, expected_selection)
        verified_checks.append("expected_export_selection")
    unverified: list[str] = []

    if ev_version == 3 and assurance is not None:
        cv_store = RunStore(store.competition_dir.parent.parent)
        if gate_version(cv_store) < 3:
            raise ValueError(
                f"{run_id}: v3 export に対して quality-gates.toml が旧バージョンへ降格しています"
            )
        sealed_reconciled_obj = assurance["reconciled_artifacts"]
        sealed_reconciled = (
            set(cast(dict[str, str], sealed_reconciled_obj))
            if isinstance(sealed_reconciled_obj, dict)
            else set[str]()
        )
        if audit_mode == "published_contract":
            _verify_v3_contract_match(
                run_id,
                assurance,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
            )
    else:
        sealed_reconciled = set[str]()

    if (
        expected_selection is not None
        and require_level == "semantic_reverified"
        and (
            audit_mode != "published_contract"
            or artifact_contract is None
            or not sealed_reconciled <= set(reconcilers or ())
        )
    ):
        raise ValueError(
            f"{run_id}: semantic_reverified に必要な export の意味契約が不足しています"
        )

    reconciler_keys_before = tuple(sorted(reconcilers)) if reconcilers else ()

    schema_checked = False
    if artifact_contract is not None:
        validated = _contracts().validate_artifact_dir(
            evidence.parent,
            artifact_contract,
            managed_files=frozenset({SELECTION, EXPORT_EVIDENCE}),
            valid_masks=valid_masks,
            allow_nested=False,
        )
        expected_manifest = {
            k: v for k, v in record.artifacts.items() if k not in {SELECTION, EXPORT_EVIDENCE}
        }
        if validated != expected_manifest:
            raise ValueError(f"{run_id}: 再検証した export 成果物ハッシュが記録と一致しません")
        verified_checks.append("artifact_schema")
        schema_checked = True
    else:
        unverified.append("artifact_schema_recheck")

    reconciled_checked = not sealed_reconciled
    if reconcilers:
        contracts = _contracts()
        for rel_name, build_expected in sorted(reconcilers.items()):
            if rel_name not in record.artifacts:
                raise ValueError(
                    f"{run_id}: reconcilers の対象 {rel_name!r} が export 成果物にありません"
                )
            eff_policy = contracts.resolve_reconciliation_policy(
                rel_name, build_expected, reconciliation_policies
            )
            expected_doc = build_expected(evidence.parent)
            contracts.reconcile_json_evidence(
                evidence.parent / rel_name,
                expected_doc,
                expected_sha256=record.artifacts[rel_name],
                policy=eff_policy,
            )
        verified_checks.append("evidence_reconciliation")
        reconciled_checked = sealed_reconciled <= set(reconcilers)
    if not reconciled_checked:
        unverified.append("evidence_reconciliation_recheck")

    if ev_version == 3 and assurance is not None and audit_mode == "published_contract":
        reconciler_keys_after = tuple(sorted(reconcilers)) if reconcilers else ()
        if reconciler_keys_after != reconciler_keys_before:
            raise ValueError(
                f"{run_id}: export 再監査の実行中に reconcilers の構成が変更されました"
            )
        _verify_v3_contract_match(
            run_id,
            assurance,
            artifact_contract=artifact_contract,
            valid_masks=valid_masks,
            reconcilers=reconcilers,
            reconciliation_policies=reconciliation_policies,
        )

    unverified.extend(_non_reexecuted_aspects(assurance))
    unverified.append("reproduced_from_inputs")

    if audit_mode == "custom_audit":
        if schema_checked or reconcilers:
            verified_checks.append("custom_audit")
        unverified.append("published_contract_reverification")
        level: VerificationLevel = (
            "custom_audited" if (schema_checked or bool(reconcilers)) else "sealed_identity"
        )
    else:
        level = (
            "semantic_reverified" if (schema_checked and reconciled_checked) else "sealed_identity"
        )
    if require_level == "semantic_reverified" and level != "semantic_reverified":
        raise ValueError(
            f"{run_id}: semantic_reverified 水準の再検証が未達です（水準: {level}, 未検証: {', '.join(unverified)}）"
        )

    return VerificationReport(
        run_id=run_id,
        gate_version=ev_version,
        record=record,
        level=level,
        verified_checks=tuple(verified_checks),
        unverified_aspects=tuple(unverified),
    )


def verify_export(
    store: RunStore,
    run_id: str,
    *,
    artifact_contract: ArtifactContract | None = None,
    reconcilers: Mapping[str, ReconcilerCallable] | None = None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
    audit_mode: AuditMode = "published_contract",
    require_level: Literal["sealed_identity", "semantic_reverified"] = "sealed_identity",
) -> ExperimentRecord:
    """公開済み export Store から、成果物・ログ・CV 依存（および任意の v3 意味契約）を再照合する。"""
    return audit_export(
        store,
        run_id,
        artifact_contract=artifact_contract,
        reconcilers=reconcilers,
        reconciliation_policies=reconciliation_policies,
        valid_masks=valid_masks,
        audit_mode=audit_mode,
        require_level=require_level,
    ).record


def publish_export(
    store: RunStore,
    run_id: str,
    *,
    plan: SelectionPlan,
    receipt: Path,
    assess: AssessOOF,
    source: SourceSpec,
    write: Callable[[Path, ExperimentRecord], None],
    required_outputs: tuple[str, ...],
    validate_outputs: Callable[[Path], None],
    export_files: tuple[str, ...] = (),
    recorder: CheckRecorder | None = None,
    check_outputs: Callable[[Path, CheckRecorder], None] | None = None,
    artifact_contract: ArtifactContract | None = None,
    reconcilers: Mapping[str, ReconcilerCallable] | None = None,
    reconciliation_policies: Mapping[str, ReconciliationPolicy] | None = None,
    valid_masks: Mapping[str, np.ndarray[Any, Any]] | None = None,
) -> Path:
    """選定とソースを確認後、選定 run を渡して export し、証跡ごと公開する。"""
    start_version, policy, start_policy_hash = _read_policy_state(store)
    _assert_no_v3_downgrade(store, start_version)
    _require_execution(store, source)
    if start_version >= 2 and plan.configuration is None:
        raise ValueError("実効設定を含む選定計画が必要です")

    selected = verify_selection(store, plan, receipt, assess)
    candidates = {cand: store.record(cand) for cand in plan.candidates}
    if any(
        record.artifacts.get(CV_EVIDENCE) != selected.evidence[record.run_id]
        for record in candidates.values()
    ):
        raise ValueError("選定後に候補の CV 証跡が変わりました")

    is_v3 = start_version == 3
    artifact_contract_sha256 = ""
    valid_masks_sha256: dict[str, str] = {}
    reconciliation_contracts: dict[str, str] = {}
    if is_v3:
        assert policy is not None
        assert start_policy_hash is not None
        _require_marker_in_source(store, source)
        policy_hash = start_policy_hash
        for cand_id, cand_record in candidates.items():
            _, _, _, cand_ver, _ = _read_evidence_full(store, cand_record)
            if cand_ver != 3:
                raise ValueError(
                    f"Quality Gate v3 の export には全候補が v3 CV 証跡を持つ必要があります（{cand_id}: v{cand_ver}）"
                )
        if artifact_contract is None:
            raise ValueError("Quality Gate v3 の export では artifact_contract の指定が必須です")
        if artifact_contract.allow_extra:
            raise ValueError("Quality Gate v3 では ArtifactContract(allow_extra=False) が必須です")
        (
            artifact_contract_sha256,
            valid_masks_sha256,
            reconciliation_contracts,
        ) = _capture_v3_semantic_contracts(
            artifact_contract, valid_masks, reconcilers, reconciliation_policies
        )
    else:
        policy_hash = ""

    expected_semantic = (
        artifact_contract_sha256,
        valid_masks_sha256,
        reconciliation_contracts,
    )

    winner = candidates[selected.winner]
    _, expected, _ = _read_evidence(store, winner)
    if source.snapshot() != expected:
        raise ValueError("export のソースまたは設定が選定された CV と一致しません")
    export_source = replace(source, files=(*source.files, *export_files))
    export_snapshot = export_source.snapshot() if export_files else expected

    active_recorder: CheckRecorder | None = None
    if is_v3:
        assert source.execution is not None
        contracts = _contracts()
        expected_export_binding = contracts.RecorderBinding(
            scope="export",
            competition_dir=store.competition_dir.resolve().as_posix(),
            run_id=run_id,
            token="export",
            source_sha256=_sha256_text(export_snapshot),
            data_hash=source.execution.data_hash,
        )
        if recorder is not None:
            if recorder.binding != expected_export_binding:
                raise ValueError(
                    "別 run・別スコープ・別契約の CheckRecorder は export に使用できません"
                )
            recorder.assert_clean()
            active_recorder = recorder
        else:
            active_recorder = contracts.CheckRecorder(expected_export_binding)

    export_store = RunStore(store.competition_dir / "outputs" / "exports")
    inputs = {
        f"cv:{candidate}/{name}": digest
        for candidate, record in candidates.items()
        for name, digest in record.artifacts.items()
    }
    _verify_export_dependencies(export_store, inputs)
    record = replace(
        winner,
        run_id=run_id,
        model=f"export:{winner.model}",
        metric=f"cv_reference:{winner.metric}",
        inputs=inputs,
        hypothesis="選定済みモデルの export",
        changed_one_thing="全学習データでの最終学習または提出生成",
        runtime_sec=None,
        peak_memory_mb=None,
        code_version=code_version(REPO_ROOT),
        late_score=None,
        conclusion="",
        next_experiment="",
    )

    checked_artifacts: dict[str, str] = {}
    reconciled_artifacts: dict[str, str] = {}
    structural_entries: list[dict[str, object]] = []

    def _assert_export_policy_unchanged() -> None:
        cur_version, _, cur_hash = _read_policy_state(store)
        if cur_version != start_version or cur_hash != start_policy_hash:
            raise ValueError("export 生成中に quality-gates.toml が変更されました")

    def checked_write(path: Path) -> None:
        write(path, winner)
        if not required_outputs or not set(required_outputs) <= {
            item.name
            for item in path.iterdir()
            if item.is_file() and item.name not in {SELECTION, EXPORT_EVIDENCE}
        }:
            raise ValueError("必須の export 成果物がありません")

        if is_v3:
            assert policy is not None
            assert artifact_contract is not None
            assert active_recorder is not None
            assert source.execution is not None

            _assert_v3_semantic_contracts_unchanged(
                expected_semantic,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
                stage="export 成果物生成",
            )
            contracts = _contracts()
            validated = contracts.validate_artifact_dir(
                path,
                artifact_contract,
                managed_files=frozenset({SELECTION, EXPORT_EVIDENCE}),
                valid_masks=valid_masks,
                allow_nested=False,
            )
            checked_artifacts.clear()
            checked_artifacts.update(validated)

            validate_outputs(path)
            if check_outputs is not None:
                check_outputs(path, active_recorder)

            _assert_export_policy_unchanged()
            if export_source.snapshot() != export_snapshot:
                raise ValueError("export 中にソースまたは設定が変わりました")
            _verify_export_dependencies(export_store, inputs)

            roles = artifact_contract.normalized_roles()
            reconciled_artifacts.clear()
            if policy.uses_holdout:
                holdout_preds = {
                    name for name, role in roles.items() if role == "holdout_prediction"
                }
                holdout_evids = {name for name, role in roles.items() if role == "holdout_evidence"}
                if not holdout_preds:
                    raise ValueError(
                        "uses_holdout=true の export では ArtifactContract.roles に "
                        "'holdout_prediction' の成果物宣言が必須です"
                    )
                if not holdout_evids:
                    raise ValueError(
                        "uses_holdout=true の export では ArtifactContract.roles に "
                        "'holdout_evidence' の成果物宣言が必須です"
                    )
                if not reconcilers:
                    raise ValueError(
                        "uses_holdout=true の export ではホールドアウト証跡の reconcilers が必須です"
                    )
                # 役割宣言による必須証跡に加え、名前に holdout を含む JSON も補助的に漏れ検出する
                aux_holdout_json = {
                    name
                    for name in checked_artifacts
                    if name.endswith(".json") and "holdout" in name.lower()
                }
                missing_holdout = sorted((holdout_evids | aux_holdout_json) - set(reconcilers))
                if missing_holdout:
                    raise ValueError(
                        f"ホールドアウト証跡ファイルが reconcilers に含まれていません: {missing_holdout}"
                    )
            if reconcilers:
                for rel_name, build_expected in sorted(reconcilers.items()):
                    if rel_name not in checked_artifacts:
                        raise ValueError(
                            f"reconcilers の対象 {rel_name!r} が export 成果物に含まれていません"
                        )
                    eff_policy = contracts.resolve_reconciliation_policy(
                        rel_name, build_expected, reconciliation_policies
                    )
                    expected_doc = build_expected(path)
                    reconciled_digest = contracts.reconcile_json_evidence(
                        path / rel_name,
                        expected_doc,
                        expected_sha256=checked_artifacts[rel_name],
                        policy=eff_policy,
                    )
                    reconciled_artifacts[rel_name] = reconciled_digest

            _assert_v3_semantic_contracts_unchanged(
                expected_semantic,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
                stage="export 検証・証跡照合",
            )

            # validate_outputs / check_outputs 後に成果物ハッシュが変わっていないことを再確認
            post_check_hashes = {
                name: file_sha256(path / name) for name in sorted(checked_artifacts)
            }
            if post_check_hashes != checked_artifacts:
                raise ValueError("export 検証処理中に成果物が改変されました")

            reload_subjects = _detect_export_reload_subjects(
                checked_artifacts, required_outputs, roles
            )
            required_artifact_subjects: dict[str, frozenset[str]] = {}
            # CV で通過した検査は、最終再学習・推論の検査を兼ねない。
            required_specs: dict[str, CheckRequirement] = dict(
                contracts.required_cv_check_specs(policy)
            )
            if reload_subjects:
                if "export_reload" not in active_recorder.verdicts:
                    raise ValueError(
                        "モデル成果物と予測・提出ファイルを含む export では export_reload パリティ検査が必須です"
                    )
                required_artifact_subjects["export_reload"] = reload_subjects
                required_specs["export_reload"] = contracts.export_reload_requirement()
            passed_names = {
                name
                for name, verdict in active_recorder.verdicts.items()
                if verdict.status == "passed"
            }
            missing_checks = sorted(set(required_specs) - passed_names)
            if missing_checks:
                raise ValueError(
                    "必須の意味的不変条件・パリティ検査が未実行です: " + ", ".join(missing_checks)
                )

            authoritative = frozenset(
                {
                    source.execution.data_hash,
                    _sha256_text(export_snapshot),
                    policy_hash,
                    *inputs.values(),
                }
            )
            active_recorder.verify_subject_bindings(
                authoritative_digests=authoritative,
                published_artifacts=checked_artifacts,
                required_artifact_subjects=required_artifact_subjects,
                required_specs=required_specs,
            )

            structural_entries.clear()
            structural_entries.append(
                {
                    "name": "artifact_schema",
                    "kind": "schema",
                    "boundary": "export_reload",
                    "status": "passed",
                    "subject_hashes": dict(sorted(checked_artifacts.items())),
                    "details": {
                        "allow_extra": False,
                        "artifact_contract_sha256": artifact_contract_sha256,
                    },
                }
            )
            if reconciled_artifacts:
                structural_entries.append(
                    {
                        "name": "evidence_reconciliation",
                        "kind": "evidence",
                        "boundary": "export_reload",
                        "status": "passed",
                        "subject_hashes": dict(sorted(reconciled_artifacts.items())),
                        "details": {"files": sorted(reconciled_artifacts)},
                    }
                )
        else:
            validate_outputs(path)
            _assert_export_policy_unchanged()
            if export_source.snapshot() != export_snapshot:
                raise ValueError("export 中にソースまたは設定が変わりました")
            _verify_export_dependencies(export_store, inputs)

        write_selection(path / SELECTION, selected)

    def seal(artifacts: Mapping[str, str]) -> str:
        _assert_export_policy_unchanged()
        if export_source.snapshot() != export_snapshot:
            raise ValueError("export 中にソースまたは設定が変わりました")
        document: dict[str, object] = {
            "source": export_snapshot,
            "record": _record_identity(record),
            "artifacts": dict(artifacts),
        }
        if is_v3:
            assert policy is not None
            assert artifact_contract is not None
            assert active_recorder is not None
            non_selection = {k: v for k, v in artifacts.items() if k != SELECTION}
            if non_selection != checked_artifacts:
                raise ValueError("検証後に export 成果物一覧またはハッシュが変化しました")
            _assert_v3_semantic_contracts_unchanged(
                expected_semantic,
                artifact_contract=artifact_contract,
                valid_masks=valid_masks,
                reconcilers=reconcilers,
                reconciliation_policies=reconciliation_policies,
                stage="export 封印直前",
            )
            active_recorder.reverify_watched_paths()
            checks = [
                *structural_entries,
                *active_recorder.snapshot(),
            ]
            document["gate_version"] = 3
            document["assurance"] = _contracts().build_export_assurance(
                policy=policy,
                policy_hash=policy_hash,
                checked_artifacts=checked_artifacts,
                artifact_contract_sha256=artifact_contract_sha256,
                valid_masks_sha256=valid_masks_sha256,
                reconciled_artifacts=reconciled_artifacts,
                reconciliation_contracts=reconciliation_contracts,
                checks=checks,
            )
        return _json(document) + "\n"

    with export_store.reserve(run_id) as reservation:
        return export_store.publish(
            reservation,
            record,
            checked_write,
            seal=(EXPORT_EVIDENCE, seal),
        )
