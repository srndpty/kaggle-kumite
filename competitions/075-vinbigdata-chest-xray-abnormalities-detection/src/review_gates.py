"""Read-only Phase D entry points shared by the CLI and integration tests."""

from collections.abc import Callable, Mapping
from pathlib import Path

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    AnalysisVerificationReport,
    ArtifactContract,
    ReconcilerContract,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.quality_gates import AssessOOF, SelectionPlan, audit_export, verify_selection
from kumite.runs import RunStore


def write_analysis(
    path: Path, inputs: AnalysisInputContract, recompute: Callable[[], Mapping[str, object]]
) -> Path:
    if path.exists():
        raise FileExistsError(path)
    return write_analysis_bundle(path, AnalysisManifest(**inputs, results=recompute()))


def verify_analysis(
    path: Path,
    inputs: AnalysisInputContract,
    store: RunStore,
    repo: Path,
    recompute: Callable[[], Mapping[str, object]],
) -> AnalysisVerificationReport:
    return audit_analysis_bundle(
        path,
        cv_store=store,
        repo_root=repo,
        expected_inputs=inputs,
        recompute=lambda _stored: recompute(),
        require_level="analysis_reproduced",
    )


def audit_holdout(
    cv: RunStore,
    exports: RunStore,
    run_id: str,
    plan: SelectionPlan,
    receipt: Path,
    assess: AssessOOF,
    contract: ArtifactContract,
    reconcilers: Mapping[str, ReconcilerContract],
    score: Callable[[], float],
) -> float:
    selected = verify_selection(cv, plan, receipt, assess)
    audit_export(
        exports,
        run_id,
        expected_selection=selected,
        artifact_contract=contract,
        reconcilers=reconcilers,
        require_level="semantic_reverified",
    )
    return score()
