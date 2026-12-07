"""新規コンペの v3 テンプレートを、生成入口から公開まで通す。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from kumite.catalog import find_competition, load_catalog
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    JsonSchema,
    TableSchema,
    parse_gate_policy_bytes,
)
from kumite.crossfit import CrossFitResult, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.experiments import ExperimentRecord
from kumite.paths import CATALOG_CSV, REPO_ROOT, TEMPLATE_DIR
from kumite.policy_check import audit_git_policy_diff, main
from kumite.provenance import array_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_export,
    write_selection,
)
from kumite.runs import RunStore
from kumite.scaffold import create_competition_dir

_COMPETITION = find_competition(load_catalog(CATALOG_CSV), 1)
_TEMPLATE = (TEMPLATE_DIR / "quality-gates.toml").read_text(encoding="utf-8")
_DATA_HASH = "a" * 64


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")


def _scaffold(tmp_path: Path) -> Path:
    return create_competition_dir(_COMPETITION, tmp_path / "comps", TEMPLATE_DIR)


def _confirm_tabular(marker: Path, *, postprocess: bool = False) -> None:
    """生成された雛形の文面を、この合成タスクの確定契約へ変える。"""
    text = _TEMPLATE.replace('task_family = "unconfirmed"', 'task_family = "tabular"')
    text = text.replace(
        "required_invariants = []",
        'required_invariants = ["prediction_matches_fit"]',
    )
    if postprocess:
        text = text.replace("has_postprocessing = false", "has_postprocessing = true")
    marker.write_text(text, encoding="utf-8")


def _fit(y: np.ndarray) -> np.ndarray:
    return y + 0.1


def test_existing_competitions_keep_their_own_gate_version() -> None:
    """テンプレートが v3 でも、既存コンペの quality-gates.toml は v3 にならない。"""
    markers = list((REPO_ROOT / "competitions").glob("*/quality-gates.toml"))
    assert markers
    for marker in markers:
        policy = parse_gate_policy_bytes(marker.read_bytes())
        assert policy.version < 3
    legacy = [
        path
        for path in (REPO_ROOT / "competitions").iterdir()
        if path.is_dir() and not (path / "quality-gates.toml").is_file()
    ]
    assert legacy


def test_template_upgrade_is_allowed_and_downgrade_stays_red(tmp_path: Path) -> None:
    repo = tmp_path / "upgrade"
    _init_repo(repo)
    marker = repo / "templates" / "competition" / "quality-gates.toml"
    marker.parent.mkdir(parents=True)
    marker.write_text("version = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "v2 template")
    base = _git(repo, "rev-parse", "HEAD")
    marker.write_text(_TEMPLATE, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "adopt v3 template")
    head = _git(repo, "rev-parse", "HEAD")
    report = audit_git_policy_diff(repo, base, head)
    assert report.ok
    assert main(["--repo", str(repo), "--base", base, "--head", head]) == 0

    marker.write_text("version = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "QUALITY_GATE_WEAKENING_ACK: templates/competition/quality-gates.toml | "
        "テンプレートを旧版へ戻す理由を書く\n",
    )
    downgraded = _git(repo, "rev-parse", "HEAD")
    weakened = audit_git_policy_diff(repo, head, downgraded)
    assert not weakened.ok
    assert weakened.failures[0].reason_declared is True
    assert main(["--repo", str(repo), "--base", head, "--head", downgraded]) == 1


def test_ci_scope_does_not_treat_policy_template_as_docs(tmp_path: Path) -> None:
    """ローカルで ci-scope.ps1 を実行する。実 GitHub Actions の結果ではない。"""
    script = REPO_ROOT / ".github" / "scripts" / "ci-scope.ps1"

    policy_repo = tmp_path / "policy"
    _init_repo(policy_repo)
    (policy_repo / "README.md").write_text("before\n", encoding="utf-8")
    policy_marker = policy_repo / "templates" / "competition" / "quality-gates.toml"
    policy_marker.parent.mkdir(parents=True)
    policy_marker.write_text("version = 2\n", encoding="utf-8")
    _git(policy_repo, "add", ".")
    _git(policy_repo, "commit", "-m", "base")
    policy_base = _git(policy_repo, "rev-parse", "HEAD")
    policy_marker.write_text(_TEMPLATE, encoding="utf-8")
    _git(policy_repo, "add", ".")
    _git(policy_repo, "commit", "-m", "template")
    policy_head = _git(policy_repo, "rev-parse", "HEAD")
    policy_scope = subprocess.run(
        ["pwsh", "-File", str(script), "-Base", policy_base, "-Head", policy_head],
        cwd=policy_repo,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "mode=full" in policy_scope.stdout

    docs_repo = tmp_path / "docs"
    _init_repo(docs_repo)
    (docs_repo / "README.md").write_text("before\n", encoding="utf-8")
    _git(docs_repo, "add", ".")
    _git(docs_repo, "commit", "-m", "base")
    docs_base = _git(docs_repo, "rev-parse", "HEAD")
    (docs_repo / "README.md").write_text("after\n", encoding="utf-8")
    _git(docs_repo, "add", ".")
    _git(docs_repo, "commit", "-m", "readme")
    docs_head = _git(docs_repo, "rev-parse", "HEAD")
    docs_scope = subprocess.run(
        ["pwsh", "-File", str(script), "-Base", docs_base, "-Head", docs_head],
        cwd=docs_repo,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "mode=docs" in docs_scope.stdout


def _source(comp: Path) -> SourceSpec:
    return SourceSpec(
        comp,
        ("quality-gates.toml", "src/train.py"),
        {"seed": 1},
        execution=ExecutionContract(_DATA_HASH, {"seed": 1, "recipe": "mean"}),
    )


def _evaluation(y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> Evaluation:
    return Evaluation(
        "adoption-smoke",
        "mae",
        False,
        lambda yt, yp: float(np.mean(np.abs(yt - yp))),
        _DATA_HASH,
        "s1",
        array_sha256(split_roles(len(y), splits)),
        1,
    )


def _contract(n_rows: int) -> ArtifactContract:
    return ArtifactContract(
        rules={
            "oof.npy": ArraySchema(dtype="float64", shape=(n_rows,), finite="all"),
            "fold_info.json": JsonSchema(root_type="array"),
        },
        allow_extra=False,
    )


def _publish(
    comp: Path,
    run_id: str,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    oof: np.ndarray,
    *,
    source: SourceSpec | None = None,
    contract: ArtifactContract | None = None,
    record_fit: bool = True,
    extra_file: bool = False,
) -> None:
    store = RunStore(comp)
    plan = SelectionPlan((run_id,), 0.0, {"task": "tabular"})
    spec = source if source is not None else _source(comp)
    with reserve_cv(store, run_id, spec, {}, plan) as (reservation, start):
        recorder = start.recorder
        assert recorder is not None
        if record_fit:

            def _check_fit() -> dict[str, int]:
                expected = _fit(y)
                if oof.shape != expected.shape or not np.array_equal(oof, expected):
                    raise ValueError("CV に使った予測が fit の結果と一致しません")
                return {"rows": len(oof)}

            recorder.run(
                "prediction_matches_fit",
                kind="invariant",
                boundary="feature_build",
                check=_check_fit,
                subject_hashes={"data_hash": _DATA_HASH},
            )
        result = CrossFitResult(oof=oof, query=np.zeros(0), infos=[{}, {}])

        def _write(out: Path) -> None:
            if extra_file:
                (out / "extra.txt").write_text("nope", encoding="utf-8")

        publish_cv_run(
            store,
            reservation,
            _evaluation(y, splits),
            Trial("baseline", "synthetic", "constant", "smoke"),
            y,
            splits,
            result,
            0.01,
            _write,
            save_query=False,
            gate=(spec, start, (len(y),)),
            artifact_contract=contract,
        )


def test_new_competition_smoke_publishes_selection_and_export(tmp_path: Path) -> None:
    comp = _scaffold(tmp_path)
    marker = comp / "quality-gates.toml"
    assert marker.read_text(encoding="utf-8") == _TEMPLATE
    assert parse_gate_policy_bytes(marker.read_bytes()).task_family == "unconfirmed"
    _confirm_tabular(marker)
    (comp / "src" / "train.py").write_text("# synthetic baseline\n", encoding="utf-8")
    y = np.array([1.0, 2.0, 3.0, 4.0])
    splits = [
        (np.array([0, 1]), np.array([2, 3])),
        (np.array([2, 3]), np.array([0, 1])),
    ]
    oof = _fit(y)
    contract = _contract(len(y))
    _publish(comp, "E00", y, splits, oof, contract=contract)
    store = RunStore(comp)
    assess = dense_oof(
        y,
        splits,
        lambda yt, yp: float(np.mean(np.abs(yt - yp))),
        expected_shape=(len(y),),
        data_hash=_DATA_HASH,
    )
    verified = verify_cv_run(
        store,
        "E00",
        assess,
        artifact_contract=contract,
        require_level="semantic_reverified",
    )
    assert verified.run_id == "E00"
    plan = SelectionPlan(("E00",), 0.0, {"task": "tabular"})
    receipt = comp / "selection.json"
    write_selection(receipt, select_runs(store, plan, assess))
    export_contract = ArtifactContract(
        rules={
            "submission.csv": TableSchema(columns=("id", "target"), expected_rows=2),
        },
        roles={"submission.csv": "submission"},
        allow_extra=False,
    )

    def _write_export(out: Path, _winner: ExperimentRecord) -> None:
        (out / "submission.csv").write_text("id,target\n0,1.1\n1,2.1\n", encoding="utf-8")

    def _validate(path: Path) -> None:
        text = (path / "submission.csv").read_text(encoding="utf-8")
        if not text.startswith("id,target\n"):
            raise ValueError("提出の列が違います")

    publish_export(
        store,
        "final",
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=_source(comp),
        write=_write_export,
        required_outputs=("submission.csv",),
        validate_outputs=_validate,
        artifact_contract=export_contract,
    )
    export_store = RunStore(comp / "outputs" / "exports")
    exported = verify_export(
        export_store,
        "final",
        artifact_contract=export_contract,
        require_level="semantic_reverified",
    )
    assert exported.run_id == "final"


def test_new_competition_smoke_rejects_broken_publishes(tmp_path: Path) -> None:
    comp = _scaffold(tmp_path)
    _confirm_tabular(comp / "quality-gates.toml")
    (comp / "src" / "train.py").write_text("# synthetic baseline\n", encoding="utf-8")
    y = np.array([1.0, 2.0, 3.0, 4.0])
    splits = [
        (np.array([0, 1]), np.array([2, 3])),
        (np.array([2, 3]), np.array([0, 1])),
    ]
    oof = _fit(y)
    bare = SourceSpec(
        comp,
        ("src/train.py",),
        {"seed": 1},
        execution=ExecutionContract(_DATA_HASH, {"seed": 1, "recipe": "mean"}),
    )
    with pytest.raises(ValueError, match=r"quality-gates\.toml"):
        _publish(comp, "E10", y, splits, oof, source=bare, contract=_contract(len(y)))
    assert RunStore(comp).records() == []

    with pytest.raises(ValueError, match="artifact_contract"):
        _publish(comp, "E11", y, splits, oof, contract=None)
    assert all(record.run_id != "E11" for record in RunStore(comp).records())

    _confirm_tabular(comp / "quality-gates.toml", postprocess=True)
    with pytest.raises(ValueError, match="pre_postprocess"):
        _publish(comp, "E12", y, splits, oof, contract=_contract(len(y)))
    assert all(record.run_id != "E12" for record in RunStore(comp).records())

    _confirm_tabular(comp / "quality-gates.toml", postprocess=False)
    with pytest.raises(ValueError, match="未宣言"):
        _publish(comp, "E13", y, splits, oof, contract=_contract(len(y)), extra_file=True)
    assert all(record.run_id != "E13" for record in RunStore(comp).records())

    with pytest.raises(ValueError, match="fit の結果"):
        _publish(comp, "E14", y, splits, oof + 1.0, contract=_contract(len(y)))
    assert all(record.run_id != "E14" for record in RunStore(comp).records())
