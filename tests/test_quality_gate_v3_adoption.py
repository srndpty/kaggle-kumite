"""新規コンペの v3 テンプレートを、生成入口から公開まで通す。"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest

from kumite.catalog import find_competition, load_catalog
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    TableSchema,
    parse_gate_policy_bytes,
)
from kumite.crossfit import CrossFitResult, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.experiments import ExperimentRecord
from kumite.paths import CATALOG_CSV, REPO_ROOT, TEMPLATE_DIR
from kumite.policy_check import audit_git_policy_diff, main
from kumite.provenance import array_sha256, file_sha256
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
from kumite.runs import CV_EVIDENCE, EXPORT_EVIDENCE_FILE, RunStore
from kumite.scaffold import create_competition_dir

_COMPETITION = find_competition(load_catalog(CATALOG_CSV), 1)
_TEMPLATE = (TEMPLATE_DIR / "quality-gates.toml").read_text(encoding="utf-8")
# 正式採用時点の competitions/。この集合だけが v1 / v2 / Legacy のままであることを見る。
# 後から足したディレクトリは v3 でもよい。
_ADOPTED_COMPETITIONS = frozenset(
    {
        "001-otto-group-product-classification-challenge",
        "002-porto-seguro-safe-driver-prediction",
        "003-santander-customer-transaction-prediction",
        "004-home-credit-default-risk",
        "005-home-credit-credit-risk-model-stability",
        "006-amex-default-prediction",
        "007-ieee-fraud-detection",
        "008-microsoft-malware-prediction",
        "009-talkingdata-adtracking-fraud-detection",
        "010-bnp-paribas-cardif-claims-management",
        "011-allstate-claims-severity",
        "012-mercedes-benz-greener-manufacturing",
        "013-bosch-production-line-performance",
        "014-zillow-prize-1",
        "015-elo-merchant-category-recommendation",
        "016-petfinder-adoption-prediction",
        "017-riiid-test-answer-prediction",
        "018-data-science-bowl-2019",
        "019-rossmann-store-sales",
        "020-favorita-grocery-sales-forecasting",
        "021-m5-forecasting-accuracy",
        "022-m5-forecasting-uncertainty",
        "023-ashrae-energy-prediction",
        "024-recruit-restaurant-visitor-forecasting",
        "025-optiver-realized-volatility-prediction",
        "026-optiver-trading-at-the-close",
        "031-LANL-Earthquake-Prediction",
        "033-h-and-m-personalized-fashion-recommendations",
        "034-santander-product-recommendation",
        "035-kkbox-music-recommendation-challenge",
        "036-kkbox-churn-prediction-challenge",
        "037-shopee-product-matching",
        "040-otto-recommender-system",
        "041-jigsaw-toxic-comment-classification-challenge",
        "042-jigsaw-unintended-bias-in-toxicity-classification",
        "043-jigsaw-multilingual-toxic-comment-classification",
        "044-jigsaw-toxic-severity-rating",
        "045-quora-question-pairs",
        "046-quora-insincere-questions-classification",
        "047-google-quest-challenge",
        "048-tweet-sentiment-extraction",
        "049-commonlitreadabilityprize",
        "050-commonlit-evaluate-student-summaries",
        "051-feedback-prize-2021",
        "052-feedback-prize-effectiveness",
        "053-feedback-prize-english-language-learning",
        "054-us-patent-phrase-to-phrase-matching",
        "055-nbme-score-clinical-patient-notes",
        "056-llm-detect-ai-generated-text",
        "057-kaggle-llm-science-exam",
        "058-eedi-mining-misconceptions-in-mathematics",
        "059-cassava-leaf-disease-classification",
        "060-state-farm-distracted-driver-detection",
        "061-planet-understanding-the-amazon-from-space",
        "062-rsna-pneumonia-detection-challenge",
        "068-siim-isic-melanoma-classification",
        "069-isic-2024-challenge",
        "070-tgs-salt-identification-challenge",
        "071-carvana-image-masking-challenge",
        "072-severstal-steel-defect-detection",
        "073-airbus-ship-detection",
        "074-global-wheat-detection",
        "077-sartorius-cell-instance-segmentation",
        "080-uw-madison-gi-tract-image-segmentation",
        "082-google-research-identify-contrails-reduce-global-warming",
        "083-tensorflow-speech-recognition-challenge",
        "084-freesound-audio-tagging-2019",
        "085-rfcx-species-audio-detection",
        "086-birdclef-2021",
        "088-birdclef-2026",
        "089-hms-harmful-brain-activity-classification",
        "090-child-mind-institute-detect-sleep-states",
        "091-tlvmc-parkinsons-freezing-gait-prediction",
        "092-g2net-gravitational-wave-detection",
        "093-lish-moa",
        "094-stanford-covid-vaccine",
    }
)
_SPLITS: list[tuple[np.ndarray, np.ndarray]] = [
    (np.array([0, 1]), np.array([2, 3])),
    (np.array([2, 3]), np.array([0, 1])),
]
_QUERY = np.array([[10.0], [11.0]], dtype=np.float64)
_TRAIN_SOURCE = '''\
"""合成データの平均値予測。検証行のラベルは学習に渡さない。"""

import numpy as np


def fit(x: np.ndarray, y: np.ndarray) -> float:
    if x.shape[0] != y.shape[0] or y.size == 0:
        raise ValueError("学習行がありません")
    return float(np.mean(y))


def predict(model: float, x: np.ndarray) -> np.ndarray:
    return np.full(x.shape[0], model, dtype=np.float64)
'''
_load_count = 0


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")


def _scaffold(tmp_path: Path) -> Path:
    return create_competition_dir(
        _COMPETITION, tmp_path / "comps", TEMPLATE_DIR, tmp_path / "storage"
    )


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


class _MeanTrainer(Protocol):
    def fit(self, x: np.ndarray, y: np.ndarray) -> float: ...

    def predict(self, model: float, x: np.ndarray) -> np.ndarray: ...


def _table() -> np.ndarray:
    features = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    target = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    return np.column_stack((features, target))


def _install_training(comp: Path) -> Path:
    (comp / "src" / "train.py").write_text(_TRAIN_SOURCE, encoding="utf-8")
    data = comp / "data" / "train.npy"
    np.save(data, _table())
    return data


def _load_train(path: Path) -> _MeanTrainer:
    global _load_count
    _load_count += 1
    spec = importlib.util.spec_from_file_location(f"adoption_train_{_load_count}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"学習ソースを読み込めません: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(_MeanTrainer, module)


def _training_columns(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(table[:, :1], dtype=np.float64), np.asarray(table[:, 1], dtype=np.float64)


def _fold_oof(
    train: _MeanTrainer,
    features: np.ndarray,
    target: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    oof = np.empty(len(target), dtype=np.float64)
    covered = np.zeros(len(target), dtype=bool)
    for train_idx, valid_idx in splits:
        model = train.fit(features[train_idx], target[train_idx])
        oof[valid_idx] = train.predict(model, features[valid_idx])
        covered[valid_idx] = True
    if not covered.all():
        raise ValueError("検証行が fold を覆っていません")
    return oof


def _sealed_source(store: RunStore, run_id: str, evidence_name: str) -> dict[str, object]:
    decoded_payload: object = json.loads(
        store.artifact_path(run_id, evidence_name).read_text(encoding="utf-8")
    )
    if not isinstance(decoded_payload, dict):
        raise AssertionError("証跡の形式が不正です")
    payload = cast(dict[str, object], decoded_payload)
    source = payload.get("source")
    if not isinstance(source, str):
        raise AssertionError("学習ソースが証跡にありません")
    decoded_source: object = json.loads(source)
    if not isinstance(decoded_source, dict):
        raise AssertionError("学習ソースの形式が不正です")
    return cast(dict[str, object], decoded_source)


def test_existing_competitions_keep_their_own_gate_version() -> None:
    """正式採用時点のコンペは v3 にしない。対象外の新規コンペは v3 でもよい。"""
    root = REPO_ROOT / "competitions"
    seen_marker = False
    seen_legacy = False
    for name in sorted(_ADOPTED_COMPETITIONS):
        path = root / name
        assert path.is_dir()
        marker = path / "quality-gates.toml"
        if marker.is_file():
            seen_marker = True
            assert parse_gate_policy_bytes(marker.read_bytes()).version < 3
        else:
            seen_legacy = True
    assert seen_marker
    assert seen_legacy


def test_v3_marker_does_not_change_older_gate_versions(tmp_path: Path) -> None:
    root = tmp_path / "competitions"
    legacy = root / "001-legacy"
    legacy.mkdir(parents=True)
    versions = {"002-v1": "version = 1\n", "003-v2": "version = 2\n", "004-v3": _TEMPLATE}
    for name, text in versions.items():
        path = root / name
        path.mkdir()
        (path / "quality-gates.toml").write_text(text, encoding="utf-8")
    assert not (legacy / "quality-gates.toml").exists()
    assert (
        parse_gate_policy_bytes((root / "002-v1" / "quality-gates.toml").read_bytes()).version == 1
    )
    assert (
        parse_gate_policy_bytes((root / "003-v2" / "quality-gates.toml").read_bytes()).version == 2
    )
    assert (
        parse_gate_policy_bytes((root / "004-v3" / "quality-gates.toml").read_bytes()).version == 3
    )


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


def _source(comp: Path, data_hash: str) -> SourceSpec:
    return SourceSpec(
        comp,
        ("quality-gates.toml", "src/train.py"),
        {"seed": 1},
        execution=ExecutionContract(data_hash, {"seed": 1, "recipe": "mean"}),
    )


def _evaluation(
    y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], data_hash: str
) -> Evaluation:
    return Evaluation(
        "adoption-smoke",
        "mae",
        False,
        lambda yt, yp: float(np.mean(np.abs(yt - yp))),
        data_hash,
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
    *,
    source: SourceSpec | None = None,
    contract: ArtifactContract | None = None,
    record_fit: bool = True,
    extra_file: bool = False,
    corrupt_prediction: bool = False,
) -> None:
    store = RunStore(comp)
    plan = SelectionPlan((run_id,), 0.0, {"task": "tabular"})
    data_path = comp / "data" / "train.npy"
    data_hash = file_sha256(data_path)
    spec = source if source is not None else _source(comp, data_hash)
    if spec.execution is None:
        raise AssertionError("実行契約がありません")
    with reserve_cv(store, run_id, spec, {}, plan) as (reservation, start):
        train = _load_train(comp / "src" / "train.py")
        features, target = _training_columns(np.load(data_path))
        oof = _fold_oof(train, features, target, _SPLITS)
        if corrupt_prediction:
            oof = oof + 1.0
        recorder = start.recorder
        assert recorder is not None
        if record_fit:

            def _check_fit() -> dict[str, int]:
                expected = _fold_oof(train, features, target, _SPLITS)
                if oof.shape != expected.shape or not np.array_equal(oof, expected):
                    raise ValueError("CV に使った予測が fit の結果と一致しません")
                return {"rows": len(oof)}

            recorder.run(
                "prediction_matches_fit",
                kind="invariant",
                boundary="feature_build",
                check=_check_fit,
                subject_hashes={"data_hash": spec.execution.data_hash},
            )
        result = CrossFitResult(oof=oof, query=np.zeros(0), infos=[{}, {}])

        def _write(out: Path) -> None:
            if extra_file:
                (out / "extra.txt").write_text("nope", encoding="utf-8")

        publish_cv_run(
            store,
            reservation,
            _evaluation(target, _SPLITS, spec.execution.data_hash),
            Trial("baseline", "synthetic", "mean", "smoke"),
            target,
            _SPLITS,
            result,
            0.01,
            _write,
            save_query=False,
            gate=(spec, start, (len(target),)),
            artifact_contract=contract,
        )


def test_new_competition_smoke_publishes_selection_and_export(tmp_path: Path) -> None:
    comp = _scaffold(tmp_path)
    marker = comp / "quality-gates.toml"
    assert marker.read_text(encoding="utf-8") == _TEMPLATE
    assert parse_gate_policy_bytes(marker.read_bytes()).task_family == "unconfirmed"
    _confirm_tabular(marker)
    data_path = _install_training(comp)
    data_hash = file_sha256(data_path)
    contract = _contract(len(_table()))
    _publish(comp, "E00", contract=contract)
    store = RunStore(comp)
    target = np.asarray(np.load(data_path)[:, 1], dtype=np.float64)
    saved_oof = np.load(store.artifact_path("E00", "oof.npy"))
    fresh = _load_train(comp / "src" / "train.py")
    features, loaded_target = _training_columns(np.load(data_path))
    assert np.array_equal(saved_oof, _fold_oof(fresh, features, loaded_target, _SPLITS))
    assert np.array_equal(saved_oof, np.array([3.5, 3.5, 1.5, 1.5]))
    sealed = _sealed_source(store, "E00", CV_EVIDENCE)
    sealed_files = sealed["files"]
    sealed_execution = sealed["execution"]
    assert isinstance(sealed_files, dict)
    assert isinstance(sealed_execution, dict)
    assert sealed_files["src/train.py"] == file_sha256(comp / "src" / "train.py")
    assert sealed_execution["data_hash"] == data_hash
    assess = dense_oof(
        target,
        _SPLITS,
        lambda yt, yp: float(np.mean(np.abs(yt - yp))),
        expected_shape=(len(target),),
        data_hash=data_hash,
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

    def _submission(train: _MeanTrainer) -> str:
        table = np.load(data_path)
        model = train.fit(*_training_columns(table))
        pred = train.predict(model, _QUERY)
        rows = "".join(f"{index},{value:.1f}\n" for index, value in enumerate(pred))
        return f"id,target\n{rows}"

    def _write_export(out: Path, _winner: ExperimentRecord) -> None:
        text = _submission(_load_train(comp / "src" / "train.py"))
        (out / "submission.csv").write_text(text, encoding="utf-8")

    def _validate(path: Path) -> None:
        text = (path / "submission.csv").read_text(encoding="utf-8")
        if text != _submission(_load_train(comp / "src" / "train.py")):
            raise ValueError("提出の列が違います")

    def _check_export(path: Path, recorder: CheckRecorder) -> None:
        expected = _submission(_load_train(comp / "src" / "train.py"))
        actual = (path / "submission.csv").read_text(encoding="utf-8")
        if actual != expected:
            raise ValueError("CV に使った予測が fit の結果と一致しません")

        def _matches() -> dict[str, int]:
            return {"rows": actual.count("\n") - 1}

        recorder.run(
            "prediction_matches_fit",
            kind="invariant",
            boundary="export_reload",
            check=_matches,
            subject_hashes={"data_hash": data_hash},
        )

    publish_export(
        store,
        "final",
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=_source(comp, data_hash),
        write=_write_export,
        required_outputs=("submission.csv",),
        validate_outputs=_validate,
        check_outputs=_check_export,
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
    submission = export_store.artifact_path("final", "submission.csv").read_text(encoding="utf-8")
    assert submission == "id,target\n0,2.5\n1,2.5\n"
    exported_source = _sealed_source(export_store, "final", EXPORT_EVIDENCE_FILE)
    exported_files = exported_source["files"]
    assert isinstance(exported_files, dict)
    assert exported_files["src/train.py"] == file_sha256(comp / "src" / "train.py")


def test_new_competition_smoke_rejects_broken_publishes(tmp_path: Path) -> None:
    comp = _scaffold(tmp_path)
    _confirm_tabular(comp / "quality-gates.toml")
    data_path = _install_training(comp)
    data_hash = file_sha256(data_path)
    contract = _contract(len(_table()))
    bare = SourceSpec(
        comp,
        ("src/train.py",),
        {"seed": 1},
        execution=ExecutionContract(data_hash, {"seed": 1, "recipe": "mean"}),
    )
    with pytest.raises(ValueError, match=r"quality-gates\.toml"):
        _publish(comp, "E10", source=bare, contract=contract)
    assert RunStore(comp).records() == []

    with pytest.raises(ValueError, match="artifact_contract"):
        _publish(comp, "E11", contract=None)
    assert all(record.run_id != "E11" for record in RunStore(comp).records())

    _confirm_tabular(comp / "quality-gates.toml", postprocess=True)
    with pytest.raises(ValueError, match="pre_postprocess"):
        _publish(comp, "E12", contract=contract)
    assert all(record.run_id != "E12" for record in RunStore(comp).records())

    _confirm_tabular(comp / "quality-gates.toml", postprocess=False)
    with pytest.raises(ValueError, match="未宣言"):
        _publish(comp, "E13", contract=contract, extra_file=True)
    assert all(record.run_id != "E13" for record in RunStore(comp).records())

    with pytest.raises(ValueError, match="fit の結果"):
        _publish(comp, "E14", contract=contract, corrupt_prediction=True)
    assert all(record.run_id != "E14" for record in RunStore(comp).records())
