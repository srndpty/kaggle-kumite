"""Phase C 実コンペパイロット用の隔離モジュールローダと v3 正式契約アダプター。

全パイロットのカスタム検証器・再構築器は Phase B.3 の正式 callable 契約に従い、
クロージャや非宣言グローバル状態を持たないモジュールトップレベル関数として定義する。
必要な設定と参照入力ファイルは `ValidatorContract` / `ReconcilerContract` の
`settings`・`input_paths` で明示的に封印して受け取る。
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import json
import sys
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pandas as pd

from kumite.contracts import (
    ReconcilerContract,
    ReconciliationPolicy,
    ValidatorContract,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import SourceSpec


def load_competition_modules(
    comp_dir: Path,
    module_names: Sequence[str],
) -> dict[str, ModuleType]:
    """指定コンペの `src/` からモジュール群を隔離ロードし、呼び出し元の `sys.modules` を汚さない。"""
    src_dir = comp_dir / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"コンペ src ディレクトリが存在しません: {src_dir}")
    src_str = str(src_dir)
    saved_modules: dict[str, ModuleType | None] = {
        name: sys.modules.get(name) for name in module_names
    }
    loaded: dict[str, ModuleType] = {}
    sys.path.insert(0, src_str)
    try:
        for name in module_names:
            sys.modules.pop(name, None)
        for name in module_names:
            mod_path = src_dir / f"{name}.py"
            spec = importlib.util.spec_from_file_location(name, mod_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"モジュールをロードできません: {mod_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
    finally:
        if src_str in sys.path:
            sys.path.remove(src_str)
        for name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return loaded


@contextlib.contextmanager
def activate_modules(modules: Mapping[str, ModuleType]) -> Generator[None]:
    """`joblib.load` 等がローカルクラス名を解決する間だけ `sys.modules` に一時配置する。"""
    saved: dict[str, ModuleType | None] = {name: sys.modules.get(name) for name in modules}
    for name, mod in modules.items():
        sys.modules[name] = mod
    try:
        yield
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def load_module_from_file(module_name: str, file_path: Path) -> ModuleType:
    """任意の単一 Python ファイル（例: 修正前コミットから抽出したファイル）を隔離ロードする。"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"ファイルをロードできません: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def adapter_source_spec(settings: Mapping[str, object] | None = None) -> SourceSpec:
    """このアダプターファイル自体を追跡する最小 `SourceSpec`。"""
    return SourceSpec(
        root=Path(__file__).resolve().parent,
        files=(Path(__file__).name,),
        settings=dict(settings or {}),
    )


def comp_source_spec(
    comp_rel: str,
    comp_files: Sequence[str],
    settings: Mapping[str, object],
    *,
    extra_files: Sequence[str] = (),
    marker_rel: str | None = None,
    execution: Any = None,
) -> SourceSpec:
    """コンペ実コードと共通アダプターをまとめて追跡する `SourceSpec` を作る。"""
    files: list[str] = [*(f"{comp_rel}/{name}" for name in comp_files), *extra_files]
    if marker_rel is not None and marker_rel not in files:
        files.append(marker_rel)
    return SourceSpec(
        root=REPO_ROOT,
        files=tuple(files),
        settings=dict(settings),
        execution=execution,
    )


# ---------------------------------------------------------------------------
# C1: #008 Microsoft Malware Prediction アダプター (G301, G303, G308)
# ---------------------------------------------------------------------------

MALWARE_DIR = REPO_ROOT / "competitions" / "008-microsoft-malware-prediction"


def validate_malware_unknown_mask(
    path: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, str]:
    """実コンペ `#008/src/experiment.py` の `check_saved_unknown` で保存マスクを検証する。"""
    mods = load_competition_modules(MALWARE_DIR, ("prepare", "model", "experiment"))
    exp_mod: Any = mods["experiment"]
    saved = np.load(path, allow_pickle=False)
    actual = np.load(input_paths["expected_unknown"], allow_pickle=False)
    expected_rows = settings["rows"]
    if not isinstance(expected_rows, int) or len(actual) != expected_rows:
        raise ValueError("期待行数と参照マスクが一致しません")
    exp_mod.check_saved_unknown(saved, actual)
    return {
        "unknown_mask": file_sha256(path),
        "expected_unknown": file_sha256(input_paths["expected_unknown"]),
    }


def reconcile_malware_holdout(
    directory: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, object]:
    """実コンペ `#008/src/experiment.py` の `holdout_evidence` で `holdout.json` を再構築する。"""
    mods = load_competition_modules(MALWARE_DIR, ("prepare", "model", "experiment"))
    model_mod: Any = mods["model"]
    exp_mod: Any = mods["experiment"]

    y = np.load(input_paths["holdout_y"], allow_pickle=False)
    rows = np.load(input_paths["holdout_rows"], allow_pickle=False)
    preds = np.load(directory / "holdout_pred.npy", allow_pickle=False)
    unk_all = np.load(input_paths["unknown_all"], allow_pickle=False)
    unk_nosig = np.load(input_paths["unknown_without_signature"], allow_pickle=False)
    stats_raw = json.loads(input_paths["categorical_stats"].read_bytes())
    selection = settings["selection"]
    if not isinstance(selection, str):
        raise ValueError("settings.selection が文字列ではありません")

    unknown = model_mod.UnknownMasks(all_columns=unk_all, without_signature=unk_nosig)
    return cast(
        Mapping[str, object],
        exp_mod.holdout_evidence(y, rows, selection, preds, unknown, stats_raw),
    )


def malware_unknown_validator_contract(
    *,
    rows: int,
    expected_unknown_path: Path,
) -> ValidatorContract:
    return ValidatorContract(
        validator_id="malware_unknown_mask",
        source=adapter_source_spec({"pilot": "C1"}),
        validate=validate_malware_unknown_mask,
        settings={"rows": rows},
        input_paths={"expected_unknown": expected_unknown_path},
    )


def malware_holdout_reconciler_contract(
    *,
    selection_sha: str,
    holdout_y_path: Path,
    holdout_rows_path: Path,
    unknown_all_path: Path,
    unknown_without_signature_path: Path,
    categorical_stats_path: Path,
) -> ReconcilerContract:
    return ReconcilerContract(
        reconciler_id="malware_holdout_evidence",
        source=adapter_source_spec({"pilot": "C1"}),
        build_expected=reconcile_malware_holdout,
        settings={"selection": selection_sha},
        policy=ReconciliationPolicy(),
        input_paths={
            "holdout_y": holdout_y_path,
            "holdout_rows": holdout_rows_path,
            "unknown_all": unknown_all_path,
            "unknown_without_signature": unknown_without_signature_path,
            "categorical_stats": categorical_stats_path,
        },
    )


# ---------------------------------------------------------------------------
# C2: #056 LLM - Detect AI Generated Text アダプター (G307, G304, G306)
# ---------------------------------------------------------------------------

DETECT_AI_DIR = REPO_ROOT / "competitions" / "056-llm-detect-ai-generated-text"


def validate_detect_ai_nll_array(
    path: Path,
    *,
    settings: Mapping[str, object],
) -> Mapping[str, str]:
    """実コンペ `#056/src/features.py` の `check_nll_values` で NLL キャッシュ配列を検証する。"""
    mods = load_competition_modules(DETECT_AI_DIR, ("features",))
    feat_mod: Any = mods["features"]
    values = np.load(path, allow_pickle=False)
    n_rows = settings["n_rows"]
    if not isinstance(n_rows, int):
        raise ValueError("settings.n_rows が整数ではありません")
    feat_mod.check_nll_values(values, n_rows)
    return {"nll": file_sha256(path)}


def validate_detect_ai_submission(
    path: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, str]:
    """実コンペ `#056/src/model.py` の `check_probabilities` と ID 順序照合で提出 CSV を検証する。"""
    mods = load_competition_modules(DETECT_AI_DIR, ("data", "features", "model"))
    model_mod: Any = mods["model"]
    sub = pd.read_csv(path)
    test = pd.read_csv(input_paths["test_csv"])
    if list(sub.columns) != ["id", "generated"]:
        raise ValueError("提出列は id, generated です")
    if sub["id"].tolist() != test["id"].tolist():
        raise ValueError("提出の id がテストの id と順序まで一致しません")
    scores = sub["generated"].to_numpy(dtype=np.float64)
    model_mod.check_probabilities(scores, len(test))
    expected_block = settings["block"]
    if not isinstance(expected_block, str):
        raise ValueError("settings.block が文字列ではありません")
    return {"submission": file_sha256(path), "test_csv": file_sha256(input_paths["test_csv"])}


def validate_detect_ai_model_joblib(
    path: Path,
    *,
    settings: Mapping[str, object],
) -> Mapping[str, str]:
    """実コンペ `#056/src/model.py` の `SubmissionModel` として保存モデルを再ロード検査する。"""
    mods = load_competition_modules(DETECT_AI_DIR, ("data", "features", "model"))
    model_mod: Any = mods["model"]
    joblib_mod: Any = importlib.import_module("joblib")
    with activate_modules(mods):
        loaded: Any = joblib_mod.load(path)
    if not isinstance(loaded, model_mod.SubmissionModel):
        raise ValueError("model.joblib が SubmissionModel ではありません")
    if loaded.block != settings["block"]:
        raise ValueError("model.joblib の block が設定と一致しません")
    return {"model_joblib": file_sha256(path)}


def detect_ai_nll_validator_contract(*, n_rows: int) -> ValidatorContract:
    return ValidatorContract(
        validator_id="detect_ai_nll_values",
        source=adapter_source_spec({"pilot": "C2"}),
        validate=validate_detect_ai_nll_array,
        settings={"n_rows": n_rows},
    )


def detect_ai_submission_validator_contract(
    *,
    block: str,
    test_csv_path: Path,
) -> ValidatorContract:
    return ValidatorContract(
        validator_id="detect_ai_submission",
        source=adapter_source_spec({"pilot": "C2"}),
        validate=validate_detect_ai_submission,
        settings={"block": block},
        input_paths={"test_csv": test_csv_path},
    )


def detect_ai_model_validator_contract(*, block: str) -> ValidatorContract:
    return ValidatorContract(
        validator_id="detect_ai_model_joblib",
        source=adapter_source_spec({"pilot": "C2"}),
        validate=validate_detect_ai_model_joblib,
        settings={"block": block},
    )


# ---------------------------------------------------------------------------
# C3: #062 RSNA Pneumonia Detection Challenge アダプター (G302, G304, G306, G307)
# ---------------------------------------------------------------------------

RSNA_DIR = REPO_ROOT / "competitions" / "062-rsna-pneumonia-detection-challenge"


def validate_rsna_detection_batch(
    path: Path,
    *,
    settings: Mapping[str, object],
) -> Mapping[str, str]:
    """実コンペ `#062/src/model.py` の `validate_prediction_batch` と `detections` で予測配列を検証する。"""
    mods = load_competition_modules(RSNA_DIR, ("prepare", "model"))
    model_mod: Any = mods["model"]
    values = np.load(path, allow_pickle=False)
    count = settings["count"]
    dtype_name = settings.get("dtype", "float32")
    if not isinstance(count, int) or dtype_name not in ("float32", "float64"):
        raise ValueError("settings.count / dtype が不正です")
    expected_dtype = np.float32 if dtype_name == "float32" else np.float64
    model_mod.validate_prediction_batch(values, count, dtype=expected_dtype)
    for row in values:
        model_mod.detections(row)
    return {"detections": file_sha256(path)}


def reconcile_rsna_audit(
    directory: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, object]:
    """実コンペ `#062/src/experiment.py` の `audit` で検出監査 JSON を再構築する。"""
    mods = load_competition_modules(RSNA_DIR, ("prepare", "model", "experiment"))
    exp_mod: Any = mods["experiment"]
    rows = json.loads(input_paths["rows_json"].read_bytes())
    ids = np.load(input_paths["eval_ids"], allow_pickle=False)
    preds = np.load(directory / str(settings["pred_name"]), allow_pickle=False)
    return cast(Mapping[str, object], exp_mod.audit(rows, ids, preds))


def rsna_detection_validator_contract(*, count: int, dtype: str = "float32") -> ValidatorContract:
    return ValidatorContract(
        validator_id="rsna_detection_batch",
        source=adapter_source_spec({"pilot": "C3"}),
        validate=validate_rsna_detection_batch,
        settings={"count": count, "dtype": dtype},
    )


def rsna_audit_reconciler_contract(
    *,
    pred_name: str,
    rows_json_path: Path,
    eval_ids_path: Path,
) -> ReconcilerContract:
    return ReconcilerContract(
        reconciler_id="rsna_detection_audit",
        source=adapter_source_spec({"pilot": "C3"}),
        build_expected=reconcile_rsna_audit,
        settings={"pred_name": pred_name},
        policy=ReconciliationPolicy(),
        input_paths={"rows_json": rows_json_path, "eval_ids": eval_ids_path},
    )


# ---------------------------------------------------------------------------
# C4: #057 Kaggle - LLM Science Exam アダプター (G304, G305, G307, G302)
# ---------------------------------------------------------------------------

SCIENCE_DIR = REPO_ROOT / "competitions" / "057-kaggle-llm-science-exam"


def reconcile_science_retrieval(
    directory: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, object]:
    """実コンペ `#057/src/science.py` の `retrieve` で検索根拠 JSON を再構築する。"""
    del directory
    mods = load_competition_modules(SCIENCE_DIR, ("science",))
    sci_mod: Any = mods["science"]
    index = json.loads(input_paths["index_json"].read_bytes())
    hold_rows = sci_mod.questions(input_paths["holdout_csv"], labelled=True)
    test_rows = sci_mod.questions(input_paths["test_csv"], labelled=False)
    hits = settings["hits"]
    options = settings["options"]
    cycles = settings["cycles"]
    if not isinstance(hits, int) or not isinstance(options, bool) or not isinstance(cycles, int):
        raise ValueError("science recipe settings が不正です")
    recipe = sci_mod.Recipe(hits=hits, options=options, cycles=cycles)
    return {
        "holdout": sci_mod.retrieve(index, hold_rows, recipe),
        "test": sci_mod.retrieve(index, test_rows, recipe),
    }


def science_retrieval_reconciler_contract(
    *,
    hits: int,
    options: bool,
    cycles: int,
    index_json_path: Path,
    holdout_csv_path: Path,
    test_csv_path: Path,
) -> ReconcilerContract:
    return ReconcilerContract(
        reconciler_id="science_retrieval_evidence",
        source=adapter_source_spec({"pilot": "C4"}),
        build_expected=reconcile_science_retrieval,
        settings={"hits": hits, "options": options, "cycles": cycles},
        input_paths={
            "index_json": index_json_path,
            "holdout_csv": holdout_csv_path,
            "test_csv": test_csv_path,
        },
    )


# ---------------------------------------------------------------------------
# C5: #017 Riiid Answer Correctness Prediction アダプター (G304, G306, G301, 外部評価不能)
# ---------------------------------------------------------------------------

RIIID_DIR = REPO_ROOT / "competitions" / "017-riiid-test-answer-prediction"


def validate_riiid_initial_state(
    path: Path,
    *,
    settings: Mapping[str, object],
) -> Mapping[str, str]:
    """実コンペ `#017/src/replay.py` の `Replay.restore` で保存初期状態 (`initial.npz`) を検証する。"""
    mods = load_competition_modules(RIIID_DIR, ("replay",))
    replay_mod: Any = mods["replay"]
    roles_raw = settings["roles"]
    if not isinstance(roles_raw, list):
        raise ValueError("settings.roles がリストではありません")
    roles = cast(list[object], roles_raw)
    n_questions = settings["n_questions"]
    if not isinstance(n_questions, int):
        raise ValueError("settings.n_questions が整数ではありません")
    parts = np.ones(n_questions, dtype=np.int8)
    tags = np.zeros(n_questions, dtype=np.int8)
    rp: Any = replay_mod.Replay(parts, tags)
    with np.load(path, allow_pickle=False) as initial:
        for role in roles:
            state_key = f"state_{role}"
            rings_key = f"rings_{role}"
            container_key = f"container_{role}"
            for key in (state_key, rings_key, container_key):
                if key not in initial.files:
                    raise ValueError(f"initial.npz に必須キーが欠落しています: {key}")
            rp.restore(initial[state_key], initial[rings_key], initial[container_key])
    return {"initial_state": file_sha256(path)}


def reconcile_riiid_holdout(
    directory: Path,
    *,
    settings: Mapping[str, object],
    input_paths: Mapping[str, Path],
) -> Mapping[str, object]:
    """実コンペ `#017/src/experiment.py` の `score` と `audit` で隔離ホールドアウト証跡を再構築する。"""
    mods = load_competition_modules(RIIID_DIR, ("prepare", "replay", "serving", "experiment"))
    exp_mod: Any = mods["experiment"]
    y = np.load(input_paths["holdout_y"], allow_pickle=False)
    counts = np.load(input_paths["holdout_counts"], allow_pickle=False)
    row_ids = np.load(input_paths["holdout_row_ids"], allow_pickle=False)
    preds = np.load(directory / "holdout_pred.npy", allow_pickle=False)
    selection = settings["selection"]
    if not isinstance(selection, str):
        raise ValueError("settings.selection が文字列ではありません")
    return {
        "rows_sha256": array_sha256(row_ids),
        "selection_sha256": selection,
        "holdout_auc": float(exp_mod.score(y, preds)),
        "audit": exp_mod.audit(y, preds, counts),
    }


def riiid_state_validator_contract(*, roles: list[int], n_questions: int) -> ValidatorContract:
    return ValidatorContract(
        validator_id="riiid_initial_state",
        source=adapter_source_spec({"pilot": "C5"}),
        validate=validate_riiid_initial_state,
        settings={"roles": roles, "n_questions": n_questions},
    )


def riiid_holdout_reconciler_contract(
    *,
    selection_sha: str,
    holdout_y_path: Path,
    holdout_counts_path: Path,
    holdout_row_ids_path: Path,
) -> ReconcilerContract:
    return ReconcilerContract(
        reconciler_id="riiid_holdout_evidence",
        source=adapter_source_spec({"pilot": "C5"}),
        build_expected=reconcile_riiid_holdout,
        settings={"selection": selection_sha},
        policy=ReconciliationPolicy(),
        input_paths={
            "holdout_y": holdout_y_path,
            "holdout_counts": holdout_counts_path,
            "holdout_row_ids": holdout_row_ids_path,
        },
    )


def deterministic_nll_stub(texts: Sequence[str], *, salt: str = "pilot-v3") -> np.ndarray:
    """`#056` パイロット用の軽量・決定的 NLL スタブ（キャッシュ・契約・モデルロード経路は実コードを使う）。"""
    out = np.empty(len(texts), dtype=np.float64)
    for idx, text in enumerate(texts):
        digest = hashlib.sha256(f"{salt}:{text}".encode()).digest()
        val = int.from_bytes(digest[:8], "little") / float(1 << 64)
        out[idx] = 1.5 + 3.0 * val
    return out
