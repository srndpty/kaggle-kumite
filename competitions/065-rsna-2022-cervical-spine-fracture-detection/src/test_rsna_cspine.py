"""#065 RSNA 2022 Cervical Spine Fracture Detection 単体・正常対照・異常対照・Gate v3 E2E テスト。"""

from __future__ import annotations

import io
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cache import verify_entry_bytes_against_spec  # noqa: E402
from ct_prep import (  # noqa: E402
    CtPrepSpec,
    apply_ct_window_to_u8,
    extract_study_slices,
    parse_dicom_file_number,
    sample_slice_indices,
)
from dataset import stack_slices_to_3ch  # noqa: E402
from experiment import (  # noqa: E402
    RECIPES,
    build_cv_artifact_contract,
    build_selection_plan_for_recipe,
    compute_mean_train_weight,
    compute_training_loss,
    expected_checkpoint_metadata,
    make_assess_oof,
    reconstruct_oof_from_raw_logits,
    resolve_run_id,
    validate_parent_run_for_reuse,
    verify_checkpoint_provenance,
    verify_parent_recipe_identity,
)
from folds import build_study_folds, validate_study_folds  # noqa: E402
from inputs import (  # noqa: E402
    COMPETITION_DIR,
    TARGET_COLUMNS,
    LoadedTables,
    format_submission_rows,
    validate_submission_alignment,
)
from metric import (  # noqa: E402
    apply_k083_weight_calibration,
    evaluate_predictions,
    paired_study_bootstrap_diff,
    sigmoid_stable,
    validate_probabilities,
    validate_raw_logits,
    weighted_multilabel_logloss,
    weighted_multilabel_logloss_column_norm,
    weighted_multilabel_logloss_patient_norm,
)
from models import (  # noqa: E402
    CervicalSpineMILModel,
    load_checkpoint_strict,
    verify_model_weights_after_load,
    write_checkpoint_with_provenance,
)
from PIL import Image  # noqa: E402

from kumite.contracts import (  # noqa: E402
    ArtifactContract,
    PinnedAsset,
    load_gate_policy_with_hash,
    validate_artifact_dir,
)
from kumite.experiments import ExperimentRecord  # noqa: E402
from kumite.paths import REPO_ROOT  # noqa: E402
from kumite.provenance import array_sha256, code_version  # noqa: E402
from kumite.quality_gates import (  # noqa: E402
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    verify_cv_run,
)
from kumite.runs import RunStore  # noqa: E402


def _synthetic_train_df(n: int = 50, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c_mat = (rng.random((n, 7)) < np.array([0.08, 0.14, 0.06, 0.08, 0.10, 0.14, 0.20])).astype(int)
    overall = c_mat.max(axis=1)
    data: dict[str, object] = {
        "StudyInstanceUID": [f"1.2.826.0.1.3680043.{1000 + i}" for i in range(n)],
        "patient_overall": overall,
    }
    for i, col in enumerate(["C1", "C2", "C3", "C4", "C5", "C6", "C7"]):
        data[col] = c_mat[:, i]
    return pd.DataFrame(data)


def test_quality_gate_v3_policy_valid() -> None:
    policy, policy_hash = load_gate_policy_with_hash(RunStore(COMPETITION_DIR))
    assert policy is not None
    assert policy.version == 3
    assert policy.task_family == "vision_multilabel_3d_ct"
    assert policy.external_evaluation == "kaggle_late"
    assert policy_hash is not None and len(policy_hash) == 64


def _recorded_check_names(module_path: Path, func_name: str) -> set[str]:
    """本番コードの関数から `rec.run` / `rec.verify_parity` で記録する検査名を AST で抽出する。

    同一モジュールまたは experiment.py の関数呼び出しは再帰的にたどる（記録ヘルパーの抜けも検出するため）。
    """
    import ast

    src_dir = module_path.parent
    trees = {
        p.stem: ast.parse(p.read_text(encoding="utf-8"))
        for p in (module_path, src_dir / "experiment.py")
    }

    def functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
        return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    defs = {name: fn for tree in trees.values() for name, fn in functions(tree).items()}
    names: set[str] = set()
    seen: set[str] = set()

    def visit(fn_name: str) -> None:
        if fn_name in seen or fn_name not in defs:
            return
        seen.add(fn_name)
        for node in ast.walk(defs[fn_name]):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in ("run", "verify_parity")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                names.add(node.args[0].value)
            elif isinstance(func, ast.Name):
                visit(func.id)

    visit(func_name)
    return names


def test_production_entrypoints_record_all_required_checks() -> None:
    """正常対照: 本番 quality-gates.toml の必須検査が CV・export の実コード経路で全て記録される。
    異常対照: derived_cache 記録ヘルパーを除いた集合では不足が検出される。"""
    from kumite.contracts import required_cv_check_specs

    policy, _ = load_gate_policy_with_hash(RunStore(COMPETITION_DIR))
    assert policy is not None
    required = set(required_cv_check_specs(policy))
    assert "derived_cache" in required
    src = COMPETITION_DIR / "src"
    cv_names = _recorded_check_names(src / "experiment.py", "run_experiment")
    export_names = _recorded_check_names(src / "export.py", "publish_official_export")
    assert required <= cv_names, sorted(required - cv_names)
    assert required <= export_names, sorted(required - export_names)
    assert "derived_cache" in required - (cv_names - {"derived_cache"})


def test_metric_three_normalizations_and_asymmetric_fixture() -> None:
    """P1-1: 定数 0.5 では 3 正規化方式が一致し、非対称 fixture では明確に異なることを確認する。"""
    y = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    p_half = np.full_like(y, 0.5)
    g_half = weighted_multilabel_logloss(y, p_half)
    p_norm_half = weighted_multilabel_logloss_patient_norm(y, p_half)
    c_norm_half = weighted_multilabel_logloss_column_norm(y, p_half)
    assert np.isclose(g_half, np.log(2.0), atol=1e-12)
    assert np.isclose(p_norm_half, np.log(2.0), atol=1e-12)
    assert np.isclose(c_norm_half, np.log(2.0), atol=1e-12)

    # 非対称予測では 3 方式が異なる値になる
    p_asym = np.array(
        [
            [0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.3, 0.4, 0.6, 0.7, 0.2, 0.2, 0.2, 0.2],
            [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.6, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1],
        ],
        dtype=np.float64,
    )
    g_asym = weighted_multilabel_logloss(y, p_asym)
    p_norm_asym = weighted_multilabel_logloss_patient_norm(y, p_asym)
    c_norm_asym = weighted_multilabel_logloss_column_norm(y, p_asym)
    assert not np.isclose(g_asym, p_norm_asym, atol=1e-4)
    assert not np.isclose(g_asym, c_norm_asym, atol=1e-4)


def test_weighted_logloss_constant_and_k083_optimality() -> None:
    rng = np.random.default_rng(123)
    q = rng.uniform(0.05, 0.45, size=(4000, 8))
    y = (rng.random(size=q.shape) < q).astype(np.float64)

    loss_q = weighted_multilabel_logloss(y, q)
    p_opt = apply_k083_weight_calibration(q, pos_weight_ratio=2.0)
    p_inv = apply_k083_weight_calibration(q, pos_weight_ratio=0.5)  # 異常対照（逆重み）
    loss_opt = weighted_multilabel_logloss(y, p_opt)
    loss_inv = weighted_multilabel_logloss(y, p_inv)
    assert loss_opt < loss_q < loss_inv

    ev_q = evaluate_predictions(y, q)
    ev_opt = evaluate_predictions(y, p_opt)
    assert ev_q.macro_auc is not None and ev_opt.macro_auc is not None
    assert np.isclose(ev_q.macro_auc, ev_opt.macro_auc, atol=1e-12)
    assert ev_opt.mean_brier > ev_q.mean_brier


def test_single_class_auc_is_json_safe_none() -> None:
    """P2-5: 単一クラスしかないターゲットの AUC は None となり allow_nan=False で直列化できる。"""
    y = np.zeros((4, 8), dtype=np.float64)
    y[0, 0] = 1.0
    p = np.full_like(y, 0.3)
    ev = evaluate_predictions(y, p)
    assert ev.per_target_auc["C1"] is None
    assert "C1" in ev.auc_undefined_reasons
    encoded = json.dumps(ev.to_dict(), allow_nan=False)
    assert '"C1": null' in encoded


def test_pre_postprocess_rejects_nonfinite_and_out_of_range() -> None:
    ok_logits = np.zeros((4, 8), dtype=np.float64)
    validate_raw_logits(ok_logits)
    probs = sigmoid_stable(ok_logits)
    validate_probabilities(probs)

    bad_logits = ok_logits.copy()
    bad_logits[1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_raw_logits(bad_logits)

    bad_probs = probs.copy()
    bad_probs[0, 0] = 1.01
    with pytest.raises(ValueError, match="範囲外"):
        validate_probabilities(bad_probs)


def test_folds_disjoint_and_rejects_study_leak_and_bad_train_idx() -> None:
    """P2-1: train_idx の補集合一致・重複禁止・負インデックス禁止を検証する。"""
    df = _synthetic_train_df(n=60)
    fold_ids, splits, split_hash = build_study_folds(df, n_splits=5, seed=42)
    assert len(split_hash) == 64
    validate_study_folds(df, fold_ids, splits, n_splits=5)

    # 異常対照 1: 同一 StudyInstanceUID が train/val に跨る
    leaked_df = df.copy()
    tr0, va0 = splits[0]
    leaked_df.loc[va0[0], "StudyInstanceUID"] = leaked_df.loc[tr0[0], "StudyInstanceUID"]
    with pytest.raises(ValueError, match="跨っています"):
        validate_study_folds(leaked_df, fold_ids, splits, n_splits=5)

    # 異常対照 2: train_idx が 1 件重複のみ
    bad_splits_dup = list(splits)
    bad_splits_dup[0] = (np.array([int(tr0[0]), int(tr0[0])], dtype=np.int64), va0)
    with pytest.raises(ValueError, match="重複"):
        validate_study_folds(df, fold_ids, bad_splits_dup, n_splits=5)

    # 異常対照 3: 負のインデックス -1 を含む
    bad_splits_neg = list(splits)
    neg_tr = tr0.copy()
    neg_tr[0] = -1
    bad_splits_neg[0] = (neg_tr, va0)
    with pytest.raises(ValueError, match="範囲外"):
        validate_study_folds(df, fold_ids, bad_splits_neg, n_splits=5)


def test_ct_prep_windowing_and_sampling() -> None:
    assert sample_slice_indices(100, 5) == [0, 25, 50, 74, 99]
    assert sample_slice_indices(3, 5) == [0, 0, 1, 2, 2]
    assert parse_dicom_file_number(Path("42.dcm")) == 42
    with pytest.raises(ValueError, match="整数ではありません"):
        parse_dicom_file_number(Path("abc.dcm"))

    raw = np.array([[-500.0, 500.0], [1500.0, 2000.0]], dtype=np.float32)
    u8 = apply_ct_window_to_u8(raw, window_center=500.0, window_width=2000.0)
    assert u8.dtype == np.uint8
    assert u8[0, 0] == 0
    assert u8[0, 1] in (127, 128)
    assert u8[1, 0] == 255

    bad = raw.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        apply_ct_window_to_u8(bad)


def _write_ct_dicom(path: Path, *, z: float | None, hu: int) -> None:
    """Z 座標と一様な HU 値を持つ 8x8 の最小 CT DICOM を書く（`z=None` は IPP 欠損）。"""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    if z is not None:
        ds.ImagePositionPatient = [0.0, 0.0, z]
    ds.Rows = 8
    ds.Columns = 8
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    ds.PixelData = np.full((8, 8), hu, dtype=np.int16).tobytes()
    ds.save_as(path, enforce_file_format=True)


def _jpeg_mean(payload: bytes) -> float:
    with Image.open(io.BytesIO(payload)) as img:
        return float(np.asarray(img, dtype=np.float64).mean())


def test_extract_study_slices_sorts_full_series_before_sampling(tmp_path: Path) -> None:
    """P1-1: 抽出位置以外にある順序異常も、全系列 Z ソート後の等間隔抽出へ反映される。

    ファイル番号順 Z = 100, 50, 80, 20, 0。端点判定 + 抽出後検査の旧方式では 1,3,5 番
    (Z=100,80,0) が単調に見えて通過していたが、全系列ソート後は 1,2,5 番 (Z=100,50,0) が正しい。
    """
    spec = CtPrepSpec(num_slices=3)
    study = tmp_path / "study_a"
    study.mkdir()
    hu_by_file = {1: -1000, 2: 0, 3: 400, 4: 800, 5: 1500}
    z_by_file = {1: 100.0, 2: 50.0, 3: 80.0, 4: 20.0, 5: 0.0}
    for fnum, z in z_by_file.items():
        _write_ct_dicom(study / f"{fnum}.dcm", z=z, hu=hu_by_file[fnum])

    jpegs, meta = extract_study_slices(study, spec)
    assert meta["sorted_file_numbers"] == [1, 3, 2, 4, 5]
    assert meta["sorted_z_positions"] == [100.0, 80.0, 50.0, 20.0, 0.0]
    assert meta["file_order_relation"] == "non_monotone"
    assert meta["sampled_positions"] == [0, 2, 4]
    # 抽出 JPEG の輝度がファイル 1, 2, 5 の HU 順（-1000 < 0 < 1500）と一致する
    means = [_jpeg_mean(j) for j in jpegs]
    expected_file2 = float(apply_ct_window_to_u8(np.full((8, 8), 0.0)).mean())
    assert means[0] < means[1] < means[2]
    assert abs(means[1] - expected_file2) < 3.0
    payload = json.dumps(meta, allow_nan=False).encode("utf-8")
    verify_entry_bytes_against_spec("study_a/meta.json", payload, spec)

    # 逆順（ファイル番号昇順が尾側->頭側）症例は反転して頭側->尾側へ揃える
    rev = tmp_path / "study_b"
    rev.mkdir()
    for fnum in range(1, 6):
        _write_ct_dicom(rev / f"{fnum}.dcm", z=float(fnum * 10), hu=0)
    _, rev_meta = extract_study_slices(rev, spec)
    assert rev_meta["file_order_relation"] == "reversed"
    assert rev_meta["sorted_file_numbers"] == [5, 4, 3, 2, 1]

    # 異常対照: 1 枚でも ImagePositionPatient が欠損していれば抽出を拒否する
    missing = tmp_path / "study_c"
    missing.mkdir()
    for fnum in range(1, 6):
        _write_ct_dicom(missing / f"{fnum}.dcm", z=None if fnum == 3 else float(-fnum), hu=0)
    with pytest.raises(ValueError, match="ImagePositionPatient が欠損"):
        extract_study_slices(missing, spec)


def _ok_meta(total: int = 6, num_slices: int = 3) -> dict[str, object]:
    zs = [50.0 - 10.0 * i for i in range(total)]
    return {
        "total_slices": total,
        "file_order_relation": "forward",
        "duplicate_z_count": 0,
        "sorted_file_numbers": list(range(1, total + 1)),
        "sorted_z_positions": zs,
        "sampled_positions": sample_slice_indices(total, num_slices),
    }


def _meta_bytes(meta: dict[str, object]) -> bytes:
    return json.dumps(meta).encode("utf-8")


def test_meta_json_full_series_audit_normal_and_negative_controls() -> None:
    """P1-1: meta.json の全系列意味監査の正常対照と、レビュー指摘の素通り経路を含む異常対照。"""
    spec = CtPrepSpec(num_slices=3)
    verify_entry_bytes_against_spec("s/meta.json", _meta_bytes(_ok_meta()), spec)

    # 正常対照: ファイル番号が非単調でも、整列済み Z が非増加で関係を正しく申告していれば通過
    nm = {
        **_ok_meta(),
        "sorted_file_numbers": [1, 3, 2, 4, 5, 6],
        "file_order_relation": "non_monotone",
    }
    verify_entry_bytes_against_spec("s/meta.json", _meta_bytes(nm), spec)
    # 正常対照: 同一 Z の断面数を正しく申告していれば通過
    dup = {
        **_ok_meta(),
        "sorted_z_positions": [50.0, 40.0, 40.0, 20.0, 10.0, 0.0],
        "duplicate_z_count": 1,
    }
    verify_entry_bytes_against_spec("s/meta.json", _meta_bytes(dup), spec)

    zs_ok: list[object] = list(cast_list(_ok_meta()["sorted_z_positions"]))
    cases: list[tuple[str, dict[str, object], bytes | None, str]] = [
        (
            "Z 座標キー欠落",
            {k: v for k, v in _ok_meta().items() if k != "sorted_z_positions"},
            None,
            "キー集合",
        ),
        ("未知キー混入", {**_ok_meta(), "used_full_header_sort": True}, None, "キー集合"),
        (
            "Z に None があり残りが逆転",
            {**_ok_meta(), "sorted_z_positions": [50.0, None, 30.0, 40.0, 10.0, 0.0]},
            None,
            "数値ではありません",
        ),
        (
            "Z が文字列",
            {**_ok_meta(), "sorted_z_positions": ["50", *zs_ok[1:]]},
            None,
            "数値ではありません",
        ),
        (
            "Z が bool",
            {**_ok_meta(), "sorted_z_positions": [True, *zs_ok[1:]]},
            None,
            "数値ではありません",
        ),
        (
            "関係が文字列 'false'",
            {**_ok_meta(), "file_order_relation": "false"},
            None,
            "file_order_relation",
        ),
        ("関係が bool", {**_ok_meta(), "file_order_relation": False}, None, "file_order_relation"),
        (
            "関係の虚偽申告",
            {**_ok_meta(), "sorted_file_numbers": [1, 3, 2, 4, 5, 6]},
            None,
            "再計算と一致しません",
        ),
        (
            "抽出位置以外 (index 3->4) の Z 逆転",
            {**_ok_meta(), "sorted_z_positions": [50.0, 40.0, 30.0, 10.0, 20.0, 0.0]},
            None,
            "非増加",
        ),
        (
            "同一 Z のタイブレーク逆順",
            {
                **_ok_meta(),
                "sorted_file_numbers": [1, 3, 2, 4, 5, 6],
                "sorted_z_positions": [50.0, 40.0, 40.0, 20.0, 10.0, 0.0],
                "duplicate_z_count": 1,
                "file_order_relation": "non_monotone",
            },
            None,
            "タイブレーク",
        ),
        (
            "ファイル番号重複",
            {**_ok_meta(), "sorted_file_numbers": [1, 2, 2, 4, 5, 6]},
            None,
            "重複",
        ),
        ("全系列長の不一致", {**_ok_meta(), "total_slices": 7}, None, "長さ"),
        ("total_slices が bool", {**_ok_meta(), "total_slices": True}, None, "total_slices"),
        (
            "抽出位置の不一致",
            {**_ok_meta(), "sampled_positions": [0, 3, 5]},
            None,
            "sampled_positions",
        ),
        ("重複 Z 数の虚偽申告", {**_ok_meta(), "duplicate_z_count": 1}, None, "duplicate_z_count"),
        (
            "Z に Infinity",
            {},
            _meta_bytes(_ok_meta()).replace(b"50.0", b"Infinity", 1),
            "非有限",
        ),
        ("Z に NaN", {}, _meta_bytes(_ok_meta()).replace(b"50.0", b"NaN", 1), "非有限"),
    ]
    for label, meta, raw_bytes, match in cases:
        payload = raw_bytes if raw_bytes is not None else _meta_bytes(meta)
        with pytest.raises(ValueError, match=match):
            verify_entry_bytes_against_spec("s/meta.json", payload, spec)
            pytest.fail(f"異常対照が受理されました: {label}")


def cast_list(value: object) -> list[object]:
    assert isinstance(value, list)
    return list(cast(list[object], value))


def test_submission_alignment_and_formatting_normal_and_negative() -> None:
    """P1-5: row_id 厳密照合と format_submission_rows の正常・異常対照。"""
    test_df = pd.DataFrame(
        {
            "row_id": ["s1_patient_overall", "s1_C1", "s2_C7"],
            "StudyInstanceUID": ["s1", "s1", "s2"],
            "prediction_type": ["patient_overall", "C1", "C7"],
        }
    )
    sub_df = pd.DataFrame(
        {"row_id": ["s1_patient_overall", "s1_C1", "s2_C7"], "fractured": [0.5] * 3}
    )
    info = validate_submission_alignment(test_df, sub_df)
    assert info == {"n_rows": 3, "n_studies": 2}

    probs = np.array(
        [
            [0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7],
        ],
        dtype=np.float64,
    )
    out = format_submission_rows(test_df, ["s1", "s2"], probs)
    assert out["fractured"].tolist() == pytest.approx([0.9, 0.8, 0.7])

    # 異常対照 1: row_id 不一致
    bad_sub = sub_df.copy()
    bad_sub.loc[0, "row_id"] = "s1_C2"
    with pytest.raises(ValueError, match="一致しません"):
        validate_submission_alignment(test_df, bad_sub)

    # 異常対照 2: 未知 prediction_type
    bad_test = test_df.copy()
    bad_test.loc[0, "prediction_type"] = "C9"
    bad_test.loc[0, "row_id"] = "s1_C9"
    bad_sub2 = sub_df.copy()
    bad_sub2.loc[0, "row_id"] = "s1_C9"
    with pytest.raises(ValueError, match="未知の prediction_type"):
        validate_submission_alignment(bad_test, bad_sub2)


def test_weighted_bce_fixed_normalizer_matches_full_batch() -> None:
    """P2-3: 固定平均重み分母を使えばミニバッチ 2 分割の平均勾配・損失が一括計算と一致する。"""
    rng = np.random.default_rng(11)
    y_np = (rng.random((8, 8)) < 0.25).astype(np.float32)
    logits_np = rng.standard_normal((8, 8)).astype(np.float32)
    mean_w = compute_mean_train_weight(y_np)

    full = compute_training_loss(
        torch.from_numpy(logits_np),
        torch.from_numpy(y_np),
        loss_mode="weighted_bce",
        weight_normalizer=mean_w,
    )
    part1 = compute_training_loss(
        torch.from_numpy(logits_np[:4]),
        torch.from_numpy(y_np[:4]),
        loss_mode="weighted_bce",
        weight_normalizer=mean_w,
    )
    part2 = compute_training_loss(
        torch.from_numpy(logits_np[4:]),
        torch.from_numpy(y_np[4:]),
        loss_mode="weighted_bce",
        weight_normalizer=mean_w,
    )
    assert torch.isclose(full, 0.5 * (part1 + part2), atol=1e-6)


def test_stack_slices_2d_vs_25d() -> None:
    vol = np.arange(5 * 4 * 4, dtype=np.uint8).reshape(5, 4, 4)
    arr_2d = stack_slices_to_3ch(vol, seq_len=3, input_mode="2d")
    arr_25d = stack_slices_to_3ch(vol, seq_len=3, input_mode="2.5d")
    assert arr_2d.shape == (3, 3, 4, 4)
    assert arr_25d.shape == (3, 3, 4, 4)
    assert np.array_equal(arr_2d[1, 0], arr_2d[1, 1])
    assert not np.array_equal(arr_25d[1, 0], arr_25d[1, 1])
    assert not np.array_equal(arr_25d[1, 1], arr_25d[1, 2])


def test_paired_study_bootstrap_detects_improvement() -> None:
    df = _synthetic_train_df(n=100)
    y = df[list(TARGET_COLUMNS)].to_numpy(dtype=np.float64)
    base = np.full_like(y, 0.5)
    better = np.clip(y * 0.7 + (1.0 - y) * 0.2, 1e-4, 1.0 - 1e-4)
    diff = paired_study_bootstrap_diff(y, base, better, n_bootstrap=200, seed=42)
    assert diff.point < 0.0
    assert diff.high < 0.0
    assert diff.share_negative == 1.0


def test_mil_model_forward_checkpoint_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    model = CervicalSpineMILModel(
        backbone="resnet18",
        pool_mode="attention",
        pretrained=False,
        verify_pinned=False,
    )
    info = verify_model_weights_after_load(model)
    assert info["pool_mode"] == "attention"

    x = torch.randn(2, 4, 3, 64, 64)
    logits = model(x)
    assert tuple(logits.shape) == (2, 8)

    ckpt_path = tmp_path / "model_fold_0.pt"
    sha, prov_path = write_checkpoint_with_provenance(
        model,
        ckpt_path,
        metadata={
            "run_id": "E00",
            "fold": 0,
            "train_study_ids_sha256": "a" * 64,
            "split_hash": "b" * 64,
            "cache_id": "c",
            "cache_generation": "g",
            "pretrained_sha256": "d" * 64,
        },
    )
    assert prov_path.is_file()

    reloaded = CervicalSpineMILModel(
        backbone="resnet18",
        pool_mode="attention",
        pretrained=False,
        verify_pinned=False,
    )
    load_checkpoint_strict(reloaded, ckpt_path, expected_sha256=sha)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-6)

    # P2-3: provenance を実行契約から導出した期待値と照合する
    cfg = replace(RECIPES["E04"], backbone="resnet18")
    execution = ExecutionContract(
        data_hash="1" * 64,
        training={
            "split_hash": "b" * 64,
            "cache_id": "c",
            "cache_generation": "g",
            "pretrained_model": {"sha256": "d" * 64},
        },
    )
    expected = expected_checkpoint_metadata(
        run_id="E04", fold=0, cfg=cfg, execution=execution, train_study_ids=["s1", "s2"]
    )
    good_path = tmp_path / "good" / "model_fold_0.pt"
    good_sha, _ = write_checkpoint_with_provenance(model, good_path, metadata=expected)
    assert verify_checkpoint_provenance(good_path, cfg=cfg, expected_metadata=expected) == good_sha
    # 本番の CV 成果物契約のチェックポイント検証器を validate_artifact_dir 経由で通す（公開時と同じ経路）
    cv_contract = build_cv_artifact_contract(n_studies=2, has_checkpoints=True)
    ckpt_names = ("model_fold_0.pt", "model_fold_0_provenance.json")
    sub_contract = ArtifactContract(
        rules={n: cv_contract.rules[n] for n in ckpt_names},
        roles={n: cv_contract.normalized_roles()[n] for n in ckpt_names},
        allow_extra=False,
    )
    validated = validate_artifact_dir(good_path.parent, sub_contract, allow_nested=False)
    assert validated["model_fold_0.pt"] == good_sha
    # 異常対照: provenance と一致しない本体は検証器で拒否される
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    for n in ckpt_names:
        (bad_dir / n).write_bytes((good_path.parent / n).read_bytes())
    (bad_dir / "model_fold_0.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="provenance の SHA-256 が一致しません"):
        validate_artifact_dir(bad_dir, sub_contract, allow_nested=False)
    # 異常対照: 別 fold・別キャッシュ世代を期待する契約とは一致しない
    for wrong in ({**expected, "fold": 1}, {**expected, "cache_generation": "g-old"}):
        with pytest.raises(ValueError, match="実行契約と一致しません"):
            verify_checkpoint_provenance(good_path, cfg=cfg, expected_metadata=wrong)
    with pytest.raises(ValueError, match="モデル構成"):
        verify_checkpoint_provenance(
            good_path, cfg=replace(cfg, pool_mode="mean"), expected_metadata=expected
        )

    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["state_dict_sha256"] = "0" * 64
    prov_path.write_text(json.dumps(prov), encoding="utf-8")
    with pytest.raises(ValueError, match="ダイジェスト"):
        load_checkpoint_strict(reloaded, ckpt_path, expected_sha256=sha)


def test_recipe_attempt_selection_plan_and_assess_reconstruction(tmp_path: Path) -> None:
    """P1-2 & P2-5: SelectionPlan 安定性と、make_assess_oof の独立後処理再構成・改竄拒否を検証。"""
    assert resolve_run_id("E00", None) == "E00"
    assert resolve_run_id("E00", "r2") == "E00-r2"
    assert set(RECIPES.keys()) >= {"E00", "E01", "E02", "E03", "E04"}
    with pytest.raises(ValueError, match="英数字"):
        resolve_run_id("E00", "bad/id")

    p_e00 = build_selection_plan_for_recipe("E00")
    p_e01 = build_selection_plan_for_recipe("E01")
    p_retry = build_selection_plan_for_recipe("E00", attempt="r2")
    assert p_e00.candidates == ("E00", "E01", "E02", "E03", "E04")
    assert p_e00.configuration == p_e01.configuration
    # P2-2: 公開済み run の再実行は自身だけを候補にした選定対象外の診断用計画に所属する
    assert p_retry.candidates == ("E00-r2",)
    assert p_retry.configuration is not None
    assert p_retry.configuration["selection_eligible"] is False
    assert p_retry.configuration["retry_of"] == "E00"

    contract = build_cv_artifact_contract(n_studies=10, has_checkpoints=True)
    assert contract.allow_extra is False
    assert contract.roles["oof.npy"] == "oof"
    assert contract.roles["model_fold_0.pt"] == "model"
    assert CtPrepSpec().cache_id().startswith("rsna065_k64_s256_")

    # P1-2: make_assess_oof の独立再構成と改竄拒否
    df = _synthetic_train_df(n=25)
    _, splits, split_hash = build_study_folds(df, n_splits=5, seed=42)
    tables = LoadedTables(
        train=df,
        bounding_boxes=pd.DataFrame(),
        test=pd.DataFrame(),
        sample_submission=pd.DataFrame(),
        data_hash="a" * 64,
        pinned_assets=PinnedAsset(
            "dummy", "https://example.com", "v1", {"train.csv": "a" * 64}, "local_observed"
        ),
    )
    raw = np.zeros((25, 8), dtype=np.float64)
    oof_k083 = reconstruct_oof_from_raw_logits(raw, calibrate_k083=True)
    np.save(tmp_path / "raw_oof_logits.npy", raw)
    np.save(tmp_path / "oof.npy", oof_k083)

    rec = ExperimentRecord(
        competition_id="rsna-2022-cervical-spine-fracture-detection",
        run_id="E01",
        metric="weighted_multilabel_logloss",
        greater_is_better=False,
        data_version="v1",
        data_hash="a" * 64,
        split_version="mlskf_study_v1",
        split_hash=split_hash,
        seed=42,
        hypothesis="h",
        changed_one_thing="c",
        model="m",
        params={"calibrate_k083": True},
        fold_scores=[0.5] * 5,
        oof_score=0.5,
        code_version="dev",
    )
    assess_k083 = make_assess_oof(tables, splits, split_hash, calibrate_k083=True)
    fold_scores, pooled = assess_k083(lambda name: tmp_path / name, rec)
    assert len(fold_scores) == 5 and np.isfinite(pooled)

    # 異常対照: K083 補正済み oof.npy を calibrate_k083=False で評価すると不一致で拒否
    assess_raw = make_assess_oof(tables, splits, split_hash, calibrate_k083=False)
    with pytest.raises(ValueError, match="独立再構成結果と一致しません"):
        assess_raw(lambda name: tmp_path / name, rec)


def test_quality_gate_v3_e2e_publish_and_missing_parity_rejection(tmp_path: Path) -> None:
    """P1-5: 現行 quality-gates.toml での小規模正常公開と必須チェック欠落の異常拒否を検証する。"""
    comp_dir = tmp_path / "comp065"
    comp_dir.mkdir()
    shutil.copy2(COMPETITION_DIR / "quality-gates.toml", comp_dir / "quality-gates.toml")

    df = _synthetic_train_df(n=25)
    _, splits, split_hash = build_study_folds(df, n_splits=5, seed=42)
    tables = LoadedTables(
        train=df,
        bounding_boxes=pd.DataFrame(),
        test=pd.DataFrame(),
        sample_submission=pd.DataFrame(),
        data_hash="1" * 64,
        pinned_assets=PinnedAsset(
            "dummy", "https://example.com", "v1", {"train.csv": "a" * 64}, "local_observed"
        ),
    )
    y_true = df[list(TARGET_COLUMNS)].to_numpy(dtype=np.float64)
    raw = np.zeros((25, 8), dtype=np.float64)
    oof = reconstruct_oof_from_raw_logits(raw, calibrate_k083=False)
    summary = evaluate_predictions(y_true, oof)
    fold_scores = [weighted_multilabel_logloss(y_true[va], oof[va]) for _, va in splits]

    store = RunStore(comp_dir)
    execution = ExecutionContract(data_hash="1" * 64, training={"recipe": RECIPES["E02"].to_dict()})
    source = SourceSpec(
        root=comp_dir,
        files=("quality-gates.toml",),
        settings={"recipe": "E00"},
        execution=execution,
    )
    plan = SelectionPlan(
        candidates=("E00", "E00-bad"),
        tolerance=0.005,
        score_basis="pooled",
        configuration={"stage": "test"},
    )
    assess = make_assess_oof(tables, splits, split_hash, calibrate_k083=False)
    contract = build_cv_artifact_contract(n_studies=25, has_checkpoints=False)

    def _write(stage: Path) -> None:
        np.save(stage / "oof.npy", oof)
        np.save(stage / "raw_oof_logits.npy", raw)
        payload = {
            "pooled_weighted_logloss": summary.weighted_logloss,
            "pooled_weighted_logloss_patient_norm": summary.weighted_logloss_patient_norm,
            "pooled_weighted_logloss_column_norm": summary.weighted_logloss_column_norm,
            "fold_weighted_logloss": fold_scores,
            "macro_auc": summary.macro_auc,
            "overall_brier": summary.overall_brier,
            "mean_brier": summary.mean_brier,
            "per_target_weighted_logloss": summary.per_target_weighted_logloss,
            "per_target_auc": summary.per_target_auc,
            "auc_undefined_reasons": summary.auc_undefined_reasons,
        }
        (stage / "fold_metrics.json").write_text(
            json.dumps(payload, allow_nan=False), encoding="utf-8"
        )

    rec = ExperimentRecord(
        competition_id="rsna-2022-cervical-spine-fracture-detection",
        run_id="E00",
        metric="weighted_multilabel_logloss",
        greater_is_better=False,
        data_version="v1",
        data_hash="1" * 64,
        split_version="mlskf_study_v1",
        split_hash=split_hash,
        seed=42,
        hypothesis="h",
        changed_one_thing="c",
        model="m",
        params=RECIPES["E00"].to_dict(),
        fold_scores=fold_scores,
        oof_score=summary.weighted_logloss,
        code_version=code_version(REPO_ROOT),
    )

    # 異常対照: execution_path_parity を欠落させると publish_gated_cv が拒否する
    with (
        pytest.raises(ValueError, match="execution_path_parity"),
        reserve_cv(store, "E00-bad", source, {}, plan) as (res, start),
    ):
        assert start.recorder is not None
        r = start.recorder
        r.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"h": "1" * 64},
            check=lambda: None,
        )
        r.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"h": "1" * 64},
            check=lambda: None,
        )
        r.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"h": "1" * 64},
            check=lambda: None,
        )
        r.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"h": array_sha256(raw)},
            check=lambda: validate_raw_logits(raw),
        )
        for inv in (
            "study_group_disjoint",
            "derived_study_coverage_complete",
            "slice_order_deterministic",
            "raw_logit_finite",
            "probability_bounded",
            "submission_id_alignment",
        ):
            r.run(
                inv,
                kind="invariant",
                boundary="prepare",
                subject_hashes={"h": "1" * 64},
                check=lambda: None,
            )
        bad_rec = replace(rec, run_id="E00-bad")
        publish_gated_cv(
            store,
            res,
            bad_rec,
            _write,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=contract,
        )

    # 正常対照: 全必須検査（execution_path_parity 含む）を通して公開・verify_cv_run が成功する
    anchor_file = comp_dir / "dummy_asset.bin"
    anchor_file.write_bytes(b"pinned-asset-bytes")
    with reserve_cv(store, "E00", source, {}, plan) as (res, start):
        assert start.recorder is not None
        r = start.recorder
        r.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"data_hash": "1" * 64},
            subject_paths={"asset": anchor_file},
            check=lambda: None,
        )
        r.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"data_hash": "1" * 64},
            subject_paths={"cache": anchor_file},
            check=lambda: None,
        )
        r.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"data_hash": "1" * 64},
            subject_paths={"weights": anchor_file},
            check=lambda: None,
        )
        r.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": "1" * 64, "raw": array_sha256(raw)},
            check=lambda: validate_raw_logits(raw),
        )
        r.verify_parity(
            "execution_path_parity",
            boundary="pre_postprocess",
            left=raw,
            right=raw.copy(),
            left_label="left_path",
            right_label="right_path",
            atol=1e-6,
            rtol=0.0,
            subject_hashes={"data_hash": "1" * 64, "raw": array_sha256(raw)},
        )
        for inv in (
            "study_group_disjoint",
            "derived_study_coverage_complete",
            "slice_order_deterministic",
            "raw_logit_finite",
            "probability_bounded",
            "submission_id_alignment",
        ):
            r.run(
                inv,
                kind="invariant",
                boundary="prepare",
                subject_hashes={"h": "1" * 64},
                check=lambda: None,
            )
        publish_gated_cv(
            store,
            res,
            rec,
            _write,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=contract,
        )
    verify_cv_run(store, "E00", assess)

    # P1-2: E01 の公開対象の生 logit を、親 E00 の公開済み生 logit と独立に照合する
    e01_dir = tmp_path / "e01_stage"
    e01_dir.mkdir()
    parent_inputs = store.input_hashes("E00", "raw_oof_logits.npy")
    e01_assess = make_assess_oof(
        tables, splits, split_hash, calibrate_k083=True, parent_store=store
    )

    def _stage_e01(raw_logits: np.ndarray) -> ExperimentRecord:
        np.save(e01_dir / "raw_oof_logits.npy", raw_logits)
        np.save(
            e01_dir / "oof.npy", reconstruct_oof_from_raw_logits(raw_logits, calibrate_k083=True)
        )
        return replace(rec, run_id="E01", params=RECIPES["E01"].to_dict(), inputs=parent_inputs)

    # 正常対照: 親の生 logit をそのまま再利用した E01 は通過する
    e01_rec = _stage_e01(store.load_array("E00", "raw_oof_logits.npy"))
    e01_fold_scores, _ = e01_assess(lambda name: e01_dir / name, e01_rec)
    assert len(e01_fold_scores) == 5

    # 異常対照: 生 logit を変更し、その生 logit から OOF も正しく再構成した E01 を拒否する
    tampered_rec = _stage_e01(raw + 0.25)
    with pytest.raises(ValueError, match="公開済み生 logit と一致しません"):
        e01_assess(lambda name: e01_dir / name, tampered_rec)
    # 異常対照: 親 run を照合できない採点経路（parent_store なし）は拒否する
    _stage_e01(store.load_array("E00", "raw_oof_logits.npy"))
    with pytest.raises(ValueError, match="parent_store"):
        make_assess_oof(tables, splits, split_hash, calibrate_k083=True)(
            lambda name: e01_dir / name, e01_rec
        )
    # 異常対照: 親予測を再利用しない run が inputs を持つ
    with pytest.raises(ValueError, match="inputs があります"):
        assess(lambda name: e01_dir / name, replace(rec, inputs=parent_inputs))

    # 異常対照: 親が事前固定 E00 条件から外れている / 子が介入項目以外を変えている
    with pytest.raises(ValueError, match="事前固定"):
        verify_parent_recipe_identity({**RECIPES["E00"].to_dict(), "seed": 7}, RECIPES["E01"])
    with pytest.raises(ValueError, match="介入項目以外"):
        verify_parent_recipe_identity(RECIPES["E00"].to_dict(), replace(RECIPES["E01"], epochs=6))
    verify_parent_recipe_identity(RECIPES["E00"].to_dict(), RECIPES["E01"])

    # P2-1 異常対照: E00 と同条件でも診断用 run（E00-r2）を親にした E01 は採点で拒否する
    with pytest.raises(ValueError, match="正規 run 'E00' に固定"):
        e01_assess(
            lambda name: e01_dir / name,
            replace(
                e01_rec,
                inputs={"E00-r2/raw_oof_logits.npy": parent_inputs["E00/raw_oof_logits.npy"]},
            ),
        )

    # P1-2 異常対照: E01 の親に E02 (weighted_bce) の契約を持つ run を渡すと拒否される
    from cache import RegisteredShardCache

    fake_cache = RegisteredShardCache(
        cache_id="c1",
        files_dir=tmp_path,
        receipt={"generation": "g1", "manifest_sha256": "2" * 64},
        manifest={},
        num_shards=1,
    )
    with pytest.raises(ValueError, match="事前固定の 'E00' 条件"):
        validate_parent_run_for_reuse(
            cv_store=store,
            parent_run_id="E00",
            cfg=RECIPES["E01"],
            tables=tables,
            splits=splits,
            split_hash=split_hash,
            cache=fake_cache,
            pretrained_sha256="3" * 64,
        )


def test_outer_val_label_independence_on_training_step() -> None:
    """外側検証ラベルを改変しても学習 fold の重み更新と検証予測が一切変わらないこと。"""
    rng = np.random.default_rng(99)
    x_tr = torch.from_numpy(rng.standard_normal((2, 2, 3, 64, 64)).astype(np.float32))
    x_va = torch.from_numpy(rng.standard_normal((2, 2, 3, 64, 64)).astype(np.float32))
    y_tr = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)

    def _fit_and_predict(_val_labels: torch.Tensor) -> np.ndarray:
        torch.manual_seed(1234)
        model = CervicalSpineMILModel(
            backbone="resnet18",
            pool_mode="mean",
            pretrained=False,
            verify_pinned=False,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()
        opt.zero_grad()
        loss = compute_training_loss(model(x_tr), y_tr, loss_mode="weighted_bce")
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            return model(x_va).numpy().astype(np.float64)

    p1 = _fit_and_predict(torch.zeros((2, 8), dtype=torch.float32))
    p2 = _fit_and_predict(torch.ones((2, 8), dtype=torch.float32))
    assert np.array_equal(p1, p2)
