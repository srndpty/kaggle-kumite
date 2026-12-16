"""#095 Open Problems - Multimodal Single-Cell Integration の本番経路 E2E・異常対照テスト。"""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from artifacts import (
    CITE_OOF,
    CITE_RAW,
    CITE_TEST,
    CITE_TEST_FOLDS_RAW,
    MULTI_BASIS,
    MULTI_OOF_Z,
    MULTI_TEST_Z,
    SUMMARY_JSON,
    cv_artifact_contract,
)
from cache import (
    EvalIndexSpec,
    verify_eval_index_against_csv,
    verify_eval_index_structure,
)
from experiment import (
    COMPETITION_ID,
    RECIPES,
    SEED,
    Recipe,
    make_assessor,
    record_common_invariants,
    run_blend_core,
    run_cv_core,
    run_temporal_core,
    selection_plan,
    verify_eval_index_invariant,
)
from export import (
    SUBMISSION_CSV,
    SUBMISSION_ZIP,
    assemble_submission_vector,
    build_export_check_outputs,
    export_contract,
    validate_submission_zip,
    verify_exported_target_transform,
    write_submission_zip,
)
from features import fit_target_svd
from folds import (
    SPLIT_VERSION,
    check_donor_group_disjoint,
    combined_split_hash,
    make_donor_splits,
    make_multi_eval_mask,
    make_temporal_split,
)
from inputs import DATA_VERSION, ROOT
from metric import (
    METRIC_NAME,
    paired_block_bootstrap,
    row_pearson_dense,
    row_pearson_low_rank,
    row_pearson_low_rank_masked,
    row_zscore,
)
from scipy import sparse

from kumite.contracts import ArraySchema, ArtifactContract, DerivedAssetContract, DerivedAssetStore
from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    audit_cv_run,
    audit_export,
    load_gate_policy,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore


def _synthetic_problem(seed: int = 0) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    donors_c = np.repeat(np.array([13176, 31800, 32606], dtype=np.int64), 12)
    days_c = np.tile(np.array([2, 3, 4], dtype=np.int64), 12)
    donors_m = np.repeat(np.array([13176, 31800, 32606], dtype=np.int64), 15)
    days_m = np.tile(np.array([2, 3, 4, 7, 2], dtype=np.int64), 9)

    cx_tr = sparse.csr_matrix(
        (rng.random((36, 40)) < 0.35).astype(np.float32)
        * rng.uniform(0.5, 4.0, (36, 40)).astype(np.float32)
    )
    cx_te = sparse.csr_matrix(
        (rng.random((4, 40)) < 0.35).astype(np.float32)
        * rng.uniform(0.5, 4.0, (4, 40)).astype(np.float32)
    )
    w_c = rng.normal(size=(40, 12)).astype(np.float32)
    cy_tr = (cx_tr @ w_c + rng.normal(scale=0.3, size=(36, 12))).astype(np.float32)

    mx_tr = sparse.csr_matrix(
        (rng.random((45, 50)) < 0.2).astype(np.float32)
        * rng.uniform(0.5, 5.0, (45, 50)).astype(np.float32)
    )
    mx_te = sparse.csr_matrix(
        (rng.random((6, 50)) < 0.2).astype(np.float32)
        * rng.uniform(0.5, 5.0, (6, 50)).astype(np.float32)
    )
    w_m = rng.uniform(0.0, 1.0, size=(50, 24)).astype(np.float32)
    my_dense = np.maximum(0.0, mx_tr @ w_m + rng.normal(scale=0.2, size=(45, 24))).astype(
        np.float32
    )
    my_tr = sparse.csr_matrix(my_dense)

    multi_eval_mask = make_multi_eval_mask(45, 24, k_eval=8, seed=123)
    eval_index = {
        "cite_row_ids": np.arange(0, 48, dtype=np.int64),
        "cite_flat_idx": np.arange(0, 48, dtype=np.int32),
        "multi_row_ids": np.arange(48, 60, dtype=np.int64),
        "multi_cell_idx": np.repeat(np.array([1, 3, 5], dtype=np.int32), 4),
        "multi_gene_idx": np.tile(np.array([0, 5, 11, 20], dtype=np.int32), 3),
    }
    eval_spec = EvalIndexSpec(
        n_eval_rows=60,
        n_cite_eval_rows=48,
        n_multi_eval_rows=12,
        n_cite_test=4,
        n_cite_targets=12,
        n_multi_test=6,
        n_multi_targets=24,
        n_multi_eval_cells=3,
        n_multi_genes_per_cell=4,
    )

    return {
        "cite_donors": donors_c,
        "cite_days": days_c,
        "multi_donors": donors_m,
        "multi_days": days_m,
        "cite_train_x": cx_tr,
        "cite_test_x": cx_te,
        "cite_train_y": cy_tr,
        "multi_train_x": mx_tr,
        "multi_test_x": mx_te,
        "multi_train_y": my_tr,
        "multi_eval_mask": multi_eval_mask,
        "eval_index": eval_index,
        "eval_spec": eval_spec,
        "cite_feature_names": tuple(f"ENSG{i:04d}_CD{i}" for i in range(40)),
        "cite_target_names": tuple(f"CD{i}" for i in range(12)),
        "cite_test_cells": [f"ccell_{i}" for i in range(4)],
        "multi_test_cells": [f"mcell_{i}" for i in range(6)],
        "multi_target_names": [f"MGENE_{i}" for i in range(24)],
    }


def _write_synthetic_eval_csv(path: Path, data: dict[str, object]) -> None:
    eval_index: dict[str, np.ndarray] = data["eval_index"]  # type: ignore[assignment]
    eval_spec: EvalIndexSpec = data["eval_spec"]  # type: ignore[assignment]
    cite_cells: list[str] = data["cite_test_cells"]  # type: ignore[assignment]
    cite_targets: list[str] = list(data["cite_target_names"])  # type: ignore[arg-type]
    multi_cells: list[str] = data["multi_test_cells"]  # type: ignore[assignment]
    multi_targets: list[str] = data["multi_target_names"]  # type: ignore[assignment]
    lines = ["row_id,cell_id,gene_id\n"]
    for rid, flat in zip(eval_index["cite_row_ids"], eval_index["cite_flat_idx"], strict=True):
        ci, gi = divmod(int(flat), eval_spec.n_cite_targets)
        lines.append(f"{int(rid)},{cite_cells[ci]},{cite_targets[gi]}\n")
    for rid, ci, gi in zip(
        eval_index["multi_row_ids"],
        eval_index["multi_cell_idx"],
        eval_index["multi_gene_idx"],
        strict=True,
    ):
        lines.append(f"{int(rid)},{multi_cells[int(ci)]},{multi_targets[int(gi)]}\n")
    path.write_text("".join(lines), encoding="utf-8")


def test_quality_gates_and_selection_plans_load() -> None:
    policy = load_gate_policy(RunStore(ROOT))
    assert policy is not None
    assert policy.version == 3
    assert policy.task_family == "multimodal"
    assert policy.uses_derived_cache is True
    assert policy.has_postprocessing is True
    assert policy.external_evaluation == "kaggle_late"
    assert set(policy.required_invariants) == {
        "donor_group_disjoint",
        "target_transform_train_only",
        "evaluation_id_alignment",
    }
    p3 = selection_plan("p3")
    p4 = selection_plan("p4")
    p6 = selection_plan("p6")
    assert p3.candidates == ("E00-p3",)
    assert p4.candidates == ("E00", "E01", "E02", "E03", "E04", "E05")
    assert p6.candidates == ("S00", "S01", "S02")


def test_metric_invariance_and_constant_penalty() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.normal(size=(20, 15))
    y_pred = y_true * 0.7 + rng.normal(scale=0.5, size=(20, 15))

    base = row_pearson_dense(y_true, y_pred)
    scaled = row_pearson_dense(y_true, y_pred * 3.5 - 12.0)
    zscored = row_pearson_dense(y_true, row_zscore(y_pred))
    np.testing.assert_allclose(base, scaled, atol=1e-12)
    np.testing.assert_allclose(base, zscored, atol=1e-12)

    const_pred = np.zeros_like(y_true)
    np.testing.assert_allclose(row_pearson_dense(y_true, const_pred), -1.0, atol=1e-12)

    bad_pred = y_pred.copy()
    bad_pred[3, 4] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        row_pearson_dense(y_true, bad_pred)


def test_masked_low_rank_metric_matches_dense_reference() -> None:
    rng = np.random.default_rng(11)
    y_dense = np.maximum(0.0, rng.normal(loc=1.0, scale=0.8, size=(30, 25))).astype(np.float32)
    y_csr = sparse.csr_matrix(y_dense)
    z = rng.normal(size=(30, 6)).astype(np.float32)
    v = rng.normal(size=(6, 25)).astype(np.float32)
    mu = rng.normal(size=(25,)).astype(np.float32)
    mask = make_multi_eval_mask(30, 25, k_eval=8, seed=99)

    full_pred = z.astype(np.float64) @ v.astype(np.float64) + mu[None, :]
    low_rank_full = row_pearson_low_rank(y_csr, z, v, mu, chunk_rows=7)
    exact_full = row_pearson_dense(y_dense, full_pred)
    np.testing.assert_allclose(low_rank_full, exact_full, atol=1e-12)

    masked = row_pearson_low_rank_masked(y_csr, z, v, mu, mask, chunk_rows=7)
    row_idx = np.arange(30)[:, None]
    exact_masked = row_pearson_dense(y_dense[row_idx, mask], full_pred[row_idx, mask])
    np.testing.assert_allclose(masked, exact_masked, atol=1e-12)

    blocks = np.repeat(np.arange(6), 5)
    boot = paired_block_bootstrap(exact_masked, exact_masked + 0.05, blocks, n_boot=200, seed=1)
    assert abs(boot["observed_diff"] - 0.05) < 1e-12
    assert boot["ci_low"] > 0.049


def test_donor_and_temporal_splits_normal_and_mutated() -> None:
    donors = np.repeat(np.array([13176, 31800, 32606], dtype=np.int64), 10)
    splits = make_donor_splits(donors)
    check_donor_group_disjoint(donors, splits)

    mutated = list(splits)
    _, va0 = mutated[0]
    _, va1 = mutated[1]
    new_va0 = np.concatenate([va0[1:], va1[:1]])
    new_va1 = np.concatenate([va1[1:], va0[:1]])
    all_idx = np.arange(len(donors))
    mutated[0] = (np.setdiff1d(all_idx, new_va0), new_va0)
    mutated[1] = (np.setdiff1d(all_idx, new_va1), new_va1)
    with pytest.raises(ValueError, match="同一ドナーが重複"):
        check_donor_group_disjoint(donors, mutated)

    days = np.tile(np.array([2, 3, 4], dtype=np.int64), 10)
    t_splits = make_temporal_split(days, train_days=(2, 3), val_day=4)
    assert len(t_splits) == 1
    assert set(days[t_splits[0][0]].tolist()) == {2, 3}
    assert set(days[t_splits[0][1]].tolist()) == {4}
    with pytest.raises(ValueError, match="検証日付以降"):
        make_temporal_split(days, train_days=(2, 4), val_day=4)


def test_eval_index_full_csv_verification_and_late_chunk_swap(tmp_path: Path) -> None:
    """全件逆変換 CSV 照合・先頭チャンク以外での座標交換拒否・細胞別遺伝子数検査（P1-1, P2-1, P2-2）。"""
    data = _synthetic_problem(seed=5)
    eval_index: dict[str, np.ndarray] = data["eval_index"]  # type: ignore[assignment]
    eval_spec: EvalIndexSpec = data["eval_spec"]  # type: ignore[assignment]
    cite_cells: list[str] = data["cite_test_cells"]  # type: ignore[assignment]
    cite_targets: list[str] = list(data["cite_target_names"])  # type: ignore[arg-type]
    multi_cells: list[str] = data["multi_test_cells"]  # type: ignore[assignment]
    multi_targets: list[str] = data["multi_target_names"]  # type: ignore[assignment]

    csv_path = tmp_path / "evaluation_ids.csv"
    _write_synthetic_eval_csv(csv_path, data)
    csv_sha = file_sha256(csv_path)

    # chunk_rows=10 で 6 チャンクすべてを逆変換照合する
    report = verify_eval_index_against_csv(
        eval_csv=csv_path,
        eval_index=eval_index,
        cite_test_cells=cite_cells,
        cite_targets=cite_targets,
        multi_test_cells=multi_cells,
        multi_targets=multi_targets,
        spec=eval_spec,
        chunk_rows=10,
    )
    assert report["verified_csv_rows"] == 60
    assert report["status"] == "passed"

    idx_sha = "b" * 64
    evidence = {**report, "eval_csv_sha256": csv_sha, "eval_index_sha256": idx_sha}
    inv_res = verify_eval_index_invariant(
        eval_index,
        eval_spec,
        alignment_evidence=evidence,
        expected_eval_csv_sha256=csv_sha,
        expected_eval_index_sha256=idx_sha,
    )
    assert inv_res["verified_csv_rows"] == 60

    # 異常対照 1 (P1-1): 先頭チャンク以外の後半（同一細胞 5 の行 56 と 57）で座標を交換する
    swapped_late = {k: v.copy() for k, v in eval_index.items()}
    swapped_late["multi_gene_idx"][8], swapped_late["multi_gene_idx"][9] = (
        swapped_late["multi_gene_idx"][9],
        swapped_late["multi_gene_idx"][8],
    )
    # 構造検査自体は一意性・件数を満たすが、全件逆変換照合が後半チャンクで確実に拒否する
    verify_eval_index_structure(swapped_late, eval_spec)
    with pytest.raises(ValueError, match="Multiome gene_id が不一致"):
        verify_eval_index_against_csv(
            eval_csv=csv_path,
            eval_index=swapped_late,
            cite_test_cells=cite_cells,
            cite_targets=cite_targets,
            multi_test_cells=multi_cells,
            multi_targets=multi_targets,
            spec=eval_spec,
            chunk_rows=10,
        )

    # 異常対照 2 (P2-2): 細胞別評価遺伝子数が均一でない（細胞 1 が 3 遺伝子、細胞 3 が 5 遺伝子）
    uneven = {k: v.copy() for k, v in eval_index.items()}
    uneven["multi_cell_idx"][3] = 3
    uneven["multi_gene_idx"][3] = 19  # ペア重複を避けつつ件数だけ不均一にする
    with pytest.raises(ValueError, match="細胞別評価遺伝子数がすべて 4 ではありません"):
        verify_eval_index_structure(uneven, eval_spec)

    # 異常対照 3 (P2-1): row_id 重複・欠落
    bad_rid = {k: v.copy() for k, v in eval_index.items()}
    bad_rid["cite_row_ids"][0] = bad_rid["cite_row_ids"][1]
    with pytest.raises(ValueError, match="row_id"):
        verify_eval_index_structure(bad_rid, eval_spec)

    # 異常対照 4 (P1-1): 証跡の verified_csv_rows 不足を fail-closed 拒否
    bad_ev = {**evidence, "verified_csv_rows": 10}
    with pytest.raises(ValueError, match="全件照合行数が不足"):
        verify_eval_index_invariant(
            eval_index,
            eval_spec,
            alignment_evidence=bad_ev,
            expected_eval_csv_sha256=csv_sha,
            expected_eval_index_sha256=idx_sha,
        )


def test_label_independence_and_target_svd_binding() -> None:
    """外側検証ラベル変異で検証予測・基底が不変であること + fit_target_svd の一体抽出検証。"""
    data = _synthetic_problem(seed=13)
    cite_splits = make_donor_splits(data["cite_donors"])  # type: ignore[arg-type]
    multi_splits = make_donor_splits(data["multi_donors"])  # type: ignore[arg-type]
    multi_eval_mask: np.ndarray = data["multi_eval_mask"]  # type: ignore[assignment]
    recipe = Recipe(
        name="E00",
        model_family="ridge",
        cite_svd_k=8,
        multi_svd_k=8,
        multi_target_k=6,
        use_tfidf=True,
        cite_direct_features=True,
        cite_top_var_k=8,
    )

    out_orig = run_cv_core(
        recipe,
        cite_train_x=data["cite_train_x"],  # type: ignore[arg-type]
        cite_train_y=data["cite_train_y"],  # type: ignore[arg-type]
        cite_test_x=data["cite_test_x"],  # type: ignore[arg-type]
        cite_splits=cite_splits,
        cite_feature_names=data["cite_feature_names"],  # type: ignore[arg-type]
        cite_target_names=data["cite_target_names"],  # type: ignore[arg-type]
        multi_train_x=data["multi_train_x"],  # type: ignore[arg-type]
        multi_train_y=data["multi_train_y"],  # type: ignore[arg-type]
        multi_test_x=data["multi_test_x"],  # type: ignore[arg-type]
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        seed=SEED,
    )

    _, c_va0 = cite_splits[0]
    _, m_va0 = multi_splits[0]
    cy_mut = data["cite_train_y"].copy()  # type: ignore[union-attr]
    cy_mut[c_va0] = cy_mut[c_va0] * -50.0 + 999.0

    my_dense_mut = data["multi_train_y"].toarray().copy()  # type: ignore[union-attr]
    my_dense_mut[m_va0] = my_dense_mut[m_va0] * 10.0 + 50.0
    my_mut = sparse.csr_matrix(my_dense_mut)

    out_mut = run_cv_core(
        recipe,
        cite_train_x=data["cite_train_x"],  # type: ignore[arg-type]
        cite_train_y=cy_mut,
        cite_test_x=data["cite_test_x"],  # type: ignore[arg-type]
        cite_splits=cite_splits,
        cite_feature_names=data["cite_feature_names"],  # type: ignore[arg-type]
        cite_target_names=data["cite_target_names"],  # type: ignore[arg-type]
        multi_train_x=data["multi_train_x"],  # type: ignore[arg-type]
        multi_train_y=my_mut,
        multi_test_x=data["multi_test_x"],  # type: ignore[arg-type]
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        seed=SEED,
    )

    np.testing.assert_array_equal(out_orig.cite_oof[c_va0], out_mut.cite_oof[c_va0])
    np.testing.assert_array_equal(out_orig.multi_oof_z[m_va0], out_mut.multi_oof_z[m_va0])
    np.testing.assert_array_equal(out_orig.multi_components[0], out_mut.multi_components[0])
    np.testing.assert_array_equal(out_orig.multi_means[0], out_mut.multi_means[0])

    m_tr0, _ = multi_splits[0]
    my_orig: sparse.csr_matrix = data["multi_train_y"]  # type: ignore[assignment]
    basis_clean = fit_target_svd(my_orig, m_tr0, n_components=6, seed=1)
    leaked_idx = np.append(m_tr0, m_va0[0])
    basis_leaked = fit_target_svd(my_orig, leaked_idx, n_components=6, seed=1)
    assert basis_clean.train_indices_hash != basis_leaked.train_indices_hash
    assert basis_clean.basis_hash != basis_leaked.basis_hash


def test_temporal_diagnostic_supports_e05_blend_and_produces_evidence() -> None:
    """Temporal CV で E05 (blend) が Temporal 専用学習の親から正常実行され再現証跡を返すこと（P1-2, P2-4）。"""
    data = _synthetic_problem(seed=31)
    small_recipes = {
        "E02": Recipe(
            name="E02",
            model_family="ridge",
            cite_svd_k=6,
            multi_svd_k=6,
            multi_target_k=5,
            use_tfidf=True,
            cite_direct_features=True,
            cite_top_var_k=6,
        ),
        "E04": Recipe(
            name="E04",
            model_family="mlp",
            cite_svd_k=6,
            multi_svd_k=6,
            multi_target_k=5,
            use_tfidf=True,
            cite_direct_features=True,
            cite_top_var_k=6,
            mlp_loss="corr",
            mlp_epochs=2,
            mlp_hidden=24,
        ),
        "E05": Recipe(
            name="E05",
            model_family="blend",
            cite_svd_k=6,
            multi_svd_k=6,
            multi_target_k=5,
            parent_runs=("E02", "E04"),
            blend_weights=(0.5, 0.5),
        ),
    }
    report = run_temporal_core(
        small_recipes["E05"],
        recipes_map=small_recipes,
        cite_train_x=data["cite_train_x"],  # type: ignore[arg-type]
        cite_train_y=data["cite_train_y"],  # type: ignore[arg-type]
        cite_test_x=data["cite_test_x"],  # type: ignore[arg-type]
        cite_days=data["cite_days"],  # type: ignore[arg-type]
        cite_feature_names=data["cite_feature_names"],  # type: ignore[arg-type]
        cite_target_names=data["cite_target_names"],  # type: ignore[arg-type]
        multi_train_x=data["multi_train_x"],  # type: ignore[arg-type]
        multi_train_y=data["multi_train_y"],  # type: ignore[arg-type]
        multi_test_x=data["multi_test_x"],  # type: ignore[arg-type]
        multi_days=data["multi_days"],  # type: ignore[arg-type]
        multi_eval_mask=data["multi_eval_mask"],  # type: ignore[arg-type]
        data_hash="a" * 64,
        seed=SEED,
        device="cpu",
    )
    for key in (
        "recipe",
        "recipe_settings_sha256",
        "split_version",
        "data_hash",
        "temporal_split_hash",
        "multi_eval_mask_sha256",
        "code_version",
        "runtime_sec",
        "scores",
    ):
        assert key in report
    scores = report["scores"]
    assert isinstance(scores, dict)
    assert np.isfinite(float(scores["combined_temporal_r"]))


def test_e05_explicit_export_e2e_numerical_equivalence_and_negative_controls(
    tmp_path: Path,
) -> None:
    """本番経路で E00/E01/E05 を公開し、E05 明示 export・数値一致・全異常対照を検証する（P1-1, P1-3, P2-3, P2-5）。"""
    comp_dir = tmp_path / "comp"
    comp_dir.mkdir()
    shutil.copyfile(ROOT / "quality-gates.toml", comp_dir / "quality-gates.toml")
    (comp_dir / "src").mkdir()
    shutil.copyfile(ROOT / "src" / "export.py", comp_dir / "src" / "export.py")
    (comp_dir / "dummy_src.py").write_text("X = 1\n", encoding="utf-8")

    data = _synthetic_problem(seed=99)
    cite_donors: np.ndarray = data["cite_donors"]  # type: ignore[assignment]
    multi_donors: np.ndarray = data["multi_donors"]  # type: ignore[assignment]
    multi_eval_mask: np.ndarray = data["multi_eval_mask"]  # type: ignore[assignment]
    eval_index: dict[str, np.ndarray] = data["eval_index"]  # type: ignore[assignment]
    eval_spec: EvalIndexSpec = data["eval_spec"]  # type: ignore[assignment]
    cite_splits = make_donor_splits(cite_donors)
    multi_splits = make_donor_splits(multi_donors)
    split_hash = combined_split_hash(
        cite_donors, cite_splits, multi_donors, multi_splits, multi_eval_mask
    )
    data_hash = "a" * 64

    eval_csv = comp_dir / "evaluation_ids.csv"
    _write_synthetic_eval_csv(eval_csv, data)
    eval_csv_sha = file_sha256(eval_csv)
    eval_npz = comp_dir / "eval_index.npz"
    np.savez(
        eval_npz,
        cite_row_ids=eval_index["cite_row_ids"],
        cite_flat_idx=eval_index["cite_flat_idx"],
        multi_row_ids=eval_index["multi_row_ids"],
        multi_cell_idx=eval_index["multi_cell_idx"],
        multi_gene_idx=eval_index["multi_gene_idx"],
    )
    eval_index_sha = file_sha256(eval_npz)
    align_report = verify_eval_index_against_csv(
        eval_csv=eval_csv,
        eval_index=eval_index,
        cite_test_cells=data["cite_test_cells"],  # type: ignore[arg-type]
        cite_targets=list(data["cite_target_names"]),  # type: ignore[arg-type]
        multi_test_cells=data["multi_test_cells"],  # type: ignore[arg-type]
        multi_targets=data["multi_target_names"],  # type: ignore[arg-type]
        spec=eval_spec,
        chunk_rows=15,
    )
    eval_alignment_evidence = {
        **align_report,
        "eval_csv_sha256": eval_csv_sha,
        "eval_index_sha256": eval_index_sha,
    }

    store = RunStore(comp_dir)
    # P2-5: E05 を明示的に勝者にする選定計画で E05 の export 経路を確実に通す
    plan_e05 = SelectionPlan(candidates=("E05",), tolerance=0.0, configuration={"seed": SEED})
    plan_parents = SelectionPlan(
        candidates=("E00", "E01", "E05"), tolerance=0.0005, configuration={"seed": SEED}
    )
    cache_root = comp_dir / "derived_cache"
    cache_contract = DerivedAssetContract(
        name="synthetic_cache",
        schema_version=1,
        input_hashes={"raw": data_hash},
        upstream_assets=(),
        generator=SourceSpec(comp_dir, ("dummy_src.py",), {"v": 1}),
        runtime={"python": "3.12"},
        output_contract=ArtifactContract(
            rules={"ok.npy": ArraySchema(shape=(2,), dtype="float32", finite="all")},
            allow_extra=False,
        ),
    )

    assess = make_assessor(
        cite_y=data["cite_train_y"],  # type: ignore[arg-type]
        cite_splits=cite_splits,
        multi_y=data["multi_train_y"],  # type: ignore[arg-type]
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        expected_data_hash=data_hash,
        expected_split_hash=split_hash,
    )

    def _run_cache(rec, *, read_only: bool = False) -> None:
        ds = DerivedAssetStore()
        if read_only:
            _, receipt = ds.verify_cached(
                cache_root, cache_contract, upstream_roots={}, recorder=rec
            )
        else:
            _, receipt = ds.get_or_compute(
                cache_root,
                cache_contract,
                upstream_roots={},
                compute=lambda st: np.save(st / "ok.npy", np.array([1.0, 2.0], dtype=np.float32)),
                recorder=rec,
            )
        hit = bool(receipt.get("cache_hit", False))
        rec.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": str(receipt["manifest_sha256"])},
            check=lambda h=hit: {"cache_hit": h},
        )

    exec_contracts: dict[str, ExecutionContract] = {}
    specs: dict[str, SourceSpec] = {}
    published_outs = {}

    for run_id, recipe, use_plan in [
        (
            "E00",
            Recipe(
                name="E00",
                model_family="ridge",
                cite_svd_k=8,
                multi_svd_k=8,
                multi_target_k=6,
                use_tfidf=False,
                hypothesis=RECIPES["E00"].hypothesis,
                changed_one_thing="Baseline",
            ),
            plan_parents,
        ),
        (
            "E01",
            Recipe(
                name="E01",
                model_family="mlp",
                cite_svd_k=8,
                multi_svd_k=8,
                multi_target_k=6,
                use_tfidf=True,
                mlp_loss="corr",
                mlp_epochs=2,
                mlp_hidden=32,
                hypothesis=RECIPES["E04"].hypothesis,
                changed_one_thing="MLP",
            ),
            plan_parents,
        ),
        (
            "E05",
            Recipe(
                name="E05",
                model_family="blend",
                cite_svd_k=8,
                multi_svd_k=8,
                multi_target_k=6,
                parent_runs=("E00", "E01"),
                blend_weights=(0.5, 0.5),
                hypothesis=RECIPES["E05"].hypothesis,
                changed_one_thing="Fixed equal-weight blend",
            ),
            plan_e05,
        ),
    ]:
        ec = ExecutionContract(data_hash=data_hash, training={"recipe": run_id})
        spec = SourceSpec(
            root=comp_dir,
            files=("quality-gates.toml", "dummy_src.py"),
            settings={"recipe": run_id},
            execution=ec,
        )
        exec_contracts[run_id] = ec
        specs[run_id] = spec

        inputs: dict[str, str] = {}
        dep_contracts: dict[str, ExecutionContract] | None = None
        if recipe.parent_runs:
            dep_contracts = {}
            for pid in recipe.parent_runs:
                inputs.update(
                    store.input_hashes(
                        pid,
                        CITE_OOF,
                        CITE_TEST,
                        CITE_TEST_FOLDS_RAW,
                        MULTI_OOF_Z,
                        MULTI_TEST_Z,
                        MULTI_BASIS,
                    )
                )
                dep_contracts[pid] = exec_contracts[pid]

        with reserve_cv(
            store, run_id, spec, inputs, use_plan, dependency_contracts=dep_contracts
        ) as (
            reservation,
            start,
        ):
            assert start.recorder is not None
            _run_cache(start.recorder)
            if recipe.model_family == "blend":
                out = run_blend_core(
                    recipe,
                    store=store,
                    cite_train_y=data["cite_train_y"],  # type: ignore[arg-type]
                    cite_splits=cite_splits,
                    multi_train_y=data["multi_train_y"],  # type: ignore[arg-type]
                    multi_splits=multi_splits,
                    multi_eval_mask=multi_eval_mask,
                )
            else:
                out = run_cv_core(
                    recipe,
                    cite_train_x=data["cite_train_x"],  # type: ignore[arg-type]
                    cite_train_y=data["cite_train_y"],  # type: ignore[arg-type]
                    cite_test_x=data["cite_test_x"],  # type: ignore[arg-type]
                    cite_splits=cite_splits,
                    cite_feature_names=data["cite_feature_names"],  # type: ignore[arg-type]
                    cite_target_names=data["cite_target_names"],  # type: ignore[arg-type]
                    multi_train_x=data["multi_train_x"],  # type: ignore[arg-type]
                    multi_train_y=data["multi_train_y"],  # type: ignore[arg-type]
                    multi_test_x=data["multi_test_x"],  # type: ignore[arg-type]
                    multi_splits=multi_splits,
                    multi_eval_mask=multi_eval_mask,
                    seed=SEED,
                    device="cpu",
                )
            published_outs[run_id] = out

            record_common_invariants(
                start.recorder,
                cite_donors=cite_donors,
                cite_splits=cite_splits,
                multi_donors=multi_donors,
                multi_splits=multi_splits,
                multi_components=out.multi_components,
                multi_means=out.multi_means,
                target_train_hashes=out.target_train_hashes,
                target_basis_hashes=out.target_basis_hashes,
                eval_index=eval_index,
                eval_index_sha256=eval_index_sha,
                eval_csv_sha256=eval_csv_sha,
                eval_alignment_evidence=eval_alignment_evidence,
                eval_spec=eval_spec,
                raw_cite=out.cite_raw,
                raw_cite_test_folds=out.cite_test_folds_raw,
                raw_multi_z=out.multi_oof_z,
                data_hash=data_hash,
            )

            contract = cv_artifact_contract(
                n_cite_train=36,
                n_cite_test=4,
                n_cite_targets=12,
                n_multi_train=45,
                n_multi_test=6,
                n_multi_targets=24,
                n_folds=3,
                multi_target_k=out.multi_oof_z.shape[1],
            )

            def _write(stage: Path, o=out) -> None:
                np.save(stage / CITE_OOF, o.cite_oof)
                np.save(stage / CITE_RAW, o.cite_raw)
                np.save(stage / CITE_TEST, o.cite_test)
                np.save(stage / CITE_TEST_FOLDS_RAW, o.cite_test_folds_raw)
                np.save(stage / MULTI_OOF_Z, o.multi_oof_z)
                np.save(stage / MULTI_TEST_Z, o.multi_test_z)
                np.savez(
                    stage / MULTI_BASIS,
                    components=o.multi_components,
                    means=o.multi_means,
                    train_indices_hashes=np.asarray(o.target_train_hashes, dtype=str),
                    basis_hashes=np.asarray(o.target_basis_hashes, dtype=str),
                )
                (stage / SUMMARY_JSON).write_text(json.dumps(asdict(o.scores)), encoding="utf-8")

            record = ExperimentRecord(
                competition_id=COMPETITION_ID,
                run_id=run_id,
                metric=METRIC_NAME,
                greater_is_better=True,
                data_version=DATA_VERSION,
                data_hash=data_hash,
                split_version=SPLIT_VERSION,
                split_hash=split_hash,
                seed=SEED,
                hypothesis=recipe.hypothesis,
                changed_one_thing=recipe.changed_one_thing,
                model=recipe.model_family,
                params=asdict(recipe),
                fold_scores=out.scores.combined_folds,
                oof_score=out.scores.combined_oof,
                code_version="test",
                inputs=inputs,
            )
            publish_gated_cv(
                store,
                reservation,
                record,
                _write,
                source=spec,
                before_training=start,
                assess=assess,
                artifact_contract=contract,
            )

    # P2-5: E05 ブロック結合予測が原空間での直接 0.5:0.5 ブレンドと数値的に一致することを確認
    o0, o1, o5 = published_outs["E00"], published_outs["E01"], published_outs["E05"]
    for fold, (_, m_va) in enumerate(multi_splits):
        direct_oof = 0.5 * (
            o0.multi_oof_z[m_va] @ o0.multi_components[fold] + o0.multi_means[fold][None, :]
        ) + 0.5 * (o1.multi_oof_z[m_va] @ o1.multi_components[fold] + o1.multi_means[fold][None, :])
        block_oof = o5.multi_oof_z[m_va] @ o5.multi_components[fold] + o5.multi_means[fold][None, :]
        np.testing.assert_allclose(block_oof, direct_oof, atol=1e-5)

        # P1-3: CITE fold 内ブレンド順序の一致検証
        expected_fold_blend = 0.5 * row_zscore(o0.cite_test_folds_raw[fold]) + 0.5 * row_zscore(
            o1.cite_test_folds_raw[fold]
        )
        np.testing.assert_allclose(o5.cite_test_folds_raw[fold], expected_fold_blend, atol=1e-5)

    # CV 再監査 (E05)
    e05_report = audit_cv_run(
        store,
        "E05",
        assess,
        artifact_contract=cv_artifact_contract(
            n_cite_train=36,
            n_cite_test=4,
            n_cite_targets=12,
            n_multi_train=45,
            n_multi_test=6,
            n_multi_targets=24,
            n_folds=3,
            multi_target_k=12,
        ),
        require_level="semantic_reverified",
    )
    assert e05_report.level == "semantic_reverified"

    # P2-5: E05 を明示的に選定し、本番 build_export_check_outputs 経由で export → audit_export(semantic_reverified)
    selected = select_runs(store, plan_e05, assess)
    receipt_path = comp_dir / "selection-e05.json"
    write_selection(receipt_path, selected)
    verified = verify_selection(store, plan_e05, receipt_path, assess)
    assert verified.winner == "E05"

    export_store = RunStore(comp_dir / "outputs" / "exports")
    exp_contract = export_contract(expected_rows=60, root=ROOT)

    def _write_export(stage: Path, winner: ExperimentRecord) -> None:
        cite_te = np.load(store.artifact_path(winner.run_id, CITE_TEST))
        multi_te_z = np.load(store.artifact_path(winner.run_id, MULTI_TEST_Z))
        with np.load(store.artifact_path(winner.run_id, MULTI_BASIS)) as b:
            comps = b["components"]
            means = b["means"]
        preds = assemble_submission_vector(
            cite_test=cite_te,
            multi_test_z=multi_te_z,
            multi_components=comps,
            multi_means=means,
            eval_index=eval_index,
        )
        write_submission_zip(stage / SUBMISSION_ZIP, preds)

    check_outputs = build_export_check_outputs(
        cv_store=store,
        winner_id="E05",
        data_hash=data_hash,
        split_hash=split_hash,
        cite_donors=cite_donors,
        cite_splits=cite_splits,
        multi_donors=multi_donors,
        multi_splits=multi_splits,
        eval_index=eval_index,
        eval_index_sha256=eval_index_sha,
        eval_csv_sha256=eval_csv_sha,
        eval_alignment_evidence=eval_alignment_evidence,
        eval_spec=eval_spec,
        verify_cache_fn=lambda rec: _run_cache(rec, read_only=True),
    )

    def _validate_out(d: Path) -> None:
        validate_submission_zip(d / SUBMISSION_ZIP, {"expected_rows": 60})

    publish_export(
        store,
        "EXP05",
        plan=plan_e05,
        receipt=receipt_path,
        assess=assess,
        source=specs["E05"],
        write=_write_export,
        required_outputs=(SUBMISSION_ZIP,),
        validate_outputs=_validate_out,
        export_files=("src/export.py",),
        check_outputs=check_outputs,
        artifact_contract=exp_contract,
    )
    exp_audit = audit_export(
        export_store,
        "EXP05",
        artifact_contract=exp_contract,
        expected_selection=verified,
        require_level="semantic_reverified",
    )
    assert exp_audit.level == "semantic_reverified"

    # 異常対照 A: リーク行ハッシュを渡すと本番 record_common_invariants が拒否
    bad_spec = SourceSpec(
        root=comp_dir,
        files=("quality-gates.toml", "dummy_src.py"),
        settings={"recipe": "E99"},
        execution=ExecutionContract(data_hash=data_hash, training={"recipe": "E99"}),
    )
    bad_plan = SelectionPlan(candidates=("E99-leak",), tolerance=0.0, configuration={"seed": SEED})
    with reserve_cv(store, "E99-leak", bad_spec, {}, bad_plan) as (_, bad_start):
        assert bad_start.recorder is not None
        _run_cache(bad_start.recorder)
        with pytest.raises(ValueError, match="外側学習行のみで fit されていません"):
            record_common_invariants(
                bad_start.recorder,
                cite_donors=cite_donors,
                cite_splits=cite_splits,
                multi_donors=multi_donors,
                multi_splits=multi_splits,
                multi_components=np.zeros((3, 6, 24), dtype=np.float32),
                multi_means=np.zeros((3, 24), dtype=np.float32),
                target_train_hashes=["0" * 64, "0" * 64, "0" * 64],
                target_basis_hashes=["0" * 64, "0" * 64, "0" * 64],
                eval_index=eval_index,
                eval_index_sha256=eval_index_sha,
                eval_csv_sha256=eval_csv_sha,
                eval_alignment_evidence=eval_alignment_evidence,
                eval_spec=eval_spec,
                raw_cite=np.ones((36, 12), dtype=np.float32),
                raw_cite_test_folds=np.ones((3, 4, 12), dtype=np.float32),
                raw_multi_z=np.ones((45, 6), dtype=np.float32),
                data_hash=data_hash,
            )

    # 異常対照 B: 勝者 CV 証跡の target_transform_train_only 欠落を fail-closed 拒否
    ev_path = store.runs_dir / "E05" / CV_EVIDENCE
    ev_doc = json.loads(ev_path.read_text(encoding="utf-8"))
    ev_doc["assurance"]["checks"] = [
        c for c in ev_doc["assurance"]["checks"] if c.get("name") != "target_transform_train_only"
    ]
    tampered_dir = tmp_path / "tampered_comp"
    shutil.copytree(comp_dir, tampered_dir)
    (tampered_dir / "outputs" / "runs" / "E05" / CV_EVIDENCE).write_text(
        json.dumps(ev_doc), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="target_transform_train_only の通過が確認できません"):
        verify_exported_target_transform(
            cv_store=RunStore(tampered_dir),
            winner_id="E05",
            expected_split_hash=split_hash,
            multi_splits=multi_splits,
        )

    # 異常対照 C (P2-1): 有限・非定数だが cite_test_folds_raw と整合しない cite_test.npy を拒否
    from kumite.contracts import CheckRecorder

    tampered_cite_dir = tmp_path / "tampered_cite"
    shutil.copytree(comp_dir, tampered_cite_dir)
    t_store = RunStore(tampered_cite_dir)
    ct_path = tampered_cite_dir / "outputs" / "runs" / "E05" / CITE_TEST
    ct_orig = np.load(ct_path)
    np.save(ct_path, -ct_orig)  # 有限・非定数だが符号反転で導出不一致
    # ハッシュチェックをバイパスしないよう experiments.jsonl の artifact hash だけ書き換えて不整合を再現
    exp_log = tampered_cite_dir / "experiments.jsonl"
    log_lines = []
    for line in exp_log.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["run_id"] == "E05":
            rec["artifacts"][CITE_TEST] = file_sha256(ct_path)
        log_lines.append(json.dumps(rec))
    exp_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    bad_check = build_export_check_outputs(
        cv_store=t_store,
        winner_id="E05",
        data_hash=data_hash,
        split_hash=split_hash,
        cite_donors=cite_donors,
        cite_splits=cite_splits,
        multi_donors=multi_donors,
        multi_splits=multi_splits,
        eval_index=eval_index,
        eval_index_sha256=eval_index_sha,
        eval_csv_sha256=eval_csv_sha,
        eval_alignment_evidence=eval_alignment_evidence,
        eval_spec=eval_spec,
        verify_cache_fn=lambda rec: _run_cache(rec, read_only=True),
    )
    with pytest.raises(ValueError, match="導出結果と一致しません"):
        bad_check(tampered_cite_dir, CheckRecorder())


def test_submission_zip_negative_controls(tmp_path: Path) -> None:
    bad_zip = tmp_path / "bad.csv.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr(SUBMISSION_CSV, "row_id,target\n0,0.1\n2,0.2\n")
    with pytest.raises(ValueError, match="row_id 連番不一致"):
        validate_submission_zip(bad_zip, {"expected_rows": 2})

    short_zip = tmp_path / "short.csv.zip"
    with zipfile.ZipFile(short_zip, "w") as zf:
        zf.writestr(SUBMISSION_CSV, "row_id,target\n0,0.1\n")
    with pytest.raises(ValueError, match="行数不一致"):
        validate_submission_zip(short_zip, {"expected_rows": 2})


def test_svd_cache_contract_and_negative_controls(tmp_path: Path) -> None:
    """P1-1 & P2-6: DerivedAssetStore ベースの SVD キャッシュ一致・無効化・改ざん拒否を検証する。"""
    from features import fit_input_transform

    rng = np.random.default_rng(123)
    x_all = sparse.csr_matrix(rng.random((40, 20), dtype=np.float32))
    y_all = sparse.csr_matrix(rng.random((40, 24), dtype=np.float32))
    idx_f0 = np.arange(0, 30, dtype=np.int64)
    idx_f1 = np.arange(10, 40, dtype=np.int64)
    cache_dir = tmp_path / "svd_cache"

    # 1. Cold / Warm cache とキャッシュなしの数値一致（入力 SVD）
    t_nocache = fit_input_transform(x_all[idx_f0], n_components=6, use_tfidf=True, seed=42)
    t_cold = fit_input_transform(
        x_all[idx_f0], n_components=6, use_tfidf=True, seed=42, cache_dir=cache_dir
    )
    t_warm = fit_input_transform(
        x_all[idx_f0], n_components=6, use_tfidf=True, seed=42, cache_dir=cache_dir
    )
    assert t_cold.cache_receipt is not None and t_cold.cache_receipt["cache_hit"] is False
    assert t_warm.cache_receipt is not None and t_warm.cache_receipt["cache_hit"] is True
    in_f0_dir = next(p for p in cache_dir.iterdir() if p.name.startswith("in_"))
    np.testing.assert_allclose(t_cold.transform(x_all), t_nocache.transform(x_all), atol=1e-6)
    np.testing.assert_allclose(t_warm.transform(x_all), t_nocache.transform(x_all), atol=1e-6)

    # 2. 学習 CSR の値変更で別キャッシュキーになり出力が変わる（古いキャッシュ誤利用防止）
    x_mod = x_all[idx_f0].copy().tolil()
    x_mod[0, 0] = 99.0
    t_mod = fit_input_transform(
        x_mod.tocsr(), n_components=6, use_tfidf=True, seed=42, cache_dir=cache_dir
    )
    assert t_mod.svd.components_ is not None and t_warm.svd.components_ is not None
    assert not np.allclose(t_mod.svd.components_, t_warm.svd.components_)

    # 3. n_iter 変更でキャッシュが無効化され別世代として生成される
    in_dirs_before = sorted(p.name for p in cache_dir.iterdir() if p.name.startswith("in_"))
    fit_input_transform(
        x_all[idx_f0], n_components=6, use_tfidf=True, seed=42, n_iter=3, cache_dir=cache_dir
    )
    in_dirs_after = sorted(p.name for p in cache_dir.iterdir() if p.name.startswith("in_"))
    assert len(in_dirs_after) == len(in_dirs_before) + 1

    # 4. ターゲット SVD: Cold/Warm とキャッシュなし一致＋検証ラベル変更に対する非依存性
    b_nocache = fit_target_svd(y_all, idx_f0, n_components=6, seed=42)
    b_cold = fit_target_svd(y_all, idx_f0, n_components=6, seed=42, cache_dir=cache_dir)
    b_warm = fit_target_svd(y_all, idx_f0, n_components=6, seed=42, cache_dir=cache_dir)
    assert b_cold.basis_hash == b_nocache.basis_hash == b_warm.basis_hash
    assert b_cold.train_indices_hash == b_warm.train_indices_hash
    assert b_cold.cache_receipt is not None and b_cold.cache_receipt["cache_hit"] is False
    assert b_warm.cache_receipt is not None and b_warm.cache_receipt["cache_hit"] is True

    y_val_mut = y_all.copy().tolil()
    y_val_mut[30:, :] = 77.0  # 検証行のみ書き換え
    b_val_mut = fit_target_svd(
        y_val_mut.tocsr(), idx_f0, n_components=6, seed=42, cache_dir=cache_dir
    )
    assert b_val_mut.basis_hash == b_nocache.basis_hash

    # 5. 異常対照: 同形状・有限な別 fold の基底でキャッシュ NPZ を置換すると fail-closed 拒否
    b_other_fold = fit_target_svd(y_all, idx_f1, n_components=6, seed=42)
    tgt_entries = [p for p in cache_dir.iterdir() if p.name.startswith("tgt_")]
    assert len(tgt_entries) == 1
    tgt_gen_files = next((tgt_entries[0] / "generations").iterdir()) / "files"
    orig_basis_bytes = (tgt_gen_files / "basis.npz").read_bytes()
    np.savez(
        tgt_gen_files / "basis.npz",
        components=b_other_fold.components,
        mean_vec=b_other_fold.mean_vec,
    )
    with pytest.raises(ValueError, match="ハッシュが不一致"):
        fit_target_svd(y_all, idx_f0, n_components=6, seed=42, cache_dir=cache_dir)
    (tgt_gen_files / "basis.npz").write_bytes(orig_basis_bytes)

    # 6. 異常対照: 入力 SVD キャッシュの emb を有限・同形状の別配列で置換すると fail-closed 拒否
    in_gen_files = next((in_f0_dir / "generations").iterdir()) / "files"
    with np.load(in_gen_files / "svd.npz") as z:
        orig_comp = z["components"].copy()
        orig_emb = z["emb"].copy()
    np.savez(in_gen_files / "svd.npz", components=orig_comp, emb=orig_emb + 1.0)
    with pytest.raises(ValueError, match="ハッシュが不一致"):
        fit_input_transform(
            x_all[idx_f0], n_components=6, use_tfidf=True, seed=42, cache_dir=cache_dir
        )

    # 7. 異常対照: provenance.json 欠落を fail-closed 拒否
    (tgt_gen_files / "provenance.json").unlink()
    with pytest.raises(ValueError, match=r"provenance\.json"):
        fit_target_svd(y_all, idx_f0, n_components=6, seed=42, cache_dir=cache_dir)


def test_cell_stats_dense_reference_and_csr_roundtrip(tmp_path: Path) -> None:
    """P2-6: compute_cell_stats の dense 参照一致・全ゼロ行耐性・CSR NPZ 形式復元一致を検証する。"""
    from features import compute_cell_stats

    dense = np.array(
        [
            [0.0, 2.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],  # 全ゼロ行
            [1.5, 3.5, 0.5, 0.0, 2.5],
        ],
        dtype=np.float32,
    )
    csr = sparse.csr_matrix(dense)
    got = compute_cell_stats(csr)
    assert np.all(np.isfinite(got))
    assert got.shape == (3, 5)

    expected = np.column_stack(
        [
            (dense != 0).mean(axis=1),
            np.log1p(np.maximum(dense.sum(axis=1), 0.0)),
            dense.mean(axis=1),
            dense.std(axis=1),
            dense.max(axis=1),
        ]
    ).astype(np.float32)
    np.testing.assert_allclose(got, expected, atol=1e-6)
    np.testing.assert_array_equal(got[1], np.zeros(5, dtype=np.float32))

    # 1D 配列 NPZ 形式（cache.py の CSR 保存規約）での保存・復元一致
    npz_path = tmp_path / "mat.npz"
    np.savez(
        npz_path,
        data=np.asarray(csr.data, dtype=np.float32),
        indices=np.asarray(csr.indices, dtype=np.int32),
        indptr=np.asarray(csr.indptr, dtype=np.int64),
        shape=np.asarray(csr.shape, dtype=np.int64),
    )
    with np.load(npz_path) as z:
        shape = (int(z["shape"][0]), int(z["shape"][1]))
        loaded = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
    assert loaded.shape == csr.shape
    np.testing.assert_array_equal(loaded.toarray(), dense)


def test_source_spec_tracks_common_kumite_dependencies(tmp_path: Path) -> None:
    """P1-2: SourceSpec が src/kumite 共通基盤を含み、変更時に監査が失敗することを検証する。"""
    from experiment import RECIPES, source_spec
    from inputs import DataManifest

    dummy_manifest = DataManifest(
        data_dir=ROOT,
        file_hashes={"dummy.csv": "0" * 64},
        data_hash="1" * 64,
    )
    spec = source_spec(RECIPES["E00"], dummy_manifest, root=ROOT)
    assert "src" in spec.import_roots
    assert any(f.endswith("src/kumite/quality_gates.py") for f in spec.files)
    assert any(f.endswith("src/kumite/contracts.py") for f in spec.files)
    # 実際のソースツリーで snapshot が通る（import 漏れなし）
    snap_before = spec.snapshot()
    assert "src/kumite/quality_gates.py" in snap_before

    # 合成リポジトリで共通基盤ファイルの変更が SourceSpec ハッシュ差として検出されることを確認
    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "kumite").mkdir(parents=True)
    (fake_repo / "comp" / "src").mkdir(parents=True)
    (fake_repo / "src" / "kumite" / "__init__.py").write_text("", encoding="utf-8")
    helper = fake_repo / "src" / "kumite" / "helper.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    (fake_repo / "comp" / "src" / "entry.py").write_text(
        "from kumite.helper import VALUE\n", encoding="utf-8"
    )
    fake_spec = SourceSpec(
        root=fake_repo,
        files=("src/kumite/__init__.py", "src/kumite/helper.py", "comp/src/entry.py"),
        settings={"seed": 42},
        import_roots=("src", "comp/src"),
    )
    snap1 = fake_spec.snapshot()
    helper.write_text("VALUE = 2\n", encoding="utf-8")
    snap2 = fake_spec.snapshot()
    assert snap1 != snap2

    # 共通基盤ファイルを SourceSpec.files から外すと verify_local_imports が拒否する
    incomplete_spec = SourceSpec(
        root=fake_repo,
        files=("comp/src/entry.py",),
        settings={"seed": 42},
        import_roots=("src", "comp/src"),
    )
    with pytest.raises(ValueError, match="未宣言のローカル import"):
        incomplete_spec.snapshot()


def test_attempt_selection_plan_and_audit_no_overwrite(tmp_path: Path) -> None:
    """attempt 付き再実行の SelectionPlan 生成と、既存監査証跡の上書き拒否を検証する。"""
    from experiment import receipt_file
    from verify_legacy_svd_cache import run_reverification

    plan_r2 = selection_plan("p4", attempt="r2")
    assert plan_r2.candidates == ("E00-r2", "E01-r2", "E02-r2", "E03-r2", "E04-r2", "E05-r2")
    assert plan_r2.configuration is not None and plan_r2.configuration["attempt"] == "r2"
    assert receipt_file("p4", attempt="r2").name == "selection-r2.json"
    assert receipt_file("p6", attempt="r2").name == "selection-p6-r2.json"

    # reserve_cv が attempt 付き候補 E00-r2 を受け入れ、既存計画 (E00) は汚さないことを確認
    comp_dir = tmp_path / "comp_attempt"
    comp_dir.mkdir()
    shutil.copy2(ROOT / "quality-gates.toml", comp_dir / "quality-gates.toml")
    (comp_dir / "dummy.py").write_text("X = 1\n", encoding="utf-8")
    spec = SourceSpec(
        root=comp_dir,
        files=("quality-gates.toml", "dummy.py"),
        settings={"recipe": "E00", "attempt": "r2"},
        execution=ExecutionContract(data_hash="1" * 64, training={"recipe": "E00"}),
    )
    with reserve_cv(RunStore(comp_dir), "E00-r2", spec, {}, plan_r2) as (reservation, _):
        assert reservation.run_id == "E00-r2"

    # 既存監査ファイルがある場合は FileExistsError で上書き拒否される
    existing = tmp_path / "svd_cache_reverification_v1.json"
    existing.write_text('{"keep": true}\n', encoding="utf-8")
    with pytest.raises(FileExistsError, match="上書きできません"):
        run_reverification(out_path=existing)
    assert existing.read_text(encoding="utf-8") == '{"keep": true}\n'
