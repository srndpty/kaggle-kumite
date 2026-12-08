"""#098 leash-BELKA の単体・統合テスト（正常対照 + 異常対照 + Quality Gate v3 E2E）。"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from analyze import weighted_ap_from_sorted
from experiment import (
    COMPETITION_DIR,
    run_cv_experiment,
    run_export,
    run_selection,
    select_stratified_parity_indices,
)
from features import label_independent_feature_fn
from metric import detailed_metrics, mean_average_precision, protein_average_precisions
from models import (
    assert_finite_logits,
    build_compact_graph_store,
    fit_predict_lgbm_fold,
    fit_predict_mpnn_fold,
    fit_predict_torch_array_fold,
    logits_to_probs,
)
from prepare import (
    CacheConfig,
    load_or_build_dataset,
    validate_submission_csv,
    verify_protein_mol_id_alignment,
    write_submission,
)
from sklearn.metrics import average_precision_score
from split import MAIN_SPLIT, build_splits, verify_nonshare_bb_disjoint

from kumite.checks import check_label_independence, shift_labels

# 合成ミニデータセット用の有効な RDKit SMILES 群
_BB1_POOL = [
    "CC(=O)N",
    "CCC(=O)N",
    "CCCC(=O)N",
    "CC(C)C(=O)N",
    "C1CCC1C(=O)N",
    "C1CCCC1C(=O)N",
    "COCC(=O)N",
    "CSCC(=O)N",
    "CF",
    "CCF",
]
_BB23_POOL = [
    "c1ccccc1N",
    "Cc1ccccc1N",
    "CCc1ccccc1N",
    "COc1ccccc1N",
    "Fc1ccccc1N",
    "Clc1ccccc1N",
    "Brc1ccccc1N",
    "c1ccncc1N",
    "c1ccoc1N",
    "c1ccsc1N",
]


def _make_mini_competition(tmp_path: Path) -> Path:
    """本番入口と同じディレクトリ構造を持つ合成ミニ BELKA コンペを作成する。"""
    comp_dir = tmp_path / "098-mini"
    (comp_dir / "data").mkdir(parents=True)
    (comp_dir / "src").mkdir(parents=True)

    # 本番ソースと quality-gates.toml をコピー（SourceSpec の import 監査を本番通りに動かす）
    shutil.copy2(COMPETITION_DIR / "quality-gates.toml", comp_dir / "quality-gates.toml")
    for name in (
        "experiment.py",
        "features.py",
        "metric.py",
        "models.py",
        "prepare.py",
        "split.py",
    ):
        shutil.copy2(COMPETITION_DIR / "src" / name, comp_dir / "src" / name)

    # 3-fold、BB1=6種, BB23=6種で全 6*6*6 = 216 分子の train.parquet を生成
    rng = np.random.default_rng(123)
    tr_bb1 = _BB1_POOL[:6]
    tr_bb23 = _BB23_POOL[:6]
    te_bb1_extra = _BB1_POOL[6:8]
    te_bb23_extra = _BB23_POOL[6:8]

    train_rows: list[dict[str, object]] = []
    row_id = 0
    for i, b1 in enumerate(tr_bb1):
        for j, b2 in enumerate(tr_bb23):
            for k, b3 in enumerate(tr_bb23):
                # 有効なトリアジン骨格 SMILES（炭素に置換基を結合）
                mol_smi = f"c1(N{'C' * (i + 1)})nc(N{'C' * (j + 1)})nc(N{'C' * (k + 1)}[Dy])n1"
                p0 = 1 if (i + j) % 5 == 0 else 0
                p1 = 1 if (j + k) % 6 == 0 else 0
                p2 = 1 if (i + k) % 4 == 0 else 0
                for pname, y in zip(("BRD4", "HSA", "sEH"), (p0, p1, p2), strict=True):
                    train_rows.append(
                        {
                            "id": row_id,
                            "buildingblock1_smiles": b1,
                            "buildingblock2_smiles": b2,
                            "buildingblock3_smiles": b3,
                            "molecule_smiles": mol_smi,
                            "protein_name": pname,
                            "binds": y,
                        }
                    )
                    row_id += 1
    pl.DataFrame(train_rows).write_parquet(comp_dir / "data" / "train.parquet")

    # テスト: share 6 分子 + non-share 4 分子 = 10 分子 × 3 タンパク質 = 30 行
    test_rows: list[dict[str, object]] = []
    te_id = row_id
    for m_i in range(10):
        if m_i < 6:
            b1 = tr_bb1[m_i % len(tr_bb1)]
            b2 = tr_bb23[m_i % len(tr_bb23)]
            b3 = tr_bb23[(m_i + 1) % len(tr_bb23)]
        else:
            b1 = te_bb1_extra[m_i % len(te_bb1_extra)]
            b2 = te_bb23_extra[m_i % len(te_bb23_extra)]
            b3 = te_bb23_extra[(m_i + 1) % len(te_bb23_extra)]
        mol_smi = f"c1(N{'C' * (m_i + 1)})nc(NC)nc(NC[Dy])n1"
        for pname in ("BRD4", "HSA", "sEH"):
            test_rows.append(
                {
                    "id": te_id,
                    "buildingblock1_smiles": b1,
                    "buildingblock2_smiles": b2,
                    "buildingblock3_smiles": b3,
                    "molecule_smiles": mol_smi,
                    "protein_name": pname,
                }
            )
            te_id += 1
    te_df = pl.DataFrame(test_rows)
    te_df.write_parquet(comp_dir / "data" / "test.parquet")
    te_df.select(["id"]).with_columns(pl.lit(0.5).alias("binds")).write_csv(
        comp_dir / "data" / "sample_submission.csv"
    )
    _ = rng

    # ミニ選定計画 selection.toml（3-fold, 小サンプル, E00 / E02 / E05）
    plan_toml = """
split_version = "bb-group-v1"
metric = "map_3protein"
higher_is_better = true
score_basis = "pooled"
tolerance = 0.001
candidates = ["E00", "E02", "E05"]

[common]
seed = 42
n_folds = 3
cache_name = "belka_mini_v1"
nonshare_per_fold = 4
share_per_fold = 8
train_pool_size = 30

[recipes.E00]
family = "lgbm"
feature_mode = "bb_ecfp4"
description = "Mini Baseline: BB ECFP4 + LightGBM"
[recipes.E00.params]
num_boost_round = 10
early_stopping_rounds = 5
learning_rate = 0.1
num_leaves = 7
min_child_samples = 3
n_jobs = 1

[recipes.E02]
family = "mlp"
feature_mode = "mol_ecfp4"
description = "Mini MLP: Mol ECFP4 + PyTorch MLP"
[recipes.E02.params]
in_dim = 1024
hidden_dim = 32
dropout = 0.0
epochs = 2
batch_size = 16
lr = 0.01
weight_decay = 0.0

[recipes.E05]
family = "blend"
feature_mode = "blend"
description = "Mini Blend: E00 + E02"
parents = ["E00", "E02"]
weights = [0.5, 0.5]
[recipes.E05.params]
space = "logit"
"""
    (comp_dir / "selection.toml").write_text(plan_toml.strip() + "\n", encoding="utf-8")
    return comp_dir


def test_metric_known_values_and_edges() -> None:
    y_true = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
            [1, 1, 0],
        ],
        dtype=np.uint8,
    )
    y_pred = np.array(
        [
            [0.9, 0.1, 0.2],
            [0.2, 0.8, 0.3],
            [0.1, 0.2, 0.4],
            [0.8, 0.9, 0.1],
        ],
        dtype=np.float64,
    )
    per = protein_average_precisions(y_true, y_pred)
    assert per["BRD4"] == pytest.approx(1.0)
    assert per["HSA"] == pytest.approx(1.0)
    # 陽性 0 件のタンパク質は 0.0
    assert per["sEH"] == pytest.approx(0.0)
    assert mean_average_precision(y_true, y_pred) == pytest.approx(2.0 / 3.0)

    is_ns = np.array([0, 0, 1, 1], dtype=np.uint8)
    det = detailed_metrics(y_true, y_pred, is_nonshare=is_ns)
    assert "share_map" in det and "nonshare_map" in det

    # 異常対照: NaN 混入は必ず拒否
    bad = y_pred.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        mean_average_precision(y_true, bad)


def test_pre_postprocess_rejects_non_finite() -> None:
    ok = np.array([[0.1, -0.2, 0.3], [1.5, -2.0, 0.0]], dtype=np.float64)
    probs = logits_to_probs(ok)
    assert probs.shape == (2, 3)
    assert float(probs.min()) > 0.0 and float(probs.max()) < 1.0

    # 異常対照: Inf 注入はクリップ前に検出・拒否される
    bad = ok.copy()
    bad[1, 2] = np.inf
    with pytest.raises(ValueError, match="非有限値"):
        assert_finite_logits(bad)


def test_split_and_cache_and_label_independence(tmp_path: Path) -> None:
    comp_dir = _make_mini_competition(tmp_path)
    cfg = CacheConfig(
        name="belka_mini_v1",
        nonshare_per_fold=4,
        share_per_fold=8,
        train_pool_size=30,
        n_folds=3,
        seed=42,
    )
    ds1 = load_or_build_dataset(comp_dir=comp_dir, cfg=cfg, allow_build=True, workers=1)
    assert ds1.cache_receipt["cache_hit"] is False
    # 2 回目はキャッシュヒット
    ds2 = load_or_build_dataset(comp_dir=comp_dir, cfg=cfg, allow_build=False, workers=1)
    assert ds2.cache_receipt["cache_hit"] is True
    assert ds1.data_hash == ds2.data_hash

    # 主分割の正常対照
    splits = build_splits(
        ds2.train_bb_idx,
        ds2.train_val_fold,
        ds2.train_is_nonshare,
        ds2.bb1_fold,
        ds2.bb23_fold,
        split_version=MAIN_SPLIT,
        n_folds=3,
        seed=42,
    )
    inv = verify_nonshare_bb_disjoint(
        splits=splits,
        bb_idx=ds2.train_bb_idx,
        is_nonshare=ds2.train_is_nonshare,
        mol_id=ds2.train_mol_id,
    )
    assert inv["total_nonshare_rows"] == 12

    # 異常対照（targeted mutation）: fold 0 の non-share 検証分子の BB2 を学習側 BB2 に書き換えて混入させる
    mutated_bb = ds2.train_bb_idx.copy()
    tr0, va0 = splits[0]
    ns_va0 = va0[ds2.train_is_nonshare[va0] == 1]
    mutated_bb[ns_va0[0], 1] = mutated_bb[tr0[0], 2]  # BB3 との対称リークを模擬
    with pytest.raises(ValueError, match="BB2/BB3"):
        verify_nonshare_bb_disjoint(
            splits=splits,
            bb_idx=mutated_bb,
            is_nonshare=ds2.train_is_nonshare,
        )

    # ラベル独立性: 全 4 表現で正常対照が通ること
    y_bin = ds2.train_y[:, 0].astype(np.int64)
    va_mask = np.zeros(y_bin.size, dtype=bool)
    va_mask[va0[:6]] = True
    y_perturbed = shift_labels(y_bin, va_mask, n_classes=2, seed=42)
    for mode in ("bb_ecfp4", "mol_ecfp4", "smiles_seq", "mol_graph"):
        fn = label_independent_feature_fn(ds2, mode)
        check_label_independence(
            lambda y_all, _fn=fn: _fn(tr0[:12], y_all[tr0[:12]], va0[:6]),
            y_bin,
            y_perturbed,
        )

    # 異常対照: 検証ラベルを特徴にリークさせる関数は拒否される
    def leaky_build(y_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return y_all[tr0[:12]].astype(np.float64)[:, None], np.full(
            (6, 1), float(np.mean(y_all[va0[:6]]))
        )

    with pytest.raises(AssertionError):
        check_label_independence(leaky_build, y_bin, y_perturbed)


def test_v3_end_to_end_cv_select_and_export(tmp_path: Path) -> None:
    comp_dir = _make_mini_competition(tmp_path)
    cfg = CacheConfig(
        name="belka_mini_v1",
        nonshare_per_fold=4,
        share_per_fold=8,
        train_pool_size=30,
        n_folds=3,
        seed=42,
    )
    ds = load_or_build_dataset(comp_dir=comp_dir, cfg=cfg, allow_build=True, workers=1)

    rec0 = run_cv_experiment("E00", comp_dir=comp_dir, allow_build_cache=False)
    rec2 = run_cv_experiment("E02", comp_dir=comp_dir, allow_build_cache=False)
    rec5 = run_cv_experiment("E05", comp_dir=comp_dir, allow_build_cache=False)
    assert rec0.run_id == "E00"
    assert rec2.run_id == "E02"
    assert rec5.run_id == "E05"

    receipt = comp_dir / "outputs" / "selection-mini.json"
    sel = run_selection(comp_dir=comp_dir, receipt_path=receipt)
    assert sel.winner in ("E00", "E02", "E05")

    export_dir = run_export("F-mini", receipt, comp_dir=comp_dir, parity_sample_size=10)
    assert (export_dir / "submission.csv").is_file()
    validate_submission_csv(export_dir / "submission.csv", ds)


def test_model_selection_independent_of_outer_val_labels() -> None:
    """P1-1 回帰テスト: fixed / inner_val モードでは外側検証ラベルを変えてもモデルと予測が不変。"""
    rng = np.random.default_rng(7)
    x_tr = rng.integers(0, 2, size=(60, 16)).astype(np.float32)
    y_tr = rng.integers(0, 2, size=(60, 3)).astype(np.uint8)
    y_tr[:3, :] = 1  # 全タンパク質に陽性を確保
    x_va = rng.integers(0, 2, size=(20, 16)).astype(np.float32)
    y_va_a = rng.integers(0, 2, size=(20, 3)).astype(np.uint8)
    y_va_b = (1 - y_va_a).astype(np.uint8)
    x_te = rng.integers(0, 2, size=(10, 16)).astype(np.float32)

    for mode in ("fixed", "inner_val"):
        lgb_params = {
            "checkpoint_mode": mode,
            "num_boost_round": 8,
            "early_stopping_rounds": 3,
            "num_leaves": 7,
            "min_child_samples": 2,
            "n_jobs": 1,
        }
        va_a, te_a, art_a = fit_predict_lgbm_fold(
            x_tr, y_tr, x_va, y_va_a, x_te, lgb_params, seed=42
        )
        va_b, te_b, art_b = fit_predict_lgbm_fold(
            x_tr, y_tr, x_va, y_va_b, x_te, lgb_params, seed=42
        )
        assert art_a["best_iters"] == art_b["best_iters"]
        np.testing.assert_allclose(va_a, va_b, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(te_a, te_b, rtol=0.0, atol=0.0)

        mlp_params = {
            "checkpoint_mode": mode,
            "in_dim": 16,
            "hidden_dim": 16,
            "dropout": 0.0,
            "epochs": 3,
            "batch_size": 16,
            "lr": 0.01,
            "weight_decay": 0.0,
        }
        va_a, te_a, art_a = fit_predict_torch_array_fold(
            "mlp", x_tr, y_tr, x_va, y_va_a, x_te, mlp_params, seed=42
        )
        va_b, te_b, art_b = fit_predict_torch_array_fold(
            "mlp", x_tr, y_tr, x_va, y_va_b, x_te, mlp_params, seed=42
        )
        assert art_a["best_epoch"] == art_b["best_epoch"]
        np.testing.assert_allclose(va_a, va_b, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(te_a, te_b, rtol=0.0, atol=1e-6)

    # MPNN (fixed) も外側検証ラベルに完全非依存
    from prepare import encode_smiles_array

    smis = [f"c1(N{'C' * ((i % 4) + 1)})nc(NC)nc(NC[Dy])n1" for i in range(40)]
    toks, lens = encode_smiles_array(smis, max_len=64)
    gstore = build_compact_graph_store(toks, lens, workers=1)
    tr_i = np.arange(0, 24, dtype=np.int64)
    va_i = np.arange(24, 34, dtype=np.int64)
    mpnn_params = {
        "checkpoint_mode": "fixed",
        "hidden_dim": 16,
        "num_layers": 2,
        "dropout": 0.0,
        "epochs": 2,
        "batch_size": 8,
        "lr": 0.01,
        "weight_decay": 0.0,
    }
    va_a, te_a, art_a = fit_predict_mpnn_fold(
        gstore, gstore, tr_i, y_tr[:24], va_i, y_va_a[:10], mpnn_params, seed=42
    )
    va_b, te_b, art_b = fit_predict_mpnn_fold(
        gstore, gstore, tr_i, y_tr[:24], va_i, y_va_b[:10], mpnn_params, seed=42
    )
    assert art_a["best_epoch"] == art_b["best_epoch"]
    np.testing.assert_allclose(va_a, va_b, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(te_a, te_b, rtol=0.0, atol=1e-6)


def test_protein_mol_id_alignment_rejects_reorder_dup_missing(tmp_path: Path) -> None:
    """P1-2 異常対照テスト: 3 タンパク質間の分子 ID 並び替え・重複・欠落を確実に拒否する。"""
    ok = np.array([0, 1, 2, 3], dtype=np.int64)
    verify_protein_mol_id_alignment(ok, ok.copy(), ok.copy(), expected_count=4)

    # 並び替え（HSA の mol_id が入れ替わり）
    with pytest.raises(ValueError, match="HSA"):
        verify_protein_mol_id_alignment(ok, np.array([0, 2, 1, 3], dtype=np.int64), ok, 4)

    # 重複（BRD4 に重複 ID）
    dup = np.array([0, 1, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="重複"):
        verify_protein_mol_id_alignment(dup, dup.copy(), dup.copy(), expected_count=4)

    # 欠落（sEH の件数不足）
    with pytest.raises(ValueError, match="分子数が一致しません"):
        verify_protein_mol_id_alignment(ok, ok, np.array([0, 1, 2], dtype=np.int64), 4)

    # 本番 Parquet 入口でも HSA の行順入れ替えが拒否されること
    comp_dir = _make_mini_competition(tmp_path)
    tr_df = pl.read_parquet(comp_dir / "data" / "train.parquet")
    hsa_rows = tr_df.filter(pl.col("id") % 3 == 1).reverse()
    other_rows = tr_df.filter(pl.col("id") % 3 != 1)
    pl.concat([other_rows, hsa_rows]).write_parquet(comp_dir / "data" / "train.parquet")
    cfg = CacheConfig(
        name="belka_bad_align",
        nonshare_per_fold=4,
        share_per_fold=8,
        train_pool_size=30,
        n_folds=3,
        seed=42,
    )
    with pytest.raises(ValueError, match="分子 ID 配列が一致しません"):
        load_or_build_dataset(comp_dir=comp_dir, cfg=cfg, allow_build=True, workers=1)


def test_weighted_ap_matches_sklearn_with_ties_and_edges() -> None:
    """P2-1 対照テスト: 同点・重み 0・陽性なし・定数予測で sklearn average_precision_score と厳密一致。"""
    cases = [
        # 反例ケース: 同点 0.5（陽性先・陰性先）
        (np.array([1, 0]), np.array([0.5, 0.5]), np.array([1.0, 1.0])),
        (np.array([0, 1]), np.array([0.5, 0.5]), np.array([1.0, 1.0])),
        # 複数同点グループ + 重み 0 混在
        (
            np.array([1, 0, 1, 0, 1, 0, 0, 1]),
            np.array([0.9, 0.9, 0.5, 0.5, 0.5, 0.2, 0.2, 0.1]),
            np.array([2.0, 0.0, 1.0, 3.0, 0.0, 1.0, 2.0, 1.0]),
        ),
        # 同点なし
        (
            np.array([1, 0, 1, 0, 1]),
            np.array([0.95, 0.72, 0.61, 0.33, 0.12]),
            np.array([1.0, 2.0, 3.0, 0.0, 1.0]),
        ),
        # 全予測一定
        (np.array([0, 1, 0, 1, 0]), np.full(5, 0.42), np.array([1.0, 2.0, 1.0, 1.0, 3.0])),
        # 陽性なし
        (np.array([0, 0, 0, 0]), np.array([0.8, 0.5, 0.5, 0.1]), np.array([1.0, 2.0, 1.0, 1.0])),
    ]
    for y, s, w in cases:
        order = np.argsort(-s, kind="mergesort")
        got = weighted_ap_from_sorted(y[order].astype(np.float64), s[order], w[order])
        if np.sum(y * w) == 0.0:
            assert got == pytest.approx(0.0, abs=1e-12)
        else:
            expected = float(average_precision_score(y, s, sample_weight=w))
            assert got == pytest.approx(expected, abs=1e-12)


def test_stratified_parity_and_submission_full_row_check(tmp_path: Path) -> None:
    """P2-5 テスト: 層化パリティ選択の網羅性と提出 CSV 全行展開一致検証の正常/異常対照。"""
    comp_dir = _make_mini_competition(tmp_path)
    cfg = CacheConfig(
        name="belka_mini_v1",
        nonshare_per_fold=4,
        share_per_fold=8,
        train_pool_size=30,
        n_folds=3,
        seed=42,
    )
    ds = load_or_build_dataset(comp_dir=comp_dir, cfg=cfg, allow_build=True, workers=1)
    idx = select_stratified_parity_indices(ds, sample_size=6, seed=42)
    assert idx.size == 6
    assert 0 in idx and (ds.test_bb_idx.shape[0] - 1) in idx
    assert np.any(ds.test_is_share[idx] == 1) and np.any(ds.test_is_share[idx] == 0)

    preds = np.linspace(0.05, 0.95, ds.test_bb_idx.shape[0] * 3, dtype=np.float64).reshape(-1, 3)
    sub_path = tmp_path / "sub.csv"
    write_submission(sub_path, preds, ds)
    validate_submission_csv(sub_path, ds, expected_test_mol_preds=preds)

    # 異常対照: 1 行だけ予測をずらすと拒否される
    tampered = preds.copy()
    tampered[-1, 2] = 0.01
    with pytest.raises(ValueError, match="展開結果と不一致"):
        validate_submission_csv(sub_path, ds, expected_test_mol_preds=tampered)


def test_diagnostic_random_split_cannot_pass_bb_disjoint_gate(tmp_path: Path) -> None:
    """異常対照: random-mol-v1 は実行分割そのものが BB 非重複を満たさないため、主 CV ゲートを PASS できない。"""
    comp_dir = _make_mini_competition(tmp_path)
    cfg = CacheConfig(
        name="belka_mini_v1",
        nonshare_per_fold=4,
        share_per_fold=8,
        train_pool_size=30,
        n_folds=3,
        seed=42,
    )
    _ = load_or_build_dataset(comp_dir=comp_dir, cfg=cfg, allow_build=True, workers=1)
    with pytest.raises(ValueError, match="重複しています"):
        run_cv_experiment(
            "E00",
            comp_dir=comp_dir,
            attempt="rand",
            split_override="random-mol-v1",
            allow_build_cache=False,
        )
