"""#096 P6 アブレーション（厳密な内側 fold OOF ターゲット統計量・複合損失）の正常・異常対照テスト。"""

from __future__ import annotations

import shutil
from pathlib import Path

import diag_e04d
import numpy as np
import p6_experiment
import pytest
from prepare import load_dataset
from split import build_celltype_anchor_splits
from test_comp096 import make_synthetic_comp

from kumite.checks import check_label_independence

REAL_COMP_DIR = Path(__file__).resolve().parents[1]


def _make_p6_synthetic_comp(tmp_path: Path) -> Path:
    comp_dir = make_synthetic_comp(tmp_path)
    shutil.copy2(REAL_COMP_DIR / "src" / "p6_experiment.py", comp_dir / "src" / "p6_experiment.py")
    p6_plan = """\
version = 1
split_version = "celltype-anchor-v1"
metric = "mrrmse"
higher_is_better = false
score_basis = "pooled"
tolerance = 0.005
candidates = ["P6A-r2", "P6B-r2", "P6AB-r2"]

[common]
seed = 42
n_folds = 4
inner_oof_folds = 4
te_svd_components = 4
mlp_hidden_dim = 16
mlp_dropout = 0.1
mlp_epochs = 10
mlp_batch_size = 16
mlp_lr = 1e-2
mlp_weight_decay = 1e-3
mrrmse_eps = 1e-8
logcosh_weight = 0.5
full_refit_rule = "same_hyperparameters_on_all_train_rows"

[recipes."P6A-r2"]
description = "P6A-r2"
use_target_stats = true
loss_mode = "mrrmse"

[recipes."P6B-r2"]
description = "P6B-r2"
use_target_stats = false
loss_mode = "mrrmse_logcosh"

[recipes."P6AB-r2"]
description = "P6AB-r2"
use_target_stats = true
loss_mode = "mrrmse_logcosh"
"""
    (comp_dir / "selection-p6-r2.toml").write_text(p6_plan, encoding="utf-8")
    return comp_dir


def test_p6_end_to_end_v3_cv_selection_and_export(tmp_path: Path) -> None:
    """正常対照: 厳密内側 OOF 版 P6A-r2 / P6B-r2 / P6AB-r2 の CV 公開・選定・export（export_reload 含む）。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    for recipe in ("P6A-r2", "P6B-r2", "P6AB-r2"):
        rec = p6_experiment.run_p6_cv_recipe(recipe, comp_dir=comp_dir)
        assert rec.run_id == recipe
        assert np.isfinite(rec.oof_score)
        assert "runtime_env" in rec.params

    receipt = comp_dir / "outputs" / "selection-p6-r2.json"
    sel = p6_experiment.run_p6_selection(comp_dir=comp_dir, receipt_path=receipt)
    assert sel.winner in {"P6A-r2", "P6B-r2", "P6AB-r2"}

    out_dir = p6_experiment.run_p6_export("F-P6-r2", receipt, comp_dir=comp_dir)
    assert (out_dir / "model.npz").is_file()
    assert (out_dir / "model_meta.json").is_file()
    assert (out_dir / "submission.csv").is_file()


def test_p6_strict_inner_oof_is_invariant_to_self_and_outer_labels(tmp_path: Path) -> None:
    """正常対照: 中心化・SVD・統計量・標準化を内側 fold で分離すると、自己ラベル改変で atol=0.0 不変。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    splits, _ = build_celltype_anchor_splits(ds)
    tr_idx, _ = splits[0]
    tr_ct = [ds.cell_type[int(i)] for i in tr_idx]
    tr_sm = [ds.sm_name[int(i)] for i in tr_idx]
    y_tr = ds.y[tr_idx].copy()

    # すべての内側検証ブロックについて、ブロック内のラベル改変がブロック自身の入力特徴量を 1 ビットも変えないこと
    inner_splits = p6_experiment.build_inner_oof_splits(len(tr_idx), n_folds=4, seed=42)
    for _, in_va in inner_splits:
        y_pert = y_tr.copy()
        y_pert[in_va] += 200.0

        def build_block(y_mat: np.ndarray, block: np.ndarray = in_va) -> list[np.ndarray]:
            _, oof_feat = p6_experiment.fit_target_stats_inner_oof(
                tr_ct, tr_sm, y_mat, n_components=4, inner_folds=4, seed=42
            )
            return [oof_feat[block]]

        check_label_independence(build_block, y_tr, y_pert, atol=0.0)


def test_p6_targeted_mutation_detects_global_centering_svd_self_leak(tmp_path: Path) -> None:
    """異常対照: 全学習行で先に中心化・SVD すると、グループ集計で自身を除外しても自己ラベル依存が検出される。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    splits, _ = build_celltype_anchor_splits(ds)
    tr_idx, _ = splits[0]
    tr_ct = [ds.cell_type[int(i)] for i in tr_idx]
    y_tr = ds.y[tr_idx].copy()
    y_pert = y_tr.copy()
    y_pert[0] += 100.0  # 学習行 0 自身のラベルだけを改変

    def leaky_global_svd_group_loo(y_mat: np.ndarray) -> list[np.ndarray]:
        yc = y_mat - np.mean(y_mat, axis=0)
        _, _, vt = np.linalg.svd(yc, full_matrices=False)
        z = yc @ vt[:4].T
        others = [j for j, c in enumerate(tr_ct) if c == tr_ct[0] and j != 0]
        return [np.mean(z[others], axis=0)]

    with pytest.raises(AssertionError, match="依存"):
        check_label_independence(leaky_global_svd_group_loo, y_tr, y_pert, atol=1e-6)


def test_p6_targeted_mutation_detects_full_row_outer_target_stats_leak(tmp_path: Path) -> None:
    """異常対照: 外側検証行を含む全行で統計量を fit すると check_label_independence が即座にリークを検出する。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    splits, _ = build_celltype_anchor_splits(ds)
    _, va0 = splits[0]
    y_base = ds.y.copy()
    y_perturbed = y_base.copy()
    y_perturbed[va0] += 50.0

    def leaky_full_fit(y_mat: np.ndarray) -> list[np.ndarray]:
        enc, _ = p6_experiment.fit_target_stats_inner_oof(
            ds.cell_type, ds.sm_name, y_mat, n_components=4, inner_folds=4, seed=42
        )
        return [
            enc.transform_eval(
                [ds.cell_type[int(i)] for i in va0],
                [ds.sm_name[int(i)] for i in va0],
            )
        ]

    with pytest.raises(AssertionError, match="依存"):
        check_label_independence(leaky_full_fit, y_base, y_perturbed, atol=0.0)


def test_e04d_diagnostic_runs_and_records_runtime_env(tmp_path: Path) -> None:
    """P2-1/P3-2: E04D 診断対照（MLP+MSE）が Quality Gate v3 と実行環境証跡込みで完走する。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    shutil.copy2(REAL_COMP_DIR / "src" / "diag_e04d.py", comp_dir / "src" / "diag_e04d.py")
    rec = diag_e04d.run_e04d_diagnostic(comp_dir=comp_dir)
    assert rec.run_id == "E04D"
    assert np.isfinite(rec.oof_score)
    assert "runtime_env" in rec.params
    assert "device" in rec.params["runtime_env"]
