"""#096 P6 アブレーション（fold-local LOO ターゲット統計量・複合損失）の正常・異常対照テスト。"""

from __future__ import annotations

import shutil
from pathlib import Path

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
candidates = ["P6A", "P6B", "P6AB"]

[common]
seed = 42
n_folds = 4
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

[recipes.P6A]
description = "P6A"
use_target_stats = true
loss_mode = "mrrmse"

[recipes.P6B]
description = "P6B"
use_target_stats = false
loss_mode = "mrrmse_logcosh"

[recipes.P6AB]
description = "P6AB"
use_target_stats = true
loss_mode = "mrrmse_logcosh"
"""
    (comp_dir / "selection-p6.toml").write_text(p6_plan, encoding="utf-8")
    return comp_dir


def test_p6_end_to_end_v3_cv_selection_and_export(tmp_path: Path) -> None:
    """正常対照: P6A / P6B / P6AB の CV 公開・選定・export（export_reload 含む）。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    for recipe in ("P6A", "P6B", "P6AB"):
        rec = p6_experiment.run_p6_cv_recipe(recipe, comp_dir=comp_dir)
        assert rec.run_id == recipe
        assert np.isfinite(rec.oof_score)

    receipt = comp_dir / "outputs" / "selection-p6.json"
    sel = p6_experiment.run_p6_selection(comp_dir=comp_dir, receipt_path=receipt)
    assert sel.winner in {"P6A", "P6B", "P6AB"}

    out_dir = p6_experiment.run_p6_export("F-P6", receipt, comp_dir=comp_dir)
    assert (out_dir / "model.npz").is_file()
    assert (out_dir / "model_meta.json").is_file()
    assert (out_dir / "submission.csv").is_file()


def test_p6_targeted_mutation_detects_full_row_target_stats_leak(tmp_path: Path) -> None:
    """異常対照: 全行でターゲット統計量を先に作ると check_label_independence が即座にリークを検出する。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    splits, _ = build_celltype_anchor_splits(ds)
    val_mask = np.zeros(ds.n_train, dtype=bool)
    for _, va_idx in splits:
        val_mask[va_idx] = True
    y_base = ds.y.copy()
    y_perturbed = y_base.copy()
    y_perturbed[val_mask] += 50.0

    def leaky_full_fit(y_mat: np.ndarray) -> list[np.ndarray]:
        enc, _ = p6_experiment.fit_target_stats_loo(ds.cell_type, ds.sm_name, y_mat, n_components=4)
        return [
            enc.transform_eval(
                [ds.cell_type[int(i)] for i in va_idx],
                [ds.sm_name[int(i)] for i in va_idx],
            )
            for _, va_idx in splits
        ]

    with pytest.raises(AssertionError, match="依存"):
        check_label_independence(leaky_full_fit, y_base, y_perturbed, atol=0.0)


def test_p6_documents_in_fold_self_label_indirect_dependency(tmp_path: Path) -> None:
    """P1-1 保証範囲の明示: 外側検証ラベルからは独立だが、学習行自身のラベルは SVD/標準化経由で間接影響する。"""
    comp_dir = _make_p6_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    splits, _ = build_celltype_anchor_splits(ds)
    tr_idx, _ = splits[0]
    tr_ct = [ds.cell_type[int(i)] for i in tr_idx]
    tr_sm = [ds.sm_name[int(i)] for i in tr_idx]

    y_tr_a = ds.y[tr_idx].copy()
    y_tr_b = y_tr_a.copy()
    y_tr_b[0] += 50.0  # 学習行 0 自身のターゲットだけを変更

    _, feat_a = p6_experiment.fit_target_stats_loo(tr_ct, tr_sm, y_tr_a, n_components=4)
    _, feat_b = p6_experiment.fit_target_stats_loo(tr_ct, tr_sm, y_tr_b, n_components=4)
    # 学習 fold 全体の中心化・SVD・標準化を通じた間接依存が存在することを明示確認する
    assert not np.allclose(feat_a[0], feat_b[0], atol=1e-6)


def test_e04d_diagnostic_runs_and_records_runtime_env(tmp_path: Path) -> None:
    """P2-1/P3-2: E04D 診断対照（MLP+MSE）が Quality Gate v3 と実行環境証跡込みで完走する。"""
    import diag_e04d

    comp_dir = _make_p6_synthetic_comp(tmp_path)
    shutil.copy2(REAL_COMP_DIR / "src" / "diag_e04d.py", comp_dir / "src" / "diag_e04d.py")
    rec = diag_e04d.run_e04d_diagnostic(comp_dir=comp_dir)
    assert rec.run_id == "E04D"
    assert np.isfinite(rec.oof_score)
    assert "runtime_env" in rec.params
    assert "device" in rec.params["runtime_env"]
