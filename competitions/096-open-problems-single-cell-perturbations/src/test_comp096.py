"""#096 の正常対照および異常対照（targeted mutation）テスト。"""

from __future__ import annotations

import shutil
from pathlib import Path

import experiment
import numpy as np
import polars as pl
import pytest
import torch
from features import FeatureSpec, fit_feature_transform
from metric import mrrmse, row_rmse
from models import CommonConfig, FittedModel, MrrmseMlp, RecipeConfig, fit_model
from prepare import load_dataset, read_submission_matrix, write_submission
from split import (
    DIAGNOSTIC_SPLIT,
    MAIN_SPLIT,
    build_celltype_anchor_splits,
    build_splits,
    verify_no_target_pair_overlap,
)

from kumite.checks import check_label_independence
from kumite.contracts import CheckRecorder
from kumite.experiments import read_records
from kumite.provenance import array_sha256
from kumite.runs import RunStore

REAL_COMP_DIR = Path(__file__).resolve().parents[1]


def make_synthetic_comp(tmp_path: Path) -> Path:
    """公式と同じ非対称ブロック欠損構造を持つ軽量合成コンペ環境を構築する。"""
    comp_dir = tmp_path / "096-synth"
    data_dir = comp_dir / "data"
    src_dir = comp_dir / "src"
    data_dir.mkdir(parents=True)
    src_dir.mkdir(parents=True)

    # 本番の quality-gates.toml と全ソースをそのままコピー（自己参照テストを避ける）
    shutil.copy2(REAL_COMP_DIR / "quality-gates.toml", comp_dir / "quality-gates.toml")
    for rel in experiment.SOURCE_FILES:
        if rel.startswith("src/"):
            shutil.copy2(REAL_COMP_DIR / rel, comp_dir / rel)

    # テスト高速化のためエポック・次元のみ小さくした選定計画を配置
    plan_text = """\
version = 1
split_version = "celltype-anchor-v1"
metric = "mrrmse"
higher_is_better = false
score_basis = "pooled"
tolerance = 0.005
candidates = ["E00", "E01", "E02", "E03", "E04"]

[common]
seed = 42
n_folds = 4
ridge_alpha = 1.0
svd_components = 4
smiles_ngram_min = 2
smiles_ngram_max = 4
smiles_max_features = 64
mlp_hidden_dim = 16
mlp_dropout = 0.1
mlp_epochs = 12
mlp_batch_size = 16
mlp_lr = 1e-2
mlp_weight_decay = 1e-3
mrrmse_eps = 1e-8
full_refit_rule = "same_hyperparameters_on_all_train_rows"

[recipes.E00]
description = "Baseline"
model_family = "ridge"
exclude_control = false
use_svd_target = false
use_smiles_tfidf = false

[recipes.E01]
description = "Exclude control"
model_family = "ridge"
exclude_control = true
use_svd_target = false
use_smiles_tfidf = false

[recipes.E02]
description = "SVD target"
model_family = "ridge"
exclude_control = false
use_svd_target = true
use_smiles_tfidf = false

[recipes.E03]
description = "SMILES TF-IDF"
model_family = "ridge"
exclude_control = false
use_svd_target = false
use_smiles_tfidf = true

[recipes.E04]
description = "MLP MRRMSE"
model_family = "mlp_mrrmse"
exclude_control = false
use_svd_target = false
use_smiles_tfidf = false
"""
    (comp_dir / "selection.toml").write_text(plan_text, encoding="utf-8")

    rng = np.random.default_rng(42)
    train_only_cts = ["NK cells", "T cells CD4+", "T cells CD8+", "T regulatory cells"]
    test_cts = ["B cells", "Myeloid cells"]
    all_cts = [*train_only_cts, *test_cts]

    ctrl_compounds = ["CtrlA", "CtrlB"]
    anchor_non_ctrl = ["Anc1", "Anc2", "Anc3"]
    anchors = [*ctrl_compounds, *anchor_non_ctrl]
    non_anchors = [f"Drug{i}" for i in range(6)]
    all_compounds = [*anchors, *non_anchors]

    smiles_pool = {
        "CtrlA": "CC(=O)NC1=CC=C(C=C1)O",
        "CtrlB": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "Anc1": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        "Anc2": "CC1=CC=C(C=C1)C(=O)O",
        "Anc3": "C1=CC=C(C=C1)CN",
        "Drug0": "CC1=CC=C(C=C1)NC(=O)C",
        "Drug1": "CC1=CC=C(C=C1)NC(=O)CC",
        "Drug2": "C1=CC=C(C=C1)C(=O)NC",
        "Drug3": "C1=CC=C(C=C1)C(=O)NCC",
        "Drug4": "CCOC1=CC=C(C=C1)N",
        "Drug5": "CC(C)OC1=CC=C(C=C1)N",
    }
    n_genes = 16
    gene_names = [f"G{j:02d}" for j in range(n_genes)]

    ct_eff = {ct: rng.normal(0.0, 0.5, size=n_genes) for ct in all_cts}
    sm_eff = {sm: rng.normal(0.0, 0.8, size=n_genes) for sm in all_compounds}
    for sm in ctrl_compounds:
        sm_eff[sm] = rng.normal(0.0, 5.0, size=n_genes)

    rows_ct: list[str] = []
    rows_sm: list[str] = []
    rows_lincs: list[str] = []
    rows_smi: list[str] = []
    rows_ctrl: list[bool] = []
    rows_y: list[np.ndarray] = []

    for ct in all_cts:
        sms = anchors if ct in test_cts else all_compounds
        for sm in sms:
            rows_ct.append(ct)
            rows_sm.append(sm)
            rows_lincs.append(f"LINCS_{sm}")
            rows_smi.append(smiles_pool[sm])
            rows_ctrl.append(sm in ctrl_compounds)
            rows_y.append(ct_eff[ct] + sm_eff[sm] + rng.normal(0.0, 0.1, size=n_genes))

    y_mat = np.vstack(rows_y)
    de_dict: dict[str, object] = {
        "cell_type": rows_ct,
        "sm_name": rows_sm,
        "sm_lincs_id": rows_lincs,
        "SMILES": rows_smi,
        "control": rows_ctrl,
    }
    for j, gene in enumerate(gene_names):
        de_dict[gene] = y_mat[:, j]
    pl.DataFrame(de_dict).write_parquet(data_dir / "de_train.parquet")

    test_rows: list[tuple[int, str, str]] = []
    tid = 0
    for ct in test_cts:
        for sm in non_anchors:
            test_rows.append((tid, ct, sm))
            tid += 1
    pl.DataFrame(
        {
            "id": [r[0] for r in test_rows],
            "cell_type": [r[1] for r in test_rows],
            "sm_name": [r[2] for r in test_rows],
        }
    ).write_csv(data_dir / "id_map.csv")

    sub_dict: dict[str, object] = {"id": [r[0] for r in test_rows]}
    for gene in gene_names:
        sub_dict[gene] = [0.0] * len(test_rows)
    pl.DataFrame(sub_dict).write_csv(data_dir / "sample_submission.csv")
    return comp_dir


def test_metric_mrrmse_matches_manual() -> None:
    y_true = np.array([[1.0, 3.0], [2.0, 2.0]], dtype=np.float64)
    y_pred = np.array([[1.0, 1.0], [5.0, 6.0]], dtype=np.float64)
    r = row_rmse(y_true, y_pred)
    assert np.allclose(r, np.array([np.sqrt(2.0), np.sqrt(12.5)]))
    assert np.isclose(mrrmse(y_true, y_pred), float(np.mean(r)))


def test_end_to_end_v3_cv_selection_export_and_attempt_append(tmp_path: Path) -> None:
    """正常対照: 全レシピ CV 公開・選定・export（export_reload 込み）・--attempt r2 追記。"""
    comp_dir = make_synthetic_comp(tmp_path)

    for recipe in ("E00", "E01", "E02", "E03", "E04"):
        rec = experiment.run_cv_recipe(recipe, comp_dir=comp_dir)
        assert rec.run_id == recipe
        assert np.isfinite(rec.oof_score)
        assert len(rec.fold_scores) == 4

    # 診断分割（random-kfold-v1）の公開
    diag = experiment.run_cv_recipe("E00", comp_dir=comp_dir, split_name=DIAGNOSTIC_SPLIT)
    assert diag.run_id == "E00R"
    assert diag.split_version == DIAGNOSTIC_SPLIT

    # --attempt r2 で既存レコードを壊さずに追記再実行
    before_records = read_records(comp_dir / "experiments.jsonl")
    r2 = experiment.run_cv_recipe("E00", comp_dir=comp_dir, attempt="r2")
    after_records = read_records(comp_dir / "experiments.jsonl")
    assert r2.run_id == "E00-r2"
    assert len(after_records) == len(before_records) + 1
    assert after_records[0] == before_records[0]
    assert np.isclose(r2.oof_score, before_records[0].oof_score, atol=1e-12)

    # 選定と export（model.npz 再ロードパリティ含む semantic_reverified）
    receipt = comp_dir / "outputs" / "selection-p4.json"
    sel = experiment.run_selection(comp_dir=comp_dir, receipt_path=receipt)
    assert sel.winner in {"E00", "E01", "E02", "E03", "E04"}

    out_dir = experiment.run_export("F00", receipt, comp_dir=comp_dir)
    assert (out_dir / "model.npz").is_file()
    assert (out_dir / "model_meta.json").is_file()
    assert (out_dir / "submission.csv").is_file()

    # 入力改ざんが verify_cv_run で検出されること（異常対照）
    ds = load_dataset(comp_dir / "data")
    splits = build_splits(ds, MAIN_SPLIT)
    store = RunStore(comp_dir)
    corrupt_path = comp_dir / "outputs" / "runs" / "E00" / "oof.npy"
    arr = np.load(corrupt_path)
    arr[splits[0][1][0], 0] += 0.5
    np.save(corrupt_path, arr)
    with pytest.raises(ValueError):
        experiment.verify_cv_run(
            store,
            "E00",
            assess=experiment.make_assess_oof(ds, splits),
            artifact_contract=experiment.build_cv_contract(ds),
            require_level="semantic_reverified",
        )


def test_mlp_numpy_inference_matches_torch_eval_and_reload(tmp_path: Path) -> None:
    """正常対照: PyTorch MLP 推論と NumPy 保存/再ロード推論の一致を確認。"""
    comp_dir = make_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    common = CommonConfig(
        seed=7,
        n_folds=4,
        ridge_alpha=1.0,
        svd_components=4,
        smiles_ngram_min=2,
        smiles_ngram_max=4,
        smiles_max_features=64,
        mlp_hidden_dim=16,
        mlp_dropout=0.1,
        mlp_epochs=8,
        mlp_batch_size=16,
        mlp_lr=1e-2,
        mlp_weight_decay=1e-3,
        mrrmse_eps=1e-8,
        full_refit_rule="same",
    )
    recipe = RecipeConfig(name="E04", description="mlp", model_family="mlp_mrrmse")
    ft = fit_feature_transform(ds.cell_type, ds.sm_name, ds.smiles, FeatureSpec())
    x_tr = ft.transform(ds.cell_type, ds.sm_name, ds.smiles)
    model = fit_model(x_tr, ds.y, ft, recipe, common, seed=7)

    # PyTorch モジュールへ同重みを載せた eval() 出力と NumPy 順伝播を比較
    torch_net = MrrmseMlp(x_tr.shape[1], 16, ds.n_genes, 0.1).double()
    with torch.no_grad():
        torch_net.fc1.weight.copy_(torch.from_numpy(model.arrays["fc1_w"]))
        torch_net.fc1.bias.copy_(torch.from_numpy(model.arrays["fc1_b"]))
        torch_net.ln.weight.copy_(torch.from_numpy(model.arrays["ln_w"]))
        torch_net.ln.bias.copy_(torch.from_numpy(model.arrays["ln_b"]))
        torch_net.fc2.weight.copy_(torch.from_numpy(model.arrays["fc2_w"]))
        torch_net.fc2.bias.copy_(torch.from_numpy(model.arrays["fc2_b"]))
    torch_net.eval()

    x_te = ft.transform(ds.test_cell_type, ds.test_sm_name, ds.test_smiles)
    with torch.no_grad():
        torch_pred = torch_net(torch.from_numpy(x_te)).numpy()
    _, numpy_pred = model.predict_from_metadata(ds.test_cell_type, ds.test_sm_name, ds.test_smiles)
    assert np.allclose(torch_pred, numpy_pred, atol=1e-12, rtol=1e-12)

    npz_path = tmp_path / "model.npz"
    meta_path = tmp_path / "model_meta.json"
    model.save(npz_path, meta_path)
    reloaded = FittedModel.load(npz_path, meta_path)
    _, reloaded_pred = reloaded.predict_from_metadata(
        ds.test_cell_type, ds.test_sm_name, ds.test_smiles
    )
    assert np.array_equal(numpy_pred, reloaded_pred)


def test_targeted_mutation_rejects_split_leak(tmp_path: Path) -> None:
    """異常対照: 検証行を学習側へ混入させた壊れた分割は不変条件で確実に拒否される。"""
    comp_dir = make_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    splits, _ = build_celltype_anchor_splits(ds)
    tr0, va0 = splits[0]
    leaked_splits = [(np.append(tr0, va0[0]), va0), *splits[1:]]
    with pytest.raises(ValueError, match=r"混入|重複"):
        verify_no_target_pair_overlap(ds, leaked_splits)


def test_targeted_mutation_detects_label_leak_in_features(tmp_path: Path) -> None:
    """異常対照: 外側検証ラベルを混ぜたリーク特徴量は check_label_independence で確実に失敗する。"""
    comp_dir = make_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    splits, _ = build_celltype_anchor_splits(ds)
    val_mask = np.zeros(ds.n_train, dtype=bool)
    for _, va_idx in splits:
        val_mask[va_idx] = True
    y_flat = ds.y[:, 0].copy()
    y_perturbed = y_flat.copy()
    y_perturbed[val_mask] += 50.0

    def leaky_build(y_vec: np.ndarray) -> list[np.ndarray]:
        global_mean = float(np.mean(y_vec))
        return [np.full((len(va_idx), 1), global_mean, dtype=np.float64) for _, va_idx in splits]

    with pytest.raises(AssertionError, match="依存"):
        check_label_independence(leaky_build, y_flat, y_perturbed, atol=0.0)


def test_targeted_mutation_rejects_nan_pre_postprocess_even_if_caught() -> None:
    """異常対照: 生予測への NaN 混入は pre_postprocess で拒否され、例外を握りつぶしても永続失敗する。"""
    recorder = CheckRecorder()
    bad_raw = np.zeros((4, 8), dtype=np.float64)
    bad_raw[2, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"raw_preds": array_sha256(bad_raw)},
            check=lambda: experiment.check_finite_before_postprocess([bad_raw], expected_cols=8),
        )
    # 呼び出し側が例外を捕捉しても CheckRecorder の失敗記録が消えないこと
    assert len(recorder.failures) == 1
    with pytest.raises(ValueError):
        recorder.assert_clean()


def test_targeted_mutation_rejects_submission_column_swap_and_model_tamper(tmp_path: Path) -> None:
    """異常対照: 提出列順破壊とモデル改ざんによる export_reload パリティ破壊を確実に拒否する。"""
    comp_dir = make_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    ft = fit_feature_transform(ds.cell_type, ds.sm_name, ds.smiles, FeatureSpec())
    x_tr = ft.transform(ds.cell_type, ds.sm_name, ds.smiles)
    common = experiment.load_plan_bundle(comp_dir).common
    recipe = experiment.load_plan_bundle(comp_dir).recipes["E00"]
    model = fit_model(x_tr, ds.y, ft, recipe, common, seed=42)
    _, pred = model.predict_from_metadata(ds.test_cell_type, ds.test_sm_name, ds.test_smiles)

    # 1. 提出 CSV の遺伝子列順スワップを拒否
    swapped_genes = (ds.gene_names[1], ds.gene_names[0], *ds.gene_names[2:])
    bad_sub = tmp_path / "bad_sub.csv"
    write_submission(bad_sub, ds.test_id, swapped_genes, pred)
    with pytest.raises(ValueError, match="列順"):
        read_submission_matrix(bad_sub, ds.test_id, ds.gene_names)

    # 2. 保存モデルの重みを改ざんした場合 export_reload パリティ検証が確実に失敗
    good_sub = tmp_path / "good_sub.csv"
    write_submission(good_sub, ds.test_id, ds.gene_names, pred)
    npz_path = tmp_path / "model.npz"
    meta_path = tmp_path / "model_meta.json"
    model.save(npz_path, meta_path)

    with np.load(npz_path, allow_pickle=False) as loaded:
        tampered = {k: loaded[k].copy() for k in loaded.files}
    tampered["weights"] = tampered["weights"] + 1e-3
    np.savez(npz_path, **tampered)

    reloaded = FittedModel.load(npz_path, meta_path)
    _, reloaded_pred = reloaded.predict_from_metadata(
        ds.test_cell_type, ds.test_sm_name, ds.test_smiles
    )
    saved_pred = read_submission_matrix(good_sub, ds.test_id, ds.gene_names)
    recorder = CheckRecorder()
    with pytest.raises(ValueError):
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=reloaded_pred,
            right=saved_pred,
            left_label="reloaded_model",
            right_label="saved_submission",
            atol=1e-9,
            rtol=1e-9,
            subject_paths={
                "model.npz": npz_path,
                "model_meta.json": meta_path,
                "submission.csv": good_sub,
            },
        )


def test_targeted_mutation_rejects_non_integer_submission_ids(tmp_path: Path) -> None:
    """異常対照 (P3-1): 提出 CSV の id 列に小数が混入した場合、切り捨てず確実に拒否する。"""
    comp_dir = make_synthetic_comp(tmp_path)
    ds = load_dataset(comp_dir / "data")
    bad_sub = tmp_path / "float_id_sub.csv"
    data: dict[str, object] = {"id": [float(v) + 0.5 for v in ds.test_id.tolist()]}
    for gene in ds.gene_names:
        data[gene] = [0.0] * ds.n_test
    pl.DataFrame(data).write_csv(bad_sub)
    with pytest.raises(ValueError, match="整数型"):
        read_submission_matrix(bad_sub, ds.test_id, ds.gene_names)


def test_analyze_binds_data_hash_and_verify_does_not_overwrite(tmp_path: Path) -> None:
    """P2-2/P2-3: analyze.py が正本データハッシュを固定し、verify が上書きせず改ざんを拒否する。"""
    import analyze

    comp_dir = make_synthetic_comp(tmp_path)
    shutil.copy2(REAL_COMP_DIR / "src" / "analyze.py", comp_dir / "src" / "analyze.py")
    experiment.run_cv_recipe("E00", comp_dir=comp_dir)

    out_path = analyze.write_p7(comp_dir, repo_root=tmp_path, run_ids=("E00",))
    before_bytes = out_path.read_bytes()

    # verify_p7 は既存ファイルを書き換えずに成功する
    manifest = analyze.verify_p7(comp_dir, repo_root=tmp_path, out_path=out_path)
    assert out_path.read_bytes() == before_bytes
    assert "data_hash" in manifest.parameters
    assert "data_file_hashes" in manifest.parameters

    # 異常対照: 正本データ de_train.parquet を改ざんすると data_hash 不一致で確実に失敗
    de_path = comp_dir / "data" / "de_train.parquet"
    de_df = pl.read_parquet(de_path)
    first_gene = de_df.columns[5]
    tampered = de_df.with_columns((pl.col(first_gene) + 1.0).alias(first_gene))
    tampered.write_parquet(de_path)
    with pytest.raises(ValueError, match="data_hash"):
        analyze.verify_p7(comp_dir, repo_root=tmp_path, out_path=out_path)
