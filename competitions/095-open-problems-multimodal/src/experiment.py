"""#095 の CV 実行・OOF 再採点・モデル選定・Temporal 診断・監査の入口。

使い方:
    uv run python experiment.py cv --recipe E00 [--attempt r1] [--phase p3|p4]
    uv run python experiment.py temporal --recipe E00 [--out outputs/diagnostics/temporal_E00.json]
    uv run python experiment.py select [--phase p3|p4]
    uv run python experiment.py verify --run-id E00
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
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
    CACHE_DIR,
    EvalIndexSpec,
    load_cache,
    verify_eval_index_structure,
)
from features import (
    compute_basis_hash,
    fit_input_transform,
    fit_target_svd,
    select_cite_direct_columns,
)
from folds import (
    MULTI_EVAL_GENES_PER_CELL,
    MULTI_EVAL_MASK_SEED,
    N_FOLDS,
    SPLIT_VERSION,
    TEMPORAL_SPLIT_VERSION,
    check_donor_group_disjoint,
    combined_split_hash,
    make_donor_splits,
    make_multi_eval_mask,
    make_temporal_split,
)
from inputs import (
    DATA,
    DATA_VERSION,
    ROOT,
    W_CITE,
    W_MULTI,
    DataManifest,
    audit_input,
    sparse_shape,
)
from metric import (
    METRIC_NAME,
    ModalityScores,
    aggregate_modality_scores,
    check_low_rank_pre_postprocess,
    row_pearson_dense,
    row_pearson_low_rank,
    row_pearson_low_rank_masked,
    row_zscore,
    validate_finite_matrix,
)
from models import MLPConfig, fit_mlp, fit_ridge, predict_mlp, predict_ridge
from scipy import sparse

from kumite.contracts import ArtifactContract, CheckRecorder
from kumite.crossfit import split_roles
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, code_version
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    audit_cv_run,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

REPO = ROOT.parents[1]
SEED = 42
COMPETITION_ID = "095-open-problems-multimodal"
PLANS = {
    "p3": ("selection-p3.toml", "selection-p3.json"),
    "p4": ("selection.toml", "selection.json"),
    "p6": ("selection-p6.toml", "selection-p6.json"),
}
SOURCES = (
    "quality-gates.toml",
    "src/artifacts.py",
    "src/cache.py",
    "src/experiment.py",
    "src/features.py",
    "src/folds.py",
    "src/inputs.py",
    "src/metric.py",
    "src/models.py",
)


@dataclass(frozen=True)
class Recipe:
    name: str
    model_family: str  # "ridge" | "mlp" | "blend"
    cite_svd_k: int = 128
    multi_svd_k: int = 128
    multi_target_k: int = 128
    use_tfidf: bool = False
    cite_direct_features: bool = False
    cite_top_var_k: int = 128
    add_cell_stats: bool = False
    ridge_alpha_cite: float = 100.0
    ridge_alpha_multi: float = 1000.0
    mlp_loss: str = "mse"  # "mse" | "corr"（CITE-seq のみ適用、Multiome は低ランク空間 MSE）
    mlp_epochs: int = 12
    mlp_hidden: int = 512
    parent_runs: tuple[str, ...] = ()
    blend_weights: tuple[float, ...] = ()
    hypothesis: str = ""
    changed_one_thing: str = ""


RECIPES: dict[str, Recipe] = {
    "E00": Recipe(
        name="E00",
        model_family="ridge",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=False,
        cite_direct_features=False,
        hypothesis="入力 TruncatedSVD(128) + Ridge 回帰を CITE-seq / Multiome の基準線として固定する",
        changed_one_thing="Baseline",
    ),
    "E01": Recipe(
        name="E01",
        model_family="ridge",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=False,
        hypothesis="スパース入力に TF-IDF (sublinear_tf=False) をかけてから TruncatedSVD すると統合 CV が改善する",
        changed_one_thing="入力前処理に TF-IDF 正規化 (sublinear_tf=False) を追加",
    ),
    "E02": Recipe(
        name="E02",
        model_family="ridge",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=True,
        hypothesis="CITE-seq の直接対応遺伝子＋高分散遺伝子を SVD 特徴へ結合すると CITE-seq CV が改善する",
        changed_one_thing="CITE-seq に直接対応遺伝子＋高分散遺伝子特徴を追加",
    ),
    "E03": Recipe(
        name="E03",
        model_family="mlp",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=True,
        mlp_loss="mse",
        mlp_epochs=12,
        mlp_hidden=512,
        hypothesis="同じ MSE 損失のまま線形 Ridge (E02) から非線形 ResidualMLP へ変更すると統合 CV が改善する",
        changed_one_thing="モデル構造を Ridge から ResidualMLP (MSE 損失) へ変更",
    ),
    "E04": Recipe(
        name="E04",
        model_family="mlp",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=True,
        mlp_loss="corr",
        mlp_epochs=12,
        mlp_hidden=512,
        hypothesis="CITE-seq の ResidualMLP 損失を MSE (E03) から行単位 Correlation Loss へ変更すると CITE-seq CV が改善する",
        changed_one_thing="CITE-seq の損失関数を MSE から行単位 Correlation Loss へ変更",
    ),
    "E05": Recipe(
        name="E05",
        model_family="blend",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=True,
        parent_runs=("E02", "E04"),
        blend_weights=(0.5, 0.5),
        hypothesis="Ridge (E02) と ResidualMLP (E04) を学習前固定の等重み (0.5:0.5) でブレンドすると単体モデルを上回る",
        changed_one_thing="E02 と E04 の学習前固定等重みブレンド（リーク遮断のため重みは固定）",
    ),
    "S00": Recipe(
        name="S00",
        model_family="mlp",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=True,
        mlp_loss="mse",
        mlp_epochs=12,
        mlp_hidden=512,
        hypothesis="P4 勝者 (E03) と同一設定の P6 対照ランとして再現性と基準を固定する",
        changed_one_thing="P4 勝者 E03 の P6 対照（変更なし）",
    ),
    "S01": Recipe(
        name="S01",
        model_family="mlp",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=True,
        add_cell_stats=True,
        mlp_loss="mse",
        mlp_epochs=12,
        mlp_hidden=512,
        hypothesis="上位解法（1位・4位・7位）の着眼点である細胞レベル行統計量 5 特徴を追加するとバッチシフト耐性が上がり S00 より改善する",
        changed_one_thing="CITE/Multiome 双方に細胞レベル行統計量 5 特徴を追加（S00 対照）",
    ),
    "S02": Recipe(
        name="S02",
        model_family="blend",
        cite_svd_k=128,
        multi_svd_k=128,
        multi_target_k=128,
        use_tfidf=True,
        cite_direct_features=True,
        parent_runs=("S00", "S01"),
        blend_weights=(0.5, 0.5),
        hypothesis="上位解法（2位・3位）の着眼点に基づき、同精度の異特徴量 NN（S00 + S01）を固定等重みブレンドすると単体を上回る",
        changed_one_thing="同精度の S00 と S01 の固定等重みブレンド",
    ),
}


def selection_plan(
    phase: str = "p4", *, root: Path = ROOT, attempt: str | None = None
) -> SelectionPlan:
    plan_file, _ = PLANS[phase]
    raw = tomllib.loads((root / plan_file).read_text(encoding="utf-8"))
    base_candidates = tuple(str(c) for c in raw["candidates"])
    candidates = tuple(f"{c}-{attempt}" for c in base_candidates) if attempt else base_candidates
    config: dict[str, object] = {
        "metric": METRIC_NAME,
        "split_version": SPLIT_VERSION,
        "temporal_diagnostic": TEMPORAL_SPLIT_VERSION,
        "multi_eval_genes_per_cell": MULTI_EVAL_GENES_PER_CELL,
        "multi_eval_mask_seed": MULTI_EVAL_MASK_SEED,
        "seed": SEED,
        "w_cite": W_CITE,
        "w_multi": W_MULTI,
    }
    if attempt:
        config["attempt"] = attempt
    return SelectionPlan(
        candidates=candidates,
        tolerance=float(raw["tolerance"]),
        configuration=config,
    )


def receipt_file(phase: str = "p4", *, root: Path = ROOT, attempt: str | None = None) -> Path:
    base = root / PLANS[phase][1]
    if attempt:
        return base.with_name(f"{base.stem}-{attempt}{base.suffix}")
    return base


def source_spec(recipe: Recipe, manifest: DataManifest, *, root: Path = ROOT) -> SourceSpec:
    rel_prefix = root.relative_to(REPO).as_posix()
    kumite_files = tuple(
        sorted(p.relative_to(REPO).as_posix() for p in (REPO / "src/kumite").glob("*.py"))
    )
    files = tuple(sorted([*(f"{rel_prefix}/{rel}" for rel in SOURCES), *kumite_files]))
    settings: dict[str, object] = {
        "recipe": asdict(recipe),
        "seed": SEED,
        "split_version": SPLIT_VERSION,
        "multi_eval_genes_per_cell": MULTI_EVAL_GENES_PER_CELL,
        "multi_eval_mask_seed": MULTI_EVAL_MASK_SEED,
        "w_cite": W_CITE,
        "w_multi": W_MULTI,
    }
    execution = ExecutionContract(
        data_hash=manifest.data_hash,
        training={
            "recipe": recipe.name,
            "model_family": recipe.model_family,
            "seed": SEED,
            "split_version": SPLIT_VERSION,
            "params": asdict(recipe),
        },
    )
    return SourceSpec(
        root=REPO,
        files=files,
        settings=settings,
        import_roots=("src", f"{rel_prefix}/src"),
        execution=execution,
    )


def verify_eval_index_invariant(
    eval_index: Mapping[str, np.ndarray],
    spec: EvalIndexSpec,
    *,
    alignment_evidence: Mapping[str, object],
    expected_eval_csv_sha256: str,
    expected_eval_index_sha256: str,
) -> dict[str, object]:
    """評価インデックスの構造検査と、DerivedAsset 構築時に封印した元 CSV 全件照合証跡を fail-closed 照合する（P1-1）。"""
    summary = verify_eval_index_structure(eval_index, spec)

    if alignment_evidence.get("status") != "passed":
        raise ValueError("eval_alignment_evidence.json の status が passed ではありません")
    if alignment_evidence.get("eval_csv_sha256") != expected_eval_csv_sha256:
        raise ValueError("eval_alignment_evidence.json の元 CSV ハッシュが一致しません")
    if alignment_evidence.get("eval_index_sha256") != expected_eval_index_sha256:
        raise ValueError("eval_alignment_evidence.json の eval_index.npz ハッシュが一致しません")
    verified_rows = alignment_evidence.get("verified_csv_rows")
    if not isinstance(verified_rows, int) or verified_rows != spec.n_eval_rows:
        raise ValueError(
            f"元 CSV の全件照合行数が不足しています: {verified_rows} != {spec.n_eval_rows}"
        )
    if alignment_evidence.get("n_multi_genes_per_cell") != spec.n_multi_genes_per_cell:
        raise ValueError("eval_alignment_evidence.json の細胞別評価遺伝子数が一致しません")

    return {
        **summary,
        "verified_csv_rows": int(verified_rows),
        "eval_csv_sha256": expected_eval_csv_sha256,
        "eval_index_sha256": expected_eval_index_sha256,
    }


def verify_target_basis_hashes(
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    components: np.ndarray,
    means: np.ndarray,
    train_indices_hashes: np.ndarray,
    basis_hashes: np.ndarray,
) -> dict[str, object]:
    """全 fold のターゲット基底が外側学習行インデックスハッシュおよび基底ハッシュと一致することを検証する。"""
    expected_idx_hashes = [array_sha256(np.asarray(tr, dtype=np.int64)) for tr, _ in multi_splits]
    actual_idx_hashes = [str(v) for v in train_indices_hashes.tolist()]
    if actual_idx_hashes != expected_idx_hashes:
        raise ValueError("Multiome ターゲット SVD が外側学習行のみで fit されていません")
    actual_basis_hashes = [str(v) for v in basis_hashes.tolist()]
    expected_basis_hashes = [
        compute_basis_hash(components[f], means[f]) for f in range(len(multi_splits))
    ]
    if actual_basis_hashes != expected_basis_hashes:
        raise ValueError("Multiome ターゲット基底ハッシュが実配列と一致しません")
    return {"n_folds": len(multi_splits)}


def make_assessor(
    *,
    cite_y: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_y: sparse.csr_matrix,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_eval_mask: np.ndarray,
    expected_data_hash: str,
    expected_split_hash: str,
    w_cite: float = W_CITE,
    w_multi: float = W_MULTI,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    """保存済み OOF 成果物から、固定 3,512 遺伝子マスク付きで独立に再採点する。"""

    def assess(
        get_path: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if record.data_hash != expected_data_hash:
            raise ValueError(f"data_hash 不一致: {record.data_hash} != {expected_data_hash}")
        if record.split_hash != expected_split_hash:
            raise ValueError(f"split_hash 不一致: {record.split_hash} != {expected_split_hash}")

        cite_oof = np.load(get_path(CITE_OOF))
        multi_oof_z = np.load(get_path(MULTI_OOF_Z))
        with np.load(get_path(MULTI_BASIS)) as b:
            components = b["components"]
            means = b["means"]
            train_hashes = b["train_indices_hashes"]
            basis_hashes = b["basis_hashes"]

        verify_target_basis_hashes(multi_splits, components, means, train_hashes, basis_hashes)

        cite_corrs = row_pearson_dense(cite_y, cite_oof)
        n_multi_rows, _ = sparse_shape(multi_y)
        multi_corrs = np.empty(n_multi_rows, dtype=np.float64)
        for fold, (_, val_idx) in enumerate(multi_splits):
            multi_corrs[val_idx] = row_pearson_low_rank_masked(
                multi_y[val_idx],
                multi_oof_z[val_idx],
                components[fold],
                means[fold],
                multi_eval_mask[val_idx],
            )
        scores = aggregate_modality_scores(
            cite_corrs, cite_splits, multi_corrs, multi_splits, w_cite=w_cite, w_multi=w_multi
        )
        return scores.combined_folds, scores.combined_oof

    return assess


@dataclass(frozen=True)
class CVOutputs:
    cite_raw: np.ndarray
    cite_oof: np.ndarray
    cite_test: np.ndarray
    cite_test_folds_raw: np.ndarray
    multi_oof_z: np.ndarray
    multi_test_z: np.ndarray
    multi_components: np.ndarray
    multi_means: np.ndarray
    target_train_hashes: list[str]
    target_basis_hashes: list[str]
    scores: ModalityScores


def finalize_cite_test_from_folds(cite_test_folds_raw: np.ndarray) -> np.ndarray:
    """fold 別生予測（または fold 内ブレンド後予測）を各 fold 行標準化してから fold 平均・再標準化する。"""
    n_folds = int(cite_test_folds_raw.shape[0])
    acc = np.zeros(cite_test_folds_raw.shape[1:], dtype=np.float64)
    for fold in range(n_folds):
        acc += row_zscore(cite_test_folds_raw[fold]) / n_folds
    return row_zscore(acc).astype(np.float32)


def run_cv_core(
    recipe: Recipe,
    *,
    cite_train_x: sparse.csr_matrix,
    cite_train_y: np.ndarray,
    cite_test_x: sparse.csr_matrix,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    cite_feature_names: tuple[str, ...],
    cite_target_names: tuple[str, ...],
    multi_train_x: sparse.csr_matrix,
    multi_train_y: sparse.csr_matrix,
    multi_test_x: sparse.csr_matrix,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_eval_mask: np.ndarray,
    seed: int = SEED,
    w_cite: float = W_CITE,
    w_multi: float = W_MULTI,
    device: str | None = None,
    compute_full_multi_aux: bool = True,
    svd_cache_dir: Path | None = None,
    cache_recorder: CheckRecorder | None = None,
) -> CVOutputs:
    """単一レシピ（ridge または mlp）の CV 学習・OOF/Test 予測を実行する。"""
    n_folds = len(cite_splits)
    n_cite_tr, n_cite_t = cite_train_y.shape
    n_cite_te, _ = sparse_shape(cite_test_x)
    n_multi_tr, n_multi_t = sparse_shape(multi_train_y)
    n_multi_te, _ = sparse_shape(multi_test_x)
    actual_multi_k = min(recipe.multi_target_k, max(1, min(n_multi_tr, n_multi_t) - 1))

    cite_raw = np.full((n_cite_tr, n_cite_t), np.nan, dtype=np.float32)
    cite_oof = np.full((n_cite_tr, n_cite_t), np.nan, dtype=np.float32)
    cite_test_folds_raw = np.empty((n_folds, n_cite_te, n_cite_t), dtype=np.float32)

    multi_oof_z = np.full((n_multi_tr, actual_multi_k), np.nan, dtype=np.float32)
    multi_test_z = np.empty((n_folds, n_multi_te, actual_multi_k), dtype=np.float32)
    multi_components = np.empty((n_folds, actual_multi_k, n_multi_t), dtype=np.float32)
    multi_means = np.empty((n_folds, n_multi_t), dtype=np.float32)
    target_train_hashes: list[str] = []
    target_basis_hashes: list[str] = []

    mlp_cfg = MLPConfig(
        hidden_dim=recipe.mlp_hidden,
        epochs=recipe.mlp_epochs,
        loss=recipe.mlp_loss,
    )

    for fold in range(n_folds):
        c_tr, c_va = cite_splits[fold]
        direct_cols = (
            select_cite_direct_columns(
                cite_train_x[c_tr],
                cite_feature_names,
                cite_target_names,
                top_var_k=recipe.cite_top_var_k,
            )
            if recipe.cite_direct_features
            else None
        )
        c_tf = fit_input_transform(
            cite_train_x[c_tr],
            n_components=recipe.cite_svd_k,
            use_tfidf=recipe.use_tfidf,
            seed=seed + fold,
            direct_cols=direct_cols,
            add_cell_stats=recipe.add_cell_stats,
            cache_dir=svd_cache_dir,
            recorder=cache_recorder,
        )
        cx_tr = c_tf.transform(cite_train_x[c_tr])
        cx_va = c_tf.transform(cite_train_x[c_va])
        cx_te = c_tf.transform(cite_test_x)
        cy_tr = cite_train_y[c_tr]

        if recipe.model_family == "ridge":
            cw = fit_ridge(cx_tr, cy_tr, alpha=recipe.ridge_alpha_cite)
            c_va_raw = predict_ridge(cw, cx_va)
            c_te_raw = predict_ridge(cw, cx_te)
        elif recipe.model_family == "mlp":
            c_state = fit_mlp(cx_tr, cy_tr, config=mlp_cfg, seed=seed + fold, device=device)
            c_va_raw = predict_mlp(
                c_state,
                cx_va,
                in_dim=cx_tr.shape[1],
                out_dim=n_cite_t,
                config=mlp_cfg,
                device=device,
            )
            c_te_raw = predict_mlp(
                c_state,
                cx_te,
                in_dim=cx_tr.shape[1],
                out_dim=n_cite_t,
                config=mlp_cfg,
                device=device,
            )
        else:
            raise ValueError(f"run_cv_core 非対応の model_family: {recipe.model_family}")

        cite_raw[c_va] = c_va_raw
        cite_oof[c_va] = row_zscore(c_va_raw).astype(np.float32)
        cite_test_folds_raw[fold] = c_te_raw

        # Multiome: 入力前処理・ターゲット SVD ともに外側学習行のみで fit（y_all + m_tr を渡す）
        m_tr, m_va = multi_splits[fold]
        m_tf = fit_input_transform(
            multi_train_x[m_tr],
            n_components=recipe.multi_svd_k,
            use_tfidf=recipe.use_tfidf,
            seed=seed + 100 + fold,
            add_cell_stats=recipe.add_cell_stats,
            cache_dir=svd_cache_dir,
            recorder=cache_recorder,
        )
        mx_tr = m_tf.transform(multi_train_x[m_tr])
        mx_va = m_tf.transform(multi_train_x[m_va])
        mx_te = m_tf.transform(multi_test_x)

        basis = fit_target_svd(
            multi_train_y,
            m_tr,
            n_components=actual_multi_k,
            seed=seed + 200 + fold,
            cache_dir=svd_cache_dir,
            recorder=cache_recorder,
        )
        target_train_hashes.append(basis.train_indices_hash)
        target_basis_hashes.append(basis.basis_hash)
        mz_tr = basis.project(multi_train_y[m_tr])

        if recipe.model_family == "ridge":
            mw = fit_ridge(mx_tr, mz_tr, alpha=recipe.ridge_alpha_multi)
            m_va_z = predict_ridge(mw, mx_va)
            m_te_z = predict_ridge(mw, mx_te)
        elif recipe.model_family == "mlp":
            m_mlp_cfg = MLPConfig(
                hidden_dim=recipe.mlp_hidden,
                epochs=recipe.mlp_epochs,
                loss="mse",  # 低ランク SVD 座標空間では MSE が原空間 L2 と一致する
            )
            m_state = fit_mlp(mx_tr, mz_tr, config=m_mlp_cfg, seed=seed + 100 + fold, device=device)
            m_va_z = predict_mlp(
                m_state,
                mx_va,
                in_dim=mx_tr.shape[1],
                out_dim=actual_multi_k,
                config=m_mlp_cfg,
                device=device,
            )
            m_te_z = predict_mlp(
                m_state,
                mx_te,
                in_dim=mx_tr.shape[1],
                out_dim=actual_multi_k,
                config=m_mlp_cfg,
                device=device,
            )
        else:
            raise ValueError(f"run_cv_core 非対応の model_family: {recipe.model_family}")

        multi_oof_z[m_va] = m_va_z
        multi_test_z[fold] = m_te_z
        multi_components[fold] = basis.components
        multi_means[fold] = basis.mean_vec

    cite_val_mask = np.zeros(n_cite_tr, dtype=bool)
    for _, c_va in cite_splits:
        cite_val_mask[c_va] = True
    cite_corrs = np.full(n_cite_tr, np.nan, dtype=np.float64)
    cite_corrs[cite_val_mask] = row_pearson_dense(
        cite_train_y[cite_val_mask], cite_oof[cite_val_mask]
    )

    multi_corrs = np.full(n_multi_tr, np.nan, dtype=np.float64)
    multi_full_corrs = np.full(n_multi_tr, np.nan, dtype=np.float64)
    for fold, (_, m_va) in enumerate(multi_splits):
        multi_corrs[m_va] = row_pearson_low_rank_masked(
            multi_train_y[m_va],
            multi_oof_z[m_va],
            multi_components[fold],
            multi_means[fold],
            multi_eval_mask[m_va],
        )
        if compute_full_multi_aux:
            multi_full_corrs[m_va] = row_pearson_low_rank(
                multi_train_y[m_va],
                multi_oof_z[m_va],
                multi_components[fold],
                multi_means[fold],
            )
    if not compute_full_multi_aux:
        multi_full_corrs = multi_corrs

    if np.all(cite_val_mask):
        scores = aggregate_modality_scores(
            cite_corrs,
            cite_splits,
            multi_corrs,
            multi_splits,
            multi_full_corrs=multi_full_corrs,
            w_cite=w_cite,
            w_multi=w_multi,
        )
    else:
        c_f = [float(np.mean(cite_corrs[va])) for _, va in cite_splits]
        m_f = [float(np.mean(multi_corrs[va])) for _, va in multi_splits]
        mf_f = [float(np.mean(multi_full_corrs[va])) for _, va in multi_splits]
        comb_f = [float(w_cite * c + w_multi * m) for c, m in zip(c_f, m_f, strict=True)]
        scores = ModalityScores(
            cite_folds=c_f,
            multi_folds=m_f,
            multi_full_folds=mf_f,
            combined_folds=comb_f,
            cite_oof=c_f[0],
            multi_oof=m_f[0],
            multi_full_oof=mf_f[0],
            combined_oof=comb_f[0],
        )
    return CVOutputs(
        cite_raw=cite_raw,
        cite_oof=cite_oof,
        cite_test=finalize_cite_test_from_folds(cite_test_folds_raw),
        cite_test_folds_raw=cite_test_folds_raw,
        multi_oof_z=multi_oof_z,
        multi_test_z=multi_test_z,
        multi_components=multi_components,
        multi_means=multi_means,
        target_train_hashes=target_train_hashes,
        target_basis_hashes=target_basis_hashes,
        scores=scores,
    )


def blend_cv_outputs(
    parent_outputs: list[CVOutputs],
    blend_weights: tuple[float, ...],
    *,
    cite_train_y: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_train_y: sparse.csr_matrix,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_eval_mask: np.ndarray,
    w_cite: float = W_CITE,
    w_multi: float = W_MULTI,
) -> CVOutputs:
    """複数の CVOutputs を学習前固定の等重みで fold 内統一ブレンドする（CV・Temporal・Test 共通: P1-2, P1-3）。"""
    if len(parent_outputs) < 2 or len(parent_outputs) != len(blend_weights):
        raise ValueError("blend には 2 件以上の親出力と同じ長さの blend_weights が必要です")
    weights = np.asarray(blend_weights, dtype=np.float64)
    if np.any(weights <= 0.0) or abs(float(weights.sum()) - 1.0) > 1e-9:
        raise ValueError(f"blend_weights は正で和が 1.0 である必要があります: {blend_weights}")

    n_folds = len(cite_splits)
    n_cite_tr, n_cite_t = cite_train_y.shape
    cite_val_mask = np.zeros(n_cite_tr, dtype=bool)
    for _, c_va in cite_splits:
        cite_val_mask[c_va] = True

    cite_oof_acc = np.zeros((n_cite_tr, n_cite_t), dtype=np.float64)
    cite_test_folds_acc = np.zeros_like(parent_outputs[0].cite_test_folds_raw, dtype=np.float64)
    z_oof_parts: list[np.ndarray] = []
    z_test_parts: list[np.ndarray] = []
    comp_parts: list[np.ndarray] = []
    mean_acc = np.zeros_like(parent_outputs[0].multi_means, dtype=np.float64)
    expected_idx_hashes = [array_sha256(np.asarray(tr, dtype=np.int64)) for tr, _ in multi_splits]

    for pout, w in zip(parent_outputs, weights, strict=True):
        if pout.target_train_hashes != expected_idx_hashes:
            raise ValueError("親出力の Multiome 外側学習行ハッシュが一致しません")
        cite_oof_acc[cite_val_mask] += w * row_zscore(pout.cite_oof[cite_val_mask])
        for fold in range(n_folds):
            cite_test_folds_acc[fold] += w * row_zscore(pout.cite_test_folds_raw[fold])

        z_oof_parts.append((pout.multi_oof_z.astype(np.float64) * w).astype(np.float32))
        z_test_parts.append((pout.multi_test_z.astype(np.float64) * w).astype(np.float32))
        comp_parts.append(pout.multi_components.astype(np.float32))
        mean_acc += pout.multi_means.astype(np.float64) * w

    cite_raw = np.full((n_cite_tr, n_cite_t), np.nan, dtype=np.float32)
    cite_oof = np.full((n_cite_tr, n_cite_t), np.nan, dtype=np.float32)
    cite_raw[cite_val_mask] = cite_oof_acc[cite_val_mask].astype(np.float32)
    cite_oof[cite_val_mask] = row_zscore(cite_raw[cite_val_mask]).astype(np.float32)

    cite_test_folds_raw = cite_test_folds_acc.astype(np.float32)
    cite_test = finalize_cite_test_from_folds(cite_test_folds_raw)

    multi_oof_z = np.concatenate(z_oof_parts, axis=1).astype(np.float32)
    multi_test_z = np.concatenate(z_test_parts, axis=2).astype(np.float32)
    multi_components = np.concatenate(comp_parts, axis=1).astype(np.float32)
    multi_means = mean_acc.astype(np.float32)
    basis_hashes = [compute_basis_hash(multi_components[f], multi_means[f]) for f in range(n_folds)]

    cite_corrs = np.full(n_cite_tr, np.nan, dtype=np.float64)
    cite_corrs[cite_val_mask] = row_pearson_dense(
        cite_train_y[cite_val_mask], cite_oof[cite_val_mask]
    )
    n_multi_rows, _ = sparse_shape(multi_train_y)
    multi_corrs = np.full(n_multi_rows, np.nan, dtype=np.float64)
    multi_full_corrs = np.full(n_multi_rows, np.nan, dtype=np.float64)
    for fold, (_, m_va) in enumerate(multi_splits):
        multi_corrs[m_va] = row_pearson_low_rank_masked(
            multi_train_y[m_va],
            multi_oof_z[m_va],
            multi_components[fold],
            multi_means[fold],
            multi_eval_mask[m_va],
        )
        multi_full_corrs[m_va] = row_pearson_low_rank(
            multi_train_y[m_va],
            multi_oof_z[m_va],
            multi_components[fold],
            multi_means[fold],
        )

    if np.all(cite_val_mask):
        scores = aggregate_modality_scores(
            cite_corrs,
            cite_splits,
            multi_corrs,
            multi_splits,
            multi_full_corrs=multi_full_corrs,
            w_cite=w_cite,
            w_multi=w_multi,
        )
    else:
        c_f = [float(np.mean(cite_corrs[va])) for _, va in cite_splits]
        m_f = [float(np.mean(multi_corrs[va])) for _, va in multi_splits]
        mf_f = [float(np.mean(multi_full_corrs[va])) for _, va in multi_splits]
        comb_f = [float(w_cite * c + w_multi * m) for c, m in zip(c_f, m_f, strict=True)]
        scores = ModalityScores(
            cite_folds=c_f,
            multi_folds=m_f,
            multi_full_folds=mf_f,
            combined_folds=comb_f,
            cite_oof=c_f[0],
            multi_oof=m_f[0],
            multi_full_oof=mf_f[0],
            combined_oof=comb_f[0],
        )
    return CVOutputs(
        cite_raw=cite_raw,
        cite_oof=cite_oof,
        cite_test=cite_test,
        cite_test_folds_raw=cite_test_folds_raw,
        multi_oof_z=multi_oof_z,
        multi_test_z=multi_test_z,
        multi_components=multi_components,
        multi_means=multi_means,
        target_train_hashes=expected_idx_hashes,
        target_basis_hashes=basis_hashes,
        scores=scores,
    )


def run_blend_core(
    recipe: Recipe,
    *,
    store: RunStore,
    cite_train_y: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_train_y: sparse.csr_matrix,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_eval_mask: np.ndarray,
    w_cite: float = W_CITE,
    w_multi: float = W_MULTI,
) -> CVOutputs:
    """保存済み親 run の成果物を読み込み、fold 内統一ブレンドを実行する（P1-3, P2-3）。"""
    parent_outputs: list[CVOutputs] = []
    dummy_scores = ModalityScores([], [], [], [], 0.0, 0.0, 0.0, 0.0)
    for parent_id in recipe.parent_runs:
        p_cite_oof = np.load(store.artifact_path(parent_id, CITE_OOF))
        p_cite_test = np.load(store.artifact_path(parent_id, CITE_TEST))
        p_cite_test_folds = np.load(store.artifact_path(parent_id, CITE_TEST_FOLDS_RAW))
        p_mz = np.load(store.artifact_path(parent_id, MULTI_OOF_Z))
        p_mte = np.load(store.artifact_path(parent_id, MULTI_TEST_Z))
        with np.load(store.artifact_path(parent_id, MULTI_BASIS)) as b:
            p_comp = b["components"]
            p_mean = b["means"]
            p_tr_h = b["train_indices_hashes"]
            p_b_h = b["basis_hashes"]
        verify_target_basis_hashes(multi_splits, p_comp, p_mean, p_tr_h, p_b_h)
        parent_outputs.append(
            CVOutputs(
                cite_raw=p_cite_oof,
                cite_oof=p_cite_oof,
                cite_test=p_cite_test,
                cite_test_folds_raw=p_cite_test_folds,
                multi_oof_z=p_mz,
                multi_test_z=p_mte,
                multi_components=p_comp,
                multi_means=p_mean,
                target_train_hashes=[str(v) for v in p_tr_h.tolist()],
                target_basis_hashes=[str(v) for v in p_b_h.tolist()],
                scores=dummy_scores,
            )
        )
    return blend_cv_outputs(
        parent_outputs,
        recipe.blend_weights,
        cite_train_y=cite_train_y,
        cite_splits=cite_splits,
        multi_train_y=multi_train_y,
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        w_cite=w_cite,
        w_multi=w_multi,
    )


def run_temporal_core(
    recipe: Recipe,
    *,
    recipes_map: Mapping[str, Recipe],
    cite_train_x: sparse.csr_matrix,
    cite_train_y: np.ndarray,
    cite_test_x: sparse.csr_matrix,
    cite_days: np.ndarray,
    cite_feature_names: tuple[str, ...],
    cite_target_names: tuple[str, ...],
    multi_train_x: sparse.csr_matrix,
    multi_train_y: sparse.csr_matrix,
    multi_test_x: sparse.csr_matrix,
    multi_days: np.ndarray,
    multi_eval_mask: np.ndarray,
    data_hash: str,
    seed: int = SEED,
    device: str | None = None,
) -> dict[str, object]:
    """Forward Temporal 診断を実行し、E05（blend）も Temporal 専用学習した親からブレンドする（P1-2, P2-4）。"""
    t0 = perf_counter()
    cite_splits = make_temporal_split(cite_days, train_days=(2, 3), val_day=4)
    multi_splits = make_temporal_split(multi_days, train_days=(2, 3, 4), val_day=7)

    if recipe.model_family == "blend":
        parent_outs = [
            run_cv_core(
                recipes_map[pid.split("-")[0]],
                cite_train_x=cite_train_x,
                cite_train_y=cite_train_y,
                cite_test_x=cite_test_x,
                cite_splits=cite_splits,
                cite_feature_names=cite_feature_names,
                cite_target_names=cite_target_names,
                multi_train_x=multi_train_x,
                multi_train_y=multi_train_y,
                multi_test_x=multi_test_x,
                multi_splits=multi_splits,
                multi_eval_mask=multi_eval_mask,
                seed=seed,
                device=device,
            )
            for pid in recipe.parent_runs
        ]
        out = blend_cv_outputs(
            parent_outs,
            recipe.blend_weights,
            cite_train_y=cite_train_y,
            cite_splits=cite_splits,
            multi_train_y=multi_train_y,
            multi_splits=multi_splits,
            multi_eval_mask=multi_eval_mask,
        )
    else:
        out = run_cv_core(
            recipe,
            cite_train_x=cite_train_x,
            cite_train_y=cite_train_y,
            cite_test_x=cite_test_x,
            cite_splits=cite_splits,
            cite_feature_names=cite_feature_names,
            cite_target_names=cite_target_names,
            multi_train_x=multi_train_x,
            multi_train_y=multi_train_y,
            multi_test_x=multi_test_x,
            multi_splits=multi_splits,
            multi_eval_mask=multi_eval_mask,
            seed=seed,
            device=device,
        )

    mask_sha = array_sha256(np.ascontiguousarray(multi_eval_mask, dtype=np.int32))
    temporal_split_hash = hashlib.sha256(
        json.dumps(
            {
                "split_version": TEMPORAL_SPLIT_VERSION,
                "cite": array_sha256(split_roles(len(cite_days), cite_splits)),
                "multi": array_sha256(split_roles(len(multi_days), multi_splits)),
                "multi_eval_mask": mask_sha,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    effective_settings = {
        "recipe": asdict(recipe),
        "parents": {pid: asdict(recipes_map[pid.split("-")[0]]) for pid in recipe.parent_runs},
        "seed": seed,
        "device": device,
    }
    recipe_settings_sha = hashlib.sha256(
        json.dumps(effective_settings, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "recipe": recipe.name,
        "recipe_settings_sha256": recipe_settings_sha,
        "split_version": TEMPORAL_SPLIT_VERSION,
        "data_hash": data_hash,
        "temporal_split_hash": temporal_split_hash,
        "multi_eval_mask_sha256": mask_sha,
        "code_version": code_version(REPO),
        "runtime_sec": round(perf_counter() - t0, 2),
        "scores": {
            "cite_day4_r": out.scores.cite_oof,
            "multi_day7_masked3512_r": out.scores.multi_oof,
            "multi_day7_full_r": out.scores.multi_full_oof,
            "combined_temporal_r": out.scores.combined_oof,
        },
    }


def record_common_invariants(
    recorder: CheckRecorder,
    *,
    cite_donors: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_donors: np.ndarray,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_components: np.ndarray,
    multi_means: np.ndarray,
    target_train_hashes: list[str],
    target_basis_hashes: list[str],
    eval_index: Mapping[str, np.ndarray],
    eval_index_sha256: str,
    eval_csv_sha256: str,
    eval_alignment_evidence: Mapping[str, object],
    eval_spec: EvalIndexSpec,
    raw_cite: np.ndarray,
    raw_cite_test_folds: np.ndarray,
    raw_multi_z: np.ndarray,
    data_hash: str,
) -> None:
    """quality-gates.toml で宣言した全必須不変条件・後処理前境界検査を recorder へ記録する。"""

    def _check_donors() -> None:
        check_donor_group_disjoint(cite_donors, cite_splits)
        check_donor_group_disjoint(multi_donors, multi_splits)

    recorder.run(
        "donor_group_disjoint",
        kind="invariant",
        boundary="prepare",
        subject_hashes={"data_hash": data_hash},
        check=_check_donors,
    )

    recorder.run(
        "target_transform_train_only",
        kind="invariant",
        boundary="feature_build",
        subject_hashes={
            "data_hash": data_hash,
            "target_basis_0": target_basis_hashes[0],
        },
        check=lambda: verify_target_basis_hashes(
            multi_splits,
            multi_components,
            multi_means,
            np.asarray(target_train_hashes, dtype=str),
            np.asarray(target_basis_hashes, dtype=str),
        ),
    )

    recorder.run(
        "evaluation_id_alignment",
        kind="invariant",
        boundary="prepare",
        subject_hashes={
            "data_hash": data_hash,
            "eval_csv_sha256": eval_csv_sha256,
            "eval_index_sha256": eval_index_sha256,
        },
        check=lambda: verify_eval_index_invariant(
            eval_index,
            eval_spec,
            alignment_evidence=eval_alignment_evidence,
            expected_eval_csv_sha256=eval_csv_sha256,
            expected_eval_index_sha256=eval_index_sha256,
        ),
    )

    def _check_pre_post() -> dict[str, object]:
        validate_finite_matrix(raw_cite, name="cite_raw")
        validate_finite_matrix(raw_multi_z, name="multi_oof_z")
        for fold in range(int(raw_cite_test_folds.shape[0])):
            row_zscore(raw_cite_test_folds[fold])
        min_std = float("inf")
        for fold, (_, m_va) in enumerate(multi_splits):
            res = check_low_rank_pre_postprocess(
                raw_multi_z[m_va], multi_components[fold], multi_means[fold]
            )
            min_std = min(min_std, float(res["min_row_std"]))  # type: ignore[arg-type]
        return {"multi_recon_min_row_std": min_std}

    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={
            "data_hash": data_hash,
            "cite_raw_array": array_sha256(raw_cite),
            "cite_test_folds_raw_array": array_sha256(raw_cite_test_folds),
            "multi_oof_z_array": array_sha256(raw_multi_z),
        },
        check=_check_pre_post,
    )


def run_cv_command(recipe_name: str, *, attempt: str | None = None, phase: str = "p4") -> Path:
    recipe = RECIPES[recipe_name]
    run_id = f"{recipe_name}-{attempt}" if attempt else recipe_name
    manifest = audit_input(DATA)
    store = RunStore(ROOT)
    plan = selection_plan(phase, attempt=attempt)
    spec = source_spec(recipe, manifest)

    inputs: dict[str, str] = {}
    dep_contracts: dict[str, ExecutionContract] = {}
    if recipe.parent_runs:
        for parent_id in recipe.parent_runs:
            inputs.update(
                store.input_hashes(
                    parent_id,
                    CITE_OOF,
                    CITE_TEST,
                    CITE_TEST_FOLDS_RAW,
                    MULTI_OOF_Z,
                    MULTI_TEST_Z,
                    MULTI_BASIS,
                )
            )
            parent_recipe = RECIPES[parent_id.split("-")[0]]
            parent_exec = source_spec(parent_recipe, manifest).execution
            assert parent_exec is not None
            dep_contracts[parent_id] = parent_exec

    t0 = perf_counter()
    with reserve_cv(
        store,
        run_id,
        spec,
        inputs,
        plan,
        dependency_contracts=dep_contracts if dep_contracts else None,
    ) as (reservation, start):
        assert start.recorder is not None
        cached = load_cache(manifest, cache_dir=CACHE_DIR, recorder=start.recorder)
        cite_splits = make_donor_splits(cached.cite_donors)
        multi_splits = make_donor_splits(cached.multi_donors)
        multi_train_y = cached.load_multi_train_y()
        n_multi_tr, n_multi_t = sparse_shape(multi_train_y)
        multi_eval_mask = make_multi_eval_mask(n_multi_tr, n_multi_t)
        split_hash = combined_split_hash(
            cached.cite_donors, cite_splits, cached.multi_donors, multi_splits, multi_eval_mask
        )

        cite_train_y = cached.load_cite_train_y()
        if recipe.model_family == "blend":
            out = run_blend_core(
                recipe,
                store=store,
                cite_train_y=cite_train_y,
                cite_splits=cite_splits,
                multi_train_y=multi_train_y,
                multi_splits=multi_splits,
                multi_eval_mask=multi_eval_mask,
            )
        else:
            out = run_cv_core(
                recipe,
                cite_train_x=cached.load_cite_train_x(),
                cite_train_y=cite_train_y,
                cite_test_x=cached.load_cite_test_x(),
                cite_splits=cite_splits,
                cite_feature_names=cached.cite_feature_names,
                cite_target_names=cached.cite_target_names,
                multi_train_x=cached.load_multi_train_x(),
                multi_train_y=multi_train_y,
                multi_test_x=cached.load_multi_test_x(),
                multi_splits=multi_splits,
                multi_eval_mask=multi_eval_mask,
                seed=SEED,
                svd_cache_dir=ROOT / "outputs" / "derived_cache" / "svd_fold_v2",
                cache_recorder=start.recorder,
            )

        eval_spec = EvalIndexSpec(
            n_cite_test=cached.n_cite_test,
            n_cite_targets=cite_train_y.shape[1],
            n_multi_test=cached.n_multi_test,
            n_multi_targets=n_multi_t,
        )
        record_common_invariants(
            start.recorder,
            cite_donors=cached.cite_donors,
            cite_splits=cite_splits,
            multi_donors=cached.multi_donors,
            multi_splits=multi_splits,
            multi_components=out.multi_components,
            multi_means=out.multi_means,
            target_train_hashes=out.target_train_hashes,
            target_basis_hashes=out.target_basis_hashes,
            eval_index=cached.load_eval_index(),
            eval_index_sha256=cached.eval_index_sha256,
            eval_csv_sha256=manifest.file_hashes["evaluation_ids.csv"],
            eval_alignment_evidence=cached.eval_alignment_evidence,
            eval_spec=eval_spec,
            raw_cite=out.cite_raw,
            raw_cite_test_folds=out.cite_test_folds_raw,
            raw_multi_z=out.multi_oof_z,
            data_hash=manifest.data_hash,
        )

        contract: ArtifactContract = cv_artifact_contract(
            n_cite_train=cite_train_y.shape[0],
            n_cite_test=cached.n_cite_test,
            n_cite_targets=cite_train_y.shape[1],
            n_multi_train=n_multi_tr,
            n_multi_test=cached.n_multi_test,
            n_multi_targets=n_multi_t,
            n_folds=N_FOLDS,
            multi_target_k=out.multi_oof_z.shape[1],
        )
        assess = make_assessor(
            cite_y=cite_train_y,
            cite_splits=cite_splits,
            multi_y=multi_train_y,
            multi_splits=multi_splits,
            multi_eval_mask=multi_eval_mask,
            expected_data_hash=manifest.data_hash,
            expected_split_hash=split_hash,
        )

        def write(stage: Path) -> None:
            np.save(stage / CITE_OOF, out.cite_oof)
            np.save(stage / CITE_RAW, out.cite_raw)
            np.save(stage / CITE_TEST, out.cite_test)
            np.save(stage / CITE_TEST_FOLDS_RAW, out.cite_test_folds_raw)
            np.save(stage / MULTI_OOF_Z, out.multi_oof_z)
            np.save(stage / MULTI_TEST_Z, out.multi_test_z)
            np.savez(
                stage / MULTI_BASIS,
                components=out.multi_components,
                means=out.multi_means,
                train_indices_hashes=np.asarray(out.target_train_hashes, dtype=str),
                basis_hashes=np.asarray(out.target_basis_hashes, dtype=str),
            )
            (stage / SUMMARY_JSON).write_text(
                json.dumps(asdict(out.scores), indent=2, sort_keys=True), encoding="utf-8"
            )

        record = ExperimentRecord(
            competition_id=COMPETITION_ID,
            run_id=run_id,
            metric=METRIC_NAME,
            greater_is_better=True,
            data_version=DATA_VERSION,
            data_hash=manifest.data_hash,
            split_version=SPLIT_VERSION,
            split_hash=split_hash,
            seed=SEED,
            hypothesis=recipe.hypothesis,
            changed_one_thing=recipe.changed_one_thing,
            model=recipe.model_family,
            params=asdict(recipe),
            fold_scores=out.scores.combined_folds,
            oof_score=out.scores.combined_oof,
            runtime_sec=round(perf_counter() - t0, 2),
            code_version=code_version(REPO),
            inputs=inputs,
        )
        return publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=spec,
            before_training=start,
            assess=assess,
            artifact_contract=contract,
        )


def run_temporal_diagnostic(recipe_name: str, *, out_path: Path | None = None) -> Path:
    """既知ドナーの未来日付外挿を診断し、再現証跡 JSON を保存する（P1-2, P2-4）。"""
    recipe = RECIPES[recipe_name]
    manifest = audit_input(DATA)
    cached = load_cache(manifest, cache_dir=CACHE_DIR, read_only=True)
    multi_train_y = cached.load_multi_train_y()
    n_multi_tr, n_multi_t = sparse_shape(multi_train_y)
    multi_eval_mask = make_multi_eval_mask(n_multi_tr, n_multi_t)

    report = run_temporal_core(
        recipe,
        recipes_map=RECIPES,
        cite_train_x=cached.load_cite_train_x(),
        cite_train_y=cached.load_cite_train_y(),
        cite_test_x=cached.load_cite_test_x(),
        cite_days=cached.cite_days,
        cite_feature_names=cached.cite_feature_names,
        cite_target_names=cached.cite_target_names,
        multi_train_x=cached.load_multi_train_x(),
        multi_train_y=multi_train_y,
        multi_test_x=cached.load_multi_test_x(),
        multi_days=cached.multi_days,
        multi_eval_mask=multi_eval_mask,
        data_hash=manifest.data_hash,
        seed=SEED,
    )
    target = (
        out_path
        if out_path is not None
        else ROOT / "outputs" / "diagnostics" / f"temporal_{recipe_name}.json"
    )
    if target.exists():
        raise FileExistsError(f"既存の Temporal 診断証跡は上書きしません: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return target


def run_select_command(phase: str = "p4", *, attempt: str | None = None) -> Path:
    manifest = audit_input(DATA)
    cached = load_cache(manifest, cache_dir=CACHE_DIR, read_only=True)
    cite_splits = make_donor_splits(cached.cite_donors)
    multi_splits = make_donor_splits(cached.multi_donors)
    multi_train_y = cached.load_multi_train_y()
    n_multi_tr, n_multi_t = sparse_shape(multi_train_y)
    multi_eval_mask = make_multi_eval_mask(n_multi_tr, n_multi_t)
    split_hash = combined_split_hash(
        cached.cite_donors, cite_splits, cached.multi_donors, multi_splits, multi_eval_mask
    )
    assess = make_assessor(
        cite_y=cached.load_cite_train_y(),
        cite_splits=cite_splits,
        multi_y=multi_train_y,
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    store = RunStore(ROOT)
    plan = selection_plan(phase, attempt=attempt)
    selected = select_runs(store, plan, assess)
    out_path = receipt_file(phase, attempt=attempt)
    write_selection(out_path, selected)
    return out_path


def run_verify_command(run_id: str) -> None:
    manifest = audit_input(DATA)
    cached = load_cache(manifest, cache_dir=CACHE_DIR, read_only=True)
    cite_splits = make_donor_splits(cached.cite_donors)
    multi_splits = make_donor_splits(cached.multi_donors)
    cite_y = cached.load_cite_train_y()
    multi_y = cached.load_multi_train_y()
    n_multi_tr, n_multi_t = sparse_shape(multi_y)
    multi_eval_mask = make_multi_eval_mask(n_multi_tr, n_multi_t)
    split_hash = combined_split_hash(
        cached.cite_donors, cite_splits, cached.multi_donors, multi_splits, multi_eval_mask
    )
    assess = make_assessor(
        cite_y=cite_y,
        cite_splits=cite_splits,
        multi_y=multi_y,
        multi_splits=multi_splits,
        multi_eval_mask=multi_eval_mask,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    store = RunStore(ROOT)
    rec_multi_z = np.load(store.artifact_path(run_id, MULTI_OOF_Z))
    contract = cv_artifact_contract(
        n_cite_train=cite_y.shape[0],
        n_cite_test=cached.n_cite_test,
        n_cite_targets=cite_y.shape[1],
        n_multi_train=n_multi_tr,
        n_multi_test=cached.n_multi_test,
        n_multi_targets=n_multi_t,
        n_folds=N_FOLDS,
        multi_target_k=rec_multi_z.shape[1],
    )
    report = audit_cv_run(
        store, run_id, assess, artifact_contract=contract, require_level="semantic_reverified"
    )
    print(json.dumps({"run_id": run_id, "level": report.level}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="#095 CV / Temporal 診断 / 選定 / 監査 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cv = sub.add_parser("cv")
    p_cv.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    p_cv.add_argument("--attempt", default=None)
    p_cv.add_argument("--phase", default="p4", choices=sorted(PLANS))

    p_tmp = sub.add_parser("temporal")
    p_tmp.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    p_tmp.add_argument("--out", type=Path, default=None)

    p_sel = sub.add_parser("select")
    p_sel.add_argument("--phase", default="p4", choices=sorted(PLANS))
    p_sel.add_argument("--attempt", default=None)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--run-id", required=True)

    args = parser.parse_args()
    if args.cmd == "cv":
        path = run_cv_command(args.recipe, attempt=args.attempt, phase=args.phase)
        print(f"published: {path}")
    elif args.cmd == "temporal":
        path = run_temporal_diagnostic(args.recipe, out_path=args.out)
        print(f"temporal diagnostic written: {path}")
    elif args.cmd == "select":
        path = run_select_command(args.phase, attempt=args.attempt)
        print(f"selection written: {path}")
    elif args.cmd == "verify":
        run_verify_command(args.run_id)


if __name__ == "__main__":
    main()
