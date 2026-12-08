"""#096 P6 上位解法着眼点アブレーション（厳密な内側 fold OOF ターゲット統計量 + MRRMSE/LogCosh 複合損失）。

中心化・SVD 射影・決定的符号正規化・グループ統計量（mean/std/median）・標準化（z-score）のすべてを
各内側学習 fold T_m = T \\ I_m のラベルのみから fit し、内側検証行 I_m の特徴量を生成する。
これにより、外側検証ラベルからの独立性だけでなく、任意の学習行 i のターゲットを改変しても
行 i 自身の学習入力特徴量が 1 ビットも変化しない（atol=0.0）厳密な内側 OOF 分離と、
学習時・推論時で同一変換器を用いる対称性を満たす。
"""

from __future__ import annotations

import argparse
import json
import math
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import experiment
import numpy as np
import torch
from features import FeatureSpec, FittedFeatureTransform, fit_feature_transform
from metric import mrrmse
from models import (
    MrrmseMlp,
    expected_model_array_shapes,
    numpy_forward_mlp,
    runtime_environment_info,
)
from prepare import Dataset, load_dataset, read_submission_matrix, write_submission
from split import build_splits, verify_no_target_pair_overlap

from kumite.checks import check_label_independence
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    NpzSchema,
    TableSchema,
)
from kumite.crossfit import Split, split_roles
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version
from kumite.quality_gates import (
    ExecutionContract,
    Selection,
    SelectionPlan,
    SourceSpec,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_export,
    write_selection,
)
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
P6_PLAN_NAME = "selection-p6-r2.toml"
LossMode = Literal["mrrmse", "mrrmse_logcosh"]

P6_SOURCE_FILES = (
    "quality-gates.toml",
    "src/experiment.py",
    "src/features.py",
    "src/metric.py",
    "src/models.py",
    "src/p6_experiment.py",
    "src/prepare.py",
    "src/split.py",
)


@dataclass(frozen=True)
class P6CommonConfig:
    seed: int
    n_folds: int
    inner_oof_folds: int
    te_svd_components: int
    mlp_hidden_dim: int
    mlp_dropout: float
    mlp_epochs: int
    mlp_batch_size: int
    mlp_lr: float
    mlp_weight_decay: float
    mrrmse_eps: float
    logcosh_weight: float
    full_refit_rule: str

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "n_folds": self.n_folds,
            "inner_oof_folds": self.inner_oof_folds,
            "te_svd_components": self.te_svd_components,
            "mlp_hidden_dim": self.mlp_hidden_dim,
            "mlp_dropout": self.mlp_dropout,
            "mlp_epochs": self.mlp_epochs,
            "mlp_batch_size": self.mlp_batch_size,
            "mlp_lr": self.mlp_lr,
            "mlp_weight_decay": self.mlp_weight_decay,
            "mrrmse_eps": self.mrrmse_eps,
            "logcosh_weight": self.logcosh_weight,
            "full_refit_rule": self.full_refit_rule,
        }


@dataclass(frozen=True)
class P6RecipeConfig:
    name: str
    description: str
    use_target_stats: bool
    loss_mode: LossMode

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "use_target_stats": self.use_target_stats,
            "loss_mode": self.loss_mode,
        }


@dataclass(frozen=True)
class P6PlanBundle:
    plan_file: str
    split_version: str
    metric: str
    higher_is_better: bool
    score_basis: str
    tolerance: float
    candidates: tuple[str, ...]
    common: P6CommonConfig
    recipes: dict[str, P6RecipeConfig]

    def to_selection_plan(self, attempt: str | None = None) -> SelectionPlan:
        candidates = tuple(experiment.format_run_id(c, attempt) for c in self.candidates)
        return SelectionPlan(
            candidates=candidates,
            tolerance=self.tolerance,
            score_basis="mean_fold" if self.score_basis == "mean_fold" else "pooled",
            configuration={
                "attempt": attempt,
                "split_version": self.split_version,
                "metric": self.metric,
                "higher_is_better": self.higher_is_better,
                "common": self.common.to_dict(),
                "recipes": {k: v.to_dict() for k, v in sorted(self.recipes.items())},
            },
        )


def load_p6_plan(comp_dir: Path, plan_file: str = P6_PLAN_NAME) -> P6PlanBundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    c = raw["common"]
    common = P6CommonConfig(
        seed=int(c["seed"]),
        n_folds=int(c["n_folds"]),
        inner_oof_folds=int(c.get("inner_oof_folds", 5)),
        te_svd_components=int(c["te_svd_components"]),
        mlp_hidden_dim=int(c["mlp_hidden_dim"]),
        mlp_dropout=float(c["mlp_dropout"]),
        mlp_epochs=int(c["mlp_epochs"]),
        mlp_batch_size=int(c["mlp_batch_size"]),
        mlp_lr=float(c["mlp_lr"]),
        mlp_weight_decay=float(c["mlp_weight_decay"]),
        mrrmse_eps=float(c["mrrmse_eps"]),
        logcosh_weight=float(c["logcosh_weight"]),
        full_refit_rule=str(c["full_refit_rule"]),
    )
    recipes: dict[str, P6RecipeConfig] = {}
    for name, item in raw["recipes"].items():
        recipes[str(name)] = P6RecipeConfig(
            name=str(name),
            description=str(item["description"]),
            use_target_stats=bool(item["use_target_stats"]),
            loss_mode=cast(LossMode, str(item["loss_mode"])),
        )
    return P6PlanBundle(
        plan_file=plan_file,
        split_version=str(raw["split_version"]),
        metric=str(raw["metric"]),
        higher_is_better=bool(raw["higher_is_better"]),
        score_basis=str(raw["score_basis"]),
        tolerance=float(raw["tolerance"]),
        candidates=tuple(str(v) for v in raw["candidates"]),
        common=common,
        recipes=recipes,
    )


def _group_stats(z: np.ndarray) -> np.ndarray:
    """(m, k) の行列から [mean, std, median] の (3*k,) ベクトルを計算する。"""
    mean = np.mean(z, axis=0)
    std = np.std(z, axis=0) if z.shape[0] > 1 else np.zeros(z.shape[1], dtype=np.float64)
    med = np.median(z, axis=0)
    return np.concatenate([mean, std, med], axis=0).astype(np.float64, copy=False)


def _canonicalize_svd_signs(vt: np.ndarray) -> np.ndarray:
    """各特異ベクトルの最大絶対値要素が正になるよう符号を揃える（他 fold 非依存の決定的規約）。"""
    out = vt.copy()
    max_idx = np.argmax(np.abs(out), axis=1)
    signs = np.sign(out[np.arange(out.shape[0]), max_idx])
    signs = np.where(signs < 0.0, -1.0, 1.0)
    return out * signs[:, np.newaxis]


@dataclass(frozen=True)
class TargetStatsEncoder:
    """学習サブセットのみから中心化・SVD・グループ統計量・標準化を完結させたエンコーダ。"""

    k: int
    ct_stats: dict[str, np.ndarray]
    sm_stats: dict[str, np.ndarray]
    global_stats: np.ndarray
    scaler_mean: np.ndarray
    scaler_std: np.ndarray

    def transform_eval(self, cell_types: Sequence[str], sm_names: Sequence[str]) -> np.ndarray:
        n = len(cell_types)
        dim = 6 * self.k
        out = np.zeros((n, dim), dtype=np.float64)
        half = 3 * self.k
        for i, (ct, sm) in enumerate(zip(cell_types, sm_names, strict=True)):
            out[i, :half] = self.ct_stats.get(ct, self.global_stats)
            out[i, half:] = self.sm_stats.get(sm, self.global_stats)
        scaled = (out - self.scaler_mean) / self.scaler_std
        if not bool(np.isfinite(scaled).all()):
            raise ValueError("ターゲット統計量特徴に NaN または Inf が含まれています")
        return scaled

    def to_metadata(self) -> dict[str, object]:
        return {
            "k": self.k,
            "ct_stats": {k: v.tolist() for k, v in sorted(self.ct_stats.items())},
            "sm_stats": {k: v.tolist() for k, v in sorted(self.sm_stats.items())},
            "global_stats": self.global_stats.tolist(),
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_std": self.scaler_std.tolist(),
        }

    @classmethod
    def from_metadata(cls, meta: dict[str, object]) -> TargetStatsEncoder:
        k = int(cast(int, meta["k"]))
        ct_raw = cast(dict[str, list[float]], meta["ct_stats"])
        sm_raw = cast(dict[str, list[float]], meta["sm_stats"])
        return cls(
            k=k,
            ct_stats={key: np.asarray(val, dtype=np.float64) for key, val in ct_raw.items()},
            sm_stats={key: np.asarray(val, dtype=np.float64) for key, val in sm_raw.items()},
            global_stats=np.asarray(cast(list[float], meta["global_stats"]), dtype=np.float64),
            scaler_mean=np.asarray(cast(list[float], meta["scaler_mean"]), dtype=np.float64),
            scaler_std=np.asarray(cast(list[float], meta["scaler_std"]), dtype=np.float64),
        )


def _top_k_right_singular_vectors(yc: np.ndarray, k: int) -> np.ndarray:
    """中心化行列 yc (n, g) の上位 k 右特異ベクトル Vt (k, g) を決定的に求める。

    n <= g（例: 490 x 18,211）ではグラム行列 yc @ yc.T の対称固有値分解を用いることで、
    np.linalg.svd と数学的に同値な結果を得つつ大幅に高速化する。
    """
    n, g = yc.shape
    eff_k = min(k, n, g)
    if n <= g:
        gram = yc @ yc.T
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1][:eff_k]
        s = np.sqrt(np.maximum(eigvals[order], 0.0))
        u = eigvecs[:, order]
        vt = np.zeros((eff_k, g), dtype=np.float64)
        nz = s > 1e-12
        if bool(nz.any()):
            vt[nz] = (u[:, nz].T @ yc) / s[nz, np.newaxis]
    else:
        _, _, vt_full = np.linalg.svd(yc, full_matrices=False)
        vt = vt_full[:eff_k].astype(np.float64, copy=False)
    return _canonicalize_svd_signs(vt)


def _fit_single_target_stats_encoder(
    cell_types: Sequence[str],
    sm_names: Sequence[str],
    y: np.ndarray,
    *,
    n_components: int,
) -> TargetStatsEncoder:
    """与えられたサブセットのみから中心化・SVD・グループ統計量・標準化を一貫 fit する。"""
    n = len(cell_types)
    if n < 2:
        raise ValueError(f"ターゲット統計量の学習行数が不足しています: {n}")
    mean_y = np.mean(y, axis=0)
    yc = y - mean_y
    vt = _top_k_right_singular_vectors(yc, n_components)
    k = int(vt.shape[0])
    z = (yc @ vt.T).astype(np.float64, copy=False)
    global_stats = _group_stats(z)

    ct_indices: dict[str, list[int]] = {}
    sm_indices: dict[str, list[int]] = {}
    for i, (ct, sm) in enumerate(zip(cell_types, sm_names, strict=True)):
        ct_indices.setdefault(ct, []).append(i)
        sm_indices.setdefault(sm, []).append(i)

    ct_stats = {ct: _group_stats(z[idxs]) for ct, idxs in ct_indices.items()}
    sm_stats = {sm: _group_stats(z[idxs]) for sm, idxs in sm_indices.items()}

    half = 3 * k
    raw_sub = np.zeros((n, 2 * half), dtype=np.float64)
    for i, (ct, sm) in enumerate(zip(cell_types, sm_names, strict=True)):
        raw_sub[i, :half] = ct_stats[ct]
        raw_sub[i, half:] = sm_stats[sm]

    scaler_mean = np.mean(raw_sub, axis=0)
    scaler_std = np.std(raw_sub, axis=0)
    scaler_std = np.where(scaler_std > 1e-8, scaler_std, 1.0)
    return TargetStatsEncoder(
        k=k,
        ct_stats=ct_stats,
        sm_stats=sm_stats,
        global_stats=global_stats,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
    )


def build_inner_oof_splits(
    n_rows: int, *, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """外側学習 fold 内部の決定的な K-fold 分割を返す。"""
    eff_folds = min(n_folds, n_rows)
    if eff_folds < 2:
        raise ValueError(f"内側 OOF の分割には 2 行以上が必要です: n_rows={n_rows}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_rows)
    chunks = np.array_split(perm, eff_folds)
    all_idx = np.arange(n_rows, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for chunk in chunks:
        va_idx = np.sort(chunk.astype(np.int64, copy=False))
        mask = np.zeros(n_rows, dtype=bool)
        mask[va_idx] = True
        tr_idx = all_idx[~mask]
        splits.append((tr_idx, va_idx))
    return splits


def fit_target_stats_inner_oof(
    train_cell_types: Sequence[str],
    train_sm_names: Sequence[str],
    y_train: np.ndarray,
    *,
    n_components: int,
    inner_folds: int = 5,
    seed: int = 42,
) -> tuple[TargetStatsEncoder, np.ndarray]:
    """中心化・SVD・グループ統計量・標準化のすべてを内側 K-fold OOF で分離して構築する。

    - 学習行 i（内側検証ブロック I_m に所属）の特徴量は T_m = T \\ I_m のラベルのみから計算されるため、
      学習行自身のターゲット改変に対して atol=0.0 で完全に不変である。
    - 評価・テスト推論用には T 全体から同じ手順で fit した TargetStatsEncoder を返す。
    """
    n = len(train_cell_types)
    inner_splits = build_inner_oof_splits(n, n_folds=inner_folds, seed=seed)
    # 最小内側学習行数と遺伝子数から全内側 fold で共通の次元 k を決定
    min_inner_tr = min(len(tr_i) for tr_i, _ in inner_splits)
    eff_k = min(n_components, min_inner_tr, int(y_train.shape[1]))
    if eff_k < 1:
        raise ValueError(f"有効な SVD 次元数が不足しています: eff_k={eff_k}")

    oof_features = np.zeros((n, 6 * eff_k), dtype=np.float64)
    for in_tr, in_va in inner_splits:
        tr_ct = [train_cell_types[int(i)] for i in in_tr]
        tr_sm = [train_sm_names[int(i)] for i in in_tr]
        va_ct = [train_cell_types[int(i)] for i in in_va]
        va_sm = [train_sm_names[int(i)] for i in in_va]
        inner_enc = _fit_single_target_stats_encoder(
            tr_ct, tr_sm, y_train[in_tr], n_components=eff_k
        )
        oof_features[in_va] = inner_enc.transform_eval(va_ct, va_sm)

    full_encoder = _fit_single_target_stats_encoder(
        train_cell_types, train_sm_names, y_train, n_components=eff_k
    )
    return full_encoder, oof_features


def _log_cosh_loss(diff: torch.Tensor) -> torch.Tensor:
    abs_d = torch.abs(diff)
    return torch.mean(abs_d + torch.nn.functional.softplus(-2.0 * abs_d) - math.log(2.0))


def _train_p6_mlp(
    x: np.ndarray,
    y: np.ndarray,
    *,
    common: P6CommonConfig,
    loss_mode: LossMode,
    seed: int,
) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_samples, in_dim = x.shape
    out_dim = y.shape[1]
    model = MrrmseMlp(in_dim, common.mlp_hidden_dim, out_dim, common.mlp_dropout).to(device)
    with torch.no_grad():
        mean_y = torch.as_tensor(np.mean(y, axis=0), dtype=torch.float32, device=device)
        model.fc2.bias.copy_(mean_y)

    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=common.mlp_lr, weight_decay=common.mlp_weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(common.mlp_epochs, 1)
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    eff_batch = max(1, min(common.mlp_batch_size, n_samples))
    w_lc = common.logcosh_weight
    for _ in range(common.mlp_epochs):
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, eff_batch):
            idx = perm[start : start + eff_batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_t[idx])
            diff = pred - y_t[idx]
            mrrmse_l = torch.sqrt(torch.mean(diff * diff, dim=1) + common.mrrmse_eps).mean()
            loss = (
                mrrmse_l
                if loss_mode == "mrrmse"
                else (1.0 - w_lc) * mrrmse_l + w_lc * _log_cosh_loss(diff)
            )
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    return {
        "fc1_w": model.fc1.weight.detach().cpu().numpy().astype(np.float64),
        "fc1_b": model.fc1.bias.detach().cpu().numpy().astype(np.float64),
        "ln_w": model.ln.weight.detach().cpu().numpy().astype(np.float64),
        "ln_b": model.ln.bias.detach().cpu().numpy().astype(np.float64),
        "fc2_w": model.fc2.weight.detach().cpu().numpy().astype(np.float64),
        "fc2_b": model.fc2.bias.detach().cpu().numpy().astype(np.float64),
    }


@dataclass(frozen=True)
class FittedP6Model:
    feature_transform: FittedFeatureTransform
    target_stats: TargetStatsEncoder | None
    arrays: dict[str, np.ndarray]
    n_genes: int
    seed: int
    loss_mode: LossMode

    def build_eval_features(
        self,
        cell_types: Sequence[str],
        sm_names: Sequence[str],
        smiles: Sequence[str],
    ) -> np.ndarray:
        base = self.feature_transform.transform(cell_types, sm_names, smiles)
        if self.target_stats is None:
            return base
        te = self.target_stats.transform_eval(cell_types, sm_names)
        return np.concatenate([base, te], axis=1)

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        return numpy_forward_mlp(x, self.arrays)

    def predict_from_metadata(
        self,
        cell_types: Sequence[str],
        sm_names: Sequence[str],
        smiles: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        x = self.build_eval_features(cell_types, sm_names, smiles)
        raw = self.predict_raw(x)
        if raw.ndim != 2 or raw.shape[1] != self.n_genes or not bool(np.isfinite(raw).all()):
            raise ValueError("予測配列の形状または有限性が不正です")
        return raw, raw.copy()

    def save(self, npz_path: Path, meta_path: Path) -> None:
        np.savez(npz_path, allow_pickle=False, **self.arrays)
        meta: dict[str, object] = {
            "model_family": "mlp_mrrmse",
            "loss_mode": self.loss_mode,
            "use_target_stats": self.target_stats is not None,
            "n_genes": self.n_genes,
            "seed": self.seed,
            "array_keys": sorted(self.arrays.keys()),
            "feature_transform": self.feature_transform.to_metadata(),
            "target_stats": (
                None if self.target_stats is None else self.target_stats.to_metadata()
            ),
        }
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, npz_path: Path, meta_path: Path) -> FittedP6Model:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ft = FittedFeatureTransform.from_metadata(
            cast(dict[str, object], meta["feature_transform"])
        )
        ts_raw = meta["target_stats"]
        ts = (
            None
            if ts_raw is None
            else TargetStatsEncoder.from_metadata(cast(dict[str, object], ts_raw))
        )
        expected_keys = tuple(sorted(expected_model_array_shapes("mlp_mrrmse", False)))
        with np.load(npz_path, allow_pickle=False) as loaded:
            if tuple(sorted(loaded.files)) != expected_keys:
                raise ValueError("model.npz のメンバーが契約と一致しません")
            arrays = {k: np.asarray(loaded[k], dtype=np.float64).copy() for k in expected_keys}
        return cls(
            feature_transform=ft,
            target_stats=ts,
            arrays=arrays,
            n_genes=int(meta["n_genes"]),
            seed=int(meta["seed"]),
            loss_mode=cast(LossMode, str(meta["loss_mode"])),
        )


def check_p6_label_independence(
    dataset: Dataset,
    splits: Sequence[Split],
    recipe: P6RecipeConfig,
    common: P6CommonConfig,
) -> dict[str, object]:
    """(1) 外側検証ラベル改変に対する不変性 と (2) 内側学習行の自己ラベル改変に対する不変性を検証する。"""
    y_base = dataset.y.copy()
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        y_perturbed = y_base.copy()
        y_perturbed[va_idx] = y_perturbed[va_idx] + 75.0 + np.abs(y_perturbed[va_idx])
        tr_ct = [dataset.cell_type[int(i)] for i in tr_idx]
        tr_sm = [dataset.sm_name[int(i)] for i in tr_idx]
        tr_smi = [dataset.smiles[int(i)] for i in tr_idx]
        va_ct = [dataset.cell_type[int(i)] for i in va_idx]
        va_sm = [dataset.sm_name[int(i)] for i in va_idx]
        va_smi = [dataset.smiles[int(i)] for i in va_idx]
        fold_seed = common.seed + fold_idx

        def build_one_fold(
            y_mat: np.ndarray,
            tr_i: np.ndarray = tr_idx,
            tr_c: list[str] = tr_ct,
            tr_s: list[str] = tr_sm,
            tr_m: list[str] = tr_smi,
            va_c: list[str] = va_ct,
            va_s: list[str] = va_sm,
            va_m: list[str] = va_smi,
            s: int = fold_seed,
        ) -> list[np.ndarray]:
            ft = fit_feature_transform(tr_c, tr_s, tr_m, FeatureSpec())
            x_tr = ft.transform(tr_c, tr_s, tr_m)
            x_va = ft.transform(va_c, va_s, va_m)
            if recipe.use_target_stats:
                enc, te_tr = fit_target_stats_inner_oof(
                    tr_c,
                    tr_s,
                    y_mat[tr_i],
                    n_components=common.te_svd_components,
                    inner_folds=common.inner_oof_folds,
                    seed=s,
                )
                te_va = enc.transform_eval(va_c, va_s)
                x_tr = np.concatenate([x_tr, te_tr], axis=1)
                x_va = np.concatenate([x_va, te_va], axis=1)
            return [x_tr, x_va]

        check_label_independence(build_one_fold, y_base, y_perturbed, atol=0.0)

    # 内側 OOF の自己ラベル独立性: fold 0 の各内側検証ブロック I_m のラベルを改変しても
    # I_m 自身の学習特徴量が 1 ビットも変化しないことを検証する
    self_checked_blocks = 0
    if recipe.use_target_stats:
        tr_idx0, _ = splits[0]
        tr_ct0 = [dataset.cell_type[int(i)] for i in tr_idx0]
        tr_sm0 = [dataset.sm_name[int(i)] for i in tr_idx0]
        y_tr0 = dataset.y[tr_idx0].copy()
        inner_splits = build_inner_oof_splits(
            len(tr_idx0), n_folds=common.inner_oof_folds, seed=common.seed
        )
        for _, in_va in inner_splits:
            y_self_pert = y_tr0.copy()
            y_self_pert[in_va] = y_self_pert[in_va] + 100.0 + np.abs(y_self_pert[in_va])

            def build_inner_block(
                y_mat: np.ndarray,
                block: np.ndarray = in_va,
            ) -> list[np.ndarray]:
                _, oof_feat = fit_target_stats_inner_oof(
                    tr_ct0,
                    tr_sm0,
                    y_mat,
                    n_components=common.te_svd_components,
                    inner_folds=common.inner_oof_folds,
                    seed=common.seed,
                )
                return [oof_feat[block]]

            check_label_independence(build_inner_block, y_tr0, y_self_pert, atol=0.0)
            self_checked_blocks += 1

    return {
        "checked_outer_folds": len(splits),
        "checked_inner_self_blocks": self_checked_blocks,
        "use_target_stats": recipe.use_target_stats,
        "inner_oof_folds": common.inner_oof_folds,
        "te_svd_components": common.te_svd_components,
    }


def _check_p6_export_label_independence(
    dataset: Dataset,
    recipe: P6RecipeConfig,
    common: P6CommonConfig,
) -> dict[str, object]:
    splits = build_splits(dataset, experiment.MAIN_SPLIT, seed=common.seed)
    return check_p6_label_independence(dataset, splits, recipe, common)


def build_p6_source_spec(
    comp_dir: Path,
    dataset: Dataset,
    recipe: P6RecipeConfig,
    common: P6CommonConfig,
    *,
    split_name: str,
    plan_file: str = P6_PLAN_NAME,
) -> SourceSpec:
    files: list[str] = list(P6_SOURCE_FILES)
    if plan_file not in files:
        files.append(plan_file)
    return SourceSpec(
        root=comp_dir,
        files=tuple(sorted(files)),
        settings={
            "common": common.to_dict(),
            "recipe": recipe.to_dict(),
            "split_version": split_name,
        },
        import_roots=("src",),
        execution=ExecutionContract(
            data_hash=dataset.data_hash,
            training={
                "recipe": recipe.name,
                "recipe_config": recipe.to_dict(),
                "common": common.to_dict(),
                "split_version": split_name,
                "file_hashes": dataset.file_hashes,
            },
        ),
    )


def build_p6_export_contract(dataset: Dataset) -> ArtifactContract:
    shapes = expected_model_array_shapes("mlp_mrrmse", False)
    npz_members = {
        key: ArraySchema(shape=shape, dtype="float64", finite="all")
        for key, shape in shapes.items()
    }
    expected_ids = [str(int(v)) for v in dataset.test_id.tolist()]
    meta_keys = (
        "array_keys",
        "feature_transform",
        "loss_mode",
        "model_family",
        "n_genes",
        "seed",
        "target_stats",
        "use_target_stats",
    )
    return ArtifactContract(
        rules={
            "model.npz": NpzSchema(members=npz_members, exact_members=True),
            "model_meta.json": JsonSchema(required_keys=meta_keys, allowed_keys=meta_keys),
            "submission.csv": TableSchema(
                columns=dataset.submission_columns,
                id_column="id",
                unique_id=True,
                expected_ids=expected_ids,
                expected_rows=dataset.n_test,
                non_null_columns=("id",),
            ),
        },
        roles={
            "model.npz": "model",
            "model_meta.json": "model",
            "submission.csv": "submission",
        },
        allow_extra=False,
    )


def run_p6_cv_recipe(
    recipe_name: str,
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = P6_PLAN_NAME,
    attempt: str | None = None,
) -> ExperimentRecord:
    bundle = load_p6_plan(comp_dir, plan_file)
    if recipe_name not in bundle.recipes:
        raise KeyError(f"未定義の P6 レシピです: {recipe_name!r}")
    recipe = bundle.recipes[recipe_name]
    run_id = experiment.format_run_id(recipe_name, attempt, split_name=bundle.split_version)

    dataset = load_dataset(comp_dir / "data")
    splits = build_splits(dataset, bundle.split_version, seed=bundle.common.seed)
    roles = split_roles(dataset.n_train, splits)
    split_hash = array_sha256(roles)
    valid_mask = (roles == 2).any(axis=0)
    assess = experiment.make_assess_oof(dataset, splits)
    cv_contract = experiment.build_cv_contract(dataset)

    store = RunStore(comp_dir)
    source = build_p6_source_spec(
        comp_dir,
        dataset,
        recipe,
        bundle.common,
        split_name=bundle.split_version,
        plan_file=plan_file,
    )
    plan_for_gate = bundle.to_selection_plan(attempt=attempt)

    t0 = time.perf_counter()
    with reserve_cv(store, run_id, source, {}, plan_for_gate) as (reservation, start):
        assert start.recorder is not None
        start.recorder.run(
            "split_no_target_celltype_compound_overlap",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: verify_no_target_pair_overlap(dataset, splits),
        )
        start.recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": dataset.data_hash, "split_hash": split_hash},
            check=lambda: check_p6_label_independence(dataset, splits, recipe, bundle.common),
        )

        oof = np.full((dataset.n_train, dataset.n_genes), np.nan, dtype=np.float64)
        test_preds = np.zeros((dataset.n_test, dataset.n_genes), dtype=np.float64)
        raw_blocks: list[np.ndarray] = []
        fold_scores: list[float] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            tr_ct = [dataset.cell_type[int(i)] for i in tr_idx]
            tr_sm = [dataset.sm_name[int(i)] for i in tr_idx]
            tr_smi = [dataset.smiles[int(i)] for i in tr_idx]
            va_ct = [dataset.cell_type[int(i)] for i in va_idx]
            va_sm = [dataset.sm_name[int(i)] for i in va_idx]
            va_smi = [dataset.smiles[int(i)] for i in va_idx]

            ft = fit_feature_transform(tr_ct, tr_sm, tr_smi, FeatureSpec())
            x_tr = ft.transform(tr_ct, tr_sm, tr_smi)
            x_va = ft.transform(va_ct, va_sm, va_smi)
            x_te = ft.transform(dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles)
            if recipe.use_target_stats:
                enc, te_tr = fit_target_stats_inner_oof(
                    tr_ct,
                    tr_sm,
                    dataset.y[tr_idx],
                    n_components=bundle.common.te_svd_components,
                    inner_folds=bundle.common.inner_oof_folds,
                    seed=bundle.common.seed + fold_idx,
                )
                x_tr = np.concatenate([x_tr, te_tr], axis=1)
                x_va = np.concatenate([x_va, enc.transform_eval(va_ct, va_sm)], axis=1)
                x_te = np.concatenate(
                    [x_te, enc.transform_eval(dataset.test_cell_type, dataset.test_sm_name)],
                    axis=1,
                )

            arrays = _train_p6_mlp(
                x_tr,
                dataset.y[tr_idx],
                common=bundle.common,
                loss_mode=recipe.loss_mode,
                seed=bundle.common.seed + fold_idx,
            )
            raw_va = numpy_forward_mlp(x_va, arrays)
            raw_te = numpy_forward_mlp(x_te, arrays)
            raw_blocks.append(raw_va)
            raw_blocks.append(raw_te)
            oof[va_idx] = raw_va
            test_preds += raw_te / float(len(splits))
            fold_scores.append(mrrmse(dataset.y[va_idx], raw_va))

        raw_concat = np.concatenate(raw_blocks, axis=0)
        start.recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": dataset.data_hash, "raw_preds": array_sha256(raw_concat)},
            check=lambda: experiment.check_finite_before_postprocess(
                raw_blocks, expected_cols=dataset.n_genes
            ),
        )

        oof_score = mrrmse(dataset.y[valid_mask], oof[valid_mask])
        elapsed = round(time.perf_counter() - t0, 3)

        record = ExperimentRecord(
            competition_id="096",
            run_id=run_id,
            split_version=bundle.split_version,
            metric=bundle.metric,
            greater_is_better=bundle.higher_is_better,
            data_version="de_train-v1",
            fold_scores=fold_scores,
            oof_score=oof_score,
            model=f"p6_mlp_inner_oof:{recipe.name}",
            seed=bundle.common.seed,
            data_hash=dataset.data_hash,
            split_hash=split_hash,
            code_version=code_version(REPO_ROOT),
            hypothesis=recipe.description,
            changed_one_thing=recipe.description,
            params={
                "recipe": recipe.to_dict(),
                "common": bundle.common.to_dict(),
                "runtime_env": runtime_environment_info(),
            },
            runtime_sec=elapsed,
        )

        def write_outputs(out_dir: Path) -> None:
            np.save(out_dir / "oof.npy", oof)
            np.save(out_dir / "test_pred.npy", test_preds)

        publish_gated_cv(
            store,
            reservation,
            record,
            write_outputs,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=cv_contract,
            valid_masks={"oof.npy": valid_mask},
        )

    verify_cv_run(
        store,
        run_id,
        assess=assess,
        artifact_contract=cv_contract,
        valid_masks={"oof.npy": valid_mask},
        require_level="semantic_reverified",
    )
    return store.record(run_id)


def run_p6_selection(
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = P6_PLAN_NAME,
    attempt: str | None = None,
    receipt_path: Path | None = None,
) -> Selection:
    bundle = load_p6_plan(comp_dir, plan_file)
    dataset = load_dataset(comp_dir / "data")
    splits = build_splits(dataset, bundle.split_version, seed=bundle.common.seed)
    assess = experiment.make_assess_oof(dataset, splits)
    store = RunStore(comp_dir)
    selection = select_runs(store, bundle.to_selection_plan(attempt=attempt), assess)
    out = comp_dir / "outputs" / "selection-p6-r2.json" if receipt_path is None else receipt_path
    write_selection(out, selection)
    return selection


def run_p6_export(
    export_id: str,
    receipt_path: Path,
    *,
    comp_dir: Path = COMPETITION_DIR,
    plan_file: str = P6_PLAN_NAME,
    attempt: str | None = None,
) -> Path:
    bundle = load_p6_plan(comp_dir, plan_file)
    dataset = load_dataset(comp_dir / "data")
    splits = build_splits(dataset, bundle.split_version, seed=bundle.common.seed)
    assess = experiment.make_assess_oof(dataset, splits)
    store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)

    receipt_doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner_id = str(receipt_doc["winner"])
    recipe_key = winner_id if winner_id in bundle.recipes else winner_id.split("-", 1)[0]
    recipe = bundle.recipes[recipe_key]

    source = build_p6_source_spec(
        comp_dir,
        dataset,
        recipe,
        bundle.common,
        split_name=bundle.split_version,
        plan_file=plan_file,
    )
    export_contract = build_p6_export_contract(dataset)
    raw_holder: dict[str, np.ndarray] = {}

    def write_export(out_dir: Path, _winner: ExperimentRecord) -> None:
        ft = fit_feature_transform(
            dataset.cell_type, dataset.sm_name, dataset.smiles, FeatureSpec()
        )
        x_tr = ft.transform(dataset.cell_type, dataset.sm_name, dataset.smiles)
        ts: TargetStatsEncoder | None = None
        if recipe.use_target_stats:
            ts, te_tr = fit_target_stats_inner_oof(
                dataset.cell_type,
                dataset.sm_name,
                dataset.y,
                n_components=bundle.common.te_svd_components,
                inner_folds=bundle.common.inner_oof_folds,
                seed=bundle.common.seed,
            )
            x_tr = np.concatenate([x_tr, te_tr], axis=1)
        arrays = _train_p6_mlp(
            x_tr,
            dataset.y,
            common=bundle.common,
            loss_mode=recipe.loss_mode,
            seed=bundle.common.seed,
        )
        model = FittedP6Model(
            feature_transform=ft,
            target_stats=ts,
            arrays=arrays,
            n_genes=dataset.n_genes,
            seed=bundle.common.seed,
            loss_mode=recipe.loss_mode,
        )
        raw_test, final_test = model.predict_from_metadata(
            dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles
        )
        raw_holder["raw_test"] = raw_test
        model.save(out_dir / "model.npz", out_dir / "model_meta.json")
        write_submission(
            out_dir / "submission.csv", dataset.test_id, dataset.gene_names, final_test
        )

    def validate_outputs(out_dir: Path) -> None:
        _ = read_submission_matrix(out_dir / "submission.csv", dataset.test_id, dataset.gene_names)

    def check_outputs(out_dir: Path, recorder: CheckRecorder) -> None:
        recorder.run(
            "split_no_target_celltype_compound_overlap",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": dataset.data_hash},
            check=lambda: verify_no_target_pair_overlap(dataset, None),
        )
        recorder.run(
            "feature_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": dataset.data_hash},
            check=lambda: _check_p6_export_label_independence(dataset, recipe, bundle.common),
        )
        raw_test = raw_holder["raw_test"]
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": dataset.data_hash, "raw_test": array_sha256(raw_test)},
            check=lambda: experiment.check_finite_before_postprocess(
                [raw_test], expected_cols=dataset.n_genes
            ),
        )
        model_path = out_dir / "model.npz"
        meta_path = out_dir / "model_meta.json"
        sub_path = out_dir / "submission.csv"
        reloaded = FittedP6Model.load(model_path, meta_path)
        _, reloaded_pred = reloaded.predict_from_metadata(
            dataset.test_cell_type, dataset.test_sm_name, dataset.test_smiles
        )
        saved_sub = read_submission_matrix(sub_path, dataset.test_id, dataset.gene_names)
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=reloaded_pred,
            right=saved_sub,
            left_label="reloaded_p6_model",
            right_label="saved_submission",
            atol=1e-9,
            rtol=1e-9,
            subject_paths={
                "model.npz": model_path,
                "model_meta.json": meta_path,
                "submission.csv": sub_path,
            },
        )

    out_dir = publish_export(
        store,
        export_id,
        plan=plan,
        receipt=receipt_path,
        assess=assess,
        source=source,
        write=write_export,
        required_outputs=("model.npz", "model_meta.json", "submission.csv"),
        validate_outputs=validate_outputs,
        check_outputs=check_outputs,
        artifact_contract=export_contract,
    )
    export_store = RunStore(comp_dir / "outputs" / "exports")
    verify_export(
        export_store,
        export_id,
        artifact_contract=export_contract,
        require_level="semantic_reverified",
    )
    return out_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#096 P6 厳密内側 fold OOF アブレーション入口")
    parser.add_argument("--recipe", help="P6A-r2 / P6B-r2 / P6AB-r2")
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--plan", default=P6_PLAN_NAME)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--export", default=None)
    parser.add_argument("--receipt", default=None)
    args = parser.parse_args(argv)

    if args.recipe:
        rec = run_p6_cv_recipe(args.recipe, plan_file=args.plan, attempt=args.attempt)
        print(
            f"PUBLISHED P6 CV {rec.run_id}: {rec.metric}={rec.oof_score:.6f} "
            f"folds={[round(s, 6) for s in rec.fold_scores]} runtime={rec.runtime_sec}s"
        )
        return 0
    if args.select:
        receipt = Path(args.receipt) if args.receipt else None
        sel = run_p6_selection(plan_file=args.plan, attempt=args.attempt, receipt_path=receipt)
        print(f"SELECTED P6 winner={sel.winner} scores={sel.scores}")
        return 0
    if args.export:
        if not args.receipt:
            raise SystemExit("--export には --receipt が必要です")
        out_dir = run_p6_export(
            args.export, Path(args.receipt), plan_file=args.plan, attempt=args.attempt
        )
        print(f"PUBLISHED P6 EXPORT {args.export}: {out_dir}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
