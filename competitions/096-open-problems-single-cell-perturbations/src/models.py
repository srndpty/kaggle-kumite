"""#096 のモデル学習・推論・決定的保存/再ロード（Ridge / SVD+Ridge / PyTorch MRRMSE MLP）。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from features import FeatureSpec, FittedFeatureTransform
from scipy.special import erf
from torch import nn

ModelFamily = Literal["ridge", "mlp_mrrmse"]


def runtime_environment_info(device: torch.device | str | None = None) -> dict[str, object]:
    """学習デバイス・主要ライブラリ版・決定性設定を実行証跡用に返す。"""
    resolved = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    cuda_ver = getattr(torch.version, "cuda", None)
    return {
        "device": str(resolved),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
        "cuda_version": None if cuda_ver is None else str(cuda_ver),
        "numpy_version": str(np.__version__),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }


@dataclass(frozen=True)
class CommonConfig:
    seed: int
    n_folds: int
    ridge_alpha: float
    svd_components: int
    smiles_ngram_min: int
    smiles_ngram_max: int
    smiles_max_features: int
    mlp_hidden_dim: int
    mlp_dropout: float
    mlp_epochs: int
    mlp_batch_size: int
    mlp_lr: float
    mlp_weight_decay: float
    mrrmse_eps: float
    full_refit_rule: str

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "n_folds": self.n_folds,
            "ridge_alpha": self.ridge_alpha,
            "svd_components": self.svd_components,
            "smiles_ngram_min": self.smiles_ngram_min,
            "smiles_ngram_max": self.smiles_ngram_max,
            "smiles_max_features": self.smiles_max_features,
            "mlp_hidden_dim": self.mlp_hidden_dim,
            "mlp_dropout": self.mlp_dropout,
            "mlp_epochs": self.mlp_epochs,
            "mlp_batch_size": self.mlp_batch_size,
            "mlp_lr": self.mlp_lr,
            "mlp_weight_decay": self.mlp_weight_decay,
            "mrrmse_eps": self.mrrmse_eps,
            "full_refit_rule": self.full_refit_rule,
        }


@dataclass(frozen=True)
class RecipeConfig:
    name: str
    description: str
    model_family: ModelFamily
    exclude_control: bool = False
    use_svd_target: bool = False
    use_smiles_tfidf: bool = False
    ridge_alpha: float | None = None
    svd_components: int | None = None
    mlp_hidden_dim: int | None = None
    mlp_epochs: int | None = None

    def feature_spec(self, common: CommonConfig) -> FeatureSpec:
        return FeatureSpec(
            use_smiles_tfidf=self.use_smiles_tfidf,
            smiles_ngram_min=common.smiles_ngram_min,
            smiles_ngram_max=common.smiles_ngram_max,
            smiles_max_features=common.smiles_max_features,
        )

    def effective_alpha(self, common: CommonConfig) -> float:
        return common.ridge_alpha if self.ridge_alpha is None else self.ridge_alpha

    def effective_svd_components(self, common: CommonConfig) -> int:
        return common.svd_components if self.svd_components is None else self.svd_components

    def effective_hidden_dim(self, common: CommonConfig) -> int:
        return common.mlp_hidden_dim if self.mlp_hidden_dim is None else self.mlp_hidden_dim

    def effective_epochs(self, common: CommonConfig) -> int:
        return common.mlp_epochs if self.mlp_epochs is None else self.mlp_epochs

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "model_family": self.model_family,
            "exclude_control": self.exclude_control,
            "use_svd_target": self.use_svd_target,
            "use_smiles_tfidf": self.use_smiles_tfidf,
            "ridge_alpha": self.ridge_alpha,
            "svd_components": self.svd_components,
            "mlp_hidden_dim": self.mlp_hidden_dim,
            "mlp_epochs": self.mlp_epochs,
        }


def _solve_ridge_svd(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """閉形式 SVD による決定的 Multi-Output Ridge 回帰（切片あり）。"""
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError(f"ridge_alpha は正の有限値が必要です: {alpha}")
    x_mean = np.mean(x, axis=0, keepdims=True)
    y_mean = np.mean(y, axis=0, keepdims=True)
    xc = x - x_mean
    yc = y - y_mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    shrink = s / (s * s + alpha)
    # W = V @ diag(shrink) @ U^T @ Yc
    weights = (vt.T * shrink) @ (u.T @ yc)
    bias = (y_mean - x_mean @ weights).reshape(-1)
    return weights.astype(np.float64, copy=False), bias.astype(np.float64, copy=False)


class MrrmseMlp(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.act = nn.GELU(approximate="none")
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.ln(self.fc1(x))))
        return self.fc2(h)


def _numpy_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _numpy_layernorm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def numpy_forward_mlp(x: np.ndarray, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """学習済み MLP 重み辞書による決定的な float64 NumPy 順伝播。"""
    h = np.asarray(x, dtype=np.float64) @ arrays["fc1_w"].T + arrays["fc1_b"]
    h = _numpy_layernorm(h, arrays["ln_w"], arrays["ln_b"], eps=1e-5)
    h = _numpy_gelu(h)
    return np.asarray(h @ arrays["fc2_w"].T + arrays["fc2_b"], dtype=np.float64)


def _train_mlp_mrrmse(
    x: np.ndarray,
    y: np.ndarray,
    *,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    eps: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """行単位 MRRMSE 損失を直接最小化する軽量 MLP を学習し、重みを float64 辞書で返す。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_samples, in_dim = x.shape
    out_dim = y.shape[1]
    model = MrrmseMlp(in_dim, hidden_dim, out_dim, dropout).to(device)
    with torch.no_grad():
        mean_y = torch.as_tensor(np.mean(y, axis=0), dtype=torch.float32, device=device)
        model.fc2.bias.copy_(mean_y)

    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    eff_batch = max(1, min(batch_size, n_samples))
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, eff_batch):
            idx = perm[start : start + eff_batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_t[idx])
            diff = pred - y_t[idx]
            loss = torch.sqrt(torch.mean(diff * diff, dim=1) + eps).mean()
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
class FittedModel:
    """pickle 不使用で保存・再ロード可能な学習済みモデル。"""

    model_family: ModelFamily
    use_svd_target: bool
    feature_transform: FittedFeatureTransform
    arrays: dict[str, np.ndarray]
    n_genes: int
    seed: int

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        """後処理・逆変換前の生予測を返す（pre_postprocess 検査対象）。"""
        xf = np.asarray(x, dtype=np.float64)
        if self.model_family == "ridge":
            raw = xf @ self.arrays["weights"] + self.arrays["bias"]
        elif self.model_family == "mlp_mrrmse":
            h = xf @ self.arrays["fc1_w"].T + self.arrays["fc1_b"]
            h = _numpy_layernorm(h, self.arrays["ln_w"], self.arrays["ln_b"], eps=1e-5)
            h = _numpy_gelu(h)
            raw = h @ self.arrays["fc2_w"].T + self.arrays["fc2_b"]
        else:
            raise ValueError(f"未知の model_family です: {self.model_family!r}")
        return np.asarray(raw, dtype=np.float64)

    def postprocess(self, raw: np.ndarray) -> np.ndarray:
        """生予測を最終的な遺伝子発現変化空間 (n, n_genes) へ変換する。"""
        arr = np.asarray(raw, dtype=np.float64)
        out = arr @ self.arrays["vt"] + self.arrays["mean_y"] if self.use_svd_target else arr.copy()
        if out.ndim != 2 or out.shape[1] != self.n_genes:
            raise ValueError(f"後処理後の形状が不正です: {out.shape} (期待列数 {self.n_genes})")
        if not bool(np.isfinite(out).all()):
            raise ValueError("後処理後の予測に NaN または Inf が含まれています")
        return out

    def predict_from_metadata(
        self,
        cell_types: tuple[str, ...] | list[str],
        sm_names: tuple[str, ...] | list[str],
        smiles: tuple[str, ...] | list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """メタ列から特徴変換・生予測・後処理を実行し (raw, final) を返す。"""
        x = self.feature_transform.transform(cell_types, sm_names, smiles)
        raw = self.predict_raw(x)
        final = self.postprocess(raw)
        return raw, final

    def save(self, npz_path: Path, meta_path: Path) -> None:
        np.savez(npz_path, allow_pickle=False, **self.arrays)
        meta: dict[str, object] = {
            "model_family": self.model_family,
            "use_svd_target": self.use_svd_target,
            "n_genes": self.n_genes,
            "seed": self.seed,
            "array_keys": sorted(self.arrays.keys()),
            "feature_transform": self.feature_transform.to_metadata(),
        }
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, npz_path: Path, meta_path: Path) -> FittedModel:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("model_meta.json のルートがオブジェクトではありません")
        family_raw = meta["model_family"]
        if family_raw not in ("ridge", "mlp_mrrmse"):
            raise ValueError(f"未知の model_family です: {family_raw!r}")
        family: ModelFamily = family_raw
        use_svd = bool(meta["use_svd_target"])
        n_genes = int(meta["n_genes"])
        seed = int(meta["seed"])
        ft_raw = meta["feature_transform"]
        if not isinstance(ft_raw, dict):
            raise ValueError("feature_transform がオブジェクトではありません")
        ft = FittedFeatureTransform.from_metadata(ft_raw)
        expected_keys = expected_model_array_keys(family, use_svd)
        with np.load(npz_path, allow_pickle=False) as loaded:
            actual_keys = tuple(sorted(loaded.files))
            if actual_keys != expected_keys:
                raise ValueError(
                    f"model.npz のメンバーが契約と一致しません: {actual_keys} != {expected_keys}"
                )
            arrays = {k: np.asarray(loaded[k], dtype=np.float64).copy() for k in actual_keys}
        return cls(
            model_family=family,
            use_svd_target=use_svd,
            feature_transform=ft,
            arrays=arrays,
            n_genes=n_genes,
            seed=seed,
        )


def expected_model_array_shapes(
    model_family: ModelFamily, use_svd_target: bool
) -> dict[str, tuple[int | None, ...]]:
    """レシピごとの model.npz 必須メンバー名と期待ランク（次元）。"""
    if model_family == "ridge":
        if use_svd_target:
            return {
                "bias": (None,),
                "mean_y": (None,),
                "vt": (None, None),
                "weights": (None, None),
            }
        return {"bias": (None,), "weights": (None, None)}
    if model_family == "mlp_mrrmse":
        return {
            "fc1_b": (None,),
            "fc1_w": (None, None),
            "fc2_b": (None,),
            "fc2_w": (None, None),
            "ln_b": (None,),
            "ln_w": (None,),
        }
    raise ValueError(f"未知の model_family です: {model_family!r}")


def expected_model_array_keys(model_family: ModelFamily, use_svd_target: bool) -> tuple[str, ...]:
    """レシピごとの model.npz 必須メンバー名（ソート済み）。"""
    return tuple(sorted(expected_model_array_shapes(model_family, use_svd_target)))


def fit_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_transform: FittedFeatureTransform,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    seed: int,
) -> FittedModel:
    """単一学習セットからレシピどおりにモデルを学習して返す。"""
    n_train, _ = x_train.shape
    n_genes = y_train.shape[1]
    if n_train < 2:
        raise ValueError(f"学習行数が不足しています: {n_train}")

    if recipe.model_family == "ridge":
        alpha = recipe.effective_alpha(common)
        if recipe.use_svd_target:
            mean_y = np.mean(y_train, axis=0)
            yc = y_train - mean_y
            _, _, vt_full = np.linalg.svd(yc, full_matrices=False)
            k = min(recipe.effective_svd_components(common), vt_full.shape[0])
            vt = vt_full[:k].astype(np.float64, copy=True)
            z_train = yc @ vt.T
            weights, bias = _solve_ridge_svd(x_train, z_train, alpha)
            arrays = {
                "weights": weights,
                "bias": bias,
                "vt": vt,
                "mean_y": mean_y.astype(np.float64),
            }
        else:
            weights, bias = _solve_ridge_svd(x_train, y_train, alpha)
            arrays = {"weights": weights, "bias": bias}
        return FittedModel(
            model_family="ridge",
            use_svd_target=recipe.use_svd_target,
            feature_transform=feature_transform,
            arrays=arrays,
            n_genes=n_genes,
            seed=seed,
        )

    if recipe.model_family == "mlp_mrrmse":
        if recipe.use_svd_target:
            raise ValueError("mlp_mrrmse では use_svd_target=True は未対応です")
        arrays = _train_mlp_mrrmse(
            x_train,
            y_train,
            hidden_dim=recipe.effective_hidden_dim(common),
            dropout=common.mlp_dropout,
            epochs=recipe.effective_epochs(common),
            batch_size=common.mlp_batch_size,
            lr=common.mlp_lr,
            weight_decay=common.mlp_weight_decay,
            eps=common.mrrmse_eps,
            seed=seed,
        )
        return FittedModel(
            model_family="mlp_mrrmse",
            use_svd_target=False,
            feature_transform=feature_transform,
            arrays=arrays,
            n_genes=n_genes,
            seed=seed,
        )

    raise ValueError(f"未知の model_family です: {recipe.model_family!r}")
