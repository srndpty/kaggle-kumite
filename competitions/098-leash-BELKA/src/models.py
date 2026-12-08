"""#098 leash-BELKA のモデル群（LightGBM / MLP / SMILES 1D-CNN / 分子グラフ MPNN）。

全モデルで以下を統一する:
1. 生スコア（ロジット）を返してから `assert_finite_logits` → `logits_to_probs` で確率 `[0, 1]` に変換する。
   これにより、クリップや確率変換の前に異常値（NaN/Inf）を検出する `pre_postprocess` 境界を厳守する。
2. 全モデル族で保存・再ロード・再予測（`export_reload` パリティ検証）をサポートする。
3. 分子グラフ MPNN は PyTorch 標準演算（`index_add_`）のみで実装し、追加の外部グラフライブラリに依存しない。
"""

from __future__ import annotations

import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from features import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    FeatureMode,
    extract_tabular_features,
    smiles_to_graph,
)
from metric import PROTEIN_NAMES, mean_average_precision
from prepare import SMILES_VOCAB_SIZE, BelkaDataset, decode_smiles_row

ModelFamily = Literal["lgbm", "mlp", "smiles_cnn", "mol_mpnn", "blend"]


@dataclass(frozen=True)
class CommonConfig:
    """全レシピ共通の実験設定。"""

    seed: int = 42
    n_folds: int = 5
    cache_name: str = "belka_snapshot_v1"
    nonshare_per_fold: int = 20_000
    share_per_fold: int = 40_000
    train_pool_size: int = 300_000

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "n_folds": self.n_folds,
            "cache_name": self.cache_name,
            "nonshare_per_fold": self.nonshare_per_fold,
            "share_per_fold": self.share_per_fold,
            "train_pool_size": self.train_pool_size,
        }


@dataclass(frozen=True)
class RecipeConfig:
    """1 実験レシピの構成。"""

    recipe_id: str
    family: ModelFamily
    feature_mode: FeatureMode | Literal["blend"]
    params: dict[str, Any]
    parents: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_id": self.recipe_id,
            "family": self.family,
            "feature_mode": self.feature_mode,
            "params": self.params,
            "parents": list(self.parents),
            "weights": list(self.weights),
        }


def runtime_environment_info() -> dict[str, str]:
    """実行環境情報を返す。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "lightgbm": lgb.__version__,
        "torch": torch.__version__,
        "device": device,
        "gpu": gpu,
    }


def set_all_seeds(seed: int) -> None:
    """NumPy / PyTorch の乱数シードを固定する。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_finite_logits(raw_logits: np.ndarray, *, label: str = "raw_logits") -> dict[str, float]:
    """後処理（sigmoid / クリップ）前の境界で有限性と形状を検査する。"""
    arr = np.asarray(raw_logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{label}: 形状 (N, 3) が必要です: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"{label}: 非有限値（NaN/Inf）が {bad} 件検出されました")
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def logits_to_probs(raw_logits: np.ndarray) -> np.ndarray:
    """有限性検査済みのロジットを確率 [0, 1] へ変換する。"""
    assert_finite_logits(raw_logits, label="pre_sigmoid_logits")
    clipped = np.clip(np.asarray(raw_logits, dtype=np.float64), -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-clipped))
    return probs.astype(np.float64)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """確率配列 [0, 1] をロジットへ変換する（ブレンド用）。"""
    p = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("probs に非有限値が含まれています")
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


# ---------------------------------------------------------------------------
# 1. LightGBM（3 タンパク質独立二値分類）
# ---------------------------------------------------------------------------


def _split_inner_val_indices(
    n_tr: int, seed: int, val_frac: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """外側学習行のみから決定論的に内側学習/検証インデックスを分割する（外側検証ラベル非依存）。"""
    rng = np.random.default_rng(seed + 9999)
    perm = rng.permutation(n_tr)
    n_val = max(1, min(n_tr - 1, round(n_tr * val_frac)))
    in_va = np.sort(perm[:n_val])
    in_tr = np.sort(perm[n_val:])
    return in_tr, in_va


def fit_predict_lgbm_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray | None,
    x_te: np.ndarray,
    params: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """1 fold 分の LightGBM（3 タンパク質個別）を学習し、検証・テストの生ロジットとモデル文字列を返す。

    `checkpoint_mode`:
    - `"fixed"`（既定）: 外側検証ラベルを一切参照せず、事前固定の `num_boost_round` で学習する。
    - `"inner_val"`: 外側学習行のみを内側分割し、内側検証で early stopping 後に全学習行で再学習する。
    - `"outer_val"`: 既存 historical run 互換（外側検証 fold で early stopping。選択バイアスあり）。
    """
    n_va = x_va.shape[0]
    n_te = x_te.shape[0]
    va_logits = np.zeros((n_va, 3), dtype=np.float64)
    te_logits = np.zeros((n_te, 3), dtype=np.float64)
    model_strs: dict[str, str] = {}
    best_iters: dict[str, int] = {}

    checkpoint_mode = str(params.get("checkpoint_mode", "fixed"))
    if checkpoint_mode not in ("fixed", "inner_val", "outer_val"):
        raise ValueError(f"未対応の checkpoint_mode です: {checkpoint_mode!r}")
    num_boost_round = int(params.get("num_boost_round", 600))
    early_stopping_rounds = int(params.get("early_stopping_rounds", 50))
    lgb_params: dict[str, Any] = {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",
        "learning_rate": float(params.get("learning_rate", 0.05)),
        "num_leaves": int(params.get("num_leaves", 63)),
        "min_child_samples": int(params.get("min_child_samples", 50)),
        "subsample": float(params.get("subsample", 0.8)),
        "subsample_freq": 1,
        "colsample_bytree": float(params.get("colsample_bytree", 0.5)),
        "reg_alpha": float(params.get("reg_alpha", 1.0)),
        "reg_lambda": float(params.get("reg_lambda", 5.0)),
        "n_jobs": int(params.get("n_jobs", -1)),
        "verbose": -1,
        "force_col_wise": True,
    }

    for p_idx, pname in enumerate(PROTEIN_NAMES):
        p_params = dict(lgb_params)
        p_params["seed"] = seed + p_idx * 101
        if checkpoint_mode == "fixed":
            dtrain = lgb.Dataset(x_tr, label=y_tr[:, p_idx], free_raw_data=False)
            booster = lgb.train(p_params, dtrain, num_boost_round=num_boost_round)
            best_iter = num_boost_round
        elif checkpoint_mode == "inner_val":
            in_tr, in_va = _split_inner_val_indices(x_tr.shape[0], seed + p_idx * 101)
            d_in_tr = lgb.Dataset(x_tr[in_tr], label=y_tr[in_tr, p_idx], free_raw_data=False)
            d_in_va = lgb.Dataset(
                x_tr[in_va], label=y_tr[in_va, p_idx], reference=d_in_tr, free_raw_data=False
            )
            probe = lgb.train(
                p_params,
                d_in_tr,
                num_boost_round=num_boost_round,
                valid_sets=[d_in_va],
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
            best_iter = int(probe.best_iteration) if probe.best_iteration > 0 else num_boost_round
            dtrain_full = lgb.Dataset(x_tr, label=y_tr[:, p_idx], free_raw_data=False)
            booster = lgb.train(p_params, dtrain_full, num_boost_round=best_iter)
        else:
            if y_va is None:
                raise ValueError("checkpoint_mode='outer_val' には y_va が必要です")
            dtrain = lgb.Dataset(x_tr, label=y_tr[:, p_idx], free_raw_data=False)
            dval = lgb.Dataset(x_va, label=y_va[:, p_idx], reference=dtrain, free_raw_data=False)
            booster = lgb.train(
                p_params,
                dtrain,
                num_boost_round=num_boost_round,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
            best_iter = (
                int(booster.best_iteration) if booster.best_iteration > 0 else num_boost_round
            )

        va_logits[:, p_idx] = np.asarray(
            booster.predict(x_va, num_iteration=best_iter, raw_score=True), dtype=np.float64
        )
        te_logits[:, p_idx] = np.asarray(
            booster.predict(x_te, num_iteration=best_iter, raw_score=True), dtype=np.float64
        )
        model_strs[pname] = booster.model_to_string(num_iteration=best_iter)
        best_iters[pname] = best_iter

    artifact = {
        "family": "lgbm",
        "checkpoint_mode": checkpoint_mode,
        "models": model_strs,
        "best_iters": best_iters,
    }
    return va_logits, te_logits, artifact


def predict_lgbm_from_artifact(artifact: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """保存済み LightGBM モデル文字列から生ロジット (N, 3) を推論する。"""
    models = cast(dict[str, str], artifact["models"])
    out = np.zeros((x.shape[0], 3), dtype=np.float64)
    for p_idx, pname in enumerate(PROTEIN_NAMES):
        booster = lgb.Booster(model_str=models[pname])
        out[:, p_idx] = np.asarray(booster.predict(x, raw_score=True), dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# 2. PyTorch ニューラルモデル群（MLP / SMILES 1D-CNN / 分子グラフ MPNN）
# ---------------------------------------------------------------------------


class EcfpMLP(nn.Module):
    """ECFP4 入力の 3 出力マルチタスク MLP。"""

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 512, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(x))


class ResidualConvBlock(nn.Module):
    """SMILES 1D-CNN 用の残差畳み込みブロック。"""

    def __init__(self, channels: int, kernel_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.silu(x + h)


class SmilesCNN(nn.Module):
    """SMILES トークン列を直接入力するマルチスケール 1D-CNN（3 出力マルチタスク + 任意 ECFP4 補助ヘッド）。"""

    def __init__(
        self,
        vocab_size: int = SMILES_VOCAB_SIZE,
        embed_dim: int = 64,
        channels: int = 192,
        dropout: float = 0.15,
        aux_ecfp_dim: int = 0,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.stem = nn.Sequential(
            nn.Conv1d(embed_dim, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.block1 = ResidualConvBlock(channels, kernel_size=5, dropout=dropout)
        self.block2 = ResidualConvBlock(channels, kernel_size=7, dropout=dropout)
        self.block3 = ResidualConvBlock(channels, kernel_size=3, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, 3),
        )
        self.aux_ecfp_head: nn.Linear | None = (
            nn.Linear(channels * 2, aux_ecfp_dim) if aux_ecfp_dim > 0 else None
        )

    def _encode(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (tokens != 0).unsqueeze(1)  # (B, 1, L)
        x = self.emb(tokens).transpose(1, 2)  # (B, E, L)
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        mask_f = mask.to(h.dtype)
        mean_pool = (h * mask_f).sum(dim=2) / mask_f.sum(dim=2).clamp(min=1.0)
        max_pool = h.masked_fill(~mask, -1e9).max(dim=2).values
        return torch.cat([mean_pool, max_pool], dim=1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        feat = self._encode(tokens)
        return cast(torch.Tensor, self.head(feat))

    def forward_with_aux(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        feat = self._encode(tokens)
        binds_logits = cast(torch.Tensor, self.head(feat))
        aux_logits = (
            cast(torch.Tensor, self.aux_ecfp_head(feat)) if self.aux_ecfp_head is not None else None
        )
        return binds_logits, aux_logits


class MolMPNN(nn.Module):
    """PyTorch 標準演算のみで実装したエッジ条件付きメッセージパッシング GNN（3 出力）。"""

    def __init__(
        self,
        node_dim: int = ATOM_FEAT_DIM,
        edge_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_in = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.SiLU(),
        )
        self.msg_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.upd_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                )
                for _ in range(num_layers)
            ]
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_attr: torch.Tensor,
        batch_idx: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        h = self.node_in(node_x)
        e = (
            self.edge_in(edge_attr)
            if edge_attr.shape[0] > 0
            else torch.zeros((0, h.shape[1]), device=h.device, dtype=h.dtype)
        )

        for msg_fn, upd_fn in zip(self.msg_layers, self.upd_layers, strict=True):
            agg = torch.zeros_like(h)
            if edge_src.numel() > 0:
                m = msg_fn(torch.cat([h[edge_src], e], dim=1))
                agg.index_add_(0, edge_dst, m)
            h = h + self.drop(upd_fn(torch.cat([h, agg], dim=1)))

        # Global mean + sum-normalized pooling (torch scatter_reduce 互換のため index_add_ + max)
        mean_pool = torch.zeros((num_graphs, h.shape[1]), device=h.device, dtype=h.dtype)
        counts = torch.zeros((num_graphs, 1), device=h.device, dtype=h.dtype)
        mean_pool.index_add_(0, batch_idx, h)
        counts.index_add_(0, batch_idx, torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype))
        mean_pool = mean_pool / counts.clamp(min=1.0)

        max_pool = torch.full((num_graphs, h.shape[1]), -1e9, device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(
            0,
            batch_idx.unsqueeze(1).expand(-1, h.shape[1]),
            h,
            reduce="amax",
            include_self=True,
        )
        return cast(torch.Tensor, self.head(torch.cat([mean_pool, max_pool], dim=1)))


# ---------------------------------------------------------------------------
# 分子グラフの高速 CSR メモリキャッシュ（MPNN 用）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompactGraphStore:
    """全分子グラフを平坦 CSR 配列で保持し、バッチ切り出しを高速化するコンテナ。"""

    node_x: np.ndarray  # (sum_nodes, ATOM_FEAT_DIM) float32
    edge_src: np.ndarray  # (sum_edges,) int32 (グラフ内ローカル頂点番号)
    edge_dst: np.ndarray  # (sum_edges,) int32
    edge_attr: np.ndarray  # (sum_edges, BOND_FEAT_DIM) float32
    node_ptr: np.ndarray  # (N + 1,) int64
    edge_ptr: np.ndarray  # (N + 1,) int64


def _graph_chunk_worker(
    args: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """SMILES トークンチャンクを並列にグラフ平坦配列へ変換するワーカー。"""
    toks, lens = args
    n = toks.shape[0]
    nodes_list: list[np.ndarray] = []
    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    attr_list: list[np.ndarray] = []
    node_counts = np.zeros(n, dtype=np.int32)
    edge_counts = np.zeros(n, dtype=np.int32)
    for i in range(n):
        s = decode_smiles_row(toks[i], int(lens[i]))
        nx, es, ed, ea = smiles_to_graph(s)
        nodes_list.append(nx)
        node_counts[i] = nx.shape[0]
        edge_counts[i] = es.size
        if es.size > 0:
            src_list.append(es.astype(np.int32))
            dst_list.append(ed.astype(np.int32))
            attr_list.append(ea)
    return (
        np.vstack(nodes_list),
        np.concatenate(src_list) if src_list else np.zeros(0, dtype=np.int32),
        np.concatenate(dst_list) if dst_list else np.zeros(0, dtype=np.int32),
        np.vstack(attr_list) if attr_list else np.zeros((0, BOND_FEAT_DIM), dtype=np.float32),
        node_counts,
        edge_counts,
    )


def build_compact_graph_store(
    smiles_tok: np.ndarray,
    smiles_len: np.ndarray,
    *,
    workers: int | None = None,
) -> CompactGraphStore:
    """トークン配列から全分子の CompactGraphStore を並列構築する。"""
    n = smiles_tok.shape[0]
    n_workers = workers if workers is not None else min(16, max(1, (os.cpu_count() or 4) // 2))
    if n < 2000 or n_workers <= 1:
        parts = [_graph_chunk_worker((smiles_tok, smiles_len))]
    else:
        chunk_size = max(1000, (n + n_workers * 4 - 1) // (n_workers * 4))
        tasks = [
            (smiles_tok[s : s + chunk_size], smiles_len[s : s + chunk_size])
            for s in range(0, n, chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            parts = list(pool.map(_graph_chunk_worker, tasks))

    node_x = np.vstack([p[0] for p in parts])
    edge_src = (
        np.concatenate([p[1] for p in parts])
        if any(p[1].size > 0 for p in parts)
        else np.zeros(0, dtype=np.int32)
    )
    edge_dst = (
        np.concatenate([p[2] for p in parts])
        if any(p[2].size > 0 for p in parts)
        else np.zeros(0, dtype=np.int32)
    )
    edge_attr = (
        np.vstack([p[3] for p in parts if p[3].shape[0] > 0])
        if any(p[3].shape[0] > 0 for p in parts)
        else np.zeros((0, BOND_FEAT_DIM), dtype=np.float32)
    )
    node_counts = np.concatenate([p[4] for p in parts])
    edge_counts = np.concatenate([p[5] for p in parts])
    node_ptr = np.zeros(n + 1, dtype=np.int64)
    edge_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(node_counts, out=node_ptr[1:])
    np.cumsum(edge_counts, out=edge_ptr[1:])
    return CompactGraphStore(
        node_x=node_x,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_attr=edge_attr,
        node_ptr=node_ptr,
        edge_ptr=edge_ptr,
    )


def slice_graph_batch(
    store: CompactGraphStore, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CompactGraphStore から指定分子インデックス群のバッチグラフを切り出す。"""
    n_graphs = int(indices.size)
    n_starts = store.node_ptr[indices]
    n_ends = store.node_ptr[indices + 1]
    n_lens = n_ends - n_starts
    total_nodes = int(n_lens.sum())

    e_starts = store.edge_ptr[indices]
    e_ends = store.edge_ptr[indices + 1]
    e_lens = e_ends - e_starts
    total_edges = int(e_lens.sum())

    # ノード結合
    node_x = np.empty((total_nodes, ATOM_FEAT_DIM), dtype=np.float32)
    batch_idx = np.empty(total_nodes, dtype=np.int64)
    edge_src = np.empty(total_edges, dtype=np.int64)
    edge_dst = np.empty(total_edges, dtype=np.int64)
    edge_attr = np.empty((total_edges, BOND_FEAT_DIM), dtype=np.float32)

    n_off = 0
    e_off = 0
    for g_i in range(n_graphs):
        ns = int(n_starts[g_i])
        ne = int(n_ends[g_i])
        nl = ne - ns
        node_x[n_off : n_off + nl] = store.node_x[ns:ne]
        batch_idx[n_off : n_off + nl] = g_i

        es = int(e_starts[g_i])
        ee = int(e_ends[g_i])
        el = ee - es
        if el > 0:
            edge_src[e_off : e_off + el] = store.edge_src[es:ee] + n_off
            edge_dst[e_off : e_off + el] = store.edge_dst[es:ee] + n_off
            edge_attr[e_off : e_off + el] = store.edge_attr[es:ee]
            e_off += el
        n_off += nl

    return node_x, edge_src, edge_dst, edge_attr, batch_idx


# ---------------------------------------------------------------------------
# PyTorch 学習・推論ヘルパー
# ---------------------------------------------------------------------------


def _build_torch_model(family: ModelFamily, params: dict[str, Any]) -> nn.Module:
    if family == "mlp":
        return EcfpMLP(
            in_dim=int(params.get("in_dim", 1024)),
            hidden_dim=int(params.get("hidden_dim", 512)),
            dropout=float(params.get("dropout", 0.2)),
        )
    if family == "smiles_cnn":
        return SmilesCNN(
            vocab_size=SMILES_VOCAB_SIZE,
            embed_dim=int(params.get("embed_dim", 64)),
            channels=int(params.get("channels", 192)),
            dropout=float(params.get("dropout", 0.15)),
            aux_ecfp_dim=int(params.get("aux_ecfp_dim", 0)),
        )
    if family == "mol_mpnn":
        return MolMPNN(
            node_dim=ATOM_FEAT_DIM,
            edge_dim=BOND_FEAT_DIM,
            hidden_dim=int(params.get("hidden_dim", 128)),
            num_layers=int(params.get("num_layers", 3)),
            dropout=float(params.get("dropout", 0.1)),
        )
    raise ValueError(f"PyTorch モデル族ではありません: {family!r}")


@torch.no_grad()
def predict_torch_array(
    model: nn.Module,
    x: np.ndarray,
    *,
    batch_size: int = 2048,
    device: torch.device,
    is_tokens: bool = False,
) -> np.ndarray:
    """配列入力（ECFP4 または SMILES トークン）に対する生ロジット (N, 3) を推論する。"""
    model.eval()
    n = x.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)
    for start in range(0, n, batch_size):
        chunk = x[start : start + batch_size]
        if is_tokens:
            xb = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.int64)).to(
                device, non_blocking=True
            )
        else:
            xb = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32)).to(
                device, non_blocking=True
            )
        logits = model(xb)
        out[start : start + batch_size] = logits.detach().cpu().numpy().astype(np.float64)
    return out


@torch.no_grad()
def predict_torch_graph(
    model: nn.Module,
    graph_store: CompactGraphStore,
    indices: np.ndarray,
    *,
    batch_size: int = 1024,
    device: torch.device,
) -> np.ndarray:
    """CompactGraphStore に対する生ロジット (N, 3) を推論する。"""
    model.eval()
    n = int(indices.size)
    out = np.zeros((n, 3), dtype=np.float64)
    for start in range(0, n, batch_size):
        batch_ids = indices[start : start + batch_size]
        nx, es, ed, ea, bidx = slice_graph_batch(graph_store, batch_ids)
        logits = model(
            torch.from_numpy(nx).to(device, non_blocking=True),
            torch.from_numpy(es).to(device, non_blocking=True),
            torch.from_numpy(ed).to(device, non_blocking=True),
            torch.from_numpy(ea).to(device, non_blocking=True),
            torch.from_numpy(bidx).to(device, non_blocking=True),
            int(batch_ids.size),
        )
        out[start : start + batch_size] = logits.detach().cpu().numpy().astype(np.float64)
    return out


def fit_predict_torch_array_fold(
    family: Literal["mlp", "smiles_cnn"],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray | None,
    x_te: np.ndarray,
    params: dict[str, Any],
    seed: int,
    aux_ecfp_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """1 fold 分の MLP / SMILES 1D-CNN を学習し、検証・テストロジットと state_dict を返す。

    `checkpoint_mode`:
    - `"fixed"`（既定）: 外側検証ラベルを一切参照せず、事前固定 `epochs` 完了時の重みを使用する。
    - `"inner_val"`: 外側学習行のみを内側分割し、内側検証 mAP 最良の epoch の重みを使用する。
    - `"outer_val"`: 既存 historical run 互換（外側検証 fold で最良 epoch 選択。選択バイアスあり）。
    """
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_torch_model(family, params).to(device)
    checkpoint_mode = str(params.get("checkpoint_mode", "fixed"))
    if checkpoint_mode not in ("fixed", "inner_val", "outer_val"):
        raise ValueError(f"未対応の checkpoint_mode です: {checkpoint_mode!r}")
    epochs = int(params.get("epochs", 12))
    batch_size = int(params.get("batch_size", 1024))
    lr = float(params.get("lr", 1e-3))
    weight_decay = float(params.get("weight_decay", 1e-4))
    aux_weight = float(params.get("aux_ecfp_weight", 0.0))
    is_tokens = family == "smiles_cnn"

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss()

    if checkpoint_mode == "inner_val":
        in_tr_idx, in_va_idx = _split_inner_val_indices(x_tr.shape[0], seed)
        fit_x, fit_y = x_tr[in_tr_idx], y_tr[in_tr_idx]
        fit_aux = aux_ecfp_tr[in_tr_idx] if aux_ecfp_tr is not None else None
        sel_x, sel_y = x_tr[in_va_idx], y_tr[in_va_idx]
    else:
        fit_x, fit_y, fit_aux = x_tr, y_tr, aux_ecfp_tr
        sel_x, sel_y = x_va, y_va

    rng = np.random.default_rng(seed)
    n_fit = fit_x.shape[0]
    best_map = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = epochs

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_fit)
        for start in range(0, n_fit, batch_size):
            bidx = perm[start : start + batch_size]
            if bidx.size < 2:
                continue
            if is_tokens:
                xb = torch.from_numpy(np.ascontiguousarray(fit_x[bidx], dtype=np.int64)).to(
                    device, non_blocking=True
                )
            else:
                xb = torch.from_numpy(np.ascontiguousarray(fit_x[bidx], dtype=np.float32)).to(
                    device, non_blocking=True
                )
            yb = torch.from_numpy(np.ascontiguousarray(fit_y[bidx], dtype=np.float32)).to(
                device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            if aux_weight > 0.0 and fit_aux is not None and isinstance(model, SmilesCNN):
                logits, aux_logits = model.forward_with_aux(xb)
                assert aux_logits is not None
                aux_y = torch.from_numpy(
                    np.unpackbits(fit_aux[bidx], axis=1).astype(np.float32)
                ).to(device, non_blocking=True)
                loss = criterion(logits, yb) + aux_weight * criterion(aux_logits, aux_y)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if checkpoint_mode in ("inner_val", "outer_val"):
            if sel_y is None:
                raise ValueError("checkpoint_mode='outer_val' には y_va が必要です")
            sel_logits = predict_torch_array(
                model, sel_x, batch_size=batch_size * 2, device=device, is_tokens=is_tokens
            )
            sel_map = mean_average_precision(sel_y, logits_to_probs(sel_logits))
            if sel_map > best_map:
                best_map = sel_map
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if checkpoint_mode == "fixed":
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epochs
    assert best_state is not None
    model.load_state_dict(best_state)
    va_logits = predict_torch_array(
        model, x_va, batch_size=batch_size * 2, device=device, is_tokens=is_tokens
    )
    te_logits = predict_torch_array(
        model, x_te, batch_size=batch_size * 2, device=device, is_tokens=is_tokens
    )
    artifact = {
        "family": family,
        "checkpoint_mode": checkpoint_mode,
        "params": dict(params),
        "best_epoch": best_epoch,
        "best_val_map": best_map,
        "state_dict": best_state,
    }
    return va_logits, te_logits, artifact


def fit_predict_mpnn_fold(
    train_graphs: CompactGraphStore,
    test_graphs: CompactGraphStore,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    va_idx: np.ndarray,
    y_va: np.ndarray | None,
    params: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """1 fold 分の分子グラフ MPNN を学習し、検証・テストロジットと state_dict を返す。"""
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_torch_model("mol_mpnn", params).to(device)
    checkpoint_mode = str(params.get("checkpoint_mode", "fixed"))
    if checkpoint_mode not in ("fixed", "inner_val", "outer_val"):
        raise ValueError(f"未対応の checkpoint_mode です: {checkpoint_mode!r}")
    epochs = int(params.get("epochs", 10))
    batch_size = int(params.get("batch_size", 512))
    lr = float(params.get("lr", 1e-3))
    weight_decay = float(params.get("weight_decay", 1e-4))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss()

    if checkpoint_mode == "inner_val":
        in_tr_local, in_va_local = _split_inner_val_indices(int(tr_idx.size), seed)
        fit_idx, fit_y = tr_idx[in_tr_local], y_tr[in_tr_local]
        sel_idx, sel_y = tr_idx[in_va_local], y_tr[in_va_local]
    else:
        fit_idx, fit_y = tr_idx, y_tr
        sel_idx, sel_y = va_idx, y_va

    rng = np.random.default_rng(seed)
    n_fit = int(fit_idx.size)
    best_map = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = epochs

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_fit)
        for start in range(0, n_fit, batch_size):
            local = perm[start : start + batch_size]
            if local.size < 2:
                continue
            g_ids = fit_idx[local]
            nx, es, ed, ea, bidx = slice_graph_batch(train_graphs, g_ids)
            yb = torch.from_numpy(np.ascontiguousarray(fit_y[local], dtype=np.float32)).to(
                device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                torch.from_numpy(nx).to(device, non_blocking=True),
                torch.from_numpy(es).to(device, non_blocking=True),
                torch.from_numpy(ed).to(device, non_blocking=True),
                torch.from_numpy(ea).to(device, non_blocking=True),
                torch.from_numpy(bidx).to(device, non_blocking=True),
                int(g_ids.size),
            )
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if checkpoint_mode in ("inner_val", "outer_val"):
            if sel_y is None:
                raise ValueError("checkpoint_mode='outer_val' には y_va が必要です")
            sel_logits = predict_torch_graph(
                model, train_graphs, sel_idx, batch_size=batch_size * 2, device=device
            )
            sel_map = mean_average_precision(sel_y, logits_to_probs(sel_logits))
            if sel_map > best_map:
                best_map = sel_map
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if checkpoint_mode == "fixed":
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epochs
    assert best_state is not None
    model.load_state_dict(best_state)
    va_logits = predict_torch_graph(
        model, train_graphs, va_idx, batch_size=batch_size * 2, device=device
    )
    all_test_idx = np.arange(test_graphs.node_ptr.size - 1, dtype=np.int64)
    te_logits = predict_torch_graph(
        model, test_graphs, all_test_idx, batch_size=batch_size * 2, device=device
    )
    artifact = {
        "family": "mol_mpnn",
        "checkpoint_mode": checkpoint_mode,
        "params": dict(params),
        "best_epoch": best_epoch,
        "best_val_map": best_map,
        "state_dict": best_state,
    }
    return va_logits, te_logits, artifact


# ---------------------------------------------------------------------------
# 3. Export 用モデル保存・再ロード・再予測（export_reload パリティ検証用）
# ---------------------------------------------------------------------------


def save_fold_bundle(
    path: Path, recipe: RecipeConfig, fold_artifacts: list[dict[str, Any]]
) -> None:
    """全 fold のモデル成果物を 1 ファイル（JSON または PyTorch .pt）に保存する。"""
    if recipe.family == "lgbm":
        payload = {
            "family": "lgbm",
            "recipe": recipe.to_dict(),
            "folds": fold_artifacts,
        }
        path.write_text(json.dumps(payload, ensure_ascii=True) + "\n", encoding="utf-8")
        return
    if recipe.family in ("mlp", "smiles_cnn", "mol_mpnn"):
        payload = {
            "family": recipe.family,
            "recipe": recipe.to_dict(),
            "folds": fold_artifacts,
        }
        torch.save(payload, path)
        return
    if recipe.family == "blend":
        payload = {
            "family": "blend",
            "recipe": recipe.to_dict(),
            "weights": list(recipe.weights),
            "parents": list(recipe.parents),
        }
        path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        return
    raise ValueError(f"未対応の family です: {recipe.family!r}")


def reload_and_predict_subset(
    path: Path,
    dataset: BelkaDataset,
    sample_indices: np.ndarray,
    *,
    is_test: bool = True,
    graph_store: CompactGraphStore | None = None,
) -> np.ndarray:
    """保存済みモデルを再ロードし、指定サンプル群に対する fold 平均確率予測 (M, 3) を返す。"""
    if path.suffix == ".json":
        payload = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    else:
        payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))

    family = str(payload["family"])
    recipe_dict = cast(dict[str, Any], payload["recipe"])
    feature_mode = str(recipe_dict["feature_mode"])
    folds = cast(list[dict[str, Any]], payload["folds"])

    if family == "lgbm":
        x = extract_tabular_features(
            dataset, sample_indices, cast(FeatureMode, feature_mode), is_test=is_test
        )
        probs_sum = np.zeros((sample_indices.size, 3), dtype=np.float64)
        for art in folds:
            logits = predict_lgbm_from_artifact(art, x)
            probs_sum += logits_to_probs(logits)
        return probs_sum / float(len(folds))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if family in ("mlp", "smiles_cnn"):
        x = extract_tabular_features(
            dataset, sample_indices, cast(FeatureMode, feature_mode), is_test=is_test
        )
        is_tokens = family == "smiles_cnn"
        probs_sum = np.zeros((sample_indices.size, 3), dtype=np.float64)
        for art in folds:
            model = _build_torch_model(
                cast(ModelFamily, family), cast(dict[str, Any], art["params"])
            ).to(device)
            model.load_state_dict(cast(dict[str, torch.Tensor], art["state_dict"]))
            logits = predict_torch_array(
                model, x, batch_size=2048, device=device, is_tokens=is_tokens
            )
            probs_sum += logits_to_probs(logits)
        return probs_sum / float(len(folds))

    if family == "mol_mpnn":
        if graph_store is None:
            toks = (
                dataset.test_smiles_tok[sample_indices]
                if is_test
                else dataset.train_smiles_tok[sample_indices]
            )
            lens = (
                dataset.test_smiles_len[sample_indices]
                if is_test
                else dataset.train_smiles_len[sample_indices]
            )
            local_store = build_compact_graph_store(toks, lens, workers=1)
            local_idx = np.arange(sample_indices.size, dtype=np.int64)
        else:
            local_store = graph_store
            local_idx = sample_indices
        probs_sum = np.zeros((sample_indices.size, 3), dtype=np.float64)
        for art in folds:
            model = _build_torch_model("mol_mpnn", cast(dict[str, Any], art["params"])).to(device)
            model.load_state_dict(cast(dict[str, torch.Tensor], art["state_dict"]))
            logits = predict_torch_graph(
                model, local_store, local_idx, batch_size=1024, device=device
            )
            probs_sum += logits_to_probs(logits)
        return probs_sum / float(len(folds))

    raise ValueError(f"再ロード推論に未対応の family です: {family!r}")
