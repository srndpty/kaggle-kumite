"""#097 の長さ不変・パディング不変 RNA 配列モデル群（1D Dilated CNN / BiGRU / RoPE Transformer + 2D 対合バイアス）。

全モデルは絶対位置埋め込みを使用せず、パディング長によらず有効位置の出力が一致する。
train (<=206) から test future=1 (207..457) への長さ外挿に対応する。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from folds import split_inner_train_val
from metric import apply_clip_postprocess, clipped_mae, compute_eval_mask

from kumite.provenance import array_sha256


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


class DilatedResBlock(nn.Module):
    """残差接続付き 1D Dilated Convolution ブロック（パディング不変）。"""

    def __init__(self, d_model: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size, padding=padding, dilation=dilation)
        self.norm2 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # LayerNorm(0) = beta が畳み込みを通じて有効位置へ伝播するのを防ぐため、畳み込み前に必ずマスクする
        h = (self.norm1(x) * mask).transpose(1, 2)
        h = F.gelu(self.conv1(h)).transpose(1, 2) * mask
        h = self.drop(h)
        h = (self.norm2(h) * mask).transpose(1, 2)
        h = self.conv2(h).transpose(1, 2) * mask
        h = self.drop(h)
        return (x + h) * mask


class DilatedConvNet(nn.Module):
    """Baseline モデル (E00/E01): 長さ不変・パディング不変 1D Residual Dilated CNN。"""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(5, d_model, padding_idx=0)
        dilations = [2 ** (i % 5) for i in range(n_layers)]
        self.blocks = nn.ModuleList(
            [
                DilatedResBlock(d_model, kernel_size=5, dilation=d, dropout=dropout)
                for d in dilations
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (tokens > 0).unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        x = self.emb(tokens) * mask
        for block in self.blocks:
            x = block(x, mask)
        return self.head(x) * mask


class ConvBiGRUNet(nn.Module):
    """E02 モデル: 局所 1D Conv Stem + 多層双方向 GRU（pack_padded_sequence によりパディング不変）。"""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(5, d_model, padding_idx=0)
        self.stem = DilatedResBlock(d_model, kernel_size=5, dilation=1, dropout=dropout)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (tokens > 0).unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        x = self.emb(tokens) * mask
        x = self.stem(x, mask)
        lengths = (tokens != 0).sum(dim=1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=tokens.shape[1]
        )
        return self.head(out * mask) * mask


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """(B, H, L, D) テンソルに動的 Rotary Position Embedding を適用する（任意長 L へ外挿可能）。"""
    seq_len = x.shape[2]
    dim = x.shape[3]
    half = dim // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype=x.dtype)[None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half : half * 2]
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if half * 2 < dim:
        rotated = torch.cat([rotated, x[..., half * 2 :]], dim=-1)
    return rotated


def compute_pair_bias_features(tokens: torch.Tensor) -> torch.Tensor:
    """塩基配列 (B, L) から決定的な 2D 対合可能特徴 (B, 3, L, L) を計算する（距離減衰なし）。

    - ch0: GC / CG 強対合 (|i-j| >= 4)
    - ch1: AU / UA / GU / UG 対合 (|i-j| >= 4)
    - ch2: 3-mer 反平行ステム連続性（(i-1, j+1), (i, j), (i+1, j-1) の平均対合強度）
    """
    bsz, seq_len = tokens.shape
    t_i = tokens.unsqueeze(2)  # (B, L, 1)
    t_j = tokens.unsqueeze(1)  # (B, 1, L)

    # 1=A, 2=C, 3=G, 4=U
    gc = ((t_i == 3) & (t_j == 2)) | ((t_i == 2) & (t_j == 3))
    au = ((t_i == 1) & (t_j == 4)) | ((t_i == 4) & (t_j == 1))
    gu = ((t_i == 3) & (t_j == 4)) | ((t_i == 4) & (t_j == 3))

    idx = torch.arange(seq_len, device=tokens.device)
    hairpin_ok = (idx[:, None] - idx[None, :]).abs() >= 4
    valid_pair = (t_i > 0) & (t_j > 0) & hairpin_ok.unsqueeze(0)

    ch0 = (gc & valid_pair).to(torch.float32)
    ch1 = ((au | gu) & valid_pair).to(torch.float32)
    pair_score = ch0 + 0.6 * ch1

    # 反平行対角 (i-1, j+1) と (i+1, j-1) の和で局所 3-mer ステム連続性を算出
    padded = F.pad(pair_score, (1, 1, 1, 1), mode="constant", value=0.0)
    diag_up = padded[:, :-2, 2:]
    diag_dn = padded[:, 2:, :-2]
    ch2 = (pair_score + diag_up + diag_dn) / 3.0

    # 遠距離減衰なしの生対合チャネル 3 枚を (B, 3, L, L) で返す
    return torch.stack([ch0, ch1, ch2], dim=1).reshape(bsz, 3, seq_len, seq_len)


def _compute_alibi_bias(seq_len: int, n_heads: int, device: torch.device) -> torch.Tensor:
    """ALiBi (Attention with Linear Biases) の距離バイアス (1, H, L, L) を任意長 L で動的生成する。"""
    # 幾何級数スロープ（Press et al. 2022）を双方向距離 |i - j| に適用
    slopes = torch.tensor(
        [2.0 ** (-8.0 * (h + 1) / n_heads) for h in range(n_heads)],
        device=device,
        dtype=torch.float32,
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    dist = (pos[:, None] - pos[None, :]).abs()  # (L, L)
    return -slopes[None, :, None, None] * dist[None, None, :, :]


class PairConv2DNet(nn.Module):
    """P6 (1位・2位着眼点): パディング不変な 2 層 3x3 2D ConvNet で対合行列から空間パターンを抽出する。"""

    def __init__(self, in_channels: int, hidden_channels: int, out_heads: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(hidden_channels, out_heads, kernel_size=3, padding=1, bias=False)

    def forward(self, pair_feat: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(pair_feat * pair_mask)) * pair_mask
        return self.conv2(h) * pair_mask


class SqueezeformerConvModule(nn.Module):
    """P6 (2位・3位着眼点): パディング不変な Depthwise 1D Conv モジュール (kernel=7)。"""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.pw2 = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.pw1(self.norm(x) * mask)
        h1, h2 = h.chunk(2, dim=-1)
        h = (h1 * torch.sigmoid(h2)) * mask
        h = F.silu(self.dw(h.transpose(1, 2)).transpose(1, 2)) * mask
        h = self.drop(self.pw2(h)) * mask
        return (x + h) * mask


class RoPETransformerBlock(nn.Module):
    """Pre-Norm Transformer ブロック（RoPE / ALiBi・パディング不変・2D Bias・オプション Squeezeformer Conv 対応）。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        use_rope: bool = True,
        use_depthwise_conv: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) は n_heads ({n_heads}) で割り切れる必要があります"
            )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.conv_mod: SqueezeformerConvModule | None = (
            SqueezeformerConvModule(d_model, kernel_size=7, dropout=dropout)
            if use_depthwise_conv
            else None
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        attn_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        h = self.norm1(x) * mask
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        if self.use_rope:
            q = _apply_rope(q)
            k = _apply_rope(k)
        v = v.transpose(1, 2)

        key_pad = (mask.squeeze(-1) < 0.5)[:, None, None, :]  # (B, 1, 1, L)
        if attn_bias is not None:
            combined_mask = attn_bias.to(dtype=q.dtype).masked_fill(key_pad, float("-inf"))
        else:
            combined_mask = torch.zeros(
                (bsz, 1, 1, seq_len), device=x.device, dtype=q.dtype
            ).masked_fill(key_pad, float("-inf"))

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=combined_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, d_model)
        x = (x + self.drop(self.proj(attn_out))) * mask
        if self.conv_mod is not None:
            x = self.conv_mod(x, mask)
        x = (x + self.ffn(self.norm2(x) * mask)) * mask
        return x


class RoPETransformerNet(nn.Module):
    """E03/E04/S01/S02 モデル: 1D Conv Stem + Transformer Encoder (RoPE/ALiBi + 2D Pair Bias/Conv2D + Squeezeformer Conv)。"""

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_pair_bias: bool = False,
        pos_encoding: str = "rope",
        pair_conv2d: bool = False,
        use_depthwise_conv: bool = False,
    ) -> None:
        super().__init__()
        if pos_encoding not in ("rope", "alibi"):
            raise ValueError(f"未対応の pos_encoding です: {pos_encoding}")
        self.use_pair_bias = use_pair_bias
        self.pos_encoding = pos_encoding
        self.n_heads = n_heads
        self.emb = nn.Embedding(5, d_model, padding_idx=0)
        self.stem = DilatedResBlock(d_model, kernel_size=5, dilation=1, dropout=dropout)
        self.pair_proj: nn.Conv2d | None = None
        self.pair_conv_net: PairConv2DNet | None = None
        if use_pair_bias:
            if pair_conv2d:
                self.pair_conv_net = PairConv2DNet(3, hidden_channels=16, out_heads=n_heads)
            else:
                self.pair_proj = nn.Conv2d(3, n_heads, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                RoPETransformerBlock(
                    d_model,
                    n_heads,
                    dropout,
                    use_rope=(pos_encoding == "rope"),
                    use_depthwise_conv=use_depthwise_conv,
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (tokens > 0).unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        x = self.emb(tokens) * mask
        x = self.stem(x, mask)
        attn_bias: torch.Tensor | None = None
        if self.pos_encoding == "alibi":
            attn_bias = _compute_alibi_bias(tokens.shape[1], self.n_heads, tokens.device).to(
                dtype=x.dtype
            )
        if self.pair_conv_net is not None:
            pair_feat = compute_pair_bias_features(tokens).to(dtype=x.dtype)
            valid_1d = (tokens > 0).to(dtype=x.dtype)
            pair_mask = valid_1d[:, None, :, None] * valid_1d[:, None, None, :]
            pair_bias = self.pair_conv_net(pair_feat, pair_mask)
            attn_bias = pair_bias if attn_bias is None else (attn_bias + pair_bias)
        elif self.pair_proj is not None:
            pair_feat = compute_pair_bias_features(tokens).to(dtype=self.pair_proj.weight.dtype)
            pair_bias = self.pair_proj(pair_feat)
            attn_bias = pair_bias if attn_bias is None else (attn_bias + pair_bias)
        for block in self.blocks:
            x = block(x, mask, attn_bias)
        return self.head(x) * mask


def build_model(arch: str, model_kwargs: dict[str, Any]) -> nn.Module:
    if arch == "dilated_cnn":
        return DilatedConvNet(**model_kwargs)
    if arch == "conv_bigru":
        return ConvBiGRUNet(**model_kwargs)
    if arch == "rope_transformer":
        return RoPETransformerNet(**model_kwargs)
    raise ValueError(f"未対応の arch です: {arch}")


@dataclass(frozen=True)
class TrainConfig:
    arch: str
    model_kwargs: dict[str, Any]
    sample_mode: str  # "sn1_only" | "all_snr_weighted"
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    seed: int
    inner_val_fraction: float = 0.05
    sn0_max_weight: float = 0.25


@dataclass(frozen=True)
class FoldTrainEvidence:
    """target_weighting_train_only の実質的検証と学習予算記録のための fold 学習証跡。"""

    fold_idx: int
    outer_train_indices_hash: str
    inner_train_indices: np.ndarray  # グローバル配列インデックス (int32)
    inner_val_indices: np.ndarray  # グローバル配列インデックス (int32)
    active_fit_indices: np.ndarray  # グローバル配列インデックス (int32)
    sample_weights_hash: str
    best_epoch: int
    inner_val_mae: float
    n_fit_sequences: int
    n_optimizer_steps: int
    weight_sum_sn1: float
    weight_sum_sn0: float
    runtime_sec: float

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "fold_idx": self.fold_idx,
            "outer_train_indices_hash": self.outer_train_indices_hash,
            "n_inner_train": int(self.inner_train_indices.size),
            "n_inner_val": int(self.inner_val_indices.size),
            "n_fit_sequences": self.n_fit_sequences,
            "sample_weights_hash": self.sample_weights_hash,
            "best_epoch": self.best_epoch,
            "inner_val_mae": self.inner_val_mae,
            "n_optimizer_steps": self.n_optimizer_steps,
            "weight_sum_sn1": self.weight_sum_sn1,
            "weight_sum_sn0": self.weight_sum_sn0,
            "runtime_sec": self.runtime_sec,
        }


def compute_sample_weights(
    *,
    reactivity: np.ndarray,
    sn_filter: np.ndarray,
    signal_to_noise: np.ndarray,
    sample_mode: str,
    sn0_max_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """学習行のみに対するクリップ済みターゲット (N, L, 2) と位置重み (N, L, 2) を算出する。"""
    finite = np.isfinite(reactivity)
    targets = np.where(finite, np.clip(reactivity, 0.0, 1.0), 0.0).astype(np.float32)
    sn1 = sn_filter == 1

    if sample_mode == "sn1_only":
        row_w = sn1.astype(np.float32)
    elif sample_mode == "all_snr_weighted":
        snr_clean = np.where(np.isfinite(signal_to_noise), signal_to_noise, 0.0).astype(np.float32)
        sn0_w = sn0_max_weight * np.clip(
            np.log1p(np.maximum(snr_clean, 0.0)) / math.log(2.0), 0.0, 1.0
        )
        row_w = np.where(sn1, 1.0, sn0_w).astype(np.float32)
    else:
        raise ValueError(f"未対応の sample_mode です: {sample_mode}")

    weights = np.where(finite, row_w[:, None, :], 0.0).astype(np.float32)
    return targets, weights


def verify_target_weighting_train_only(
    *,
    fold_evidences: list[FoldTrainEvidence],
    splits: list[tuple[np.ndarray, np.ndarray]],
    reactivity: np.ndarray,
    sn_filter: np.ndarray,
    signal_to_noise: np.ndarray,
    cluster_id: np.ndarray,
    cfg: TrainConfig,
) -> dict[str, object]:
    """全 fold の学習証跡に対し、外側学習行限定・内部クラスタ非重複・重み再計算一致を厳密検査する。"""
    if len(fold_evidences) != len(splits):
        raise ValueError(
            f"学習証跡数 ({len(fold_evidences)}) が fold 数 ({len(splits)}) と不一致です"
        )

    per_fold: list[dict[str, object]] = []
    for expected_fold_idx, (ev, (tr_idx, va_idx)) in enumerate(
        zip(fold_evidences, splits, strict=True)
    ):
        if ev.fold_idx != expected_fold_idx:
            raise ValueError(f"fold_idx 不一致: got={ev.fold_idx}, expected={expected_fold_idx}")
        tr = np.asarray(tr_idx, dtype=np.int32)
        va = np.asarray(va_idx, dtype=np.int32)
        expected_outer_hash = array_sha256(tr)
        if ev.outer_train_indices_hash != expected_outer_hash:
            raise ValueError(
                f"fold {ev.fold_idx}: outer_train_indices が active split と不一致です"
            )

        itr = np.asarray(ev.inner_train_indices, dtype=np.int32)
        iva = np.asarray(ev.inner_val_indices, dtype=np.int32)
        afit = np.asarray(ev.active_fit_indices, dtype=np.int32)
        if itr.size == 0 or iva.size == 0 or afit.size == 0:
            raise ValueError(f"fold {ev.fold_idx}: 内部学習・内部検証・有効学習行が空です")

        if np.intersect1d(itr, iva).size > 0:
            raise ValueError(f"fold {ev.fold_idx}: inner_train と inner_val が重複しています")
        if np.intersect1d(itr, va).size > 0 or np.intersect1d(iva, va).size > 0:
            raise ValueError(
                f"fold {ev.fold_idx}: 外側検証行が内部学習または内部検証に混入しています"
            )
        if not np.array_equal(np.sort(np.concatenate([itr, iva])), np.sort(tr)):
            raise ValueError(
                f"fold {ev.fold_idx}: inner_train と inner_val の和が outer_train の完全分割になっていません"
            )

        itr_clusters = np.unique(cluster_id[itr])
        iva_clusters = np.unique(cluster_id[iva])
        if np.intersect1d(itr_clusters, iva_clusters).size > 0:
            raise ValueError(f"fold {ev.fold_idx}: 内部 train/val 間で配列クラスタが跨っています")

        if not (1 <= ev.best_epoch <= cfg.epochs):
            raise ValueError(
                f"fold {ev.fold_idx}: best_epoch ({ev.best_epoch}) が [1, {cfg.epochs}] の範囲外です"
            )

        _, recomputed_w = compute_sample_weights(
            reactivity=reactivity[itr],
            sn_filter=sn_filter[itr],
            signal_to_noise=signal_to_noise[itr],
            sample_mode=cfg.sample_mode,
            sn0_max_weight=cfg.sn0_max_weight,
        )
        if array_sha256(recomputed_w) != ev.sample_weights_hash:
            raise ValueError(
                f"fold {ev.fold_idx}: sample_weights の再計算ハッシュが学習証跡と一致しません"
            )

        expected_active_fit = itr[recomputed_w.sum(axis=(1, 2)) > 0.0]
        if not np.array_equal(afit, expected_active_fit):
            raise ValueError(
                f"fold {ev.fold_idx}: active_fit_indices が正の重みを持つ inner_train と完全一致しません"
            )
        if ev.n_fit_sequences != int(expected_active_fit.size):
            raise ValueError(
                f"fold {ev.fold_idx}: n_fit_sequences ({ev.n_fit_sequences}) != expected ({expected_active_fit.size})"
            )

        per_fold.append(ev.to_summary_dict())

    return {
        "sample_mode": cfg.sample_mode,
        "n_folds_verified": len(per_fold),
        "total_optimizer_steps": sum(ev.n_optimizer_steps for ev in fold_evidences),
        "per_fold": per_fold,
    }


@torch.no_grad()
def predict_padded_tokens(
    model: nn.Module,
    tokens: np.ndarray,
    *,
    batch_size: int = 256,
    device: torch.device,
) -> np.ndarray:
    """パディング済みトークン配列 (N, L) に対して生予測 (N, L, 2) float32 を返す。"""
    model.eval()
    n, seq_len = tokens.shape
    preds = np.empty((n, seq_len, 2), dtype=np.float32)
    use_amp = device.type == "cuda"
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.from_numpy(tokens[start:end].astype(np.int64)).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=torch.bfloat16):
            out = model(xb)
        preds[start:end] = out.float().cpu().numpy()
    return preds


@torch.no_grad()
def predict_concat_sequences(
    models: list[nn.Module],
    *,
    tokens_concat: np.ndarray,
    seq_len: np.ndarray,
    id_min: np.ndarray,
    id_max: np.ndarray,
    seq_indices: np.ndarray | None = None,
    batch_size: int = 256,
    device: torch.device,
    clip: bool = True,
) -> np.ndarray:
    """1 次元連結トークン配列から対象配列群を長さ別バッチで fold 平均推論し、(M_pos, 2) を返す。"""
    for m in models:
        m.eval()

    indices = (
        np.arange(len(seq_len), dtype=np.int32)
        if seq_indices is None
        else np.asarray(seq_indices, dtype=np.int32)
    )
    sub_lens = seq_len[indices].astype(np.int64)
    total_pos = int(sub_lens.sum())
    out_preds = np.empty((total_pos, 2), dtype=np.float32)

    offsets = np.zeros(len(indices) + 1, dtype=np.int64)
    np.cumsum(sub_lens, out=offsets[1:])

    use_amp = device.type == "cuda"
    n_models = len(models)

    for length in sorted(int(v) for v in np.unique(sub_lens)):
        local_pos_idx = np.flatnonzero(sub_lens == length)
        eff_bs = batch_size if length <= 220 else max(32, batch_size // 4)
        for b_start in range(0, len(local_pos_idx), eff_bs):
            b_local = local_pos_idx[b_start : b_start + eff_bs]
            batch_tokens = np.empty((len(b_local), length), dtype=np.int64)
            for j, li in enumerate(b_local):
                si = int(indices[li])
                batch_tokens[j] = tokens_concat[int(id_min[si]) : int(id_max[si]) + 1]
            xb = torch.from_numpy(batch_tokens).to(device, non_blocking=True)
            acc = np.zeros((len(b_local), length, 2), dtype=np.float64)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=torch.bfloat16):
                for m in models:
                    acc += m(xb).float().cpu().numpy() / n_models
            batch_out = (
                apply_clip_postprocess(acc.astype(np.float32)) if clip else acc.astype(np.float32)
            )
            for j, li in enumerate(b_local):
                o0 = int(offsets[li])
                o1 = int(offsets[li + 1])
                out_preds[o0:o1] = batch_out[j]

    return out_preds


def train_single_fold(
    *,
    outer_train_indices: np.ndarray,
    train_tokens: np.ndarray,
    train_reactivity: np.ndarray,
    train_sn_filter: np.ndarray,
    train_signal_to_noise: np.ndarray,
    train_cluster_id: np.ndarray,
    cfg: TrainConfig,
    fold_idx: int,
    device: torch.device,
) -> tuple[nn.Module, FoldTrainEvidence]:
    """外側学習行のみを受け取り、内部クラスタ検証で best checkpoint を選定して学習証跡とともに返す。

    外側検証行は引数に一切渡さないことで、ラベル独立性を構造的に保証する。
    """
    t0 = time.perf_counter()
    outer_idx = np.asarray(outer_train_indices, dtype=np.int32)
    if len(outer_idx) != len(train_tokens):
        raise ValueError("outer_train_indices と train_tokens の長さが一致しません")

    fold_seed = cfg.seed + fold_idx * 1009
    set_seed(fold_seed)

    n_outer = len(train_tokens)
    has_sn1 = (train_sn_filter[:, 0] == 1) | (train_sn_filter[:, 1] == 1)
    inner_tr_local, inner_va_local = split_inner_train_val(
        np.arange(n_outer, dtype=np.int32),
        train_cluster_id,
        has_sn1,
        val_fraction=cfg.inner_val_fraction,
        seed=fold_seed,
    )

    tr_targets, tr_weights = compute_sample_weights(
        reactivity=train_reactivity[inner_tr_local],
        sn_filter=train_sn_filter[inner_tr_local],
        signal_to_noise=train_signal_to_noise[inner_tr_local],
        sample_mode=cfg.sample_mode,
        sn0_max_weight=cfg.sn0_max_weight,
    )
    sample_weights_hash = array_sha256(tr_weights)

    sn1_mask = train_sn_filter[inner_tr_local][:, None, :] == 1
    weight_sum_sn1 = float(np.where(sn1_mask, tr_weights, 0.0).sum(dtype=np.float64))
    weight_sum_sn0 = float(np.where(~sn1_mask, tr_weights, 0.0).sum(dtype=np.float64))

    active_tr = tr_weights.sum(axis=(1, 2)) > 0.0
    if not np.any(active_tr):
        raise ValueError("有効な学習サンプルが 0 件です")
    fit_local = inner_tr_local[active_tr]
    fit_tokens = train_tokens[fit_local]
    fit_targets = tr_targets[active_tr]
    fit_weights = tr_weights[active_tr]

    va_tokens = train_tokens[inner_va_local]
    va_reactivity = train_reactivity[inner_va_local]
    va_eval_mask = compute_eval_mask(va_reactivity, train_sn_filter[inner_va_local])

    model = build_model(cfg.arch, cfg.model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    use_amp = device.type == "cuda"

    best_inner_mae = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    n_steps = 0

    rng = np.random.default_rng(fold_seed)
    n_fit = len(fit_tokens)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(n_fit)
        for start in range(0, n_fit, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            xb = torch.from_numpy(fit_tokens[idx].astype(np.int64)).to(device, non_blocking=True)
            yb = torch.from_numpy(fit_targets[idx]).to(device, non_blocking=True)
            wb = torch.from_numpy(fit_weights[idx]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=torch.bfloat16):
                pred = model(xb)
                loss = (torch.abs(pred - yb) * wb).sum() / wb.sum().clamp_min(1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            n_steps += 1
        scheduler.step()

        va_raw = predict_padded_tokens(
            model, va_tokens, batch_size=max(256, cfg.batch_size), device=device
        )
        inner_mae = clipped_mae(va_reactivity, va_raw, va_eval_mask)
        if inner_mae < best_inner_mae:
            best_inner_mae = inner_mae
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("best_state が保存されませんでした")
    model.load_state_dict(best_state)
    model.to(device)
    evidence = FoldTrainEvidence(
        fold_idx=fold_idx,
        outer_train_indices_hash=array_sha256(outer_idx),
        inner_train_indices=outer_idx[inner_tr_local].copy(),
        inner_val_indices=outer_idx[inner_va_local].copy(),
        active_fit_indices=outer_idx[fit_local].copy(),
        sample_weights_hash=sample_weights_hash,
        best_epoch=best_epoch,
        inner_val_mae=best_inner_mae,
        n_fit_sequences=n_fit,
        n_optimizer_steps=n_steps,
        weight_sum_sn1=weight_sum_sn1,
        weight_sum_sn0=weight_sum_sn0,
        runtime_sec=round(time.perf_counter() - t0, 3),
    )
    return model, evidence


def save_fold_models(
    path: Path,
    *,
    models: list[nn.Module],
    arch: str,
    model_kwargs: dict[str, Any],
) -> None:
    """全 fold のモデル重みを allow_pickle=False 互換の単一 .npz に保存する。"""
    payload: dict[str, Any] = {
        "meta_json": np.array(
            json.dumps(
                {"arch": arch, "n_folds": len(models), "model_kwargs": model_kwargs},
                sort_keys=True,
            )
        )
    }
    for f, model in enumerate(models):
        for k, v in model.state_dict().items():
            payload[f"fold{f}__{k}"] = v.detach().cpu().numpy()
    with path.open("wb") as fh:
        np.savez(fh, **payload)


def load_fold_models(path: Path, *, device: torch.device) -> tuple[list[nn.Module], dict[str, Any]]:
    """保存済み models.npz から全 fold モデルを厳密復元する。"""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        arch = str(meta["arch"])
        n_folds = int(meta["n_folds"])
        model_kwargs = dict(meta["model_kwargs"])
        models: list[nn.Module] = []
        for f in range(n_folds):
            prefix = f"fold{f}__"
            state: dict[str, torch.Tensor] = {}
            for key in data.files:
                if key.startswith(prefix):
                    state[key[len(prefix) :]] = torch.from_numpy(data[key].copy())
            model = build_model(arch, model_kwargs)
            missing, unexpected = model.load_state_dict(state, strict=True)
            if missing or unexpected:
                raise ValueError(
                    f"fold {f} の重みロード不一致: missing={missing}, unexpected={unexpected}"
                )
            model.to(device)
            model.eval()
            models.append(model)
    return models, meta


def save_fold_train_evidence(path: Path, fold_evidences: list[FoldTrainEvidence]) -> None:
    """全 fold の学習インデックス証跡を allow_pickle=False の単一 .npz に永続化する (P1-1)。"""
    meta = [ev.to_summary_dict() for ev in fold_evidences]
    payload: dict[str, Any] = {
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
    }
    for ev in fold_evidences:
        f = ev.fold_idx
        payload[f"fold{f}__inner_train_indices"] = np.asarray(
            ev.inner_train_indices, dtype=np.int32
        )
        payload[f"fold{f}__inner_val_indices"] = np.asarray(ev.inner_val_indices, dtype=np.int32)
        payload[f"fold{f}__active_fit_indices"] = np.asarray(ev.active_fit_indices, dtype=np.int32)
    with path.open("wb") as fh:
        np.savez(fh, **payload)


def load_fold_train_evidence(path: Path) -> list[FoldTrainEvidence]:
    """永続化された fold_train_evidence.npz から FoldTrainEvidence 一覧を復元する。"""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        if not isinstance(meta, list):
            raise ValueError("fold_train_evidence.npz の meta_json が list ではありません")
        out: list[FoldTrainEvidence] = []
        for item in meta:
            f = int(item["fold_idx"])
            out.append(
                FoldTrainEvidence(
                    fold_idx=f,
                    outer_train_indices_hash=str(item["outer_train_indices_hash"]),
                    inner_train_indices=data[f"fold{f}__inner_train_indices"].copy(),
                    inner_val_indices=data[f"fold{f}__inner_val_indices"].copy(),
                    active_fit_indices=data[f"fold{f}__active_fit_indices"].copy(),
                    sample_weights_hash=str(item["sample_weights_hash"]),
                    best_epoch=int(item["best_epoch"]),
                    inner_val_mae=float(item["inner_val_mae"]),
                    n_fit_sequences=int(item["n_fit_sequences"]),
                    n_optimizer_steps=int(item["n_optimizer_steps"]),
                    weight_sum_sn1=float(item["weight_sum_sn1"]),
                    weight_sum_sn0=float(item["weight_sum_sn0"]),
                    runtime_sec=float(item["runtime_sec"]),
                )
            )
    return out
