"""#066 の 2.5D モデル。系列の K スライスを 1 本のバックボーンに通して集約する。

出力は 13 列（`targets.target_columns()` の順）。群ごとに softmax を掛けるので、
`any_injury` は出力に持たない（採点時に各群の `1 - p(healthy)` の最大値から導かれる）。

集約は `max` と `attention` を切り替えられるようにする（K080 の別条件再検証）。
"""

from typing import Literal

import timm
import torch
from targets import ALL_GROUPS, group_columns, target_columns
from torch import Tensor, nn

PoolMode = Literal["max", "mean", "attention", "gru"]
DEFAULT_BACKBONE = "tf_efficientnet_b0_ns"


def group_slices() -> tuple[tuple[int, int], ...]:
    """13 列のうち、各群が占める区間を返す（softmax を群ごとに掛けるため）。"""
    columns = list(target_columns())
    spans: list[tuple[int, int]] = []
    for group in ALL_GROUPS:
        names = group_columns(group)
        start = columns.index(names[0])
        if columns[start : start + len(names)] != list(names):
            raise ValueError(f"{group} の列が連続していません: {columns}")
        spans.append((start, start + len(names)))
    return tuple(spans)


class AttentionPool(nn.Module):
    """スライス方向の注意プーリング。どのスライスを見たかを重みとして出す。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 4), nn.Tanh(), nn.Linear(dim // 4, 1))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """`features`: (batch, slices, dim) → プール結果 (batch, dim) と重み (batch, slices)。"""
        logits = self.score(features).squeeze(-1)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.einsum("bs,bsd->bd", weights, features)
        return pooled, weights


class TraumaModel(nn.Module):
    """2.5D CNN。(batch, slices, 3, H, W) を受けて 13 列の生 logit を返す。"""

    def __init__(
        self,
        *,
        backbone: str = DEFAULT_BACKBONE,
        pool_mode: PoolMode = "max",
        pretrained: bool = True,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.pool_mode: PoolMode = pool_mode
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, drop_rate=drop_rate
        )
        num_features = getattr(self.backbone, "num_features", None)
        if not isinstance(num_features, int) or num_features <= 0:
            raise ValueError(f"バックボーンの特徴次元を取得できません: {num_features!r}")
        dim = num_features
        self.attention = AttentionPool(dim) if pool_mode == "attention" else None
        # 上位解法（README の P5 節 S1・S2・6 位）が共通して使う系列モデル。
        # 双方向にして最終状態を連結するので、head の入力は 2 倍になる。
        self.gru = (
            nn.GRU(dim, dim // 2, num_layers=1, batch_first=True, bidirectional=True)
            if pool_mode == "gru"
            else None
        )
        head_dim = dim if pool_mode != "gru" else (dim // 2) * 2
        self.head = nn.Linear(head_dim, len(target_columns()))

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 5:
            raise ValueError(f"(batch, slices, 3, H, W) が必要です: shape={tuple(images.shape)}")
        batch, slices = images.shape[0], images.shape[1]
        flat = images.reshape(batch * slices, *images.shape[2:])
        features = self.backbone(flat).reshape(batch, slices, -1)

        if self.pool_mode == "max":
            pooled = features.amax(dim=1)
        elif self.pool_mode == "mean":
            pooled = features.mean(dim=1)
        elif self.pool_mode == "gru":
            if self.gru is None:
                raise ValueError("pool_mode が gru なのに GRU が作られていません")
            # スライスは頭側 → 尾側の順に並んでいる（meta.json の z_first > z_last で検査済み）。
            # 双方向なので、向きを固定しても両方向から読める。
            sequence, _ = self.gru(features)
            pooled = sequence.amax(dim=1)
        else:
            if self.attention is None:
                raise ValueError("pool_mode が attention なのに注意プーリングがありません")
            pooled, _ = self.attention(features)
        return self.head(pooled)


def group_softmax(logits: Tensor) -> Tensor:
    """群ごとに softmax を掛けて、行和 1 の確率にする。

    採点が群内で正規化するので、学習時も群ごとの多クラスとして扱う。
    """
    if logits.shape[-1] != len(target_columns()):
        raise ValueError(f"13 列が必要です: shape={tuple(logits.shape)}")
    parts = [torch.softmax(logits[..., start:stop], dim=-1) for start, stop in group_slices()]
    return torch.cat(parts, dim=-1)


def group_cross_entropy(
    logits: Tensor, targets: Tensor, *, class_weights: Tensor | None = None
) -> Tensor:
    """群ごとの重み付きクロスエントロピーの和。

    `targets` は 13 列の 0/1（群ごとに 1 つだけ 1）。公式 metric と同じ重みを掛けると、
    学習時の損失と評価指標の向きが揃う。
    """
    total = logits.new_zeros(())
    for group_index, (start, stop) in enumerate(group_slices()):
        block_logits = logits[..., start:stop]
        block_targets = targets[..., start:stop]
        labels = block_targets.argmax(dim=-1)
        losses = nn.functional.cross_entropy(block_logits, labels, reduction="none")
        if class_weights is not None:
            weights = class_weights[start:stop][labels]
            total = total + (losses * weights).sum() / weights.sum()
        else:
            total = total + losses.mean()
        del group_index
    return total / len(ALL_GROUPS)


def group_focal_loss(
    logits: Tensor, targets: Tensor, *, gamma: float, class_weights: Tensor | None = None
) -> Tensor:
    """群ごとの focal loss の平均。

    陽性が 2%（bowel）・6%（extravasation）しかない群で、易しい陰性の寄与を下げる
    （README の P5 節 A5）。`gamma=0` は `group_cross_entropy` と一致する。
    """
    if gamma < 0.0:
        raise ValueError(f"gamma は 0 以上が必要です: {gamma}")
    total = logits.new_zeros(())
    for start, stop in group_slices():
        labels = targets[..., start:stop].argmax(dim=-1)
        log_probs = torch.log_softmax(logits[..., start:stop], dim=-1)
        picked = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        focal = (1.0 - picked.exp()).pow(gamma) * (-picked)
        if class_weights is not None:
            weights = class_weights[start:stop][labels]
            total = total + (focal * weights).sum() / weights.sum()
        else:
            total = total + focal.mean()
    return total / len(ALL_GROUPS)
