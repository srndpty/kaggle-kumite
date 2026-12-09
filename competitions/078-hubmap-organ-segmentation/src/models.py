"""#078 HuBMAP + HPA のセグメンテーションモデル（timm エンコーダ + U-Net デコーダ）・学習・推論。"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import timm
import torch
from data import SegmentationDataset
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from kumite.provenance import array_sha256

ModelFamily = Literal["encoder_unet", "organ_threshold", "blend"]


@dataclass(frozen=True)
class CommonConfig:
    seed: int = 42
    n_folds: int = 5
    eval_size: int = 512

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "n_folds": self.n_folds,
            "eval_size": self.eval_size,
        }


@dataclass(frozen=True)
class RecipeConfig:
    recipe_id: str
    family: ModelFamily
    encoder_name: str
    image_size: int
    cache_name: str
    params: dict[str, Any]
    parents: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_id": self.recipe_id,
            "family": self.family,
            "encoder_name": self.encoder_name,
            "image_size": self.image_size,
            "cache_name": self.cache_name,
            "params": dict(sorted(self.params.items())),
            "parents": list(self.parents),
            "weights": list(self.weights),
        }


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class EncoderUNet(nn.Module):
    """任意の timm features_only エンコーダに対応するマルチスケール U-Net。"""

    def __init__(
        self,
        encoder_name: str,
        *,
        pretrained: bool = True,
        decoder_channels: Sequence[int] = (256, 128, 64, 32),
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        # オフライン環境でもキャッシュ済み HuggingFace 重みを優先利用
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.encoder = timm.create_model(encoder_name, pretrained=pretrained, features_only=True)
        enc_channels: list[int] = list(cast(Any, self.encoder.feature_info).channels())
        if len(enc_channels) < 2:
            raise ValueError(
                f"エンコーダ {encoder_name} の特徴ステージ数が不足しています: {enc_channels}"
            )

        # 深い特徴から浅い特徴へ順にアップサンプル＋結合
        rev_enc = list(reversed(enc_channels))
        n_steps = len(rev_enc) - 1
        dec_ch = list(decoder_channels[:n_steps])
        while len(dec_ch) < n_steps:
            dec_ch.append(max(16, dec_ch[-1] // 2))

        blocks: list[nn.Module] = []
        in_ch = rev_enc[0]
        for skip_ch, out_ch in zip(rev_enc[1:], dec_ch, strict=True):
            blocks.append(_conv_block(in_ch + skip_ch, out_ch))
            in_ch = out_ch
        self.decoder_blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(in_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_hw = x.shape[-2:]
        feats: list[torch.Tensor] = self.encoder(x)
        h = feats[-1]
        for block, skip in zip(self.decoder_blocks, reversed(feats[:-1]), strict=True):
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], dim=1))
        if h.shape[-2:] != orig_hw:
            h = F.interpolate(h, size=orig_hw, mode="bilinear", align_corners=False)
        return self.head(h)


def verify_pretrained_encoder_load(
    model: EncoderUNet, *, expect_pretrained: bool = True
) -> dict[str, object]:
    """事前学習エンコーダのロード直後に重みの有限性・非ゼロ・構造を検証する（model_load 境界）。"""
    enc_params = list(model.encoder.named_parameters())
    if not enc_params:
        raise ValueError(f"エンコーダ {model.encoder_name} にパラメータがありません")

    n_params = 0
    l2_sum = 0.0
    first_tensor: np.ndarray | None = None
    for name, p in enc_params:
        if not torch.isfinite(p).all():
            raise ValueError(f"事前学習重みに NaN/Inf が含まれています: {name}")
        n_params += int(p.numel())
        l2_sum += float(p.detach().float().pow(2).sum().item())
        if first_tensor is None and p.ndim >= 2:
            first_tensor = p.detach().cpu().float().numpy()

    if n_params == 0 or l2_sum <= 0.0:
        raise ValueError(f"エンコーダ {model.encoder_name} の重みが空または全ゼロです")

    channels: list[int] = list(cast(Any, model.encoder.feature_info).channels())
    if len(channels) < 4:
        raise ValueError(f"期待するマルチスケール特徴ステージが不足しています: {channels}")

    head_sha = array_sha256(first_tensor) if first_tensor is not None else ""
    return {
        "encoder_name": model.encoder_name,
        "expect_pretrained": expect_pretrained,
        "n_encoder_params": n_params,
        "encoder_l2_norm": float(l2_sum**0.5),
        "feature_channels": channels,
        "first_weight_sha256": head_sha,
    }


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """BCEWithLogitsLoss と画像単位 Soft Dice Loss の等重み和。"""
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    soft_dice = (2.0 * inter + 1.0) / (denom + 1.0)
    return 0.5 * bce + 0.5 * (1.0 - soft_dice.mean())


def assert_finite_logits(logits: np.ndarray, *, label: str) -> dict[str, float]:
    """後処理（sigmoid・二値化・RLE）前の生ロジット配列の有限性と値域を検査する。"""
    arr = np.asarray(logits)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label}: 生ロジットに NaN/Inf が含まれています")
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    """数値安定な sigmoid 変換。"""
    arr = np.asarray(logits, dtype=np.float32)
    clipped = np.clip(arr, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """確率マップをロジット空間へ変換する（異種モデルブレンド用）。"""
    p = np.clip(np.asarray(probs, dtype=np.float32), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _predict_logits_array(
    model: nn.Module,
    images: np.ndarray,
    *,
    eval_size: int,
    batch_size: int,
    device: torch.device,
    tta_mode: str = "none",
) -> np.ndarray:
    """画像配列 `(N, S, S, 3)` に対する生ロジット `(N, eval_size, eval_size) float32` を返す。"""
    model.eval()
    ds = SegmentationDataset(images, masks=None, augment=False, stain_aug=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    use_amp = device.type == "cuda"
    outs: list[np.ndarray] = []

    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if tta_mode == "d4":
                    # 4-way geometric TTA（D4 群の部分集合: 恒等・左右反転・上下反転・90度回転）のロジット平均
                    p0 = model(xb)
                    p1 = torch.flip(model(torch.flip(xb, dims=[3])), dims=[3])
                    p2 = torch.flip(model(torch.flip(xb, dims=[2])), dims=[2])
                    p3 = torch.rot90(model(torch.rot90(xb, k=1, dims=[2, 3])), k=3, dims=[2, 3])
                    logits = 0.25 * (p0 + p1 + p2 + p3)
                else:
                    logits = model(xb)
            if logits.shape[-2:] != (eval_size, eval_size):
                logits = F.interpolate(
                    logits.float(),
                    size=(eval_size, eval_size),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                logits = logits.float()
            outs.append(logits[:, 0].cpu().numpy().astype(np.float32))

    return np.concatenate(outs, axis=0)


def predict_logits_array(
    model: nn.Module,
    images: np.ndarray,
    *,
    eval_size: int,
    batch_size: int,
    device: torch.device,
    tta_mode: str = "none",
) -> np.ndarray:
    """公開入口: 画像配列に対する生ロジットを推論する。"""
    return _predict_logits_array(
        model,
        images,
        eval_size=eval_size,
        batch_size=batch_size,
        device=device,
        tta_mode=tta_mode,
    )


def fit_predict_fold(
    *,
    encoder_name: str,
    pretrained: bool,
    tr_images: np.ndarray,
    tr_masks: np.ndarray,
    va_images: np.ndarray,
    ho_images: np.ndarray,
    te_images: np.ndarray,
    eval_size: int,
    params: Mapping[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, torch.Tensor], dict[str, object]]:
    """1 fold を学習し、検証・ホールドアウト・テストの生ロジットと state_dict・ロード検査結果を返す。"""
    set_deterministic_seed(seed)
    model = EncoderUNet(encoder_name, pretrained=pretrained).to(device)
    load_info = verify_pretrained_encoder_load(model, expect_pretrained=pretrained)

    epochs = int(params.get("epochs", 12))
    batch_size = int(params.get("batch_size", 8))
    lr = float(params.get("lr", 3e-4))
    weight_decay = float(params.get("weight_decay", 1e-4))
    stain_aug = bool(params.get("stain_aug", False))
    tta_mode = str(params.get("tta_mode", "none"))

    tr_ds = SegmentationDataset(tr_images, tr_masks, augment=True, stain_aug=stain_aug, seed=seed)
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(epochs):
        tr_ds.set_epoch(epoch)
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(xb)
                loss = bce_dice_loss(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

    va_logits = _predict_logits_array(
        model,
        va_images,
        eval_size=eval_size,
        batch_size=batch_size,
        device=device,
        tta_mode=tta_mode,
    )
    ho_logits = _predict_logits_array(
        model,
        ho_images,
        eval_size=eval_size,
        batch_size=batch_size,
        device=device,
        tta_mode=tta_mode,
    )
    te_logits = _predict_logits_array(
        model,
        te_images,
        eval_size=eval_size,
        batch_size=batch_size,
        device=device,
        tta_mode=tta_mode,
    )

    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return va_logits, ho_logits, te_logits, cpu_state, load_info


def save_fold_bundle(
    path: Path,
    *,
    recipe: RecipeConfig,
    eval_size: int,
    fold_states: list[dict[str, torch.Tensor]],
    organ_thresholds: dict[str, float],
) -> None:
    """5-fold の学習済み重みと設定を `.pt` バンドルとして保存する。"""
    payload = {
        "family": recipe.family,
        "recipe": recipe.to_dict(),
        "encoder_name": recipe.encoder_name,
        "image_size": recipe.image_size,
        "eval_size": int(eval_size),
        "organ_thresholds": dict(organ_thresholds),
        "folds": fold_states,
    }
    torch.save(payload, path)


def reload_and_predict_probs(
    bundle_path: Path,
    images: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    """保存済み `.pt` モデルバンドルを再ロードして fold 平均確率マップ `(N, E, E)` を返す。"""
    payload: dict[str, Any] = torch.load(bundle_path, map_location="cpu", weights_only=False)
    encoder_name = str(payload["encoder_name"])
    eval_size = int(payload["eval_size"])
    tta_mode = str(payload["recipe"]["params"].get("tta_mode", "none"))
    folds: list[dict[str, torch.Tensor]] = payload["folds"]

    logits_sum = np.zeros((images.shape[0], eval_size, eval_size), dtype=np.float64)
    for state in folds:
        model = EncoderUNet(encoder_name, pretrained=False).to(device)
        model.load_state_dict(state, strict=True)
        fold_logits = _predict_logits_array(
            model,
            images,
            eval_size=eval_size,
            batch_size=batch_size,
            device=device,
            tta_mode=tta_mode,
        )
        logits_sum += fold_logits.astype(np.float64)

    mean_logits = (logits_sum / len(folds)).astype(np.float32)
    return logits_to_probs(mean_logits)


def reload_single_fold_probs(
    bundle_path: Path,
    fold_idx: int,
    images: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    """保存済み `.pt` モデルバンドルから指定 fold のモデルだけを再ロードして確率マップを返す。"""
    payload: dict[str, Any] = torch.load(bundle_path, map_location="cpu", weights_only=False)
    encoder_name = str(payload["encoder_name"])
    eval_size = int(payload["eval_size"])
    tta_mode = str(payload["recipe"]["params"].get("tta_mode", "none"))
    state: dict[str, torch.Tensor] = payload["folds"][fold_idx]
    model = EncoderUNet(encoder_name, pretrained=False).to(device)
    model.load_state_dict(state, strict=True)
    fold_logits = _predict_logits_array(
        model,
        images,
        eval_size=eval_size,
        batch_size=batch_size,
        device=device,
        tta_mode=tta_mode,
    )
    return logits_to_probs(fold_logits)
