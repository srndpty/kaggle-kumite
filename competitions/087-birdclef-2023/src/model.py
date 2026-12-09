"""#087 BirdCLEF 2023 の timm 音声モデル、学習ループ、後処理較正、保存・再ロード。"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import timm
import torch
from metric import padded_cmap
from numpy.typing import NDArray
from torch import nn


@dataclass(frozen=True)
class CommonConfig:
    seed: int = 42
    n_folds: int = 5
    sample_rate: int = 32000
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 640
    fmin: float = 50.0
    fmax: float = 14000.0
    cache_seconds: int = 10
    window_seconds: int = 5
    backbone: str = "tf_efficientnet_b0.ns_jft_in1k"
    pretrained: bool = True
    head_type: str = "avg"
    epochs: int = 12
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    steps_per_epoch: int = 212

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecipeConfig:
    recipe_id: str
    description: str
    secondary_weight: float = 0.0
    use_mixup: bool = False
    mixup_alpha: float = 0.4
    mixup_prob: float = 0.5
    use_specaugment: bool = False
    sampler_mode: str = "uniform"
    use_domain_weight: bool = False
    calibrate_temperature: bool = False
    backbone_override: str | None = None
    head_type_override: str | None = None
    train_window_seconds_override: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BirdClefNet(nn.Module):
    """1ch log-mel スペクトログラムに対する 2D CNN / SED 多ラベル分類モデル。"""

    def __init__(
        self,
        backbone_name: str,
        n_classes: int,
        *,
        pretrained: bool = True,
        head_type: str = "avg",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if head_type not in ("avg", "sed"):
            raise ValueError(f"Unsupported head_type: {head_type}")
        self.backbone_name = backbone_name
        self.n_classes = int(n_classes)
        self.head_type = head_type
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool="",
        )
        num_features = int(cast(Any, self.encoder.num_features))
        self.drop = nn.Dropout(dropout)
        if head_type == "avg":
            self.classifier = nn.Linear(num_features, self.n_classes)
            self.att_conv: nn.Conv1d | None = None
            self.cls_conv: nn.Conv1d | None = None
        else:
            self.classifier = None
            self.att_conv = nn.Conv1d(num_features, self.n_classes, kernel_size=1)
            self.cls_conv = nn.Conv1d(num_features, self.n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, F, T) -> サンプル単位で標準化して録音音量の差を吸収する
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
        x_norm = (x - mean) / std
        feat = self.encoder(x_norm)
        if self.head_type == "avg":
            assert self.classifier is not None
            pooled = feat.mean(dim=(2, 3))
            return self.classifier(self.drop(pooled))
        assert self.att_conv is not None and self.cls_conv is not None
        # SED ヘッド: 周波数軸を平均し、時間軸にアテンション重み付き集約を適用
        time_feat = self.drop(feat.mean(dim=2))  # (B, C, T')
        att = torch.softmax(torch.tanh(self.att_conv(time_feat)), dim=-1)
        cls_logits = self.cls_conv(time_feat)
        return (att * cls_logits).sum(dim=-1)


def verify_model_load(
    model: BirdClefNet,
    *,
    device: torch.device | None = None,
    amp_enabled: bool | None = None,
) -> dict[str, Any]:
    """モデルロード直後の重み有限性・パラメータ数・構造整合性・実行環境証跡を検査する。"""
    total_params = 0
    for name, param in model.named_parameters():
        if param.numel() == 0:
            raise ValueError(f"Empty parameter tensor: {name}")
        if not torch.isfinite(param).all():
            raise ValueError(f"Non-finite parameter tensor at load: {name}")
        total_params += int(param.numel())
    if total_params <= 0:
        raise ValueError("Model has zero parameters")
    pretrained_cfg = getattr(model.encoder, "pretrained_cfg", None)
    cfg_summary: dict[str, Any] = {}
    if isinstance(pretrained_cfg, dict):
        for k in ("architecture", "tag", "hf_hub_id", "url"):
            if k in pretrained_cfg:
                cfg_summary[k] = pretrained_cfg[k]
    return {
        "backbone": model.backbone_name,
        "head_type": model.head_type,
        "n_classes": model.n_classes,
        "total_params": total_params,
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "pretrained_cfg": cfg_summary,
        "device": str(device) if device is not None else "unspecified",
        "amp_enabled": amp_enabled,
    }


def assert_finite_logits(
    logits: NDArray[np.floating],
    *,
    expected_shape: tuple[int, int] | None = None,
) -> NDArray[np.float32]:
    """後処理（シグモイド変換・較正）直前のロジット有限性・形状を検査する。"""
    arr = np.asarray(logits)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D logits, got shape={arr.shape}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"Expected logits shape {expected_shape}, got {arr.shape}")
    arr32 = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr32)):
        raise ValueError("Logits contain NaN or Inf before postprocessing")
    return arr32


def logits_to_probs(
    logits: NDArray[np.floating],
    *,
    temperature: float = 1.0,
) -> NDArray[np.float32]:
    """ロジットに温度スケーリング + シグモイドを適用し [0, 1] の float32 確率を返す。"""
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError(f"Invalid temperature: {temperature}")
    arr = assert_finite_logits(logits).astype(np.float64)
    scaled = np.clip(arr / float(temperature), -60.0, 60.0)
    probs = 1.0 / (1.0 + np.exp(-scaled))
    return probs.astype(np.float32)


def fit_temperature_on_train(
    train_logits: NDArray[np.floating],
    train_targets: NDArray[np.number],
    *,
    grid: tuple[float, ...] = (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0),
) -> float:
    """外側学習 fold のロジットとラベルだけから最適温度を探索する（検証ラベル不使用）。"""
    best_temp = 1.0
    best_score = -1.0
    for temp in grid:
        probs = logits_to_probs(train_logits, temperature=temp)
        score = padded_cmap(train_targets, probs, padding_factor=5)
        if score > best_score + 1e-12:
            best_score = score
            best_temp = float(temp)
    return best_temp


def _apply_specaugment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """バッチ内スペクトログラム (B, 1, F, T) に周波数・時間マスクを適用する。"""
    out = x.clone()
    _, _, n_freq, n_time = out.shape
    max_f = max(1, min(16, n_freq // 6))
    max_t = max(1, min(32, n_time // 6))
    for _ in range(2):
        f_w = int(rng.integers(0, max_f + 1))
        if f_w > 0 and n_freq > f_w:
            f0 = int(rng.integers(0, n_freq - f_w))
            out[:, :, f0 : f0 + f_w, :] = 0.0
        t_w = int(rng.integers(0, max_t + 1))
        if t_w > 0 and n_time > t_w:
            t0 = int(rng.integers(0, n_time - t_w))
            out[:, :, :, t0 : t0 + t_w] = 0.0
    return out


@torch.no_grad()
def predict_mels_logits(
    model: BirdClefNet,
    mels: NDArray[np.floating],
    *,
    crop_frames: int,
    batch_size: int = 128,
    device: torch.device,
) -> NDArray[np.float32]:
    """log-mel 配列 (N, F, T) の先頭 crop_frames に対する推論ロジット (N, C) を float32 で返す。"""
    model.eval()
    n = int(mels.shape[0])
    out = np.empty((n, model.n_classes), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_np = np.ascontiguousarray(mels[start:end, :, :crop_frames], dtype=np.float32)
        xb = torch.from_numpy(batch_np).unsqueeze(1).to(device, non_blocking=True)
        logits = model(xb)
        out[start:end] = logits.float().cpu().numpy()
    return assert_finite_logits(out, expected_shape=(n, model.n_classes))


def fit_predict_fold(
    *,
    tr_mels: NDArray[np.float16],
    tr_primary: NDArray[np.uint8],
    tr_secondary: NDArray[np.uint8],
    tr_domain_weights: NDArray[np.float32],
    va_mels: NDArray[np.float16],
    common: CommonConfig,
    recipe: RecipeConfig,
    fold_idx: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], NDArray[np.float32], float, dict[str, Any]]:
    """1 fold を学習し、(state_dict_cpu, val_logits, temperature, load_info) を返す。"""
    fold_seed = int(common.seed) + fold_idx * 100
    seed_everything(fold_seed)
    rng = np.random.default_rng(fold_seed)

    backbone_name = recipe.backbone_override or common.backbone
    head_type = recipe.head_type_override or common.head_type
    n_classes = int(tr_primary.shape[1])
    model = BirdClefNet(
        backbone_name,
        n_classes,
        pretrained=common.pretrained,
        head_type=head_type,
    ).to(device)
    load_info = verify_model_load(model, device=device, amp_enabled=(device.type == "cuda"))

    # ターゲット行列の構築（E01: secondary_labels ソフトターゲット）
    tr_targets = tr_primary.astype(np.float32)
    if recipe.secondary_weight > 0.0:
        tr_targets = np.maximum(
            tr_targets, tr_secondary.astype(np.float32) * float(recipe.secondary_weight)
        )

    # サンプル重み（E04: 品質・東アフリカ地域重み）
    if recipe.use_domain_weight:
        sample_weights = tr_domain_weights.astype(np.float32)
    else:
        sample_weights = np.ones(len(tr_mels), dtype=np.float32)

    train_win_sec = recipe.train_window_seconds_override or common.window_seconds
    train_crop_frames = (common.sample_rate * train_win_sec) // common.hop_length
    val_crop_frames = (common.sample_rate * common.window_seconds) // common.hop_length
    n_train = int(tr_mels.shape[0])
    t_total = int(tr_mels.shape[2])
    max_start = max(0, t_total - train_crop_frames)

    if recipe.sampler_mode == "inv_sqrt":
        class_counts = np.maximum(tr_primary.sum(axis=0).astype(np.float64), 1.0)
        primary_idx = np.argmax(tr_primary, axis=1)
        inv_sqrt_w = 1.0 / np.sqrt(class_counts[primary_idx])
        inv_sqrt_p = inv_sqrt_w / float(inv_sqrt_w.sum())
        epoch_size = max(common.batch_size, common.steps_per_epoch * common.batch_size)
    elif recipe.sampler_mode == "uniform":
        inv_sqrt_p = None
        epoch_size = n_train
    else:
        raise ValueError(f"Unsupported sampler_mode: {recipe.sampler_mode}")

    n_batches = (epoch_size + common.batch_size - 1) // common.batch_size
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=common.lr, weight_decay=common.weight_decay
    )
    total_steps = max(1, common.epochs * n_batches)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    use_amp = device.type == "cuda"

    model.train()
    for _epoch in range(common.epochs):
        if inv_sqrt_p is not None:
            order = rng.choice(n_train, size=epoch_size, replace=True, p=inv_sqrt_p)
        else:
            order = rng.permutation(n_train)

        for b_start in range(0, epoch_size, common.batch_size):
            b_idx = order[b_start : b_start + common.batch_size]
            if max_start > 0:
                offset = int(rng.integers(0, max_start + 1))
                x_np = tr_mels[b_idx, :, offset : offset + train_crop_frames]
            else:
                x_np = tr_mels[b_idx, :, :train_crop_frames]

            xb = (
                torch.from_numpy(np.ascontiguousarray(x_np))
                .unsqueeze(1)
                .to(device, non_blocking=True)
                .float()
            )
            yb = torch.from_numpy(tr_targets[b_idx]).to(device, non_blocking=True)
            wb = torch.from_numpy(sample_weights[b_idx]).to(device, non_blocking=True)

            if recipe.use_specaugment:
                xb = _apply_specaugment(xb, rng)

            if recipe.use_mixup and xb.size(0) > 1 and rng.random() < recipe.mixup_prob:
                lam = float(rng.beta(recipe.mixup_alpha, recipe.mixup_alpha))
                perm = torch.randperm(xb.size(0), device=device)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                yb = lam * yb + (1.0 - lam) * yb[perm]
                wb = lam * wb + (1.0 - lam) * wb[perm]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
                loss_mat = criterion(logits, yb)
                loss = (loss_mat.mean(dim=1) * wb).mean()
            loss.backward()
            optimizer.step()
            scheduler.step()

    val_logits = predict_mels_logits(
        model,
        va_mels,
        crop_frames=val_crop_frames,
        batch_size=max(64, common.batch_size * 2),
        device=device,
    )

    temperature = 1.0
    if recipe.calibrate_temperature:
        tr_logits = predict_mels_logits(
            model,
            tr_mels,
            crop_frames=val_crop_frames,
            batch_size=max(64, common.batch_size * 2),
            device=device,
        )
        temperature = fit_temperature_on_train(tr_logits, tr_primary)

    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return state_cpu, val_logits, temperature, load_info


def save_fold_bundle(
    path: Path,
    *,
    backbone_name: str,
    head_type: str,
    species: tuple[str, ...],
    fold_states: list[dict[str, torch.Tensor]],
    fold_temperatures: list[float],
    cache_config: dict[str, Any],
) -> None:
    """5-fold モデル重みとメタ情報を単一の PyTorch バンドルに保存する。"""
    payload = {
        "backbone_name": backbone_name,
        "head_type": head_type,
        "species": list(species),
        "fold_states": fold_states,
        "fold_temperatures": [float(t) for t in fold_temperatures],
        "cache_config": cache_config,
    }
    torch.save(payload, path)


def reload_and_predict_logits_and_probs(
    bundle_path: Path,
    mels: NDArray[np.floating],
    *,
    crop_frames: int,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[list[NDArray[np.float32]], list[float], NDArray[np.float32]]:
    """保存済みモデルバンドルを再ロードし、(各fold生ロジット, 各fold温度, 全fold平均確率) を返す。"""
    payload: dict[str, Any] = torch.load(bundle_path, map_location="cpu", weights_only=False)
    backbone_name = str(payload["backbone_name"])
    head_type = str(payload["head_type"])
    species = list(payload["species"])
    fold_states: list[dict[str, torch.Tensor]] = payload["fold_states"]
    fold_temps: list[float] = [float(t) for t in payload["fold_temperatures"]]
    if not fold_states or len(fold_states) != len(fold_temps):
        raise ValueError("Invalid fold_states / fold_temperatures in model bundle")

    n_classes = len(species)
    fold_logits: list[NDArray[np.float32]] = []
    prob_sum = np.zeros((mels.shape[0], n_classes), dtype=np.float64)
    for state_dict, temp in zip(fold_states, fold_temps, strict=True):
        net = BirdClefNet(backbone_name, n_classes, pretrained=False, head_type=head_type).to(
            device
        )
        net.load_state_dict(state_dict, strict=True)
        verify_model_load(net, device=device, amp_enabled=False)
        logits = predict_mels_logits(
            net, mels, crop_frames=crop_frames, batch_size=batch_size, device=device
        )
        fold_logits.append(logits)
        prob_sum += logits_to_probs(logits, temperature=temp).astype(np.float64)
    return fold_logits, fold_temps, (prob_sum / float(len(fold_states))).astype(np.float32)


def reload_and_predict_probs(
    bundle_path: Path,
    mels: NDArray[np.floating],
    *,
    crop_frames: int,
    device: torch.device,
    batch_size: int = 128,
) -> NDArray[np.float32]:
    """保存済みモデルバンドルを再ロードし、全 fold 平均確率 (N, C) を返す。"""
    _, _, probs = reload_and_predict_logits_and_probs(
        bundle_path, mels, crop_frames=crop_frames, device=device, batch_size=batch_size
    )
    return probs
