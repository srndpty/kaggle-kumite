"""#065 3D CT スライス集約モデル定義・事前学習重みピン留め・チェックポイント出所検証。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import timm
import torch
from inputs import TARGET_COLUMNS
from torch import nn

from kumite.provenance import file_sha256

DEFAULT_BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"
PoolMode = Literal["mean", "max", "attention", "bigru"]


@dataclass(frozen=True)
class PinnedPretrainedModel:
    """`timm` / HuggingFace Hub 事前学習済み重みの実効リビジョンと SHA-256 契約。"""

    backbone: str
    repo_id: str
    revision: str
    filename: str
    sha256: str
    hash_origin: Literal["upstream_pinned", "local_observed"] = "local_observed"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


# ローカル HuggingFace Hub キャッシュで観測・固定した実ファイルハッシュ
PINNED_PRETRAINED_MODELS: dict[str, PinnedPretrainedModel] = {
    "convnext_tiny.fb_in22k_ft_in1k": PinnedPretrainedModel(
        backbone="convnext_tiny.fb_in22k_ft_in1k",
        repo_id="timm/convnext_tiny.fb_in22k_ft_in1k",
        revision="bc48a87f119bae1b06418f5340bfa97ef75d4609",
        filename="model.safetensors",
        sha256="77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a",
        hash_origin="local_observed",
    ),
    "tf_efficientnetv2_s.in21k_ft_in1k": PinnedPretrainedModel(
        backbone="tf_efficientnetv2_s.in21k_ft_in1k",
        repo_id="timm/tf_efficientnetv2_s.in21k_ft_in1k",
        revision="ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e",
        filename="model.safetensors",
        sha256="6f1933fb6c0d760eae03863ad0110570393e16c0610f8fe94dc9f978e52ec59c",
        hash_origin="local_observed",
    ),
}


def default_hf_hub_cache() -> Path:
    """HuggingFace Hub のキャッシュディレクトリを返す。"""
    if env_hub := os.environ.get("HF_HUB_CACHE"):
        return Path(env_hub)
    if env_home := os.environ.get("HF_HOME"):
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_and_verify_pretrained_weights(
    backbone: str,
    *,
    hf_cache_dir: Path | None = None,
    pinned_registry: Mapping[str, PinnedPretrainedModel] | None = None,
) -> tuple[Path, PinnedPretrainedModel]:
    """ピン留めされた事前学習重みファイルを特定し、SHA-256 を厳密照合する。"""
    registry = PINNED_PRETRAINED_MODELS if pinned_registry is None else pinned_registry
    if backbone not in registry:
        raise KeyError(
            f"事前学習重みがピン留めされていないバックボーンです: {backbone!r} "
            f"(登録済み: {sorted(registry)})"
        )
    spec = registry[backbone]
    hub_dir = default_hf_hub_cache() if hf_cache_dir is None else hf_cache_dir
    repo_folder = f"models--{spec.repo_id.replace('/', '--')}"
    weight_path = hub_dir / repo_folder / "snapshots" / spec.revision / spec.filename
    if not weight_path.is_file():
        raise FileNotFoundError(
            f"ピン留め済み事前学習重みが見つかりません: {weight_path} "
            f"(repo={spec.repo_id}, revision={spec.revision})"
        )
    actual_sha = file_sha256(weight_path)
    if actual_sha != spec.sha256:
        raise ValueError(
            f"事前学習重みの SHA-256 が一致しません ({backbone}): "
            f"actual={actual_sha}, expected={spec.sha256}"
        )
    return weight_path, spec


class CervicalSpineMILModel(nn.Module):
    """2D/2.5D バックボーン + スライス系列集約ヘッド（8 ターゲット生 logit 出力）。"""

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        *,
        pool_mode: PoolMode = "mean",
        num_targets: int = len(TARGET_COLUMNS),
        pretrained: bool = True,
        drop_rate: float = 0.2,
        drop_path_rate: float = 0.1,
        grad_checkpointing: bool = False,
        verify_pinned: bool = True,
        hf_cache_dir: Path | None = None,
        pinned_registry: Mapping[str, PinnedPretrainedModel] | None = None,
    ) -> None:
        super().__init__()
        if pool_mode not in ("mean", "max", "attention", "bigru"):
            raise ValueError(f"未対応の pool_mode です: {pool_mode!r}")

        overlay: dict[str, object] | None = None
        if pretrained and verify_pinned:
            weight_path, _ = resolve_and_verify_pretrained_weights(
                backbone, hf_cache_dir=hf_cache_dir, pinned_registry=pinned_registry
            )
            overlay = {"file": str(weight_path)}

        self.backbone_name = backbone
        self.pool_mode = pool_mode
        self.num_targets = num_targets
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            pretrained_cfg_overlay=overlay,
            num_classes=0,
            drop_rate=0.0,
            drop_path_rate=drop_path_rate,
        )
        if grad_checkpointing and hasattr(self.encoder, "set_grad_checkpointing"):
            cast(Any, self.encoder).set_grad_checkpointing(enable=True)

        feat_dim = int(cast(int, self.encoder.num_features))
        self.feat_dim = feat_dim
        self.dropout = nn.Dropout(p=drop_rate)

        if pool_mode in ("mean", "max"):
            self.attn_v: nn.Module | None = None
            self.attn_u: nn.Module | None = None
            self.attn_w: nn.Module | None = None
            self.seq_gru: nn.GRU | None = None
            self.head = nn.Linear(feat_dim, num_targets)
        elif pool_mode == "attention":
            hidden = max(64, feat_dim // 4)
            self.attn_v = nn.Linear(feat_dim, hidden)
            self.attn_u = nn.Linear(feat_dim, hidden)
            self.attn_w = nn.Linear(hidden, 1)
            self.seq_gru = None
            self.head = nn.Linear(feat_dim, num_targets)
        else:
            hidden = max(128, feat_dim // 2)
            self.seq_gru = nn.GRU(
                input_size=feat_dim,
                hidden_size=hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            gru_dim = hidden * 2
            attn_h = max(64, gru_dim // 4)
            self.attn_v = nn.Linear(gru_dim, attn_h)
            self.attn_u = nn.Linear(gru_dim, attn_h)
            self.attn_w = nn.Linear(attn_h, 1)
            self.head = nn.Linear(gru_dim, num_targets)

    def _attention_pool(self, feats: torch.Tensor) -> torch.Tensor:
        assert self.attn_v is not None and self.attn_u is not None and self.attn_w is not None
        scores = self.attn_w(torch.tanh(self.attn_v(feats)) * torch.sigmoid(self.attn_u(feats)))
        weights = torch.softmax(scores, dim=1)  # (B, S, 1)
        return (feats * weights).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """入力 `(B, S, 3, H, W)` から生 logit `(B, 8)` を返す。"""
        if x.ndim != 5:
            raise ValueError(f"5D 入力 (B, S, 3, H, W) が必要です: shape={tuple(x.shape)}")
        b, s, c, h, w = x.shape
        flat = x.reshape(b * s, c, h, w)
        feats = cast(torch.Tensor, self.encoder(flat)).reshape(b, s, self.feat_dim)

        if self.pool_mode == "mean":
            pooled = feats.mean(dim=1)
        elif self.pool_mode == "max":
            pooled = feats.max(dim=1).values
        elif self.pool_mode == "attention":
            pooled = self._attention_pool(feats)
        else:
            assert self.seq_gru is not None
            seq_out, _ = self.seq_gru(feats)
            pooled = self._attention_pool(seq_out)

        return cast(torch.Tensor, self.head(self.dropout(pooled)))


def verify_model_weights_after_load(model: CervicalSpineMILModel) -> dict[str, object]:
    """事前学習モデルロード直後の重み過不足・有限性・共有構造を検査する。"""
    params = list(model.named_parameters())
    if not params:
        raise ValueError("モデルのパラメータが空です")
    total_params = 0
    seen_data_ptrs: dict[int, str] = {}
    shared_pairs: list[tuple[str, str]] = []
    for name, param in params:
        if not torch.isfinite(param).all():
            raise ValueError(f"ロード直後のパラメータに NaN/Inf が含まれます: {name}")
        total_params += int(param.numel())
        ptr = int(param.data_ptr())
        if ptr in seen_data_ptrs:
            shared_pairs.append((seen_data_ptrs[ptr], name))
        else:
            seen_data_ptrs[ptr] = name

    head_weight = model.head.weight
    if tuple(head_weight.shape) != (model.num_targets, head_weight.shape[1]):
        raise ValueError(f"ヘッド出力次元が不正です: {tuple(head_weight.shape)}")
    return {
        "backbone": model.backbone_name,
        "pool_mode": model.pool_mode,
        "num_parameters": total_params,
        "num_tensors": len(params),
        "shared_weight_pairs": len(shared_pairs),
    }


def _state_dict_digest(state_dict: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def provenance_path_for(ckpt_path: Path) -> Path:
    return ckpt_path.with_name(f"{ckpt_path.stem}_provenance.json")


def write_checkpoint_with_provenance(
    model: CervicalSpineMILModel,
    ckpt_path: Path,
    *,
    metadata: Mapping[str, object],
) -> tuple[str, Path]:
    """チェックポイントを保存し、SHA-256 と状態辞書ダイジェストを provenance JSON へ記録する。"""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state_digest = _state_dict_digest(state)

    with tempfile.NamedTemporaryFile(
        dir=ckpt_path.parent, prefix=".tmp_ckpt_", suffix=".pt", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(state, tmp_path)
        tmp_path.replace(ckpt_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    ckpt_sha = file_sha256(ckpt_path)
    prov_path = provenance_path_for(ckpt_path)
    payload = {
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "state_dict_sha256": state_digest,
        "backbone": model.backbone_name,
        "pool_mode": model.pool_mode,
        "num_targets": model.num_targets,
        "metadata": dict(metadata),
    }
    prov_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )
    return ckpt_sha, prov_path


def load_checkpoint_strict(
    model: CervicalSpineMILModel,
    ckpt_path: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, object]:
    """チェックポイントの SHA-256 と provenance を照合したうえで strict にロードする。"""
    actual_sha = file_sha256(ckpt_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"チェックポイント SHA-256 不一致 ({ckpt_path.name}): {actual_sha} != {expected_sha256}"
        )
    prov_path = provenance_path_for(ckpt_path)
    if not prov_path.is_file():
        raise FileNotFoundError(f"チェックポイント provenance が見つかりません: {prov_path}")
    prov = cast(dict[str, object], json.loads(prov_path.read_text(encoding="utf-8")))
    if prov.get("checkpoint_sha256") != actual_sha:
        raise ValueError("チェックポイント本体と provenance の SHA-256 が一致しません")

    state = cast(
        dict[str, torch.Tensor], torch.load(ckpt_path, map_location="cpu", weights_only=True)
    )
    if _state_dict_digest(state) != prov.get("state_dict_sha256"):
        raise ValueError("ロードした state_dict のダイジェストが provenance と一致しません")
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(
            f"state_dict キー不一致: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    verify_model_weights_after_load(model)
    return prov


def predict_study_logits(
    model: CervicalSpineMILModel,
    inputs: np.ndarray,
    *,
    device: torch.device,
) -> np.ndarray:
    """テスト・パリティ検証用: `(B, S, 3, H, W)` から生 logit `(B, 8)` を推論する。"""
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(device)
        logits = model(tensor).detach().cpu().numpy().astype(np.float64)
    return logits
