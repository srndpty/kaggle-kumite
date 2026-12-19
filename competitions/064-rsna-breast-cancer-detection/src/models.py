"""#064 2D 画像分類モデル定義・事前学習重みピン留め・チェックポイント出所検証。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import timm
import torch
from torch import nn

from kumite.provenance import file_sha256

DEFAULT_BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"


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


# 2026-12-18 にローカル HuggingFace Hub キャッシュで観測・固定した実ファイルハッシュ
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


def build_classifier(
    backbone: str = DEFAULT_BACKBONE,
    *,
    pretrained: bool = True,
    drop_rate: float = 0.2,
    drop_path_rate: float = 0.1,
    verify_pinned: bool = True,
    hf_cache_dir: Path | None = None,
    pinned_registry: Mapping[str, PinnedPretrainedModel] | None = None,
) -> nn.Module:
    """`timm` の 1 出力（二値分類ロジット）モデルを構築する。

    `pretrained=True` かつ `verify_pinned=True` の場合、SHA-256 照合済みの
    ローカルスナップショットファイルからのみロードする。
    """
    overlay: dict[str, object] | None = None
    if pretrained and verify_pinned:
        weight_path, _ = resolve_and_verify_pretrained_weights(
            backbone, hf_cache_dir=hf_cache_dir, pinned_registry=pinned_registry
        )
        overlay = {"file": str(weight_path)}
    model = timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=1,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
        pretrained_cfg_overlay=overlay,
    )
    verify_model_weights_after_load(model)
    return model


def verify_model_weights_after_load(
    model: nn.Module, *, expected_keys: set[str] | None = None
) -> dict[str, int]:
    """ロード直後の重み過不足・NaN/Inf・パラメータ数を検査する（`model_load` 境界用）。"""
    state = model.state_dict()
    if expected_keys is not None:
        actual = set(state.keys())
        if actual != expected_keys:
            missing = sorted(expected_keys - actual)
            unexpected = sorted(actual - expected_keys)
            raise ValueError(
                f"重みキーが一致しません: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
    total_params = 0
    trainable_params = 0
    for name, tensor in state.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"モデル重みに NaN/Inf が含まれます: {name}")
    for param in model.parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    if total_params == 0:
        raise ValueError("モデルのパラメータ数が 0 です")
    return {"total_params": total_params, "trainable_params": trainable_params}


def load_checkpoint_strict(
    model: nn.Module, checkpoint_path: str, device: torch.device
) -> nn.Module:
    """保存済み state_dict を厳密ロード（`strict=True`）し、直後に重みを検査する。"""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"state_dict 形式のチェックポイントが必要です: {checkpoint_path}")
    expected_keys = set(model.state_dict().keys())
    incompatible = model.load_state_dict(payload, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f"チェックポイントの重み過不足: {incompatible}")
    verify_model_weights_after_load(model, expected_keys=expected_keys)
    return model


def canonical_patient_set_sha256(patient_ids: np.ndarray | list[object]) -> str:
    """学習患者 ID 集合を正規化ソートして SHA-256 を返す（重複排除・順序非依存）。"""
    unique_sorted = sorted({str(pid) for pid in patient_ids})
    return hashlib.sha256("\n".join(unique_sorted).encode("utf-8")).hexdigest()


def canonical_config_sha256(config: Mapping[str, object]) -> str:
    """実効設定辞書を正規化 JSON（`allow_nan=False`）化して SHA-256 を返す。"""
    raw = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CheckpointProvenance:
    """fold チェックポイントの出所を封印するサイドカー証跡（`--resume-checkpoints-dir` 検証用）。"""

    schema_version: int
    fold_id: int
    train_patient_ids_sha256: str
    recipe: str
    backbone: str
    config_sha256: str
    cache_id: str
    cache_generation: str
    pretrained_sha256: str
    weights_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CheckpointProvenance:
        return cls(
            schema_version=int(cast(int, data["schema_version"])),
            fold_id=int(cast(int, data["fold_id"])),
            train_patient_ids_sha256=str(data["train_patient_ids_sha256"]),
            recipe=str(data["recipe"]),
            backbone=str(data["backbone"]),
            config_sha256=str(data["config_sha256"]),
            cache_id=str(data["cache_id"]),
            cache_generation=str(data["cache_generation"]),
            pretrained_sha256=str(data["pretrained_sha256"]),
            weights_sha256=str(data["weights_sha256"]),
        )


def provenance_path_for(checkpoint_path: Path) -> Path:
    """`fold_0.pt` に対応するサイドカー証跡 `fold_0.provenance.json` のパスを返す。"""
    return checkpoint_path.with_suffix(".provenance.json")


def write_checkpoint_with_provenance(
    *,
    checkpoint_path: Path,
    state_dict: Mapping[str, torch.Tensor],
    fold_id: int,
    train_patient_ids: np.ndarray | list[object],
    recipe: str,
    backbone: str,
    config: Mapping[str, object],
    cache_id: str,
    cache_generation: str,
    pretrained_sha256: str,
) -> CheckpointProvenance:
    """チェックポイント本体と出所サイドカー JSON を原子的に書き出す。"""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in state_dict.items()}
    with tempfile.NamedTemporaryFile(
        dir=checkpoint_path.parent,
        prefix=f"tmp_{checkpoint_path.stem}_",
        suffix=".pt",
        delete=False,
    ) as tmp:
        tmp_ckpt = Path(tmp.name)
    try:
        with tmp_ckpt.open("wb") as fh:
            torch.save(cpu_state, fh)
        weights_sha = file_sha256(tmp_ckpt)
        prov = CheckpointProvenance(
            schema_version=1,
            fold_id=fold_id,
            train_patient_ids_sha256=canonical_patient_set_sha256(train_patient_ids),
            recipe=recipe,
            backbone=backbone,
            config_sha256=canonical_config_sha256(config),
            cache_id=cache_id,
            cache_generation=cache_generation,
            pretrained_sha256=pretrained_sha256,
            weights_sha256=weights_sha,
        )
        prov_path = provenance_path_for(checkpoint_path)
        payload = json.dumps(prov.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=checkpoint_path.parent, prefix=f".tmp-{prov_path.stem}-", delete=False
        ) as ptmp:
            tmp_prov = Path(ptmp.name)
            ptmp.write(payload.encode("utf-8"))
        try:
            tmp_ckpt.replace(checkpoint_path)
            tmp_prov.replace(prov_path)
        except BaseException:
            tmp_prov.unlink(missing_ok=True)
            raise
    except BaseException:
        tmp_ckpt.unlink(missing_ok=True)
        raise
    return prov


def verify_checkpoint_provenance(
    *,
    checkpoint_path: Path,
    expected_fold_id: int,
    expected_train_patient_ids: np.ndarray | list[object],
    expected_recipe: str,
    expected_backbone: str,
    expected_config: Mapping[str, object],
    expected_cache_id: str,
    expected_cache_generation: str,
    expected_pretrained_sha256: str,
) -> CheckpointProvenance:
    """再開チェックポイントの出所証跡と本体 SHA-256 を全項目厳密照合する。"""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"チェックポイントがありません: {checkpoint_path}")
    prov_path = provenance_path_for(checkpoint_path)
    if not prov_path.is_file():
        raise FileNotFoundError(
            f"チェックポイントの出所証跡がありません（未封印の重みは再開できません）: {prov_path}"
        )
    raw = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"不正な出所証跡 JSON です: {prov_path}")
    prov = CheckpointProvenance.from_dict(raw)
    if prov.schema_version != 1:
        raise ValueError(f"未対応の出所証跡 schema_version です: {prov.schema_version}")

    expected_fields: dict[str, object] = {
        "fold_id": expected_fold_id,
        "train_patient_ids_sha256": canonical_patient_set_sha256(expected_train_patient_ids),
        "recipe": expected_recipe,
        "backbone": expected_backbone,
        "config_sha256": canonical_config_sha256(expected_config),
        "cache_id": expected_cache_id,
        "cache_generation": expected_cache_generation,
        "pretrained_sha256": expected_pretrained_sha256,
    }
    actual_dict = prov.to_dict()
    for key, exp_val in expected_fields.items():
        if actual_dict[key] != exp_val:
            raise ValueError(
                f"チェックポイント出所不一致 ({checkpoint_path.name}, {key}): "
                f"actual={actual_dict[key]!r}, expected={exp_val!r}"
            )
    actual_weights_sha = file_sha256(checkpoint_path)
    if actual_weights_sha != prov.weights_sha256:
        raise ValueError(
            f"チェックポイント本体 SHA-256 不一致 ({checkpoint_path.name}): "
            f"actual={actual_weights_sha}, expected={prov.weights_sha256}"
        )
    return prov
