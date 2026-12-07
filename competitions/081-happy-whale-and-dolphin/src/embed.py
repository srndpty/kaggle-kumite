"""凍結した ResNet-18 の埋め込みと、そのキャッシュ。"""

import json
import urllib.request
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.models import resnet18

IMAGE_SIZE = 224
EMBEDDING_DIM = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGENET_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
IMAGENET_REVISION = "IMAGENET1K_V1"


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def preprocess(image: np.ndarray) -> np.ndarray:
    """uint8 の HWC を、ImageNet の平均と標準偏差で正規化した 224px の CHW にする。"""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"画像は HWC の 3 チャンネルが必要です（形状 {image.shape}）")
    resized = (
        Image.fromarray(image)
        .convert("RGB")
        .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    )
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(normalized, (2, 0, 1))


def resnet18_encoder(state: Mapping[str, Tensor]) -> nn.Module:
    """全結合層を外した ResNet-18。重みは固定する。"""
    model = resnet18(weights=None)
    model.load_state_dict(state)
    # 全結合層の手前まで。avgpool の (N, 512, 1, 1) を (N, 512) にする。
    encoder = nn.Sequential(*list(model.children())[:-1], nn.Flatten(1))
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def encode_batch(model: nn.Module, batch: np.ndarray) -> np.ndarray:
    """NCHW の float32 を L2 正規化した float64 の埋め込みにする。"""
    if batch.ndim != 4 or batch.shape[1] != 3:
        raise ValueError(f"バッチは NCHW が必要です（形状 {batch.shape}）")
    with torch.no_grad():
        output = model(torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)))
    return l2_normalize(output.detach().cpu().numpy())


def download_imagenet_weights(path: Path) -> None:
    """ImageNet の ResNet-18 state dict を置く。既存ファイルは上書きしない。"""
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    urllib.request.urlretrieve(IMAGENET_URL, temporary)
    temporary.replace(path)


def write_cache(
    directory: Path, embeddings: np.ndarray, names: list[str], *, revision: str
) -> None:
    """埋め込み・画像順・前処理の記録をキャッシュ契約の形で書く。"""
    if len(names) != len(embeddings):
        raise ValueError("画像名と埋め込みの件数が一致しません")
    normalized = l2_normalize(embeddings)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "embeddings.npy", normalized)
    (directory / "order.json").write_text(
        json.dumps(names, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    meta = {
        "backbone": "resnet18",
        "image_size": IMAGE_SIZE,
        "revision": revision,
        "mean": IMAGENET_MEAN.tolist(),
        "std": IMAGENET_STD.tolist(),
        "embedding_dim": int(normalized.shape[1]),
    }
    (directory / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
