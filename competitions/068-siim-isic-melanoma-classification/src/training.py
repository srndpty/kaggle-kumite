"""候補モデルの学習と推論。CV と全量学習で共通の入口を使う。"""

import json
from collections.abc import Callable, Mapping
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from models import ImageClassifier, finite_features, metadata_model, metadata_preprocessor
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from kumite.provenance import checked_bytes

IMAGE_SIZE = 224
BATCH_SIZE = 32
IMAGE_WORKERS = 4
EPOCHS = 3
LEARNING_RATE = 0.0001

TRANSFORM = v2.Compose(
    [
        v2.ToImage(),
        v2.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


class Lesions(Dataset[tuple[Tensor, Tensor, Tensor]]):
    def __init__(
        self, rows: pd.DataFrame, image_dir: Path, metadata: np.ndarray, digests: Mapping[str, str]
    ) -> None:
        self.paths = [image_dir / f"{image}.jpg" for image in rows["image_name"]]
        self.digests = [digests[f"{image_dir.name}/{path.name}"] for path in self.paths]
        self.metadata = torch.as_tensor(metadata, dtype=torch.float32)
        self.targets = torch.as_tensor(
            rows["target"].to_numpy(copy=True) if "target" in rows else np.zeros(len(rows)),
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        with Image.open(BytesIO(checked_bytes(self.paths[index], self.digests[index]))) as image:
            image.draft("RGB", (IMAGE_SIZE, IMAGE_SIZE))
            pixels = TRANSFORM(image.convert("RGB"))
        return pixels, self.metadata[index], self.targets[index]


def finite_tensor(value: Tensor, name: str) -> Tensor:
    if not torch.isfinite(value).all().item():
        raise ValueError(f"Non-finite {name}")
    return value


def weighted_bce(variant: str, device: torch.device) -> nn.BCEWithLogitsLoss:
    return nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(5.0 if variant == "E03" else 1.0, device=device)
    )


def fit_model(
    variant: str,
    train: pd.DataFrame,
    image_dir: Path,
    *,
    digests: Mapping[str, str],
    seed: int,
    device: torch.device,
    save: Path,
) -> Callable[[pd.DataFrame, Path], np.ndarray]:
    horizontal_flip = variant.endswith("-flip")
    variant = variant.removesuffix("-flip")
    if variant == "E01":
        if horizontal_flip:
            raise ValueError("Horizontal flip requires an image model")
        transform, classifier = metadata_model(train, train["target"].to_numpy())
        joblib.dump((transform, classifier), save)

        def predict_metadata(rows: pd.DataFrame, _: Path) -> np.ndarray:
            return classifier.predict_proba(finite_features(np.asarray(transform.transform(rows))))[
                :, 1
            ]

        return predict_metadata

    if variant not in {"E00", "E02", "E03"}:
        raise ValueError(f"Unknown model variant: {variant}")
    torch.manual_seed(seed)
    transform = metadata_preprocessor().fit(train) if variant == "E02" else None

    def features(rows: pd.DataFrame) -> np.ndarray:
        if transform is None:
            return np.empty((len(rows), 0), dtype=np.float32)
        return finite_features(np.asarray(transform.transform(rows), dtype=np.float32))

    train_features = features(train)
    model = ImageClassifier(train_features.shape[1], pretrained=True).to(device)
    loss_fn = weighted_bce(variant, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    workers = IMAGE_WORKERS if device.type == "cuda" else 0
    loader = DataLoader(
        Lesions(train, image_dir, train_features, digests),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    losses: list[float] = []
    for epoch in range(EPOCHS):
        total = 0.0
        for pixels, meta, target in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = finite_tensor(model(pixels.to(device), meta.to(device)), "logits")
            loss = finite_tensor(loss_fn(logits, target.to(device)), "loss")
            total += float(loss.detach()) * len(target)
            loss.backward()
            optimizer.step()
        losses.append(total / len(train))
        print(f"{variant} epoch {epoch + 1}/{EPOCHS}: {losses[-1]:.6f}", flush=True)
    save.with_suffix(".loss.json").write_text(json.dumps(losses) + "\n", encoding="utf-8")
    torch.save(model.state_dict(), save)
    if transform is not None:
        joblib.dump(transform, save.with_suffix(".metadata.joblib"))

    return image_predictor(
        model, features, digests=digests, device=device, horizontal_flip=horizontal_flip
    )


def image_predictor(
    model: nn.Module,
    features: Callable[[pd.DataFrame], np.ndarray],
    *,
    digests: Mapping[str, str],
    device: torch.device,
    horizontal_flip: bool,
) -> Callable[[pd.DataFrame, Path], np.ndarray]:
    workers = IMAGE_WORKERS if device.type == "cuda" else 0

    def predict(rows: pd.DataFrame, directory: Path) -> np.ndarray:
        model.eval()
        batches = DataLoader(
            Lesions(rows, directory, features(rows), digests),
            batch_size=BATCH_SIZE,
            num_workers=workers,
            pin_memory=workers > 0,
        )
        predictions: list[np.ndarray] = []
        with torch.inference_mode():
            for pixels, meta, _ in batches:
                pixels, meta = pixels.to(device), meta.to(device)
                pred = finite_tensor(model(pixels, meta), "logits").sigmoid()
                if horizontal_flip:
                    pred = (
                        pred
                        + finite_tensor(model(pixels.flip(-1), meta), "flipped logits").sigmoid()
                    ) * 0.5
                predictions.append(pred.cpu().numpy())
        return np.concatenate(predictions)

    return predict


def load_predictor(
    variant: str,
    weights: Path,
    expected: str,
    *,
    digests: Mapping[str, str],
    device: torch.device,
    metadata_digest: str | None = None,
) -> Callable[[pd.DataFrame, Path], np.ndarray]:
    payload = checked_bytes(weights, expected)
    base = variant.removesuffix("-flip")
    if base == "E01":
        transform, classifier = joblib.load(BytesIO(payload))

        def predict_metadata(rows: pd.DataFrame, _: Path) -> np.ndarray:
            return classifier.predict_proba(finite_features(np.asarray(transform.transform(rows))))[
                :, 1
            ]

        return predict_metadata

    transform = None
    if base == "E02":
        if metadata_digest is None:
            raise ValueError("Fusion requires verified metadata preprocessing")
        transform = joblib.load(
            BytesIO(checked_bytes(weights.with_suffix(".metadata.joblib"), metadata_digest))
        )

    def features(rows: pd.DataFrame) -> np.ndarray:
        if transform is None:
            return np.empty((len(rows), 0), dtype=np.float32)
        return finite_features(np.asarray(transform.transform(rows), dtype=np.float32))

    state = torch.load(BytesIO(payload), map_location=device, weights_only=True)
    width = 0 if transform is None else len(transform.get_feature_names_out())
    model = ImageClassifier(width, pretrained=False).to(device)
    model.load_state_dict(state)
    return image_predictor(
        model, features, digests=digests, device=device, horizontal_flip=variant.endswith("-flip")
    )
