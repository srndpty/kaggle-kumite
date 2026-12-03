"""候補モデルの学習と推論。CV と全量学習で共通の入口を使う。"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from models import ImageClassifier, metadata_model, metadata_preprocessor
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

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
    def __init__(self, rows: pd.DataFrame, image_dir: Path, metadata: np.ndarray) -> None:
        self.paths = [image_dir / f"{image}.jpg" for image in rows["image_name"]]
        self.metadata = torch.as_tensor(metadata, dtype=torch.float32)
        self.targets = torch.as_tensor(
            rows["target"].to_numpy(copy=True) if "target" in rows else np.zeros(len(rows)),
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        with Image.open(self.paths[index]) as image:
            image.draft("RGB", (IMAGE_SIZE, IMAGE_SIZE))
            pixels = TRANSFORM(image.convert("RGB"))
        return pixels, self.metadata[index], self.targets[index]


def fit_model(
    variant: str,
    train: pd.DataFrame,
    image_dir: Path,
    *,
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
        import joblib

        joblib.dump((transform, classifier), save)

        def predict_metadata(rows: pd.DataFrame, _: Path) -> np.ndarray:
            return classifier.predict_proba(transform.transform(rows))[:, 1]

        return predict_metadata

    if variant not in {"E00", "E02", "E03"}:
        raise ValueError(f"Unknown model variant: {variant}")
    torch.manual_seed(seed)
    transform = metadata_preprocessor().fit(train) if variant == "E02" else None

    def features(rows: pd.DataFrame) -> np.ndarray:
        if transform is None:
            return np.empty((len(rows), 0), dtype=np.float32)
        return np.asarray(transform.transform(rows), dtype=np.float32)

    train_features = features(train)
    model = ImageClassifier(train_features.shape[1], pretrained=True).to(device)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(5.0 if variant == "E03" else 1.0, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    workers = IMAGE_WORKERS if device.type == "cuda" else 0
    loader = DataLoader(
        Lesions(train, image_dir, train_features),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    for epoch in range(EPOCHS):
        for pixels, meta, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(pixels.to(device), meta.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
        print(f"{variant} epoch {epoch + 1}/{EPOCHS}", flush=True)
    torch.save(model.state_dict(), save)
    if transform is not None:
        import joblib

        joblib.dump(transform, save.with_suffix(".metadata.joblib"))

    return image_predictor(model, features, device=device, horizontal_flip=horizontal_flip)


def image_predictor(
    model: ImageClassifier,
    features: Callable[[pd.DataFrame], np.ndarray],
    *,
    device: torch.device,
    horizontal_flip: bool,
) -> Callable[[pd.DataFrame, Path], np.ndarray]:
    workers = IMAGE_WORKERS if device.type == "cuda" else 0

    def predict(rows: pd.DataFrame, directory: Path) -> np.ndarray:
        model.eval()
        batches = DataLoader(
            Lesions(rows, directory, features(rows)),
            batch_size=BATCH_SIZE,
            num_workers=workers,
            pin_memory=workers > 0,
        )
        predictions: list[np.ndarray] = []
        with torch.inference_mode():
            for pixels, meta, _ in batches:
                pixels, meta = pixels.to(device), meta.to(device)
                pred = model(pixels, meta).sigmoid()
                if horizontal_flip:
                    pred = (pred + model(pixels.flip(-1), meta).sigmoid()) * 0.5
                predictions.append(pred.cpu().numpy())
        return np.concatenate(predictions)

    return predict


def load_image_fold(
    weights: Path, *, device: torch.device, horizontal_flip: bool
) -> Callable[[pd.DataFrame, Path], np.ndarray]:
    model = ImageClassifier(0, pretrained=False).to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))

    def empty_metadata(rows: pd.DataFrame) -> np.ndarray:
        return np.empty((len(rows), 0), dtype=np.float32)

    return image_predictor(model, empty_metadata, device=device, horizontal_flip=horizontal_flip)
