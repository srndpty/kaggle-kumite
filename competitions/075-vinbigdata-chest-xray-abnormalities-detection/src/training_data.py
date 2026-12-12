"""Training-only dataset constructed from the active split and fold-scoped targets."""

from collections.abc import Sequence
from pathlib import Path
from zipfile import ZipFile

import torch
from assets import Image, dicom_bytes
from detector import Letterbox
from metric import Box, Truth
from preprocess import normalized_dicom
from torch import Tensor
from torch.utils.data import Dataset

type Sample = tuple[str, Tensor, dict[str, Tensor], Letterbox]


class Radiographs(Dataset[Sample]):
    def __init__(
        self,
        archive: Path,
        inventory: dict[str, Image],
        ids: Sequence[str],
        truth: Truth,
        size: int,
        *,
        percentile: bool = False,
        training: bool = False,
    ) -> None:
        if set(ids) - inventory.keys():
            raise ValueError("image outside the authenticated inventory")
        self.ids = tuple(ids)
        self.inventory = inventory
        self.path = archive
        self.size = size
        self.percentile = percentile
        self.training = training
        self.archive: ZipFile | None = None
        labels: dict[str, list[tuple[Box, int]]] = {key: [] for key in self.ids}
        for label in range(14):
            for key, boxes in truth[label].items():
                if key not in labels:
                    raise ValueError("annotation outside the training or scoring scope")
                labels[key].extend((box, label + 1) for box in boxes)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> Sample:
        key = self.ids[index]
        if self.archive is None:
            self.archive = ZipFile(self.path)
        gray = torch.from_numpy(
            normalized_dicom(
                dicom_bytes(self.archive, key, self.inventory[key]), percentile=self.percentile
            )
        )
        height, width = gray.shape
        flip = self.training and bool(torch.rand(()).item() < 0.5)
        geometry = Letterbox(width, height, self.size, flip)
        for box, _ in self.labels[key]:
            if box[2] > width or box[3] > height:
                raise ValueError("annotation exceeds original dimensions")
        return (
            key,
            geometry.image(gray),
            {
                "boxes": torch.tensor(
                    [geometry.project(box) for box, _ in self.labels[key]], dtype=torch.float32
                ).reshape(-1, 4),
                "labels": torch.tensor([label for _, label in self.labels[key]], dtype=torch.int64),
            },
            geometry,
        )


def collate(batch: list[Sample]) -> list[Sample]:
    return batch
