"""公式タイルとアノテーションを読み込み、スライド単位で分割する。"""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np
from PIL import Image, ImageDraw

SIZE = 512
VALID_SLIDES = (1, 2)


def audit_tile_images(data: Path, tiles: list["Tile"]) -> dict[str, int]:
    coordinates: set[tuple[int, int, int]] = set()
    images: set[str] = set()
    for tile in tiles:
        position = (tile.slide, tile.x, tile.y)
        if position in coordinates:
            raise ValueError(f"同一 WSI 内の座標が重複しています: {tile.id}")
        coordinates.add(position)
        with Image.open(data / "train" / f"{tile.id}.tif") as image:
            if image.size != (SIZE, SIZE):
                raise ValueError(f"タイルの寸法が不正です: {tile.id}")
            digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        if digest in images:
            raise ValueError(f"RGB 画素が重複しています: {tile.id}")
        images.add(digest)
    return {"tiles": len(tiles), "duplicate_coordinates": 0, "duplicate_rgb": 0}


@dataclass(frozen=True)
class Tile:
    id: str
    slide: int
    dataset: int
    x: int
    y: int
    vessels: tuple[tuple[tuple[tuple[float, float], ...], ...], ...]


def read_tiles(data: Path) -> list[Tile]:
    with (data / "tile_meta.csv").open(newline="", encoding="utf-8") as stream:
        metadata = list(csv.DictReader(stream))
    ids = [row["id"] for row in metadata]
    if len(set(ids)) != len(ids):
        raise ValueError("タイル ID が重複しています")
    path = data / "polygons.jsonl"
    if is_zipfile(path):
        with ZipFile(path) as archive:
            (member,) = archive.namelist()
            lines = archive.read(member).splitlines()
    else:
        lines = path.read_bytes().splitlines()
    annotations = {}
    for line in lines:
        record = json.loads(line)
        tile_id = record["id"]
        if tile_id in annotations:
            raise ValueError(f"アノテーションが重複しています: {tile_id}")
        annotations[tile_id] = record["annotations"]
    labeled = {row["id"] for row in metadata if int(row["dataset"]) in (1, 2)}
    if annotations.keys() != labeled:
        raise ValueError("Dataset 1・2 とアノテーションの ID が一致しません")
    return sorted(
        (
            Tile(
                row["id"],
                int(row["source_wsi"]),
                int(row["dataset"]),
                int(row["i"]),
                int(row["j"]),
                tuple(
                    tuple(
                        tuple((float(x), float(y)) for x, y in ring) for ring in item["coordinates"]
                    )
                    for item in annotations[row["id"]]
                    if item["type"] == "blood_vessel"
                ),
            )
            for row in metadata
            if row["id"] in labeled
        ),
        key=lambda tile: tile.id,
    )


def split_tiles(
    tiles: list[Tile], slide: int, *, include_dataset2: bool
) -> tuple[list[Tile], list[Tile]]:
    if slide not in VALID_SLIDES:
        raise ValueError(f"未知の検証スライド: {slide}")
    valid = [tile for tile in tiles if tile.dataset == 1 and tile.slide == slide]
    train = [
        tile for tile in tiles if tile.slide != slide and (tile.dataset == 1 or include_dataset2)
    ]
    validate_split(train, valid, slide)
    return train, valid


def validate_split(train: list[Tile], valid: list[Tile], slide: int) -> None:
    if not train or not valid or any(tile.slide == slide for tile in train):
        raise ValueError("学習側が空、または検証スライドが学習側に含まれています")
    if any(tile.slide != slide or tile.dataset != 1 for tile in valid):
        raise ValueError("検証側は対象スライドの Dataset 1 のみで構成してください")
    ids = [tile.id for tile in [*train, *valid]]
    if len(set(ids)) != len(ids):
        raise ValueError("分割内のタイル ID が重複しています")


def rasterize(tile: Tile) -> list[np.ndarray]:
    masks = []
    for polygon in tile.vessels:
        outer, *holes = polygon
        canvas = Image.new("1", (SIZE, SIZE))
        draw = ImageDraw.Draw(canvas)
        draw.polygon(outer, fill=1)
        for hole in holes:
            draw.polygon(hole, fill=0)
        mask = np.asarray(canvas, dtype=bool)
        if not mask.any():
            raise ValueError(f"血管ポリゴンの領域が空です: {tile.id}")
        masks.append(mask)
    return masks
