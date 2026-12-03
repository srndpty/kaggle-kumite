"""目視確認用に dHash の近い訓練画像の組を列挙する。"""

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from prepare_data import expected_ids

MAX_DISTANCE = 4
BANDS = (13, 13, 13, 13, 12)


def signature(path: Path) -> tuple[int, np.ndarray]:
    with Image.open(path) as image:
        image.draft("RGB", (128, 128))
        rgb = image.convert("RGB")
        thumbnail = np.asarray(rgb.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.int16)
        pixels = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    result = 0
    for row in range(8):
        for column in range(8):
            offset = row * 9 + column
            result = (result << 1) | int(pixels[offset] > pixels[offset + 1])
    return result, thumbnail


def close_pairs(hashes: Iterable[tuple[str, int]]) -> Iterator[tuple[str, str, int]]:
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    previous: dict[str, int] = {}
    for image, digest in hashes:
        candidates: set[str] = set()
        offset = 0
        for band, width in enumerate(BANDS):
            key = (band, (digest >> offset) & ((1 << width) - 1))
            candidates.update(buckets[key])
            buckets[key].append(image)
            offset += width
        for other in sorted(candidates):
            distance = (digest ^ previous[other]).bit_count()
            if distance <= MAX_DISTANCE:
                yield other, image, distance
        previous[image] = digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "data"
    image_dir = data / "jpeg" / "train"
    ids = sorted(expected_ids(data, "train"))
    paths = (image_dir / f"{image}.jpg" for image in ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    with ThreadPoolExecutor(max_workers=8) as workers:
        signatures = dict(zip(ids, workers.map(signature, paths), strict=True))
    hashes = ((name, value[0]) for name, value in signatures.items())
    with temporary.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_a", "image_b", "distance"))
        for first, second, distance in close_pairs(hashes):
            difference = np.abs(signatures[first][1] - signatures[second][1])
            if difference.mean() <= 2.5 and difference[4:12, 4:12].mean() <= 3.5:
                writer.writerow((first, second, distance))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
