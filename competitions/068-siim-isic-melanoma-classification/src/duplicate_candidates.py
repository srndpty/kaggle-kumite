"""目視確認用に dHash の近い訓練画像の組を列挙する。"""

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

from PIL import Image
from prepare_data import expected_ids

MAX_DISTANCE = 4
BANDS = (13, 13, 13, 13, 12)


def difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    result = 0
    for row in range(8):
        for column in range(8):
            offset = row * 9 + column
            result = (result << 1) | int(pixels[offset] > pixels[offset + 1])
    return result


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
    hashes = ((image, difference_hash(image_dir / f"{image}.jpg")) for image in ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    with temporary.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_a", "image_b", "distance"))
        writer.writerows(close_pairs(hashes))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
