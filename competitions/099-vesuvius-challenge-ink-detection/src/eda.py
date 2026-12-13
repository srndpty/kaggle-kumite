"""断片1・2のみのラベル付き EDA を JSON に出力。"""

import argparse
import json
from pathlib import Path

import numpy as np
from fragments import MANIFEST, SLICE_COUNT, cv_sources
from ink import tile_windows


def summarize(data: Path, *, manifest: Path = MANIFEST) -> dict[str, object]:
    fragments: dict[str, object] = {}
    for fragment in cv_sources(data / "train", 0, manifest=manifest):
        valid = fragment.read_valid()
        labels = fragment.read_labels(valid.shape)
        ink = labels & valid
        valid_tiles = ink_tiles = 0
        for y, x, bottom, right in tile_windows(valid.shape):
            valid_tiles += bool(valid[y:bottom, x:right].any())
            ink_tiles += bool(ink[y:bottom, x:right].any())
        depth = []
        for index in range(SLICE_COUNT):
            values = fragment.read_slice(index, valid.shape)[valid]
            depth.append(
                {
                    "slice": index,
                    "mean_uint16": float(values.mean()),
                    "std_uint16": float(values.std(dtype=np.float64)),
                }
            )
        fragments[fragment.fragment_id] = {
            "shape": list(valid.shape),
            "valid_pixels": int(valid.sum()),
            "ink_pixels": int(ink.sum()),
            "ink_fraction": float(ink.sum() / valid.sum()),
            "valid_tiles": valid_tiles,
            "ink_tiles": ink_tiles,
            "ink_tile_fraction": ink_tiles / valid_tiles,
            "depth": depth,
        }
    return fragments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
