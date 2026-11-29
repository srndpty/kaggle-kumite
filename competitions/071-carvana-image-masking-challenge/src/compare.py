"""保存 OOF から車両単位の差、方向別 Dice、境界誤りを集計する。"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from data import COMP, decode, rows
from run import load_training
from scipy.ndimage import binary_dilation, binary_erosion

from kumite.bootstrap import group_bootstrap_diff
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def compare(run_ids: list[str]) -> dict[str, object]:
    training = load_training()
    store = RunStore(COMP)
    predictions = {}
    scores = {}
    for run_id in run_ids:
        verify_cv_run(store, run_id, training.assess)
        with store.artifact_path(run_id, "oof.csv").open(encoding="utf-8", newline="") as stream:
            predictions[run_id] = rows(stream)
        scores[run_id] = training.mask_scores(predictions[run_id])
    axis = np.arange(-5, 6)
    disk = axis[:, None] ** 2 + axis[None, :] ** 2 <= 25

    def errors(item: tuple[str, str]) -> np.ndarray:
        name, encoded = item
        truth = decode(encoded)
        edge = truth & np.logical_not(binary_erosion(truth))
        band = binary_dilation(edge, structure=disk)
        size = int(band.sum())
        return np.array(
            [
                (np.count_nonzero((decode(predictions[r][name]) != truth) & band), size)
                for r in run_ids
            ]
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        boundary = np.sum(list(pool.map(errors, training.truth.items())), axis=0)
    angles = np.array([int(Path(name).stem.rsplit("_", 1)[1]) for name in training.truth])
    base = scores[run_ids[0]]
    return {
        run_id: {
            "dice": float(scores[run_id].mean()),
            "dice_by_angle": [
                float(scores[run_id][angles == angle].mean()) for angle in range(1, 17)
            ],
            "boundary_error": float(wrong / total),
            "bootstrap": asdict(
                group_bootstrap_diff(
                    base, scores[run_id], training.groups, transform=lambda x: x, n_bootstrap=1000
                )
            ),
        }
        for run_id, (wrong, total) in zip(run_ids, boundary, strict=True)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(args.run_ids), allow_nan=False))


if __name__ == "__main__":
    main()
