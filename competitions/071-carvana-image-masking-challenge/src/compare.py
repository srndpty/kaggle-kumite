"""保存 OOF から車両単位の差、方向別 Dice、境界誤りを集計する。"""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from data import COMP, DATA, decode, members, rows
from PIL import Image, ImageDraw
from run import load_training
from scipy.ndimage import binary_dilation, binary_erosion

from kumite.bootstrap import group_bootstrap_diff
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def worst_sheet(
    path: Path,
    ids: list[str],
    scores: np.ndarray,
    truth: dict[str, str],
    predictions: dict[str, str],
) -> None:
    width, height = 512, 350
    sheet = Image.new("RGB", (2 * width, 5 * height), "white")
    draw = ImageDraw.Draw(sheet)
    with ZipFile(DATA / "train.zip") as archive:
        names = members(archive, ".jpg")
        for i, (name, score) in enumerate(zip(ids, scores, strict=True)):
            image = Image.open(io.BytesIO(archive.read(names[name]))).convert("RGB")
            image = image.resize((width, height - 28))
            actual, pred = decode(truth[name]), decode(predictions[name])
            overlay = np.array(image)
            for error, color in ((actual & ~pred, (235, 40, 85)), (pred & ~actual, (30, 120, 255))):
                scaled = np.asarray(
                    Image.fromarray(error).resize(image.size, Image.Resampling.NEAREST)
                )
                overlay[scaled] = overlay[scaled].astype(float) * 0.35 + np.array(color) * 0.65
            x, y = i % 2 * width, i // 2 * height
            sheet.paste(Image.fromarray(overlay), (x, y + 28))
            draw.text(
                (x + 10, y + 6), f"{name}   Dice {score:.4f}   FN pink / FP blue", fill="black"
            )
    sheet.save(path)


def compare(
    run_ids: list[str], *, historical: bool = False, sheet: Path | None = None
) -> dict[str, object]:
    training = load_training(historical=historical)
    if historical:
        if (
            training.cache_hash
            != "18ff622ddcfbd36affa9c1e5e601f91a1372179bde5fdead9adf7d8951b293cc"
        ):
            raise ValueError("再生成キャッシュが旧実験と一致しません")
        training = replace(training, data_hash=training.raw_hash)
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
        outside = np.logical_not(band)
        stats = []
        for run_id in run_ids:
            pred = decode(predictions[run_id][name])
            stats.append(
                (
                    np.count_nonzero((pred != truth) & band),
                    size,
                    np.count_nonzero(pred & ~truth & outside),
                    np.count_nonzero(truth & ~pred & outside),
                    np.count_nonzero(pred) / np.count_nonzero(truth),
                )
            )
        return np.asarray(stats)

    with ThreadPoolExecutor(max_workers=8) as pool:
        image_stats = np.asarray(list(pool.map(errors, training.truth.items())))
    boundary = image_stats.sum(axis=0)
    ids = np.array(list(training.truth))
    if sheet is not None:
        target = run_ids[-1]
        fold = np.flatnonzero(training.folds == 2)
        worst = fold[np.argsort(scores[target][fold], kind="stable")[:10]]
        worst_sheet(
            sheet, ids[worst].tolist(), scores[target][worst], training.truth, predictions[target]
        )
    angles = np.array([int(Path(name).stem.rsplit("_", 1)[1]) for name in training.truth])
    base = scores[run_ids[0]]
    output = {}
    for i, run_id in enumerate(run_ids):
        values = scores[run_id]
        fold_stats = []
        for fold in range(3):
            keep = training.folds == fold
            subset = image_stats[keep, i, :]
            sums = subset.sum(axis=0)
            car_scores = [
                values[keep & (training.groups == group)].mean()
                for group in np.unique(training.groups[keep])
            ]
            fold_stats.append(
                {
                    "boundary_error": float(sums[0] / sums[1]),
                    "outside_fp": int(sums[2]),
                    "outside_fn": int(sums[3]),
                    "below_0_95": int(np.count_nonzero(values[keep] < 0.95)),
                    "below_0_90": int(np.count_nonzero(values[keep] < 0.90)),
                    "vehicle_dice_p0_p10_p50_p90": np.quantile(
                        car_scores, [0, 0.1, 0.5, 0.9]
                    ).tolist(),
                    "foreground_ratio_p10_p50_p90": np.quantile(
                        subset[:, 4], [0.1, 0.5, 0.9]
                    ).tolist(),
                }
            )
        output[run_id] = {
            "dice": float(scores[run_id].mean()),
            "dice_by_angle": [
                float(scores[run_id][angles == angle].mean()) for angle in range(1, 17)
            ],
            "boundary_error": float(boundary[i, 0] / boundary[i, 1]),
            "folds": fold_stats,
            "bootstrap": asdict(
                group_bootstrap_diff(
                    base, scores[run_id], training.groups, transform=lambda x: x, n_bootstrap=1000
                )
            ),
        }
    training.check()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--worst-sheet", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.run_ids, historical=args.historical, sheet=args.worst_sheet),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
