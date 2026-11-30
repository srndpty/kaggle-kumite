"""選定済み OOF の臓器別誤差と患者単位の比較を出力する。"""

import argparse
import json
from collections import defaultdict

import numpy as np
from gi_data import CLASSES, decode_rle
from gi_metric import assess_masks, dice
from train import OOF, ROOT, dataset

from kumite.runs import RunStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("winner")
    parser.add_argument("--baseline", default="E00")
    args = parser.parse_args()
    scans, labels, folds, manifest_hash = dataset()
    store = RunStore(ROOT)
    stored = []
    for run_id in (args.baseline, args.winner):
        record = store.record(run_id)
        if (record.data_hash, record.split_hash) != (manifest_hash, manifest_hash):
            raise ValueError(f"データ・分割が一致しません: {run_id}")
        rows = json.loads(store.artifact_path(run_id, OOF).read_text(encoding="utf-8"))
        assess_masks(scans, folds, labels, rows)
        stored.append(rows)

    slices: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    patient_deltas: dict[str, list[float]] = defaultdict(list)
    for key, before, after in zip(sorted(scans), *stored, strict=True):
        scan = scans[key]
        for region, previous, current in zip(CLASSES, before["masks"], after["masks"], strict=True):
            truth = decode_rle(labels[key, region], scan.height, scan.width)
            baseline = decode_rle(previous, scan.height, scan.width)
            final = decode_rle(current, scan.height, scan.width)
            area = int(truth.sum())
            if area == 0:
                slices[region, "空マスクの偽陽性率"].append(
                    (float(baseline.any()), float(final.any()))
                )
            else:
                bucket = "1-999" if area < 1000 else "1000+"
                slices[region, f"陽性面積 {bucket} の Dice"].append(
                    (dice(truth, baseline), dice(truth, final))
                )
            patient_deltas[scan.patient].append(dice(truth, final) - dice(truth, baseline))

    for (region, group), values in sorted(slices.items()):
        means = np.mean(values, axis=0)
        print(f"{region} {group} n={len(values)} {means[0]:.5f} -> {means[1]:.5f}")
    # 患者が同じ回数で抽出されるよう、患者内 Dice 差の平均を再標本化する。
    means = np.array([np.mean(values) for values in patient_deltas.values()])
    rng = np.random.default_rng(80)
    sampled = rng.choice(means, size=(2000, len(means)), replace=True).mean(axis=1)
    lower, upper = np.quantile(sampled, [0.025, 0.975])
    print(f"患者等重みの Dice 差 {means.mean():.5f} 95% CI [{lower:.5f}, {upper:.5f}]")


if __name__ == "__main__":
    main()
