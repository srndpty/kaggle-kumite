"""選定済み OOF の臓器別誤差と患者単位の比較を出力する。"""

import argparse
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
from gi_data import CLASSES, decode_rle, patient_groups
from gi_metric import PatientScore, assess_masks, dice
from numpy.typing import NDArray
from train import OOF, ROOT, dataset, read_oof

from kumite.experiments import ExperimentRecord
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def paired_bootstrap(patients: list[dict[str, PatientScore]], groups: dict[str, str]) -> None:
    keys = sorted(patients[0])
    terms = np.array(
        [
            [
                (p.dice_sum, p.slice_classes, p.hd_sum, p.visit_classes)
                for p in (group[key] for key in keys)
            ]
            for group in patients
        ]
    )

    def composite(totals: NDArray[np.float64]) -> NDArray[np.float64]:
        return 0.4 * totals[..., 0] / totals[..., 1] + 0.6 * totals[..., 2] / totals[..., 3]

    totals = terms.sum(axis=1)
    average_dice = totals[:, 0] / totals[:, 1]
    average_hd = totals[:, 2] / totals[:, 3]
    print(f"全スライス・臓器の Dice {average_dice[0]:.5f} -> {average_dice[1]:.5f}")
    print(f"撮像日・臓器の HD スコア {average_hd[0]:.5f} -> {average_hd[1]:.5f}")
    rng = np.random.default_rng(80)
    representatives = sorted(set(groups.values()))
    grouped = np.stack(
        [
            terms[:, [groups[key] == group for key in keys], :].sum(axis=1)
            for group in representatives
        ],
        axis=1,
    )
    draws = rng.integers(len(representatives), size=(2000, len(representatives)))
    sampled = composite(grouped[:, draws, :].sum(axis=2))
    print(f"再標本化単位 {len(representatives)} 連結成分 / {len(keys)} 患者")
    lower, upper = np.quantile(sampled[1] - sampled[0], [0.025, 0.975])
    before, after = composite(totals)
    print(f"合成スコア差 {after - before:.5f} 95% CI [{lower:.5f}, {upper:.5f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("winner")
    parser.add_argument("--baseline", default="E00")
    args = parser.parse_args()
    scans, labels, folds, manifest_hash, image_hashes = dataset()
    groups = patient_groups(scans, image_hashes)
    store = RunStore(ROOT)
    stored = []
    patient_scores: list[dict[str, PatientScore]] = []
    for run_id in (args.baseline, args.winner):
        patients: dict[str, PatientScore] = {}

        def assess(
            artifact: Callable[[str], Path],
            record: ExperimentRecord,
            patients: dict[str, PatientScore] = patients,
        ) -> tuple[list[float], float]:
            rows = read_oof(artifact(OOF), record, manifest_hash)
            stored.append(rows)
            return assess_masks(scans, folds, labels, rows, patients)

        verify_cv_run(store, run_id, assess)
        patient_scores.append(patients)

    slices: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    patient_deltas: dict[str, list[float]] = defaultdict(list)
    for key, before, after in zip(sorted(scans), *stored, strict=True):
        scan = scans[key]
        for region, previous, current in zip(CLASSES, before["masks"], after["masks"], strict=True):
            truth = decode_rle(labels[key, region], scan.height, scan.width)
            baseline = decode_rle(previous, scan.height, scan.width)
            final = decode_rle(current, scan.height, scan.width)
            before_dice, after_dice = dice(truth, baseline), dice(truth, final)
            area = int(truth.sum())
            if area == 0:
                slices[region, "空マスクの偽陽性率"].append(
                    (float(baseline.any()), float(final.any()))
                )
            else:
                bucket = "1-999" if area < 1000 else "1000+"
                slices[region, f"陽性面積 {bucket} の Dice"].append((before_dice, after_dice))
                slices[region, f"陽性面積 {bucket} の再現率"].append(
                    (
                        np.count_nonzero(truth & baseline) / area,
                        np.count_nonzero(truth & final) / area,
                    )
                )
            patient_deltas[groups[scan.patient]].append(after_dice - before_dice)

    for (region, group), values in sorted(slices.items()):
        means = np.mean(values, axis=0)
        print(f"{region} {group} n={len(values)} {means[0]:.5f} -> {means[1]:.5f}")
    paired_bootstrap(patient_scores, groups)
    # 患者が同じ回数で抽出されるよう、患者内 Dice 差の平均を再標本化する。
    means = np.array([np.mean(values) for values in patient_deltas.values()])
    rng = np.random.default_rng(80)
    sampled = rng.choice(means, size=(2000, len(means)), replace=True).mean(axis=1)
    lower, upper = np.quantile(sampled, [0.025, 0.975])
    print(f"連結成分等重みの Dice 差 {means.mean():.5f} 95% CI [{lower:.5f}, {upper:.5f}]")


if __name__ == "__main__":
    main()
