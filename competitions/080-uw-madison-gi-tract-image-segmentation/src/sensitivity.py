"""保存 OOF で空マスク規約と集約の感度を測る。"""

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
from gi_data import CLASSES, Slice, patient_groups
from gi_metric import PatientScore, assess_masks
from train import OOF, ROOT, dataset, read_oof

from kumite.experiments import ExperimentRecord
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="*", default=["E00", "E01", "E02", "E03", "S00", "S01"])
    args = parser.parse_args()
    scans, labels, folds, digest, hashes = dataset()
    groups = patient_groups(scans, hashes)
    print(
        "group sizes", dict(sorted(Counter(Counter(groups.values()).values()).items())), flush=True
    )
    visits = {(scans[key].visit, region) for (key, region), mask in labels.items() if mask.strip()}
    visit_count = len({scan.visit for scan in scans.values()})
    print("all-empty", 0.6 * (1 - len(visits) / (len(CLASSES) * visit_count)), flush=True)
    store = RunStore(ROOT)
    for run_id in args.run_ids:
        verify_cv_run(store, run_id, assessor(scans, folds, labels, digest))


def assessor(
    scans: dict[str, Slice],
    folds: dict[str, int],
    labels: dict[tuple[str, str], str],
    digest: str,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        rows = read_oof(artifact(OOF), record, digest)
        patients: dict[str, PatientScore] = {}
        volumes: list[tuple[str, bool, bool, float, float]] = []
        result = assess_masks(scans, folds, labels, rows, patients, volumes)
        per_slice = sum(item.dice_sum for item in patients.values()) / len(labels)
        hd_zero = float(np.mean([hd if truth or pred else 0 for _, truth, pred, _, hd in volumes]))
        visit_scores: dict[str, list[float]] = defaultdict(list)
        visit_states: dict[str, tuple[bool, bool]] = {}
        for visit, truth, pred, volume_dice, hd in volumes:
            visit_scores[visit].append(0.4 * volume_dice + 0.6 * hd)
            a, b = visit_states.get(visit, (False, False))
            visit_states[visit] = (a or truth, b or pred)
        counts = Counter(int(truth) + int(pred) for _, truth, pred, _, _ in volumes)
        counts_by_visit = Counter(int(a) + int(b) for a, b in visit_states.values())
        visit_score = float(np.mean([np.mean(values) for values in visit_scores.values()]))
        print(
            record.run_id,
            f"{result[1]:.9f}",
            f"{0.4 * per_slice + 0.6 * hd_zero:.9f}",
            f"{visit_score:.9f}",
            [counts[i] for i in range(3)],
            [counts_by_visit[i] for i in range(3)],
            flush=True,
        )
        return result

    return assess


if __name__ == "__main__":
    main()
