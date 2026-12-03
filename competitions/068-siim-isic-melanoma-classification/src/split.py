"""患者と確認済み重複の連結成分を保つ層化分割。"""

from collections.abc import Iterable

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_FOLDS = 5
SPLIT_VERSION = "patient-duplicate-v1"


def split_rows(
    image_ids: list[str],
    patient_ids: list[str],
    targets: list[int],
    duplicate_pairs: Iterable[tuple[str, str]],
) -> list[tuple[str, str, int]]:
    """元の順序で画像 ID、グループ ID、検証 fold を返す。除外行は -1。"""
    if not (
        len(image_ids) == len(set(image_ids)) == len(patient_ids) == len(targets)
        and all(image_ids)
        and all(patient_ids)
        and set(targets) == {0, 1}
    ):
        raise ValueError("Invalid image IDs, patient IDs, or targets")
    index = {image: row for row, image in enumerate(image_ids)}
    patients = list(range(len(image_ids)))
    duplicates = patients.copy()

    def root(parents: list[int], row: int) -> int:
        while parents[row] != row:
            parents[row] = parents[parents[row]]
            row = parents[row]
        return row

    def join(parents: list[int], first: int, second: int) -> None:
        left, right = sorted((root(parents, first), root(parents, second)))
        parents[right] = left

    first_by_patient: dict[str, int] = {}
    for row, patient in enumerate(patient_ids):
        join(patients, row, first_by_patient.setdefault(patient, row))
    for first, second in duplicate_pairs:
        if first not in index or second not in index:
            raise ValueError(f"Unknown duplicate image: {first}, {second}")
        join(duplicates, index[first], index[second])

    labels_by_duplicate: dict[int, set[int]] = {}
    for row, target in enumerate(targets):
        representative = root(duplicates, row)
        labels_by_duplicate.setdefault(representative, set()).add(target)
        join(patients, row, representative)

    groups = [image_ids[root(patients, row)] for row in range(len(image_ids))]
    keep = np.array(
        [len(labels_by_duplicate[root(duplicates, row)]) == 1 for row in range(len(image_ids))]
    )
    rows = np.flatnonzero(keep)
    y = np.asarray(targets)
    folds = np.full(len(image_ids), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, valid) in enumerate(splitter.split(rows, y[rows], np.asarray(groups)[rows])):
        if len(np.unique(y[rows[valid]])) != 2 or len(np.unique(y[rows[train]])) != 2:
            raise ValueError(f"Fold {fold} lacks a class")
        folds[rows[valid]] = fold
    return list(zip(image_ids, groups, folds.tolist(), strict=True))
