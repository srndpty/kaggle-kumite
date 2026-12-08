"""個体を単位にした open-set 分割と、画像単位の診断用分割。

ギャラリーは外側 fold の学習画像だけ。クエリ画像自身はギャラリーに入れない。
個体がギャラリーに 1 枚でもあれば正解はその個体 ID、1 枚も無ければ `new_individual`。
同じ画像を 2 つの fold でクエリにすると `split_roles` が拒否するため、各画像のクエリは 1 fold だけにする。
"""

from dataclasses import dataclass

import numpy as np
from metric import NEW_INDIVIDUAL

from kumite.crossfit import folds_to_splits, split_roles


class SplitError(ValueError):
    """fold が空、またはクエリとギャラリーが重なる。"""


@dataclass(frozen=True)
class Fold:
    train_idx: np.ndarray
    query_idx: np.ndarray
    labels: tuple[str, ...]


def _as_str(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=str)


def _grouped(individual_ids: np.ndarray) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, individual in enumerate(individual_ids.tolist()):
        groups.setdefault(str(individual), []).append(index)
    return groups


def _assign_individuals(
    individual_ids: np.ndarray, species: np.ndarray, n_folds: int, seed: int
) -> dict[str, tuple[int, str]]:
    groups = _grouped(individual_ids)
    species_of: dict[str, str] = {}
    for individual, indexes in groups.items():
        names = {str(species[index]) for index in indexes}
        if len(names) != 1:
            raise SplitError(f"個体 {individual} の種が画像ごとに違います")
        species_of[individual] = next(iter(names))
    by_species: dict[str, list[str]] = {}
    for individual in sorted(groups):
        by_species.setdefault(species_of[individual], []).append(individual)
    rng = np.random.Generator(np.random.PCG64(seed))
    assigned: dict[str, tuple[int, str]] = {}
    for name in sorted(by_species):
        order = rng.permutation(len(by_species[name]))
        for position, slot in enumerate(order.tolist()):
            individual = by_species[name][slot]
            kind = "known" if len(groups[individual]) >= 2 and position % 2 == 0 else "new"
            assigned[individual] = (position % n_folds, kind)
    return assigned


def _labels(
    individual_ids: np.ndarray, train_idx: np.ndarray, query_idx: np.ndarray
) -> tuple[str, ...]:
    gallery = {str(individual_ids[index]) for index in train_idx.tolist()}
    labels: list[str] = []
    for index in query_idx.tolist():
        individual = str(individual_ids[index])
        labels.append(individual if individual in gallery else NEW_INDIVIDUAL)
    return tuple(labels)


def _folds_from_query_fold(
    individual_ids: np.ndarray, query_fold: np.ndarray, n_folds: int
) -> tuple[Fold, ...]:
    n_rows = len(individual_ids)
    folds: list[Fold] = []
    for fold_id in range(n_folds):
        query_idx = np.flatnonzero(query_fold == fold_id).astype(np.int64)
        train_idx = np.flatnonzero(query_fold != fold_id).astype(np.int64)
        if len(query_idx) == 0 or len(train_idx) == 0:
            raise SplitError(f"fold {fold_id} のクエリまたはギャラリーが空です")
        folds.append(Fold(train_idx, query_idx, _labels(individual_ids, train_idx, query_idx)))
    split_roles(n_rows, [(fold.train_idx, fold.query_idx) for fold in folds])
    return tuple(folds)


def individual_open_split(
    individual_ids: np.ndarray, species: np.ndarray, *, n_folds: int = 3, seed: int = 42
) -> tuple[Fold, ...]:
    """種で層化した個体分割。複数枚の個体は既知と未知を交互に割り当てる。

    未知の個体は、その個体の画像をすべて同じ fold のクエリにする。
    既知の個体は最後の画像だけをクエリにし、残りの画像はどの fold でもギャラリーに残す。
    """
    if n_folds < 2:
        raise SplitError("fold は 2 つ以上必要です")
    ids = _as_str(individual_ids)
    kinds = _assign_individuals(ids, _as_str(species), n_folds, seed)
    groups = _grouped(ids)
    query_fold = np.full(len(ids), -1, dtype=np.int64)
    for individual, (fold_id, kind) in kinds.items():
        indexes = groups[individual]
        chosen = indexes if kind == "new" else indexes[-1:]
        for index in chosen:
            query_fold[index] = fold_id
    return _folds_from_query_fold(ids, query_fold, n_folds)


def image_random_split(
    individual_ids: np.ndarray, species: np.ndarray, *, n_folds: int = 3, seed: int = 42
) -> tuple[Fold, ...]:
    """診断用。画像を種で層化して分け、ギャラリーに同じ個体があれば既知ラベルにする。"""
    if n_folds < 2:
        raise SplitError("fold は 2 つ以上必要です")
    ids = _as_str(individual_ids)
    species_arr = _as_str(species)
    if len(ids) != len(species_arr):
        raise SplitError("個体と種の件数が一致しません")
    rng = np.random.Generator(np.random.PCG64(seed))
    image_fold = np.empty(len(ids), dtype=np.int64)
    for name in sorted(set(species_arr.tolist())):
        indexes = np.flatnonzero(species_arr == name)
        order = rng.permutation(len(indexes))
        for position, slot in enumerate(order.tolist()):
            image_fold[indexes[slot]] = position % n_folds
    converted = folds_to_splits(image_fold)
    folds = [
        Fold(
            train_idx.astype(np.int64),
            query_idx.astype(np.int64),
            _labels(ids, train_idx, query_idx),
        )
        for train_idx, query_idx in converted
    ]
    split_roles(len(ids), [(fold.train_idx, fold.query_idx) for fold in folds])
    return tuple(folds)
