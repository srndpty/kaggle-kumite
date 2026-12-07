import numpy as np
from metric import NEW_INDIVIDUAL
from split import image_random_split, individual_open_split

from kumite.crossfit import split_roles


def _table() -> tuple[np.ndarray, np.ndarray]:
    ids: list[str] = []
    species: list[str] = []
    for group in range(2):
        for individual in range(6):
            for _shot in range(2):
                ids.append(f"id{group * 6 + individual:02d}")
                species.append(f"sp{group}")
    return np.array(ids), np.array(species)


def test_individual_split_has_known_and_new_queries() -> None:
    ids, species = _table()
    folds = individual_open_split(ids, species, n_folds=3, seed=42)
    split_roles(len(ids), [(fold.train_idx, fold.query_idx) for fold in folds])
    labels = [label for fold in folds for label in fold.labels]
    assert NEW_INDIVIDUAL in labels
    assert any(label != NEW_INDIVIDUAL for label in labels)
    queried: list[int] = []
    for fold in folds:
        assert set(fold.query_idx.tolist()).isdisjoint(fold.train_idx.tolist())
        gallery = {str(ids[index]) for index in fold.train_idx.tolist()}
        for index, label in zip(fold.query_idx.tolist(), fold.labels, strict=True):
            individual = str(ids[index])
            expected = individual if individual in gallery else NEW_INDIVIDUAL
            assert label == expected
        queried.extend(fold.query_idx.tolist())
    assert len(queried) == len(set(queried))


def test_random_split_marks_a_sibling_in_the_gallery_as_known() -> None:
    ids, species = _table()
    open_folds = individual_open_split(ids, species, n_folds=3, seed=42)
    random_folds = image_random_split(ids, species, n_folds=3, seed=42)
    new_individuals = {
        str(ids[index])
        for fold in open_folds
        for index, label in zip(fold.query_idx.tolist(), fold.labels, strict=True)
        if label == NEW_INDIVIDUAL
    }
    known_in_random: set[str] = set()
    for fold in random_folds:
        gallery = {str(ids[index]) for index in fold.train_idx.tolist()}
        for index, label in zip(fold.query_idx.tolist(), fold.labels, strict=True):
            individual = str(ids[index])
            assert index not in fold.train_idx.tolist()
            assert (label == individual) == (individual in gallery)
            if label == individual:
                known_in_random.add(individual)
    assert new_individuals & known_in_random
