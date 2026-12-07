import numpy as np
from experiment import Frame, evaluate, score_arrays
from metric import NEW_INDIVIDUAL
from rank import fit_open_set_threshold, predict_species, rank_queries
from split import Fold, individual_open_split


def _frame() -> tuple[Frame, np.ndarray]:
    images: list[str] = []
    species: list[str] = []
    individuals: list[str] = []
    vectors: list[np.ndarray] = []
    width = 16
    for group in range(2):
        for offset in range(6):
            individual = group * 6 + offset
            for shot in range(2):
                vector = np.zeros(width, dtype=np.float64)
                vector[individual] = 1.0
                vector[(individual + 1) % width] = 0.02 * shot
                images.append(f"s{group}_{individual}_{shot}.jpg")
                species.append(f"sp{group}")
                individuals.append(f"id{individual:02d}")
                vectors.append(vector)
    for index in range(2):
        vector = np.zeros(width, dtype=np.float64)
        vector[index] = 1.0
        images.append(f"test_{index}.jpg")
        species.append("sp0")
        individuals.append(f"id{index:02d}")
        vectors.append(vector)
    frame = Frame(
        tuple(images),
        tuple(species),
        tuple(individuals),
        (True,) * 24 + (False,) * 2,
    )
    return frame, np.stack(vectors)


def _open_folds(frame: Frame) -> tuple[Fold, ...]:
    mask = np.array(frame.train)
    index = np.flatnonzero(mask)
    ids = np.asarray(frame.individual_id, dtype=str)[index]
    species = np.asarray(frame.species, dtype=str)[index]
    local = individual_open_split(ids, species, n_folds=3, seed=42)
    return tuple(Fold(index[fold.train_idx], index[fold.query_idx], fold.labels) for fold in local)


def test_threshold_ignores_outer_validation_labels() -> None:
    frame, embeddings = _frame()
    normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    folds = _open_folds(frame)
    fold = folds[0]
    ids = np.asarray(frame.individual_id, dtype=str)
    species = np.asarray(frame.species, dtype=str)
    original = fit_open_set_threshold(
        normalized[fold.train_idx], ids[fold.train_idx], species[fold.train_idx], seed=42
    )
    mutated_ids = ids.copy()
    mutated_species = species.copy()
    mutated_ids[fold.query_idx] = "mutated-individual"
    mutated_species[fold.query_idx] = "mutated-species"
    changed = fit_open_set_threshold(
        normalized[fold.train_idx],
        mutated_ids[fold.train_idx],
        mutated_species[fold.train_idx],
        seed=42,
    )
    assert original == changed
    assert 0.05 < original < 0.9


def test_threshold_rule_lifts_new_queries_without_reading_query_species() -> None:
    frame, embeddings = _frame()
    normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    folds = _open_folds(frame)
    baseline = evaluate(frame, normalized, folds, "E00", 42)
    opened = evaluate(frame, normalized, folds, "E01", 42)
    restricted = evaluate(frame, normalized, folds, "E02", 42)
    base_score = score_arrays(baseline.rankings, baseline.truth, baseline.fold_id, baseline.vocab)
    open_score = score_arrays(opened.rankings, opened.truth, opened.fold_id, opened.vocab)
    assert open_score[1] > base_score[1] + 0.005
    assert opened.new_map > baseline.new_map
    assert NEW_INDIVIDUAL not in {
        baseline.vocab[int(code)]
        for row in baseline.rankings
        for code in row.tolist()
        if int(code) >= 0
    }
    known = [
        index
        for index, label in enumerate([opened.vocab[int(code)] for code in opened.truth.tolist()])
        if label != NEW_INDIVIDUAL
    ]
    for index in known:
        assert (
            opened.vocab[int(opened.rankings[index, 0])] == opened.vocab[int(opened.truth[index])]
        )
    # E02 はクエリ行の種文字列を受け取らない。予測種のギャラリーに正解の個体が残る。
    assert restricted.known_map == baseline.known_map
    query = normalized[folds[0].query_idx[0]]
    gallery = normalized[folds[0].train_idx]
    gallery_species = np.asarray(frame.species, dtype=str)[folds[0].train_idx]
    centroids: dict[str, np.ndarray] = {}
    for name in sorted(set(gallery_species.tolist())):
        rows = gallery[gallery_species == name]
        mean = rows.mean(axis=0, keepdims=True)
        centroids[name] = (mean / np.linalg.norm(mean)).reshape(-1)
    predicted = predict_species(query, centroids)
    labels, _scores = rank_queries(
        query.reshape(1, -1),
        gallery,
        np.asarray(frame.individual_id, dtype=str)[folds[0].train_idx],
        gallery_species,
        variant="E02",
    )
    assert labels[0][0] != ""
    assert predicted in set(gallery_species.tolist())
