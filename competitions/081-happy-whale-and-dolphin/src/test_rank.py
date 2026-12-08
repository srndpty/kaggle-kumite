import numpy as np
from experiment import Frame, evaluate, score_arrays
from metric import NEW_INDIVIDUAL
from rank import fit_open_set_threshold, predict_species, rank_by_ratio, rank_queries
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


def _reference(
    queries: np.ndarray,
    gallery: np.ndarray,
    ids: np.ndarray,
    species: np.ndarray,
    variant: str,
    threshold: float | None,
) -> list[list[str]]:
    """1 クエリずつ素朴に数える参照。並べ替えは (-類似度, 個体 ID)。"""
    species_of = {str(i): str(s) for i, s in zip(ids.tolist(), species.tolist(), strict=True)}
    centroids: dict[str, np.ndarray] = {}
    for name in sorted(set(species.tolist())):
        mean = gallery[species == name].mean(axis=0)
        centroids[name] = mean / np.linalg.norm(mean)
    rows: list[list[str]] = []
    for query in queries:
        per: dict[str, list[float]] = {}
        for vector, individual in zip(gallery, ids.tolist(), strict=True):
            per.setdefault(str(individual), []).append(float(vector @ query))
        if variant == "E03":
            scored = {key: float(np.mean(sorted(v)[-3:])) for key, v in per.items()}
        else:
            scored = {key: max(v) for key, v in per.items()}
        if variant == "E02":
            predicted = max(sorted(centroids), key=lambda name: float(query @ centroids[name]))
            kept = {key: v for key, v in scored.items() if species_of[key] == predicted}
            scored = kept or scored
        ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))[:5]
        labels = [key for key, _value in ranked]
        if threshold is not None and ranked[0][1] < threshold:
            labels = [NEW_INDIVIDUAL, *labels][:5]
        rows.append(labels + [""] * (5 - len(labels)))
    return rows


def test_vectorized_ranking_matches_reference() -> None:
    rng = np.random.default_rng(0)
    gallery = rng.normal(size=(300, 8))
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    queries = rng.normal(size=(600, 8))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    # 個体ごとの枚数を 1〜9 枚でばらつかせ、同点が出るよう重複行も入れる。
    ids = np.array([f"id{int(v):03d}" for v in rng.integers(0, 60, size=300)])
    gallery[10] = gallery[11]
    ids[10], ids[11] = "id001", "id002"
    species = np.array([f"sp{int(i[2:]) % 4}" for i in ids])
    species[ids == "id007"] = "sp9"
    for variant, threshold in (("E00", None), ("E01", 0.6), ("E02", None), ("E03", None)):
        labels, _scores = rank_queries(
            queries, gallery, ids, species, variant=variant, threshold=threshold
        )
        assert labels == _reference(queries, gallery, ids, species, variant, threshold), variant


def test_ratio_rule_matches_first_place_column_construction() -> None:
    """1 位の作り方: 個体スコア行列の末尾に定数列を足し、二分探索した閾値で上位 5 件を取る。"""
    rng = np.random.default_rng(1)
    gallery = np.abs(rng.normal(size=(200, 6)))
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    queries = np.abs(rng.normal(size=(400, 6)))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    ids = np.array([f"id{int(v):03d}" for v in rng.integers(0, 40, size=200)])
    species = np.array(["sp"] * 200)
    labels, _scores, threshold = rank_by_ratio(queries, gallery, ids, species, new_ratio=0.165)
    names = sorted(set(ids.tolist()))
    matrix = np.array(
        [
            [
                max(float(g @ q) for g, i in zip(gallery, ids.tolist(), strict=True) if i == n)
                for n in names
            ]
            for q in queries
        ]
    )
    best = matrix.max(axis=1)
    ok, ng = 0.0, 1.0
    for _ in range(30):
        mid = (ok + ng) / 2
        with_new = np.concatenate([matrix, np.full((len(matrix), 1), mid)], axis=1)
        if float(np.mean(np.argmax(with_new, axis=1) == len(names))) <= 0.165:
            ok = mid
        else:
            ng = mid
    assert threshold == ok
    assert 0.0 < float(np.mean(best < ok)) <= 0.165
    full = np.concatenate([matrix, np.full((len(matrix), 1), ok)], axis=1)
    columns = [*names, NEW_INDIVIDUAL]
    expected = [[columns[c] for c in np.argsort(-row, kind="stable")[:5].tolist()] for row in full]
    assert labels == expected
