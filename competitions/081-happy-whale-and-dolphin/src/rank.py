"""凍結埋め込みの上の決定規則。E00 からの変更は 1 つだけ。"""

import numpy as np
from metric import NEW_INDIVIDUAL, TOP_K, map_at_5
from split import SplitError, individual_open_split

VARIANTS = ("E00", "E01", "E02", "E03")


def _l2(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _scores_by_individual(
    similarities: np.ndarray, gallery_ids: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    if len(gallery_ids) == 0:
        raise ValueError("ギャラリーが空です")
    order = np.argsort(gallery_ids, kind="mergesort")
    ordered_ids = gallery_ids[order]
    ordered = similarities[order]
    starts = np.flatnonzero(np.r_[True, ordered_ids[1:] != ordered_ids[:-1]])
    ends = np.r_[starts[1:], len(ordered_ids)]
    unique = ordered_ids[starts]
    scores = np.empty(len(unique), dtype=np.float64)
    for index, (start, end) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True)):
        part = ordered[start:end]
        if mode == "max":
            scores[index] = float(part.max())
        elif mode == "top3mean":
            if len(part) > 3:
                part = np.partition(part, -3)[-3:]
            scores[index] = float(part.mean())
        else:
            raise ValueError(f"未知の集約です: {mode}")
    return unique, scores


def _centroids(embeddings: np.ndarray, species: np.ndarray) -> dict[str, np.ndarray]:
    buckets: dict[str, list[np.ndarray]] = {}
    for vector, name in zip(embeddings, species.tolist(), strict=True):
        buckets.setdefault(str(name), []).append(vector)
    return {
        name: _l2(np.mean(np.stack(rows), axis=0, keepdims=True))[0]
        for name, rows in buckets.items()
    }


def predict_species(query: np.ndarray, centroids: dict[str, np.ndarray]) -> str:
    """種の重心とのコサイン類似度。同点は種名の昇順で先にある方。"""
    if not centroids:
        raise ValueError("種の重心がありません")
    best_name = ""
    best_score = -np.inf
    for name in sorted(centroids):
        score = float(query @ centroids[name])
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def fit_open_set_threshold(
    embeddings: np.ndarray, individual_ids: np.ndarray, species: np.ndarray, *, seed: int
) -> float:
    """ギャラリー行だけで閾値を決める。外側の検証ラベルは引数に無い。

    同点のときは、低い方の閾値を残す。内側分割が作れないギャラリーは 0.0。
    """
    grid = np.linspace(0.0, 0.8, 9)
    try:
        folds = individual_open_split(individual_ids, species, n_folds=3, seed=seed + 1)
    except SplitError:
        return float(grid[0])
    best_threshold = float(grid[0])
    best_score = -1.0
    for threshold in grid.tolist():
        predictions: list[list[str]] = []
        truths: list[str] = []
        for fold in folds:
            ranked, _scores = rank_queries(
                embeddings[fold.query_idx],
                embeddings[fold.train_idx],
                individual_ids[fold.train_idx],
                species[fold.train_idx],
                variant="E00",
                threshold=float(threshold),
                insert_new=True,
            )
            predictions.extend(ranked)
            truths.extend(fold.labels)
        score = map_at_5(predictions, truths)
        if score > best_score + 1e-12:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def rank_queries(
    queries: np.ndarray,
    gallery: np.ndarray,
    gallery_ids: np.ndarray,
    gallery_species: np.ndarray,
    *,
    variant: str,
    threshold: float | None = None,
    insert_new: bool = False,
) -> tuple[list[list[str]], np.ndarray]:
    """クエリごとのラベル（最大 5 件、不足は空欄）と、その類似度。"""
    if variant not in VARIANTS and not insert_new:
        raise ValueError(f"未知の実験です: {variant}")
    ids = np.asarray(gallery_ids, dtype=str)
    species = np.asarray(gallery_species, dtype=str)
    mode = "top3mean" if variant == "E03" else "max"
    use_species = variant == "E02"
    use_threshold = insert_new or variant == "E01"
    if use_threshold and threshold is None:
        raise ValueError("閾値つきの順位には threshold が必要です")
    centroids = _centroids(gallery, species) if use_species else {}
    species_of = {
        str(individual): str(name)
        for individual, name in zip(ids.tolist(), species.tolist(), strict=True)
    }
    labels: list[list[str]] = []
    scores = np.zeros((len(queries), TOP_K), dtype=np.float64)
    for row, query in enumerate(queries):
        unique, values = _scores_by_individual(gallery @ query, ids, mode)
        if use_species:
            predicted = predict_species(query, centroids)
            mask = np.array(
                [species_of[str(individual)] == predicted for individual in unique.tolist()]
            )
            if bool(mask.any()):
                unique = unique[mask]
                values = values[mask]
        order = np.lexsort((unique, -values))
        unique = unique[order]
        values = values[order]
        top_labels = [str(individual) for individual in unique[:TOP_K].tolist()]
        top_scores = [float(value) for value in values[:TOP_K].tolist()]
        if (
            use_threshold
            and threshold is not None
            and (not top_scores or top_scores[0] < threshold)
        ):
            top_labels = [NEW_INDIVIDUAL, *top_labels][:TOP_K]
            top_scores = [top_scores[0] if top_scores else 0.0, *top_scores][:TOP_K]
        while len(top_labels) < TOP_K:
            top_labels.append("")
            top_scores.append(0.0)
        labels.append(top_labels)
        scores[row] = np.clip(top_scores, -1.0, 1.0)
    return labels, scores
