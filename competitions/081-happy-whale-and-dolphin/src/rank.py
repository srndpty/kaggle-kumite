"""凍結埋め込みの上の決定規則。E00 からの変更は 1 つだけ。"""

from dataclasses import dataclass

import numpy as np
from metric import NEW_INDIVIDUAL, TOP_K, map_at_5
from split import SplitError, individual_open_split

VARIANTS = ("E00", "E01", "E02", "E03")


def _l2(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


QUERY_BATCH = 256


@dataclass(frozen=True)
class _Gallery:
    """個体 ID の昇順に並べたギャラリー。個体ごとの列の範囲は starts と ends。"""

    order: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    unique: np.ndarray
    species: np.ndarray

    @classmethod
    def build(cls, gallery_ids: np.ndarray, gallery_species: np.ndarray) -> "_Gallery":
        if len(gallery_ids) == 0:
            raise ValueError("ギャラリーが空です")
        order = np.argsort(gallery_ids, kind="mergesort")
        ordered_ids = gallery_ids[order]
        starts = np.flatnonzero(np.r_[True, ordered_ids[1:] != ordered_ids[:-1]])
        ends = np.r_[starts[1:], len(ordered_ids)]
        # 個体の種は、ギャラリー内で最後に現れた行の種（安定ソートなので各範囲の末尾）。
        return cls(order, starts, ends, ordered_ids[starts], gallery_species[order][ends - 1])


def _scores_by_individual(similarities: np.ndarray, gallery: _Gallery, mode: str) -> np.ndarray:
    """(クエリ, ギャラリー行) の類似度を (クエリ, 個体) に集約する。列は gallery.unique の順。"""
    ordered = similarities[:, gallery.order]
    if mode == "max":
        return np.maximum.reduceat(ordered, gallery.starts, axis=1)
    if mode != "top3mean":
        raise ValueError(f"未知の集約です: {mode}")
    sizes = gallery.ends - gallery.starts
    group = np.repeat(np.arange(len(sizes), dtype=np.float64), sizes)
    # 類似度は [-1, 1] なので、個体番号 * 4 + (1 - 類似度) で個体内を降順に並べられる。
    within = np.argsort(group[None, :] * 4.0 + (1.0 - ordered), axis=1, kind="stable")
    ranked = np.take_along_axis(ordered, within, axis=1)
    total = np.zeros((ordered.shape[0], len(sizes)), dtype=np.float64)
    for offset in range(3):
        valid = offset < sizes
        columns = np.minimum(gallery.starts + offset, ordered.shape[1] - 1)
        total += np.where(valid[None, :], ranked[:, columns], 0.0)
    return total / np.minimum(sizes, 3)[None, :]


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


def predict_species_batch(
    queries: np.ndarray, gallery: np.ndarray, gallery_species: np.ndarray
) -> np.ndarray:
    """クエリごとに、ギャラリーの種の重心とのコサイン類似度が最大の種。同点は種名の昇順で先。"""
    centroids = _centroids(gallery, np.asarray(gallery_species, dtype=str))
    names = sorted(centroids)
    matrix = np.stack([centroids[name] for name in names])
    # argmax は最初の最大を返すので、同点は種名の昇順で先にある方（predict_species と同じ）。
    # 行列積は E02 の記録時と同じ QUERY_BATCH 件ずつ（浮動小数の丸めまで揃える）。
    chosen = [
        np.argmax(queries[start : start + QUERY_BATCH] @ matrix.T, axis=1)
        for start in range(0, len(queries), QUERY_BATCH)
    ]
    return np.asarray(names)[np.concatenate([np.empty(0, np.int64), *chosen])]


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
    # 閾値で変わるのは new_individual の挿入だけなので、順位は fold ごとに 1 回だけ計算する。
    ranked_folds = [
        _rank_individuals(
            embeddings[fold.query_idx],
            embeddings[fold.train_idx],
            individual_ids[fold.train_idx],
            species[fold.train_idx],
            mode="max",
            use_species=False,
        )
        for fold in folds
    ]
    truths = [label for fold in folds for label in fold.labels]
    best_threshold = float(grid[0])
    best_score = -1.0
    for threshold in grid.tolist():
        predictions: list[list[str]] = []
        for top_labels, top_scores in ranked_folds:
            predictions.extend(_finish(top_labels, top_scores, float(threshold))[0])
        score = map_at_5(predictions, truths)
        if score > best_score + 1e-12:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def _rank_individuals(
    queries: np.ndarray,
    gallery: np.ndarray,
    gallery_ids: np.ndarray,
    gallery_species: np.ndarray,
    *,
    mode: str,
    use_species: bool,
) -> tuple[list[list[str]], list[list[float]]]:
    """クエリごとの上位個体（最大 5 件、空欄なし）と類似度。

    同じ類似度の個体は ID の昇順。E02 では予測種の個体だけを残す（該当が無ければ全個体）。
    """
    ids = np.asarray(gallery_ids, dtype=str)
    species = np.asarray(gallery_species, dtype=str)
    grouped = _Gallery.build(ids, species)
    predicted_species = (
        predict_species_batch(queries, gallery, species) if use_species else np.empty(0, str)
    )
    labels: list[list[str]] = []
    scores: list[list[float]] = []
    for start in range(0, len(queries), QUERY_BATCH):
        batch = queries[start : start + QUERY_BATCH]
        values = _scores_by_individual(batch @ gallery.T, grouped, mode)
        if use_species:
            predicted = predicted_species[start : start + QUERY_BATCH]
            allowed = grouped.species[None, :] == predicted[:, None]
            keep = allowed | ~allowed.any(axis=1, keepdims=True)
            values = np.where(keep, values, -np.inf)
        # 安定ソートなので、同じ類似度の個体は列の順（ID の昇順）に並ぶ。
        order = np.argsort(-values, axis=1, kind="stable")[:, :TOP_K]
        top_values = np.take_along_axis(values, order, axis=1)
        for row_order, row_values in zip(order, top_values, strict=True):
            finite = np.isfinite(row_values)
            labels.append([str(grouped.unique[column]) for column in row_order[finite].tolist()])
            scores.append([float(value) for value in row_values[finite].tolist()])
    return labels, scores


def _finish(
    top_labels: list[list[str]], top_scores: list[list[float]], threshold: float | None
) -> tuple[list[list[str]], np.ndarray]:
    """閾値があれば、最良類似度が閾値未満の行の 1 位に new_individual を入れ、5 件に埋める。"""
    labels: list[list[str]] = []
    scores = np.zeros((len(top_labels), TOP_K), dtype=np.float64)
    for row, (row_labels, row_scores) in enumerate(zip(top_labels, top_scores, strict=True)):
        chosen = list(row_labels)
        values = list(row_scores)
        if threshold is not None and (not values or values[0] < threshold):
            chosen = [NEW_INDIVIDUAL, *chosen][:TOP_K]
            values = [values[0] if values else 0.0, *values][:TOP_K]
        while len(chosen) < TOP_K:
            chosen.append("")
            values.append(0.0)
        labels.append(chosen)
        scores[row] = np.clip(values, -1.0, 1.0)
    return labels, scores


NEW_RATIO = 0.165


def ratio_threshold(best_scores: np.ndarray, new_ratio: float) -> float:
    """1 位のコードの二分探索。最良類似度が閾値未満の割合が new_ratio 以下になる最大の閾値。"""
    ok, ng = 0.0, 1.0
    for _ in range(30):
        mid = (ok + ng) / 2
        if float(np.mean(best_scores < mid)) <= new_ratio:
            ok = mid
        else:
            ng = mid
    return ok


def rank_by_ratio(
    queries: np.ndarray,
    gallery: np.ndarray,
    gallery_ids: np.ndarray,
    gallery_species: np.ndarray,
    *,
    new_ratio: float = NEW_RATIO,
) -> tuple[list[list[str]], np.ndarray, float]:
    """E00 の順位に、クエリ集合から決めた定数スコアの new_individual を差し込む（P6A）。

    new_individual は閾値以上の候補の後ろに入る。同点は既存の個体が先。ラベルは読まない。
    """
    top_labels, top_scores = _rank_individuals(
        queries, gallery, gallery_ids, gallery_species, mode="max", use_species=False
    )
    best = np.array([row[0] for row in top_scores], dtype=np.float64)
    threshold = ratio_threshold(best, new_ratio)
    labels: list[list[str]] = []
    scores = np.zeros((len(top_labels), TOP_K), dtype=np.float64)
    for row, (row_labels, row_scores) in enumerate(zip(top_labels, top_scores, strict=True)):
        position = sum(1 for value in row_scores if value >= threshold)
        chosen = [*row_labels[:position], NEW_INDIVIDUAL, *row_labels[position:]][:TOP_K]
        values = [*row_scores[:position], threshold, *row_scores[position:]][:TOP_K]
        while len(chosen) < TOP_K:
            chosen.append("")
            values.append(0.0)
        labels.append(chosen)
        scores[row] = np.clip(values, -1.0, 1.0)
    return labels, scores, threshold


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
    use_threshold = insert_new or variant == "E01"
    if use_threshold and threshold is None:
        raise ValueError("閾値つきの順位には threshold が必要です")
    top_labels, top_scores = _rank_individuals(
        queries,
        gallery,
        gallery_ids,
        gallery_species,
        mode="top3mean" if variant == "E03" else "max",
        use_species=variant == "E02",
    )
    return _finish(top_labels, top_scores, threshold if use_threshold else None)
