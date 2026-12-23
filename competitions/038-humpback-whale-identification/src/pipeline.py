"""学習入力の組み立て、順位付け、リークを調べる検査。検査は学習と推論が実際に使う関数を呼ぶ。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from data import TOP_K
from models import Embedder, FoldInputs, RecipeConfig, embed
from split import Fold, check_gallery

from kumite.open_set import (
    fit_unknown_threshold,
    max_similarity_by_id,
    mean_vector_by_id,
    top_ids,
)
from kumite.provenance import array_sha256

Prepare = Callable[[np.ndarray, Fold, RecipeConfig], FoldInputs]
Embed = Callable[[Embedder, np.ndarray, np.ndarray], np.ndarray]


def prepare_fold(label: np.ndarray, fold: Fold, recipe: RecipeConfig) -> FoldInputs:
    known = fold.gallery(label)
    new = fold.train[label[fold.train] == fold.n_ids]
    return FoldInputs(known, label[known], new if recipe.use_new_whale else new[:0])


def fingerprint(inputs: FoldInputs) -> dict[str, str]:
    return {
        "rows": array_sha256(inputs.rows),
        "label": array_sha256(inputs.label),
        "new_rows": array_sha256(inputs.new_rows),
    }


def check_fold_inputs(
    label: np.ndarray, fold: Fold, recipe: RecipeConfig, inputs: FoldInputs
) -> None:
    """学習に渡す行が学習区画だけに属し、ラベルが正しいこと。"""
    rows = np.concatenate([inputs.rows, inputs.new_rows])
    if len(np.unique(rows)) != len(rows):
        raise ValueError("学習に同じ行が 2 回入っています")
    if len(np.setdiff1d(rows, fold.train)):
        raise ValueError("学習に、内側か外側のクエリが入っています")
    if not np.array_equal(inputs.label, label[inputs.rows]) or (inputs.label >= fold.n_ids).any():
        raise ValueError("学習ラベルが正本と一致しないか、new_whale を個体として扱っています")
    if (label[inputs.new_rows] != fold.n_ids).any():
        raise ValueError("負例に、既知個体の画像が入っています")
    if bool(len(inputs.new_rows)) != recipe.use_new_whale:
        raise ValueError("new_whale の有無がレシピと一致しません")


def check_train_state_validation_independent(
    label: np.ndarray, folds: Sequence[Fold], recipe: RecipeConfig, prepare: Prepare = prepare_fold
) -> dict[str, dict[str, str]]:
    """クエリのラベルを壊しても学習入力が変わらないこと。"""
    state: dict[str, dict[str, str]] = {}
    for k, fold in enumerate(folds):
        base = prepare(label, fold, recipe)
        check_fold_inputs(label, fold, recipe, base)
        for name, rows in (("内側", fold.inner), ("外側", fold.query)):
            for value in (0, fold.n_ids):
                broken = label.copy()
                broken[rows] = value
                if fingerprint(prepare(broken, fold, recipe)) != fingerprint(base):
                    raise ValueError(f"fold {k}: 学習の入力が{name}クエリのラベルに依存しています")
        state[f"fold{k}"] = fingerprint(base)
    return state


def id_scores(
    queries: np.ndarray, gallery: np.ndarray, gallery_label: np.ndarray, n_ids: int, aggregate: str
) -> np.ndarray:
    """(クエリ, 個体) の点数。max は最も似た 1 枚、mean は個体の平均ベクトルとの類似度。"""
    if aggregate == "mean":
        gallery, gallery_label = mean_vector_by_id(gallery, gallery_label, n_ids)
    return max_similarity_by_id(queries, gallery, gallery_label, n_ids)


def check_similarity(scores: np.ndarray) -> None:
    """全個体の点数を、上位 5 件に絞る前に検査する（絞ると 6 位以下の異常が見えなくなる）。

    どの個体もギャラリーに 1 枚以上あるので、-inf も異常とみなす。
    """
    if not np.isfinite(scores).all():
        raise ValueError("類似度に NaN または Inf があります")
    if np.abs(scores).max() > 1 + 1e-4:
        raise ValueError("類似度が -1〜1 の範囲外です")


@dataclass(frozen=True)
class FoldPrediction:
    inner_ids: np.ndarray
    inner_scores: np.ndarray
    query_ids: np.ndarray
    query_scores: np.ndarray
    threshold: float
    test_margin: np.ndarray  # (テスト, 個体) の「点数 − 閾値」


def rank_fold(
    vectors: np.ndarray, test_vectors: np.ndarray, label: np.ndarray, fold: Fold, aggregate: str
) -> FoldPrediction:
    """vectors は学習データ全行の埋め込み。閾値は内側クエリだけで決める。

    内側・外側・テストを同じギャラリーで採点し、閾値を決めた条件と使う条件をそろえる。
    """
    gallery = fold.gallery(label)
    check_gallery(label, gallery, fold.n_ids)

    def scores(queries: np.ndarray) -> np.ndarray:
        out = id_scores(queries, vectors[gallery], label[gallery], fold.n_ids, aggregate)
        check_similarity(out)
        return out

    inner_ids, inner_scores = top_ids(scores(vectors[fold.inner]), TOP_K)
    threshold, _ = fit_unknown_threshold(label[fold.inner], inner_ids, inner_scores, fold.n_ids)
    query_ids, query_scores = top_ids(scores(vectors[fold.query]), TOP_K)
    margin = scores(test_vectors) - np.float32(threshold)
    return FoldPrediction(inner_ids, inner_scores, query_ids, query_scores, threshold, margin)


def check_query_row_local(
    model: Embedder, images: np.ndarray, rows: np.ndarray, embedder: Embed = embed
) -> dict[str, object]:
    """あるクエリの埋め込みが、同時に処理する他の画像と並び順に依存しないこと。"""
    if len(rows) < 4:
        raise ValueError("検査には 4 枚以上が必要です")
    local = np.array(images[rows])
    every, keep = np.arange(len(rows)), np.arange(0, len(rows), 2)
    base = embedder(model, local, every)
    broken = local.copy()
    broken[1::2] = 255 - broken[1::2]
    changed = embedder(model, broken, every)
    if np.abs(changed[1::2] - base[1::2]).max() < 1e-3:
        raise ValueError("画像を壊しても埋め込みが変わりません（検査が効いていない）")
    gaps = {
        "others_changed": np.abs(changed[keep] - base[keep]).max(),
        "others_removed": np.abs(embedder(model, local, keep) - base[keep]).max(),
        "reversed": np.abs(embedder(model, local, every[::-1])[::-1] - base).max(),
    }
    if max(gaps.values()) > 1e-4:
        raise ValueError(f"埋め込みが、同時に処理する他の画像に依存しています: {gaps}")
    return {"rows": len(rows), **{k: float(v) for k, v in gaps.items()}}
