"""MAP@5 と、空白区切りの提出文字列。"""

import numpy as np

from kumite.ranking import average_precision

NEW_INDIVIDUAL = "new_individual"
TOP_K = 5


def hits_at_k(predictions: list[list[str]], truths: list[str], k: int = TOP_K) -> np.ndarray:
    """予測順位の先頭 k 件が正解と一致するかを 0/1 で返す。空欄は命中しない。"""
    if len(predictions) != len(truths):
        raise ValueError("予測と正解の件数が一致しません")
    hits = np.zeros((len(truths), k), dtype=np.int8)
    for row, (labels, truth) in enumerate(zip(predictions, truths, strict=True)):
        for rank, label in enumerate(labels[:k]):
            if label and label == truth:
                hits[row, rank] = 1
                break
    return hits


def map_at_5(predictions: list[list[str]], truths: list[str]) -> float:
    """1 クエリ 1 正解の MAP@5。1 位なら 1、3 位なら 1/3、圏外は 0。"""
    if not truths:
        raise ValueError("採点するクエリがありません")
    hits = hits_at_k(predictions, truths, TOP_K)
    relevance = np.ones(len(truths), dtype=np.int64)
    return float(average_precision(hits, relevance).mean())


def prediction_string(labels: list[str]) -> str:
    """空白区切りで最大 5 件。空欄と重複は除く。"""
    chosen: list[str] = []
    for label in labels:
        if not label or label in chosen:
            continue
        chosen.append(label)
        if len(chosen) == TOP_K:
            break
    if not chosen:
        raise ValueError("提出する予測が空です")
    return " ".join(chosen)
