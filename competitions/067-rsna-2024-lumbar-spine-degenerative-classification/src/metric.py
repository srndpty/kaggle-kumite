"""#067 の公式指標（重み付き LogLoss 3 群 + any_severe_spinal の平均）。

公式 Notebook `metric/rsna-lumbar-metric-71549` に合わせる。予測は float64 で、行ごとに和が 1 の確率を
要求する（float16 では eps が 0 に丸められ、float32 では sklearn のクリップ幅が変わるため）。
sklearn と同じく float64 の eps でクリップする。正解が欠けた行は採点しない。
"""

from dataclasses import dataclass

import numpy as np
from labels import GROUP_MASKS, GROUPS, LOCATIONS, MISSING, SEVERITIES

SAMPLE_WEIGHTS = np.array([1.0, 2.0, 4.0])
ANY_SEVERE_SCALAR = 1.0
EPS = float(np.finfo(np.float64).eps)
ROW_SUM_ATOL = 1e-6
SPINAL = np.flatnonzero(GROUP_MASKS["spinal"])


@dataclass(frozen=True)
class Score:
    overall: float
    groups: dict[str, float]


def validate_predictions(probs: np.ndarray, n_studies: int) -> None:
    expected = (n_studies, len(LOCATIONS), len(SEVERITIES))
    if probs.dtype != np.float64:
        raise ValueError(f"予測は float64 が必要です: {probs.dtype}")
    if probs.shape != expected:
        raise ValueError(f"予測の形状が {expected} ではありません: {probs.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("予測に NaN または Inf があります")
    if (probs < 0).any() or (probs > 1).any():
        raise ValueError("予測に [0, 1] 外の値があります")
    if not np.allclose(probs.sum(axis=2), 1.0, rtol=0.0, atol=ROW_SUM_ATOL):
        raise ValueError("予測の行和が 1 ではありません")


def _weighted_log_loss(truth: np.ndarray, probs: np.ndarray, weights: np.ndarray) -> float:
    """`truth` は one-hot、`probs` は同形の確率。sklearn.metrics.log_loss と同じ定義。"""
    clipped = np.clip(probs, EPS, 1 - EPS)
    losses = -(truth * np.log(clipped)).sum(axis=1)
    loss = float(np.average(losses, weights=weights))
    if not np.isfinite(loss):
        raise ValueError("LogLoss が有限ではありません")
    return loss


def score(grades: np.ndarray, probs: np.ndarray) -> Score:
    """`grades` は study × 部位の重症度添字（欠損は -1）、`probs` は study × 部位 × 3。"""
    validate_predictions(probs, grades.shape[0])
    if grades.shape != probs.shape[:2]:
        raise ValueError("正解と予測の study・部位の形状が一致しません")
    scored = grades != MISSING
    one_hot = np.eye(len(SEVERITIES))[np.where(scored, grades, 0)]
    losses: dict[str, float] = {}
    for group in GROUPS:
        mask = scored & GROUP_MASKS[group][None, :]
        if not mask.any():
            raise ValueError(f"採点対象の行がない条件群です: {group}")
        labels = grades[mask]
        losses[group] = _weighted_log_loss(one_hot[mask], probs[mask], SAMPLE_WEIGHTS[labels])

    spinal_scored = scored[:, SPINAL]
    has_spinal = spinal_scored.any(axis=1)
    spinal_grades = np.where(spinal_scored, grades[:, SPINAL], -1)[has_spinal]
    spinal_severe = np.where(spinal_scored, probs[:, SPINAL, 2], -np.inf)[has_spinal]
    any_label = (spinal_grades == 2).any(axis=1).astype(float)
    any_weight = SAMPLE_WEIGHTS[spinal_grades.max(axis=1)]
    any_prob = spinal_severe.max(axis=1)
    any_truth = np.stack([1 - any_label, any_label], axis=1)
    any_probs = np.stack([1 - any_prob, any_prob], axis=1)
    losses["any_severe_spinal"] = _weighted_log_loss(any_truth, any_probs, any_weight)

    weights = [1.0, 1.0, 1.0, ANY_SEVERE_SCALAR]
    overall = float(
        np.average([losses[name] for name in (*GROUPS, "any_severe_spinal")], weights=weights)
    )
    if not np.isfinite(overall):
        raise ValueError("総合スコアが有限ではありません")
    return Score(overall, losses)
