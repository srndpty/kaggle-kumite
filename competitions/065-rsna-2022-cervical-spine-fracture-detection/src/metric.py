"""#065 RSNA 2022 Cervical Spine Fracture Detection 評価指標と補助指標・較正補正。

公式指標: Weighted Multi-Label Logarithmic Loss（小さいほど良い）
- ターゲット順: (`patient_overall`, `C1`, `C2`, `C3`, `C4`, `C5`, `C6`, `C7`)
- クラス・ターゲット別重み:
  - `patient_overall`: y=1 -> 14.0, y=0 -> 7.0
  - `C1`..`C7`:        y=1 ->  2.0, y=0 -> 1.0
- 正規化方式の扱い（P1-1 制約の明記）:
  - 主指標 `weighted_multilabel_logloss` は全要素の重み和による正規化
    `sum(w_ij * bce_ij) / sum(w_ij)`（`sklearn.metrics.log_loss(..., sample_weight=w)` 相当）を採用する。
  - 公開情報上、患者単位正規化 `mean_i(sum_j w_ij * bce_ij / sum_j w_ij)` および
    列別正規化後に 7:1 で集約する方式も候補になり得るが、P0 の定数 0.5 提出（`ln 2 = 0.6931`）では
    3 方式を識別できない。そのため全実験で 3 方式を同時算出し、P3 以降の非定数 Late Submission と
    整合を確認する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from inputs import TARGET_COLUMNS
from sklearn.metrics import roc_auc_score

from kumite.bootstrap import BootstrapDiff

NUM_TARGETS = len(TARGET_COLUMNS)
POS_WEIGHTS = np.array([14.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
NEG_WEIGHTS = np.array([7.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
COLUMN_AGG_WEIGHTS = np.array([7.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
POS_NEG_RATIO = POS_WEIGHTS / NEG_WEIGHTS  # 全ターゲットで 2.0

PROB_CLIP_EPS = 1e-15


def validate_raw_logits(logits: np.ndarray) -> None:
    """sigmoid / 後処理前の生 logit 配列の形状・有限性を検査する。"""
    arr = np.asarray(logits)
    if arr.ndim != 2 or arr.shape[1] != NUM_TARGETS or arr.shape[0] <= 0:
        raise ValueError(f"raw logits の形状が不正です: {arr.shape} (期待: (N, {NUM_TARGETS}))")
    if not np.isfinite(arr).all():
        raise ValueError("raw logits に NaN または Inf が含まれます")


def validate_probabilities(probs: np.ndarray) -> None:
    """予測確率配列の形状・有限性・[0, 1] 範囲を検査する（クリップ前境界）。"""
    arr = np.asarray(probs)
    if arr.ndim != 2 or arr.shape[1] != NUM_TARGETS or arr.shape[0] <= 0:
        raise ValueError(f"予測確率の形状が不正です: {arr.shape} (期待: (N, {NUM_TARGETS}))")
    if not np.isfinite(arr).all():
        raise ValueError("予測確率に NaN または Inf が含まれます")
    if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise ValueError(
            f"予測確率が [0, 1] の範囲外です: min={float(arr.min())}, max={float(arr.max())}"
        )


def validate_targets(y_true: np.ndarray) -> None:
    """正解ラベル配列の形状・有限性・{0, 1} 値域を検査する。"""
    arr = np.asarray(y_true)
    if arr.ndim != 2 or arr.shape[1] != NUM_TARGETS or arr.shape[0] <= 0:
        raise ValueError(f"正解ラベルの形状が不正です: {arr.shape} (期待: (N, {NUM_TARGETS}))")
    if not np.isfinite(arr).all():
        raise ValueError("正解ラベルに NaN または Inf が含まれます")
    if not np.isin(arr, [0, 1]).all():
        raise ValueError("正解ラベルに 0/1 以外の値が含まれます")


def sigmoid_stable(logits: np.ndarray) -> np.ndarray:
    """数値安定な sigmoid 変換（生 logit の有限性検査を先に行う）。"""
    validate_raw_logits(logits)
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def apply_k083_weight_calibration(
    probs: np.ndarray,
    *,
    pos_weight_ratio: np.ndarray | float = POS_NEG_RATIO,
) -> np.ndarray:
    """K083: クラス重み付き LogLoss の最適予測補正 `p' = (r * q) / (r * q + (1 - q))`。

    事後確率 `q` に対して陽性:陰性の重み比 `r = w_pos / w_neg`（本コンペでは全列 2.0）を掛ける。
    単調変換のため順位指標（ROC-AUC）は不変、較正指標（Brier）と重み付き LogLoss は変化する。
    """
    validate_probabilities(probs)
    q = np.asarray(probs, dtype=np.float64)
    ratio = np.asarray(pos_weight_ratio, dtype=np.float64)
    if not np.isfinite(ratio).all() or float(np.min(ratio)) <= 0.0:
        raise ValueError("pos_weight_ratio は正の有限値が必要です")
    num = ratio * q
    denom = num + (1.0 - q)
    return np.clip(num / denom, 0.0, 1.0)


def elementwise_weighted_logloss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    eps: float = PROB_CLIP_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """セルごとの `(weighted_loss, weight)` 配列（shape: `(N, 8)`）を返す。"""
    validate_targets(y_true)
    validate_probabilities(y_prob)
    if y_true.shape != y_prob.shape:
        raise ValueError(f"形状不一致: y_true={y_true.shape}, y_prob={y_prob.shape}")
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    weights = np.where(y == 1.0, POS_WEIGHTS, NEG_WEIGHTS)
    bce = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return weights * bce, weights


def weighted_multilabel_logloss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    eps: float = PROB_CLIP_EPS,
) -> float:
    """主指標: 全要素重み和正規化 `sum(w_ij * bce_ij) / sum(w_ij)`（小さいほど良い）。"""
    w_loss, weights = elementwise_weighted_logloss(y_true, y_prob, eps=eps)
    return float(w_loss.sum() / weights.sum())


def weighted_multilabel_logloss_patient_norm(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    eps: float = PROB_CLIP_EPS,
) -> float:
    """代替正規化 (1): 症例ごとに重み和で正規化してから全症例平均を取る。"""
    w_loss, weights = elementwise_weighted_logloss(y_true, y_prob, eps=eps)
    return float(np.mean(w_loss.sum(axis=1) / weights.sum(axis=1)))


def weighted_multilabel_logloss_column_norm(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    eps: float = PROB_CLIP_EPS,
) -> float:
    """代替正規化 (2): 各列を列の重み和で正規化した後、`patient_overall:C1..C7 = 7:1` で集約する。"""
    w_loss, weights = elementwise_weighted_logloss(y_true, y_prob, eps=eps)
    col_losses = w_loss.sum(axis=0) / weights.sum(axis=0)
    return float(np.sum(col_losses * COLUMN_AGG_WEIGHTS) / np.sum(COLUMN_AGG_WEIGHTS))


@dataclass(frozen=True)
class EvaluationSummary:
    """主指標・代替正規化診断・ターゲット別指標・ROC-AUC・Brier の分離報告（NaN 非出力）。"""

    weighted_logloss: float
    weighted_logloss_patient_norm: float
    weighted_logloss_column_norm: float
    per_target_weighted_logloss: dict[str, float]
    macro_auc: float | None
    per_target_auc: dict[str, float | None]
    auc_undefined_reasons: dict[str, str]
    overall_brier: float
    mean_brier: float

    def to_dict(self) -> dict[str, object]:
        return {
            "weighted_logloss": self.weighted_logloss,
            "weighted_logloss_patient_norm": self.weighted_logloss_patient_norm,
            "weighted_logloss_column_norm": self.weighted_logloss_column_norm,
            "per_target_weighted_logloss": dict(self.per_target_weighted_logloss),
            "macro_auc": self.macro_auc,
            "per_target_auc": dict(self.per_target_auc),
            "auc_undefined_reasons": dict(self.auc_undefined_reasons),
            "overall_brier": self.overall_brier,
            "mean_brier": self.mean_brier,
        }


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> EvaluationSummary:
    """主指標・代替正規化 2 種・ターゲット別指標・ROC-AUC・Brier を分離算出する。"""
    w_loss, weights = elementwise_weighted_logloss(y_true, y_prob)
    total_loss = float(w_loss.sum() / weights.sum())
    patient_norm = float(np.mean(w_loss.sum(axis=1) / weights.sum(axis=1)))
    col_losses = w_loss.sum(axis=0) / weights.sum(axis=0)
    column_norm = float(np.sum(col_losses * COLUMN_AGG_WEIGHTS) / np.sum(COLUMN_AGG_WEIGHTS))

    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)

    per_target_loss: dict[str, float] = {}
    per_target_auc: dict[str, float | None] = {}
    auc_undefined_reasons: dict[str, str] = {}
    aucs: list[float] = []
    for idx, col in enumerate(TARGET_COLUMNS):
        per_target_loss[col] = float(col_losses[idx])
        unique_classes = np.unique(y[:, idx])
        if len(unique_classes) == 2:
            auc = float(roc_auc_score(y[:, idx], p[:, idx]))
            per_target_auc[col] = auc
            aucs.append(auc)
        else:
            per_target_auc[col] = None
            auc_undefined_reasons[col] = f"single_class_only:{unique_classes.tolist()}"

    brier_per_col = np.mean((p - y) ** 2, axis=0)
    return EvaluationSummary(
        weighted_logloss=total_loss,
        weighted_logloss_patient_norm=patient_norm,
        weighted_logloss_column_norm=column_norm,
        per_target_weighted_logloss=per_target_loss,
        macro_auc=float(np.mean(aucs)) if aucs else None,
        per_target_auc=per_target_auc,
        auc_undefined_reasons=auc_undefined_reasons,
        overall_brier=float(brier_per_col[0]),
        mean_brier=float(np.mean(brier_per_col)),
    )


def paired_study_bootstrap_diff(
    y_true: np.ndarray,
    base_prob: np.ndarray,
    other_prob: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> BootstrapDiff:
    """症例 (`StudyInstanceUID`) 単位のペア bootstrap で Weighted LogLoss 差 `(other - base)` を算出する。

    小さいほど良い指標のため、`point < 0` かつ `high < 0` が改善を示す。
    """
    base_w_loss, weights = elementwise_weighted_logloss(y_true, base_prob)
    other_w_loss, other_weights = elementwise_weighted_logloss(y_true, other_prob)
    if not np.array_equal(weights, other_weights):
        raise ValueError("bootstrap 比較対象の重み配列が一致しません")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap は 1 以上が必要です: {n_bootstrap}")

    base_study_loss = base_w_loss.sum(axis=1)
    other_study_loss = other_w_loss.sum(axis=1)
    study_weights = weights.sum(axis=1)
    n_studies = len(study_weights)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    batch_size = max(1, 500_000 // max(1, n_studies))
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        draws = rng.integers(0, n_studies, size=(stop - start, n_studies))
        w_sum = study_weights[draws].sum(axis=1)
        b_score = base_study_loss[draws].sum(axis=1) / w_sum
        o_score = other_study_loss[draws].sum(axis=1) / w_sum
        diffs[start:stop] = o_score - b_score

    point = float(
        (other_study_loss.sum() / study_weights.sum())
        - (base_study_loss.sum() / study_weights.sum())
    )
    low, high = np.percentile(diffs, [2.5, 97.5])
    return BootstrapDiff(
        point=point,
        low=float(low),
        high=float(high),
        share_negative=float((diffs < 0.0).mean()),
    )
