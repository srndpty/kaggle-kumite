"""#098 leash-BELKA の評価指標（3 タンパク質平均 Average Precision）。

公式指標は各タンパク質（BRD4, HSA, sEH）に対する Average Precision（AP）の算術平均（mAP）。
検証では全体 mAP に加え、share / non-share サブグループ別 mAP とタンパク質別 AP を算出する。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

PROTEIN_NAMES: tuple[str, str, str] = ("BRD4", "HSA", "sEH")


def protein_average_precisions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """3 タンパク質ごとの Average Precision を返す。

    Parameters
    ----------
    y_true : (N, 3) の 0/1 配列
    y_pred : (N, 3) の有限な予測スコア配列
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yt.shape[1] != 3:
        raise ValueError(f"y_true は (N, 3) が必要です: {yt.shape}")
    if yp.shape != yt.shape:
        raise ValueError(f"y_pred と y_true の形状が一致しません: {yp.shape} vs {yt.shape}")
    if yt.shape[0] == 0:
        raise ValueError("空の配列は採点できません")
    if not np.all(np.isfinite(yp)):
        raise ValueError("y_pred に NaN または Inf が含まれています")

    scores: dict[str, float] = {}
    for col_idx, name in enumerate(PROTEIN_NAMES):
        col_y = yt[:, col_idx]
        if not np.all((col_y == 0) | (col_y == 1)):
            raise ValueError(f"{name} のラベルに 0/1 以外の値が含まれています")
        pos = int(np.sum(col_y == 1))
        if pos == 0:
            scores[name] = 0.0
        else:
            scores[name] = float(average_precision_score(col_y, yp[:, col_idx]))
    return scores


def mean_average_precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """3 タンパク質の Average Precision の算術平均（mAP）を返す。"""
    per_protein = protein_average_precisions(y_true, y_pred)
    return float(np.mean([per_protein[name] for name in PROTEIN_NAMES]))


def detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_nonshare: np.ndarray | None = None,
) -> dict[str, float]:
    """全体 mAP・タンパク質別 AP・share/non-share 別 mAP をまとめて返す。"""
    per_protein = protein_average_precisions(y_true, y_pred)
    out: dict[str, float] = {
        "map": float(np.mean([per_protein[name] for name in PROTEIN_NAMES])),
        "ap_BRD4": per_protein["BRD4"],
        "ap_HSA": per_protein["HSA"],
        "ap_sEH": per_protein["sEH"],
    }
    if is_nonshare is not None:
        ns_mask = np.asarray(is_nonshare, dtype=bool)
        if ns_mask.shape != (y_true.shape[0],):
            raise ValueError(f"is_nonshare の形状が不正です: {ns_mask.shape}")
        sh_mask = ~ns_mask
        if np.any(sh_mask):
            sh_ap = protein_average_precisions(y_true[sh_mask], y_pred[sh_mask])
            out["share_map"] = float(np.mean([sh_ap[n] for n in PROTEIN_NAMES]))
            for n in PROTEIN_NAMES:
                out[f"share_ap_{n}"] = sh_ap[n]
        if np.any(ns_mask):
            ns_ap = protein_average_precisions(y_true[ns_mask], y_pred[ns_mask])
            out["nonshare_map"] = float(np.mean([ns_ap[n] for n in PROTEIN_NAMES]))
            for n in PROTEIN_NAMES:
                out[f"nonshare_ap_{n}"] = ns_ap[n]
    return out
