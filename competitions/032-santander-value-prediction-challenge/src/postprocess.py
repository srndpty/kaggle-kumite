"""log1p 空間の予測の後処理。生予測の検査 → 非負化 → 復元値の置換 → 元の尺度、の順に通す。"""

import numpy as np

from kumite.checks import validate_regression


def check_raw_log(pred_log: np.ndarray, n_rows: int) -> None:
    """クリップで隠れる前に、生の予測の形・有限性・逆変換の桁あふれを調べる。負の値は許す。"""
    validate_regression(pred_log, n_rows)
    with np.errstate(over="ignore"):
        if not np.isfinite(np.expm1(pred_log)).all():
            raise ValueError("逆変換すると桁あふれする予測があります")


def clip_log(pred_log: np.ndarray) -> np.ndarray:
    return np.maximum(pred_log, 0.0)


def replace_recovered(pred_log: np.ndarray, recovered: np.ndarray) -> np.ndarray:
    """復元できた行だけを log1p(復元値) に置き換える。recovered の NaN は「読めない」。"""
    if pred_log.shape != recovered.shape:
        raise ValueError(f"形状が違います: {pred_log.shape}, {recovered.shape}")
    return np.where(np.isnan(recovered), pred_log, np.log1p(recovered))


def to_target_scale(pred_log: np.ndarray) -> np.ndarray:
    """提出する値。逆変換した後の値も検査する。"""
    pred = np.expm1(pred_log)
    validate_regression(pred, len(pred_log), lower=0.0)
    return pred
