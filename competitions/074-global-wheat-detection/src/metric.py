"""画像単位の Global Wheat Detection 評価。"""

import numpy as np
from numpy.typing import NDArray

from kumite.detection import match_counts as match_counts

THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)


def image_score(
    truth: NDArray[np.float64],
    boxes: NDArray[np.float64],
    scores: NDArray[np.float64],
) -> float | None:
    """xyxy の矩形を信頼度順に照合する。両方が空の画像は集計対象外。"""
    if len(truth) == 0 or len(boxes) == 0:
        return 0.0 if len(truth) + len(boxes) else None
    return float(
        np.mean(
            [
                count / (len(truth) + len(boxes) - count)
                for count in match_counts(truth, boxes, scores, THRESHOLDS)
            ]
        )
    )
