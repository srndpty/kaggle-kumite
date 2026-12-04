import numpy as np

from kumite.detection import match_counts


def test_matching_selects_best_unused_truth_in_stable_confidence_order():
    truth = np.array([[0, 0, 10, 10], [4, 0, 14, 10]], dtype=np.float64)
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10]], dtype=np.float64)
    # Both candidates prefer truth 0; only the second can match truth 1 above 0.5.
    assert match_counts(truth, boxes, np.array([0.9, 0.8]), (0.5, 0.6)) == [2, 1]
    assert match_counts(truth, boxes, np.array([0.8, 0.9]), (0.5,)) == [1]
    assert match_counts(truth, boxes, np.array([0.9, 0.9]), (0.5,)) == [2]
    assert match_counts(truth, boxes[::-1], np.array([0.9, 0.9]), (0.5,)) == [1]
