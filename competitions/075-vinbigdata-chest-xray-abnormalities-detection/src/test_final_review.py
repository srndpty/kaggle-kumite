import pytest
import torch
from detector import Letterbox
from inference import extract_candidates
from postprocess import postprocess
from review075 import roi_observation, rounded_prediction
from runtime import Prediction


@pytest.mark.parametrize(
    ("boxes", "scores", "expected", "raw_max"),
    [
        ([[110.0, 1.0, 120.0, 5.0]], [0.9], 1.0, 0.9),
        ([[1.0, 1.0, 4.0, 5.0], [2.0, 2.0, 5.0, 5.0]], [0.02, 0.03], 0.97, 0.03),
        ([[110.0, 1.0, 120.0, 5.0], [1.0, 1.0, 4.0, 5.0]], [0.9, 0.03], 0.97, 0.9),
    ],
)
def test_real_candidate_and_normal_path(boxes, scores, expected, raw_max):
    layout = Letterbox(100, 100, 100)
    output = {
        "boxes": torch.tensor(boxes),
        "scores": torch.tensor(scores),
        "labels": torch.ones(len(boxes), dtype=torch.int64),
    }
    candidates = extract_candidates(output, layout)
    [(label, confidence, box)] = postprocess(candidates, width=100, height=100, nms=0.35)
    assert (label, box) == (14, (0.0, 0.0, 1.0, 1.0))
    assert confidence == pytest.approx(expected)
    assert roi_observation(output, layout)[0] == pytest.approx(raw_max)


def test_rounding_matches_outward_integer_submission_geometry() -> None:
    source: Prediction = {"width": 20, "height": 20, "candidates": [(0, 0.7, (1.6, 2.3, 4.1, 5.0))]}
    assert rounded_prediction(source)["candidates"] == [(0, 0.7, (1, 2, 5, 5))]
