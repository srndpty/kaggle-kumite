import pytest
from evaluation import Detection, Frame, PreviousFrame, detection_counts, f2_score

BOX = (1.0, 1.0, 10.0, 10.0)
DETECTION = Detection(BOX, 0.8)


def test_micro_f2_counts_negative_frames_and_duplicate_detections() -> None:
    truth = {"positive": [BOX, (50.0, 50.0, 10.0, 10.0)], "empty": []}
    rows = [("positive", [DETECTION, DETECTION]), ("empty", [DETECTION])]
    counts = detection_counts(truth, rows, {key: (100, 100) for key in truth})
    assert counts == ((1, 2, 1),) * 11
    assert f2_score(counts) == pytest.approx(5 / 11)


@pytest.mark.parametrize(
    "rows",
    [[], [("wrong", [])], [("frame", []), ("frame", [])]],
)
def test_rejects_mismatched_frame_ids(rows: list[tuple[str, list[Detection]]]) -> None:
    with pytest.raises(ValueError, match="frame ID"):
        detection_counts({"frame": []}, rows, {"frame": (100, 100)})


def test_rejects_invalid_boxes_before_matching() -> None:
    with pytest.raises(ValueError, match="bounding box"):
        detection_counts(
            {"frame": []},
            [("frame", [Detection((1.0, 1.0, float("nan"), 3.0), 0.5)])],
            {"frame": (100, 100)},
        )


@pytest.mark.parametrize("next_frame", [Frame(0, 2, 2), Frame(0, 3, 1), Frame(1, 2, 1)])
def test_carry_resets_at_sequence_video_and_gap(next_frame: Frame) -> None:
    carry = PreviousFrame()
    carry.update(Frame(0, 1, 1), [DETECTION])
    assert carry.update(next_frame, []) == ()


def test_carry_is_causal_and_does_not_propagate() -> None:
    carry = PreviousFrame()
    assert carry.update(Frame(0, 1, 1), []) == ()
    assert carry.update(Frame(0, 2, 1), [DETECTION]) == (DETECTION,)
    with pytest.raises(ValueError, match="order"):
        carry.update(Frame(0, 1, 1), [])
    assert carry.update(Frame(0, 3, 1), []) == (DETECTION,)
    assert carry.update(Frame(0, 4, 1), []) == ()


def test_matching_uses_confidence_order_and_inclusive_iou() -> None:
    truth = {"f": [(0.0, 0.0, 10.0, 10.0), (6.0, 0.0, 10.0, 10.0)]}
    flexible = (2.0, 0.0, 12.0, 10.0)
    exact = truth["f"][0]
    sizes = {"f": (20, 20)}
    assert detection_counts(
        truth, [("f", [Detection(exact, 0.2), Detection(flexible, 0.9)])], sizes
    )[4] == (1, 1, 1)
    assert detection_counts(
        truth, [("f", [Detection(flexible, 0.2), Detection(exact, 0.9)])], sizes
    )[4] == (2, 0, 0)
    boundary = [(0.0, 0.0, 4.0, 2.0)]
    half = Detection((0.0, 0.0, 2.0, 2.0), 0.5)
    counts = detection_counts({"f": boundary}, [("f", [half])], sizes)
    assert counts[4:6] == ((1, 0, 0), (0, 1, 1))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_confidence_with_off_image_ground_truth(value: float) -> None:
    truth = {"f": [(0.0, 0.0, 11.0, 10.0)]}
    box = (0.0, 0.0, 10.0, 10.0)
    sizes = {"f": (10, 10)}
    assert detection_counts(truth, [("f", [Detection(box, 0.5)])], sizes)[4] == (1, 0, 0)
    with pytest.raises(ValueError, match="confidence"):
        detection_counts(truth, [("f", [Detection(box, value)])], sizes)
