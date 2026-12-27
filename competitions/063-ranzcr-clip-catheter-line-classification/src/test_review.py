"""P8 レビュー後の学習入口・公式提出の対照。"""

import json

import numpy as np
import pytest
import torch
from design import positive_weights
from experiment import expected_inputs, fit, trace_inputs
from official import RECORD, verify


def test_fixed_split_at_fit_boundary() -> None:
    folds = np.repeat(np.arange(3), 4)
    y = np.tile(np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0], dtype=np.float32)[:, None], (1, 11))
    k = 0
    train = np.flatnonzero(folds != k)
    expected = expected_inputs(y, folds, True)[k]
    weight = positive_weights(y, folds, k)
    labels = y[train]
    assert trace_inputs(k, train, labels, weight) == expected
    changed = y.copy()
    changed[folds == k] = 1 - y[folds == k]
    assert expected_inputs(changed, folds, True)[k] == expected
    np.testing.assert_array_equal(positive_weights(changed, folds, k), weight)
    assert trace_inputs(k, train, changed[train], weight) == expected
    contaminated = labels.copy()
    contaminated[0] = y[0]
    for rows, targets, w in [
        (train, labels[::-1], weight),
        (train, contaminated, weight),
        (train, y[: len(train)], weight),
        (train[::-1], labels, weight),
        (train, labels, weight + 1),
        (train, labels, None),
    ]:
        with pytest.raises(ValueError, match="学習入力"):
            fit(
                torch.nn.Identity(),
                np.empty(0),
                rows,
                targets,
                w,
                {},
                None,
                fold=k,
                expected=expected,
            )


def test_official_record() -> None:
    verify(json.loads(RECORD.read_text()))
    for key in ("selection_sha256", "public_sha256", "export"):
        record = json.loads(RECORD.read_text())
        record[key] = "cpu"
        with pytest.raises(ValueError):
            verify(record)
    for section in ("kernel", "submission"):
        for key in json.loads(RECORD.read_text())[section]:
            record = json.loads(RECORD.read_text())
            record[section][key] = "cpu"
            with pytest.raises(ValueError):
                verify(record)
