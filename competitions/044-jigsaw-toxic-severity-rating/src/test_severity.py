import numpy as np
import pandas as pd
import pytest
from model import SIDES, fit, margins, validate_submission
from split import assign_folds, pair_keys
from train import agreement


def sample_pairs() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("w1", " ｎｉｃｅ day", "rough day"),
            ("w2", "rough day", "NICE  DAY"),
            ("w1", "kind mood", "rough mood"),
            ("w3", "kind energy", "rough energy"),
        ],
        columns=["worker", *SIDES],
    )


def test_cross_comment_and_reversed_pair_grouping() -> None:
    keys = pair_keys(sample_pairs())
    folds, groups = assign_folds(keys)
    assert folds[0] == folds[1] and groups[0] == groups[1]
    assert len(set(folds)) == 3
    for i in range(3):
        assert set(keys[folds == i].to_numpy().ravel()).isdisjoint(
            keys[folds != i].to_numpy().ravel()
        )


def test_pair_model_inverts_margin_and_keeps_validation_vocabulary_out() -> None:
    pairs = sample_pairs()
    model = fit(pairs.iloc[2:], "E01")
    valid = pairs.iloc[:2]
    vocabulary = model[0].get_feature_names_out()
    assert "word__day" not in vocabulary
    reversed_pairs = valid.rename(columns=dict(zip(SIDES, reversed(SIDES), strict=True)))
    score = margins(model, valid)
    assert score[0] != 0
    np.testing.assert_allclose(score, -margins(model, reversed_pairs))


def test_agreement_uses_strict_order() -> None:
    assert agreement(np.ones(4), np.array([0.5, -2.0, 0.0, 0.1])) == 0.5


def test_submission_validation() -> None:
    sample = pd.DataFrame({"comment_id": ["7", "2"], "score": [-7.0, 122.0]})
    validate_submission(sample, sample)
    with pytest.raises(ValueError):
        validate_submission(sample.iloc[::-1].reset_index(drop=True), sample)
    with pytest.raises(ValueError):
        validate_submission(sample.assign(score=[0.5, np.inf]), sample)
