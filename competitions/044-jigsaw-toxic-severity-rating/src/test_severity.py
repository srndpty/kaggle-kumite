import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from model import SIDES, fit, load_pairs, margins, submission, validate_submission
from sklearn.linear_model import LogisticRegression
from split import assign_folds, pair_keys
from train import SLUG, agreement, notebook_source

from kumite.kaggle_notebook import write_cpu_notebook
from kumite.provenance import file_sha256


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


@pytest.mark.parametrize("trial", ["E01", "E03", "E04"])
def test_training_matrix_labels_and_weights(trial: str) -> None:
    pairs = sample_pairs()
    with patch.object(
        LogisticRegression, "fit", autospec=True, side_effect=LogisticRegression.fit
    ) as spy:
        vectorizer, model = fit(pairs, trial)
    _, matrix, targets = spy.call_args.args
    weights = spy.call_args.kwargs["sample_weight"]
    less, more = (vectorizer.transform(pairs[side]).toarray() for side in SIDES)
    np.testing.assert_array_equal(targets, [0] * 4 + [1] * 4)
    if trial == "E01":
        np.testing.assert_allclose(matrix.toarray(), np.vstack([less - more, more - less]))
        assert not model.fit_intercept
        assert weights is None
    else:
        np.testing.assert_allclose(matrix.toarray(), np.vstack([less, more]))
        expected = {
            "E03": np.array([0.5, 1, 0.5, 1, 0.5, 1, 0.5, 1]) * (4 / 3),
            "E04": np.array([1, 0.5, 1, 1, 0.5, 1, 1, 1]) * (8 / 7),
        }
        np.testing.assert_allclose(weights, expected[trial])


@pytest.mark.parametrize("trial", ["E00", "E01"])
def test_generated_notebook_matches_local_and_rejects_changed_input(
    tmp_path: Path, trial: str
) -> None:
    input_root = tmp_path / "input"
    root = input_root / SLUG
    root.mkdir(parents=True)
    pairs = root / "validation_data.csv"
    sample_pairs().to_csv(pairs, index=False)
    pd.DataFrame({"comment_id": ["02", "07"], "text": ["kind day", "rough day"]}).to_csv(
        root / "comments_to_score.csv", index=False
    )
    pd.DataFrame({"comment_id": ["07", "02"], "score": [0, 0]}).to_csv(
        root / "sample_submission.csv", index=False
    )
    output = tmp_path / "submission.csv"
    code = notebook_source(trial, file_sha256(pairs), input_root=input_root, output=output)
    write_cpu_notebook(tmp_path, code, kernel_id="test/severity", title="Test", competition=SLUG)
    notebook = json.loads((tmp_path / "submit.ipynb").read_text(encoding="utf-8"))
    cell = compile("".join(notebook["cells"][0]["source"]), "submit.ipynb", "exec")
    exec(cell, {})
    expected = submission(root, fit(load_pairs(pairs), trial))
    assert output.read_bytes() == expected.to_csv(index=False).encode()
    output.unlink()
    pairs.write_bytes(pairs.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Unexpected training data"):
        exec(cell, {})
    assert not output.exists()


@pytest.mark.parametrize("column", ["worker", *SIDES])
def test_rejects_blank_pair_fields(tmp_path: Path, column: str) -> None:
    path = tmp_path / "validation_data.csv"
    sample_pairs().assign(**{column: " \t"}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="空の"):
        load_pairs(path)


def test_unknown_trial_is_rejected() -> None:
    with pytest.raises(ValueError, match="未知の trial"):
        fit(sample_pairs(), "E99")


def test_submission_validation() -> None:
    sample = pd.DataFrame({"comment_id": ["7", "2"], "score": [-7.0, 122.0]})
    validate_submission(sample, sample)
    with pytest.raises(ValueError):
        validate_submission(sample.iloc[::-1].reset_index(drop=True), sample)
    with pytest.raises(ValueError):
        validate_submission(sample.assign(score=[0.5, np.inf]), sample)
