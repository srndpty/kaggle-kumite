from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from corpus import Essay, counts, essay_group, macro_f1, pairs, splits
from deploy import notebook_source, validate_csv
from run import saved_predictions
from sequence import DIM, N_TAGS, TOKEN, decode, infer_spans, tags_for, word_features


def test_words_and_bio_boundaries() -> None:
    text = " A\tB\u00a0C\r\n\r\nD "
    assert [m.group() for m in TOKEN.finditer(text)] == text.split()
    features = list(word_features(text, "E03"))
    assert "paragraph:end" in features[2] and "paragraph:start" in features[3]
    np.testing.assert_array_equal(tags_for(4, [(0, 0, 2), (0, 2, 4)]), [1, 2, 1, 2])
    with pytest.raises(ValueError, match="重複"):
        tags_for(4, [(0, 0, 2), (1, 1, 3)])


def test_viterbi_and_ties() -> None:
    scores = np.full((3, N_TAGS), -4.0)
    scores[0, [0, 1, 2]] = [2, 1.5, 3]
    scores[1, 2] = 3
    scores[2, 1] = 3
    assert decode(scores, constrained=False) == [(0, 0, 2), (0, 2, 3)]
    assert decode(scores, constrained=True) == [(0, 0, 2), (0, 2, 3)]
    assert decode(scores[:1], constrained=True) == []
    assert decode(np.zeros((2, N_TAGS)), constrained=True) == []
    assert decode(np.empty((0, N_TAGS)), constrained=True) == []


def test_duplicate_groups_do_not_cross_folds() -> None:
    texts = ["Ａ　B", "a b", "c", "d", "e", "f", "g"]
    essays = [
        Essay(str(i), text, essay_group(text), [(0, 0, 1)], np.zeros(2))
        for i, text in enumerate(texts)
    ]
    folds = splits(essays)
    assert folds[0] == folds[1]
    assert set(folds) == {0, 1, 2}


def test_metric_boundary_competition_and_empty() -> None:
    truth = [(0, 0, 2), (0, 2, 4)]
    pred = [(0, 0, 4)]
    assert pairs(truth, pred) == {(0, 0)}
    assert pairs(truth, [(0, 0, 5)]) == set()
    assert pairs(truth, [(1, 0, 2)]) == set()
    assert macro_f1(counts(truth, pred)) == pytest.approx((2 / 3) / 7)
    assert not counts([], []).any()


def test_oof_missing_and_submission(tmp_path: Path) -> None:
    essays = [Essay("a", "a b", "g", [], np.zeros(2))]
    oof = tmp_path / "oof.json"
    oof.write_text('{"a":[]}', encoding="utf-8")
    assert saved_predictions(oof, essays) == [[]]
    oof.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="ID"):
        saved_predictions(oof, essays)
    (tmp_path / "a.txt").write_text("a b", encoding="utf-8")
    header = "id,class,predictionstring\n"
    validate_csv(header, tmp_path)
    validate_csv(header + "a,Claim,0 1\n", tmp_path)
    with pytest.raises(ValueError):
        validate_csv(header + "a,Claim,0 2\n", tmp_path)


def test_notebook_runs_offline_and_checks_model_hash(tmp_path: Path) -> None:
    data = tmp_path / "test"
    data.mkdir()
    (data / "a.txt").write_text("one two", encoding="utf-8")
    model = tmp_path / "model.npz"
    intercept = np.zeros(N_TAGS)
    intercept[1] = 1
    np.savez_compressed(model, coef=np.zeros((N_TAGS, DIM)), intercept=intercept)
    script = notebook_source("E00", sha256(model.read_bytes()).hexdigest())
    namespace: dict[str, object] = {"__name__": "test_notebook"}
    exec(compile(script, "submission.ipynb", "exec"), namespace)
    generate = namespace["generate"]
    assert callable(generate)
    output = tmp_path / "submission.csv"
    generate(data, model, output)
    assert output.read_text(encoding="utf-8").splitlines() == [
        "id,class,predictionstring",
        "a,Claim,0",
        "a,Claim,1",
    ]
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="指紋"):
        generate(data, model, output)


def test_singleton_filter_keeps_best_or_earlier() -> None:
    from sequence import CLASSES

    lead = CLASSES.index("Lead")
    scores = np.zeros((5, N_TAGS))
    scores[[0, 2, 4], 2 * lead + 1] = [1, 2, 2]
    assert infer_spans(scores, "E00") == [(lead, 0, 1), (lead, 2, 3), (lead, 4, 5)]
    assert infer_spans(scores, "E04") == [(lead, 2, 3)]
