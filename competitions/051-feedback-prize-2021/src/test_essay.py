import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from corpus import Essay, counts, essay_group, macro_f1, pairs, read_corpus, splits
from deploy import notebook_source, validate_csv
from review_audit import reference_counts
from run import require_training_contract, saved_predictions, training_contract
from sequence import DIM, N_TAGS, TOKEN, decode, decode_tags, infer_spans, tags_for, word_features

from kumite.experiments import ExperimentRecord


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
    sample = tmp_path / "sample_submission.csv"
    sample.write_text("id,class,predictionstring\na,,\n", encoding="utf-8")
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
    sample.write_text("id,class,predictionstring\na,,\nb,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ID"):
        generate(data, model, output)
    sample.write_text("id,class,predictionstring\na,,\n", encoding="utf-8")
    assert json.loads(output.with_name("runtime.json").read_bytes())["essays"] == 1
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


@pytest.mark.parametrize(
    ("truth", "prediction"),
    [
        ([(0, 0, 4)], [(0, 0, 2)]),
        ([(0, 0, 4)], [(0, 0, 1)]),
        ([(0, 0, 2), (0, 2, 4)], [(0, 0, 4)]),
        ([(0, 0, 4)], [(0, 0, 2), (0, 2, 4)]),
        ([(0, 0, 2), (0, 2, 4)], [(0, 0, 1), (0, 1, 3), (0, 3, 4)]),
        ([(0, 0, 4), (0, 1, 5)], [(0, 0, 3), (0, 2, 5)]),
        ([(0, 0, 4)], [(1, 0, 4)]),
        ([], []),
    ],
)
def test_reference_scorer(truth, prediction) -> None:
    np.testing.assert_array_equal(counts(truth, prediction), reference_counts(truth, prediction))


def test_viterbi_matches_exhaustive_legal_search() -> None:
    paths = [
        path
        for path in product(range(N_TAGS), repeat=3)
        if all(
            tag == 0 or tag % 2 or (i > 0 and path[i - 1] in (tag - 1, tag))
            for i, tag in enumerate(path)
        )
    ]
    for seed in range(6):
        scores = np.random.default_rng(seed).integers(-3, 4, size=(3, N_TAGS)).astype(float)
        selected = tuple(decode_tags(scores, constrained=True))
        assert selected in paths
        assert sum(scores[i, tag] for i, tag in enumerate(selected)) == max(
            sum(scores[i, tag] for i, tag in enumerate(path)) for path in paths
        )


def test_e04_uses_decoded_i_at_span_start() -> None:
    from sequence import CLASSES

    lead = CLASSES.index("Lead")
    start = 2 * lead + 1
    scores = np.zeros((3, N_TAGS))
    scores[0, start : start + 2] = [-3, 4]
    scores[2, start : start + 2] = [1, -2]
    assert infer_spans(scores, "E04") == [(lead, 0, 1)]


@pytest.mark.parametrize(
    "row",
    [
        "0 1,Unknown",
        "0 x,Claim",
        "4,Claim",
        "0 2,Claim",
        ",Claim",
    ],
)
def test_invalid_annotation_cannot_be_silently_excluded(tmp_path: Path, row: str) -> None:
    (tmp_path / "train").mkdir()
    (tmp_path / "train/a.txt").write_text("one two", encoding="utf-8")
    (tmp_path / "train.csv").write_text(
        f"id,discourse_start,discourse_end,predictionstring,discourse_type\na,0,3,{row}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="a: 不正な注釈"):
        read_corpus(tmp_path)


def test_export_contract_rejects_environment_change() -> None:
    expected = training_contract("corpus", np.array([0, 1, 2]))
    record = ExperimentRecord(
        competition_id="051",
        run_id="toy",
        metric="F1",
        greater_is_better=True,
        data_version="toy",
        data_hash="toy",
        split_version="toy",
        split_hash="toy",
        seed=42,
        hypothesis="",
        changed_one_thing="",
        model="",
        fold_scores=[0.0],
        oof_score=0.0,
        code_version="toy",
        params={"training_contract": expected},
    )
    require_training_contract(record, expected)
    with pytest.raises(ValueError, match="学習契約"):
        require_training_contract(record, {**expected, "numpy": "changed"})


def test_scorer_tie_order_changes_matching_count() -> None:
    truth = [(0, 0, 2), (0, 2, 4)]
    predicted = [(0, 1, 3), (0, 3, 5)]
    np.testing.assert_array_equal(reference_counts(truth, predicted)[0], [2, 0, 0])
    np.testing.assert_array_equal(reference_counts(truth[::-1], predicted)[0], [1, 1, 1])
