import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from data import load_training_table, table_sha256, verify_training_files
from export import notebook_code, read_submission, validate_submission
from features import (
    NLL_FILES,
    cached_nll,
    char_matrices,
    distilgpt2_nll,
    load_pinned_model,
    masked_mean_nll,
    surface_matrix,
    token_nll,
    verify_model_dir,
)
from model import check_probabilities, fit_probabilities, fold_matrices, roc_auc, write_submission
from reproduce import normalize_essay
from split import prompt_splits, random_splits

COMP_DIR = Path(__file__).resolve().parents[1]


def _write_inputs(root, essays: pd.DataFrame, corpus: pd.DataFrame) -> tuple:
    data = root / "data"
    data.mkdir(parents=True)
    prompts = pd.DataFrame(
        {
            "prompt_id": [0, 1],
            "prompt_name": ["Car-free cities", "Does the electoral college work?"],
            "instructions": ["a", "b"],
            "source_text": ["a", "b"],
        }
    )
    prompts.to_csv(data / "train_prompts.csv", index=False)
    essays.to_csv(data / "train_essays.csv", index=False)
    corpus.to_csv(data / "daigt-v2-official-prompts.csv", index=False)
    return (
        data / "train_essays.csv",
        data / "train_prompts.csv",
        data / "daigt-v2-official-prompts.csv",
    )


def test_table_keeps_official_prompts_and_drops_conflicts(tmp_path) -> None:
    essays = pd.DataFrame(
        {
            "id": ["a", "b"],
            "prompt_id": [0, 1],
            "text": ["student cars", "student votes"],
            "generated": [0, 0],
        }
    )
    corpus = pd.DataFrame(
        {
            "text": [
                "student cars",
                "student votes",
                "model cars",
                "model cars",
                "other topic",
                "same label",
                "same label",
            ],
            "label": [0, 0, 1, 0, 1, 1, 1],
            "prompt_name": [
                "Car-free cities",
                "Does the electoral college work?",
                "Car-free cities",
                "Car-free cities",
                "Phones and driving",
                "Car-free cities",
                "Car-free cities",
            ],
        }
    )
    paths = _write_inputs(tmp_path, essays, corpus)
    table = load_training_table(*paths)
    assert set(table["text"]) == {"student cars", "student votes", "same label"}
    assert table_sha256(table) == table_sha256(table.copy())
    assert list(table["prompt_id"]) == sorted(table["prompt_id"])


def test_table_rejects_missing_official_text(tmp_path) -> None:
    essays = pd.DataFrame(
        {"id": ["a"], "prompt_id": [0], "text": ["missing essay"], "generated": [0]}
    )
    corpus = pd.DataFrame({"text": ["other"], "label": [0], "prompt_name": ["Car-free cities"]})
    paths = _write_inputs(tmp_path, essays, corpus)
    with pytest.raises(ValueError, match="すべて含まれていません"):
        load_training_table(*paths)


def test_table_rejects_official_label_or_prompt_that_differs_from_corpus(tmp_path) -> None:
    essays = pd.DataFrame(
        {"id": ["a"], "prompt_id": [0], "text": ["student cars"], "generated": [1]}
    )
    corpus = pd.DataFrame(
        {"text": ["student cars"], "label": [0], "prompt_name": ["Car-free cities"]}
    )
    paths = _write_inputs(tmp_path / "label", essays, corpus)
    with pytest.raises(ValueError, match="generated が食い違う"):
        load_training_table(*paths)
    moved = corpus.assign(prompt_name=["Does the electoral college work?"], label=[1])
    paths = _write_inputs(tmp_path / "prompt", essays, moved)
    with pytest.raises(ValueError, match="prompt_id が食い違う"):
        load_training_table(*paths)


def test_table_rejects_one_text_under_two_prompts(tmp_path) -> None:
    essays = pd.DataFrame({"id": ["a"], "prompt_id": [0], "text": ["essay"], "generated": [0]})
    corpus = pd.DataFrame(
        {
            "text": ["essay", "essay"],
            "label": [0, 0],
            "prompt_name": ["Car-free cities", "Does the electoral college work?"],
        }
    )
    paths = _write_inputs(tmp_path, essays, corpus)
    with pytest.raises(ValueError, match="複数の課題"):
        load_training_table(*paths)


def test_training_files_must_match_manifest(tmp_path) -> None:
    (tmp_path / "external").mkdir()
    names = ("train_essays.csv", "train_prompts.csv", "external/daigt-v2-official-prompts.csv")
    for name in names:
        (tmp_path / name).write_text(name, encoding="utf-8")
    files = {name: {"sha256": hashlib.sha256(name.encode()).hexdigest()} for name in names}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
    verify_training_files(tmp_path, manifest)
    (tmp_path / "train_essays.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match=r"train_essays\.csv"):
        verify_training_files(tmp_path, manifest)


def test_table_hash_does_not_depend_on_line_separator() -> None:
    frame = pd.DataFrame({"id": ["a"], "prompt_id": [0], "generated": [1], "text": ["x"]})
    payload = "id,prompt_id,generated,text\na,0,1,x\n"
    assert table_sha256(frame) == hashlib.sha256(payload.encode()).hexdigest()


def test_prompt_split_holds_out_one_prompt() -> None:
    prompts = np.array([0] * 12 + [1] * 10)
    splits = prompt_splits(prompts)
    assert len(splits) == 2
    seen = set()
    for train, valid in splits:
        assert set(prompts[train]).isdisjoint(prompts[valid])
        seen.add(int(prompts[valid][0]))
    assert seen == {0, 1}


def test_random_split_mixes_prompts() -> None:
    labels = np.array([0, 1] * 40)
    prompts = np.array([0] * 40 + [1] * 40)
    splits = random_splits(labels, 56)
    assert len(splits) == 2
    covered = np.concatenate([valid for _, valid in splits])
    assert sorted(covered.tolist()) == list(range(80))
    for _, valid in splits:
        assert set(np.unique(prompts[valid]).tolist()) == {0, 1}
        assert set(np.unique(labels[valid]).tolist()) == {0, 1}


def test_surface_stats_match_a_short_sentence() -> None:
    stats = surface_matrix(["ab. cd!"])
    assert stats.shape == (1, 4)
    assert stats[0, 0] == 7
    assert stats[0, 1] == 0
    assert stats[0, 2] == 1
    assert stats[0, 3] == pytest.approx(2 / 7)


def test_masked_mean_nll_ignores_padding() -> None:
    logits = np.zeros((1, 3, 2))
    logits[0, 0, 1] = 10
    token_ids = np.array([[0, 1, 0]])
    mask = np.array([[1, 1, 0]])
    score = masked_mean_nll(logits, token_ids, mask)
    expected = -(10 - np.log(np.exp(10) + 1))
    assert score.shape == (1,)
    assert score[0] == pytest.approx(expected)


CONTRACT = {"schema_version": 2, "generator_sha256": "g"}


def test_cached_nll_reuses_only_the_same_texts_and_contract(tmp_path) -> None:
    calls = {"n": 0}

    def compute(texts: list[str]) -> np.ndarray:
        calls["n"] += 1
        return np.arange(len(texts), dtype=np.float64)

    first, meta = cached_nll(["a", "b"], tmp_path, compute, CONTRACT)
    second, again = cached_nll(["a", "b"], tmp_path, compute, CONTRACT)
    np.testing.assert_array_equal(first, second)
    assert (meta["cache_hit"], again["cache_hit"]) == (False, True)
    assert again["values_sha256"] == meta["values_sha256"]
    cached_nll(["b", "a"], tmp_path, compute, CONTRACT)
    cached_nll(["b", "a"], tmp_path, compute, {**CONTRACT, "generator_sha256": "changed"})
    assert calls["n"] == 3


def test_cached_nll_rejects_tampered_or_negative_values(tmp_path) -> None:
    def compute(texts: list[str]) -> np.ndarray:
        return np.arange(1, len(texts) + 1, dtype=np.float64)

    cached_nll(["a", "b"], tmp_path, compute, CONTRACT)
    np.save(tmp_path / "nll.npy", np.zeros(2))
    with pytest.raises(ValueError, match="記録と一致しません"):
        cached_nll(["a", "b"], tmp_path, compute, CONTRACT)
    with pytest.raises(ValueError, match="非負"):
        cached_nll(["c"], tmp_path / "neg", lambda texts: -np.ones(len(texts)), CONTRACT)


def _tiny_lm():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(vocab_size=11, n_positions=16, n_embd=8, n_layer=1, n_head=2)
    return GPT2LMHeadModel(config).eval()


def _encode_digits(batch: list[str]):
    import torch

    rows = [[int(token) for token in text.split()] for text in batch]
    width = max(len(row) for row in rows)
    ids = torch.tensor([row + [0] * (width - len(row)) for row in rows])
    mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
    return ids, mask


def test_token_nll_matches_torch_cross_entropy_and_ignores_batching() -> None:
    import torch
    import torch.nn.functional as functional

    model = _tiny_lm()
    texts = ["1 2 3 4 5 6 7", "9 3", "4 4 8 1 10"]
    batched = token_nll(texts, _encode_digits, model, batch_size=3)
    single = token_nll(texts, _encode_digits, model, batch_size=1)
    with torch.no_grad():
        expected = [
            float(functional.cross_entropy(model(ids).logits[0, :-1], ids[0, 1:]))
            for ids in (_encode_digits([text])[0] for text in texts)
        ]
    np.testing.assert_allclose(batched, expected, rtol=1e-5)
    np.testing.assert_allclose(batched, single, rtol=1e-5)


@pytest.mark.skipif(
    not (COMP_DIR / "data" / "distilgpt2" / "model.safetensors").is_file(),
    reason="固定した distilgpt2 の重みが data/distilgpt2 に無い",
)
def test_distilgpt2_nll_matches_the_library_loss_on_pinned_weights(tmp_path) -> None:
    import torch

    model_dir = COMP_DIR / "data" / "distilgpt2"
    texts = ["Cars are bad for cities.", "The electoral college " * 120]
    scores = distilgpt2_nll(texts, model_dir)
    tokenizer, model = load_pinned_model(model_dir, tmp_path)
    with torch.no_grad():
        expected = []
        for text in texts:
            ids = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")["input_ids"]
            expected.append(float(model(input_ids=ids, labels=ids).loss))
    assert len(tokenizer(texts[1])["input_ids"]) > 256
    # バッチ内のパディングと float32 の計算順で 1e-5 未満ずれる。
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-5)


def test_auc_and_probability_checks() -> None:
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1
    with pytest.raises(ValueError, match="両方のクラス"):
        roc_auc(np.zeros(4), np.linspace(0, 1, 4))
    with pytest.raises(ValueError, match="0 以上 1 以下"):
        check_probabilities(np.array([0.2, 1.1]), 2)


def test_validation_labels_do_not_change_predictions() -> None:
    texts = [f"human essay about cars number {i}" for i in range(8)]
    texts += [f"generated essay about votes number {i} !!!" for i in range(8)]
    labels = np.array([0] * 8 + [1] * 8)
    train_idx, valid_idx = np.arange(12), np.arange(12, 16)
    x_train, x_valid = fold_matrices(texts, train_idx, valid_idx, "char", None, min_df=1)
    before = fit_probabilities(x_train, labels[train_idx], x_valid)
    labels[valid_idx] = 1 - labels[valid_idx]
    x_train, x_valid = fold_matrices(texts, train_idx, valid_idx, "char", None, min_df=1)
    after = fit_probabilities(x_train, labels[train_idx], x_valid)
    np.testing.assert_array_equal(before, after)


def test_char_matrices_fit_only_training_text() -> None:
    train = ["alpha beta", "alpha beta beta"]
    valid = ["zzzz unique"]
    _, valid_matrix, vectorizer = char_matrices(train, valid, min_df=1)
    assert "zzz" not in vectorizer.vocabulary_
    assert valid_matrix.shape[0] == 1


def test_submission_matches_test_ids(tmp_path) -> None:
    essays = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "prompt_id": [0, 0, 1, 1],
            "text": [
                "cars student text",
                "cars model text !!!",
                "votes student",
                "votes model !!!",
            ],
            "generated": [0, 1, 0, 1],
        }
    )
    corpus = essays.rename(columns={"generated": "label"}).assign(
        prompt_name=lambda frame: frame["prompt_id"].map(
            {0: "Car-free cities", 1: "Does the electoral college work?"}
        )
    )
    data = tmp_path / "comp"
    paths = _write_inputs(data, essays, corpus)
    test = pd.DataFrame(
        {"id": ["t2", "t1"], "prompt_id": [2, 3], "text": ["cars model !!!", "votes student"]}
    )
    test.to_csv(paths[0].parent / "test_essays.csv", index=False)
    table_hash = table_sha256(load_training_table(*paths))
    output = tmp_path / "export"
    frame, model = write_submission(
        paths[0].parent,
        paths[2],
        "surface",
        output / "submission.csv",
        tmp_path / "cache",
        tmp_path / "unused-model",
        table_hash,
    )
    assert list(frame["id"]) == ["t2", "t1"]
    check_probabilities(frame["generated"].to_numpy(), 2)
    joblib.dump(model, output / "model.joblib")
    test_path = paths[0].parent / "test_essays.csv"
    validate_submission(output, test_path, tmp_path / "cache", tmp_path / "unused-model")
    frame.iloc[::-1].to_csv(output / "submission.csv", index=False)
    with pytest.raises(ValueError, match="順序まで一致しません"):
        validate_submission(output, test_path, tmp_path / "cache", tmp_path / "unused-model")
    frame.assign(generated=0.5).to_csv(output / "submission.csv", index=False)
    with pytest.raises(ValueError, match="予測し直した値と一致しません"):
        validate_submission(output, test_path, tmp_path / "cache", tmp_path / "unused-model")
    with pytest.raises(ValueError, match="CV のデータ"):
        write_submission(
            paths[0].parent,
            paths[2],
            "surface",
            tmp_path / "other.csv",
            tmp_path / "cache",
            tmp_path / "unused-model",
            "0" * 64,
        )


def test_submission_csv_round_trips_exactly(tmp_path) -> None:
    # validate_submission は保存した CSV と再予測を完全一致で比べるので、書いて読み戻しても値が変わらないこと。
    rng = np.random.default_rng(56)
    values = np.concatenate([rng.random(100_000), 10.0 ** rng.uniform(-12, 0, 100_000)])
    frame = pd.DataFrame({"id": np.arange(len(values)).astype(str), "generated": values})
    frame.to_csv(tmp_path / "submission.csv", index=False)
    restored = read_submission(tmp_path / "submission.csv")["generated"].to_numpy(dtype=np.float64)
    assert np.array_equal(restored, values)


def test_model_dir_must_match_pinned_files(tmp_path) -> None:
    for name in NLL_FILES:
        (tmp_path / name).write_bytes(b"not the pinned bytes")
    with pytest.raises(ValueError, match="固定 revision と違います"):
        verify_model_dir(tmp_path)
    with pytest.raises(ValueError, match="ファイルがありません"):
        verify_model_dir(tmp_path / "missing")


def test_notebook_code_compiles() -> None:
    code = notebook_code("char", "a" * 64)
    compile(code, "submit.ipynb", "exec")
    assert "write_submission" in code
    assert "'a" + "a" * 63 + "'" in code
    assert "from data " not in code


def test_normalize_essay_drops_non_letters() -> None:
    assert normalize_essay("Don't  use cars, 2024!") == "don t use cars"
