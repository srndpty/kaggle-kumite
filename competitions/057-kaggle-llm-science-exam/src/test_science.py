import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import experiment
import numpy as np
import pytest
import science
import sklearn
import tokenizers
import torch
import transformers
from package import launcher
from prepare import asset_record, groups, paragraphs, runtime_versions, split
from safetensors.torch import save_file
from science import (
    EXPECTED_MODEL_HASHES,
    MODEL_FILES,
    MODEL_SHA,
    Question,
    Reader,
    Recipe,
    build_index,
    check_retrieval_rows,
    contributions,
    matching_model_hashes,
    prompt_ids,
    search,
    submission,
    validate_retrieval,
    verify_frozen_weights,
)

from kumite.quality_gates import ExecutionContract


def test_map_at_three_and_invalid_scores() -> None:
    values = np.ones((5, 5))
    np.testing.assert_allclose(contributions(np.arange(5), values), [1.0, 0.5, 1 / 3, 0.0, 0.0])
    with pytest.raises(ValueError, match="option scores"):
        contributions(np.arange(5), values[:-1])
    values[0, 0] = np.nan
    with pytest.raises(ValueError, match="option scores"):
        contributions(np.arange(5), values)


def test_grouped_split_and_test_exclusion() -> None:
    stems = [" A VERY LONG IDENTICAL SCIENCE QUESTION ", "a very long identical science question"]
    stems.extend(["a very long identical science questions", "distinct test question"])
    group_ids = groups(stems)
    assert group_ids[0] == group_ids[1] == group_ids[2] != group_ids[3]
    ids = np.repeat(np.arange(100), 2)
    labels = ids % 5
    roles = split(labels, ids, np.array([0]))
    assert (roles[:2] == -2).all()
    for group in np.unique(ids):
        assert len(np.unique(roles[ids == group])) == 1
    for role in range(-1, 4):
        assert set(labels[roles == role]) == set(range(5))


def test_bm25_ties_and_empty_hits() -> None:
    index = build_index([{"text": "common ion"}, {"text": "Common ION"}, {"text": "atom"}])
    assert search(index, "ION", 2) == [0, 1]
    assert search(index, "unseen", 3) == []
    assert search(index, "ion", 0) == []


def test_corpus_skips_inline_and_section_exercises() -> None:
    xml = ElementTree.fromstring(
        "<content><para>Scientific exposition.</para>"
        "<para>Scientific exposition. "
        "<exercise><problem>Question text.</problem><solution>Correct answer.</solution></exercise>"
        "</para>"
        '<note class="visual-connection"><para>Inline exercise.</para></note>'
        '<section class="multiple-choice"><para>Review exercise.</para></section>'
        "<exercise><problem><para>Exercise and answer.</para></problem></exercise>"
        "</content>"
    )
    assert list(paragraphs(xml)) == ["Scientific exposition."]


class FakeTokenizer:
    eos_token_id = 0

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(word[0]) for word in text.split()]


def test_prompt_budget_and_rotation() -> None:
    row = Question("x", "Q " * 600, tuple(c * 70 for c in "vwxyz"), None)
    for shift in range(5):
        ids, order = prompt_ids(FakeTokenizer(), row, [[1] * 400], shift)
        assert len(ids) == 512
        assert ids[-1] == 0
        assert [chr(i) for i in ids if i in map(ord, "vwxyz")] == ["vwxyz"[i] for i in order]
        restored = np.empty(5, dtype=np.int64)
        restored[order] = np.array(order)
        np.testing.assert_array_equal(restored, np.arange(5))


def test_submission_order_and_distinct_letters(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("id,prediction\nb,A B C\na,A B C\n", encoding="utf-8")
    rows = [Question(key, "q", tuple("abcde"), None) for key in ["a", "b"]]
    pred = np.array([[5, 4, 3, 2, 1], [1, 2, 3, 4, 5]])
    out = tmp_path / "submission.csv"
    submission(out, sample, rows, pred)
    assert out.read_text(encoding="utf-8").splitlines() == ["id,prediction", "b,E D C", "a,A B C"]
    with pytest.raises(ValueError, match="IDs"):
        submission(out, sample, rows[::-1][:1] * 2, pred)
    sample.write_text("id,prediction\na,A B C\na,A B C\n", encoding="utf-8")
    with pytest.raises(ValueError, match="IDs"):
        submission(out, sample, rows, pred)


def test_kaggle_launcher_verifies_flat_mount(tmp_path: Path) -> None:
    assets = tmp_path / "input" / "asset-dataset"
    assets.mkdir(parents=True)
    manifest = assets / "science-assets.json"
    payload = b"{}"
    manifest.write_bytes(payload)
    entry = tmp_path / "launcher.py"
    source = (
        b"import sys\nfrom pathlib import Path\n"
        b"print((Path(sys.argv[2]) / 'science-assets.json').read_text())\n"
    )
    script = launcher(source, {manifest.name: hashlib.sha256(payload).hexdigest()})
    mount = (tmp_path / "input").as_posix()
    entry.write_text(script.replace('"/kaggle/input"', repr(mount)), encoding="utf-8")
    result = subprocess.run([sys.executable, str(entry)], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.strip() == "{}"
    manifest.write_bytes(b"bad")
    result = subprocess.run([sys.executable, str(entry)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Asset fingerprint differs" in result.stderr


def test_prepare_runtime_records_tokenizer_stack() -> None:
    assert runtime_versions() == {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "tokenizers": tokenizers.__version__,
        "transformers": transformers.__version__,
    }


def test_expected_model_hashes_cover_every_asset() -> None:
    assert tuple(EXPECTED_MODEL_HASHES) == MODEL_FILES
    assert EXPECTED_MODEL_HASHES["model.safetensors"] == MODEL_SHA
    changed = {**EXPECTED_MODEL_HASHES, "tokenizer.json": "0" * 64}
    with pytest.raises(ValueError, match="Model asset SHA-256 differs"):
        matching_model_hashes(changed)


def test_asset_record_is_the_prepared_model_and_corpus() -> None:
    raw = {
        "official": "zip",
        "revision": "rev",
        "model": {"config.json": "abc"},
        "corpus": {"biology-2e": {"revision": "book"}},
    }
    assert asset_record(raw) == {
        "revision": "rev",
        "model": raw["model"],
        "corpus": raw["corpus"],
    }


def test_retrieval_evidence_checks_holdout_without_rescoring() -> None:
    index = build_index([{"text": "ion channel"}, {"text": "thermal conduction"}])
    hold = [Question("1", "ion", tuple("abcde"), 0)]
    test = [
        Question("2", "missingword", tuple("abcde"), None),
        Question("3", "ion", tuple("abcde"), None),
    ]
    validate_retrieval({"holdout": [[0]], "test": [[], [0]]}, index, hold, test, Recipe(1))
    validate_retrieval({"holdout": [[]], "test": [[], []]}, index, hold, test, Recipe())
    with pytest.raises(ValueError, match="Retrieval evidence differs"):
        validate_retrieval({"holdout": [[1]], "test": [[], [0]]}, index, hold, test, Recipe(1))
    with pytest.raises(ValueError, match="Retrieval hit is invalid"):
        check_retrieval_rows([[0, 0]], rows=1, cap=2, limit=2)
    with pytest.raises(ValueError, match="Retrieval hit is invalid"):
        check_retrieval_rows([[2]], rows=1, cap=1, limit=2)
    with pytest.raises(ValueError, match="Retrieval hit is invalid"):
        check_retrieval_rows([[0, 1]], rows=1, cap=1, limit=2)
    with pytest.raises(ValueError, match="Retrieval row count differs"):
        check_retrieval_rows([], rows=1, cap=0, limit=1)


def test_p4_compares_only_against_the_baseline_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, ExecutionContract]] = []

    def capture(_store: object, parent: str, expected: ExecutionContract) -> None:
        seen.append((parent, expected))

    monkeypatch.setattr(experiment, "verify_parent_execution", capture)
    expected = ExecutionContract("ab" * 32, {"recipe": {"hits": 0, "options": False, "cycles": 1}})
    experiment.verify_comparison_baseline(None, "p4", "E01", "E00-r5", expected)  # type: ignore[arg-type]
    experiment.verify_comparison_baseline(None, "p4", "E00", "E00-r5", expected)  # type: ignore[arg-type]
    experiment.verify_comparison_baseline(None, "p6", "S01", "E00-r5", expected)  # type: ignore[arg-type]
    assert seen == [("E00-r5", expected)]


class _Embed:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight


class _Stack:
    def __init__(self, embed: _Embed) -> None:
        self.embed_tokens = embed


class _TinyModel:
    def __init__(
        self,
        shared: torch.Tensor,
        head: torch.Tensor,
        *,
        reconnect: bool,
        tie_output: bool = False,
        tie_config: bool = False,
    ) -> None:
        self.reconnect = reconnect
        self.config = SimpleNamespace(tie_word_embeddings=tie_config, decoder_start_token_id=0)
        self.shared = _Embed(shared)
        self.encoder = _Stack(self.shared if reconnect else _Embed(shared.clone()))
        self.decoder = _Stack(self.shared if reconnect else _Embed(shared.clone()))
        self.lm_head = self.shared if tie_output else _Embed(head)

    def get_input_embeddings(self) -> _Embed:
        return self.shared

    def get_output_embeddings(self) -> _Embed:
        return self.lm_head

    def set_input_embeddings(self, new: _Embed) -> None:
        if self.reconnect:
            self.shared = new
            self.encoder.embed_tokens = new
            self.decoder.embed_tokens = new

    def to(self, _device: torch.device) -> "_TinyModel":
        return self

    def eval(self) -> "_TinyModel":
        return self


def _loading(**updates: object) -> dict[str, object]:
    info: dict[str, object] = {
        "missing_keys": {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"},
        "mismatched_keys": set(),
        "unexpected_keys": set(),
        "error_msgs": [],
    }
    info.update(updates)
    return info


def _save_checkpoint(path: Path, shared: torch.Tensor, head: torch.Tensor) -> None:
    save_file({"shared.weight": shared, "lm_head.weight": head}, path / "model.safetensors")


def test_frozen_weights_reject_disconnected_and_tied_heads(tmp_path: Path) -> None:
    shared = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    head = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)
    _save_checkpoint(tmp_path, shared, head)
    connected = _TinyModel(shared, head, reconnect=True)
    verify_frozen_weights(connected, tmp_path, _loading())
    disconnected = _TinyModel(shared, head, reconnect=False)
    with pytest.raises(ValueError, match="Encoder embedding is not shared"):
        verify_frozen_weights(disconnected, tmp_path, _loading())
    tied = _TinyModel(shared, head, reconnect=True, tie_output=True)
    with pytest.raises(ValueError, match="Unexpected output weight tying"):
        verify_frozen_weights(tied, tmp_path, _loading())
    flagged = _TinyModel(shared, head, reconnect=True, tie_config=True)
    with pytest.raises(ValueError, match="Unexpected output weight tying"):
        verify_frozen_weights(flagged, tmp_path, _loading())
    with pytest.raises(ValueError, match="Missing or mismatched frozen FLAN-T5 weights"):
        verify_frozen_weights(connected, tmp_path, _loading(missing_keys={"lm_head.weight"}))
    with pytest.raises(ValueError, match="Missing or mismatched frozen FLAN-T5 weights"):
        verify_frozen_weights(connected, tmp_path, _loading(unexpected_keys={"extra.weight"}))
    _save_checkpoint(tmp_path, shared + 1, head)
    with pytest.raises(ValueError, match="Shared embedding differs from checkpoint"):
        verify_frozen_weights(connected, tmp_path, _loading())


def test_reader_rejects_embeddings_left_disconnected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    head = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)
    _save_checkpoint(tmp_path, shared, head)
    broken = _TinyModel(shared.clone(), head.clone(), reconnect=False)

    def load(*_args: object, **_kwargs: object) -> tuple[_TinyModel, dict[str, object]]:
        return broken, _loading()

    monkeypatch.setattr(science.AutoModelForSeq2SeqLM, "from_pretrained", load)
    monkeypatch.setattr(science, "tokenizer", lambda _path: _LetterTokenizer())
    with pytest.raises(ValueError, match="Encoder embedding is not shared"):
        Reader(tmp_path)


def test_reader_accepts_reconnected_distinct_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    head = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)
    _save_checkpoint(tmp_path, shared, head)
    # 原本と同様、ロード直後は encoder / decoder が shared を指していない。
    model = _TinyModel(shared.clone(), head.clone(), reconnect=False)
    model.reconnect = True

    def load(*_args: object, **kwargs: object) -> tuple[_TinyModel, dict[str, object]]:
        assert kwargs["tie_word_embeddings"] is False
        return model, _loading()

    monkeypatch.setattr(science.AutoModelForSeq2SeqLM, "from_pretrained", load)
    monkeypatch.setattr(science, "tokenizer", lambda _path: _LetterTokenizer())
    reader = Reader(tmp_path)
    assert reader.model.encoder.embed_tokens.weight is reader.model.get_input_embeddings().weight
    assert reader.model.decoder.embed_tokens.weight is reader.model.get_input_embeddings().weight
    assert (
        reader.model.get_output_embeddings().weight
        is not reader.model.get_input_embeddings().weight
    )


class _LetterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [{"A": 2, "B": 3, "C": 4, "D": 5, "E": 6}[text]]


class _CycleTokenizer:
    eos_token_id = 1

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(text[0])]

    def pad(self, batch: dict, *, return_tensors: str) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        rows = batch["input_ids"]
        width = max(len(row) for row in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = torch.tensor(row)
        return {"input_ids": ids}


class _CycleModel:
    def __init__(self) -> None:
        self.seen = 0

    def __call__(self, **kwargs: torch.Tensor) -> SimpleNamespace:
        batch = int(kwargs["decoder_input_ids"].shape[0])
        start = self.seen
        self.seen += batch
        logits = torch.zeros(batch, 1, 16)
        for i in range(batch):
            shift = start + i
            for pos in range(5):
                logits[i, 0, 10 + pos] = shift * 10 + pos
        return SimpleNamespace(logits=logits)


def test_rotation_average_restores_original_options() -> None:
    reader = Reader.__new__(Reader)
    reader.tok = _CycleTokenizer()
    reader.codes = [10, 11, 12, 13, 14]
    reader.device = torch.device("cpu")
    reader.start = 0
    reader.model = _CycleModel()
    row = Question("id", "Ask", ("red", "blue", "cyan", "dune", "echo"), None)
    values, hits = reader.infer([row], build_index([{"text": "atom"}]), Recipe(cycles=5))
    assert hits == [[]]
    assert reader.model.seen == 5
    np.testing.assert_allclose(values, np.full((1, 5), 22.0))


PINNED_MODEL = Path(
    os.environ.get("KUMITE_057_MODEL", r"D:/KaggleKumiteStorage/057-kaggle-llm-science-exam/model")
)
GOLDEN_QUESTIONS = [
    Question(
        "134",
        "What is emissivity?",
        (
            "Emissivity is a measure of how well a surface resists deformation under stress.",
            "Emissivity is a measure of how well a surface conducts heat.",
            "Emissivity is a measure of how well a surface absorbs and emits thermal radiation.",
            "Emissivity is a measure of how well a surface reflects visible light.",
            "Emissivity is a measure of how well a surface absorbs and emits sound waves.",
        ),
        None,
    ),
    Question(
        "144",
        "What is a phageome?",
        (
            "A community of viruses and their metagenomes localized in a particular environment, similar to a microbiome.",
            "A community of bacteria and their metagenomes localized in a particular environment, similar to a microbiome.",
            "A community of bacteriophages and their metagenomes localized in a particular environment, similar to a microbiome.",
            "A community of fungi and their metagenomes localized in a particular environment, similar to a microbiome.",
            "A community of archaea and their metagenomes localized in a particular environment, similar to a microbiome.",
        ),
        None,
    ),
]
GOLDEN_LOGITS = np.array(
    [
        [
            -2.1587204933166504,
            -1.4872723817825317,
            -0.29545849561691284,
            1.1550503969192505,
            -3.6463749408721924,
        ],
        [
            -1.7015581130981445,
            0.40249204635620117,
            0.2862617075443268,
            -1.809469223022461,
            -3.053586959838867,
        ],
    ]
)


@pytest.mark.skipif(
    not (PINNED_MODEL / "model.safetensors").is_file(),
    reason="pinned FLAN-T5 weights are absent",
)
def test_pinned_flan_logits_match_adopted_scores() -> None:
    reader = Reader(PINNED_MODEL)
    values, hits = reader.infer(GOLDEN_QUESTIONS, build_index([{"text": "atom"}]), Recipe())
    assert hits == [[], []]
    np.testing.assert_allclose(values, GOLDEN_LOGITS, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(np.argsort(-values, axis=1), np.argsort(-GOLDEN_LOGITS, axis=1))
