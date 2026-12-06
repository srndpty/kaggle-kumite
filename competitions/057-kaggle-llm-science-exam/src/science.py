"""固定コーパス検索と凍結モデルの選択肢スコアリング。"""

import csv
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LETTERS = "ABCDE"
MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
)
MODEL_SHA = "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8"
EXPECTED_MODEL_HASHES = {
    "config.json": "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
    "tokenizer.json": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    "tokenizer_config.json": "4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d",
    "special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "model.safetensors": MODEL_SHA,
}
REVISION = "1b3fc5a41feda76106352ffa24e8daced1d7c944"
PROMPT_VERSION = "t5-choice-v1"
MAX_INPUT = 512


@dataclass(frozen=True)
class Question:
    id: str
    prompt: str
    options: tuple[str, ...]
    answer: int | None


@dataclass(frozen=True)
class Recipe:
    hits: int = 0
    options: bool = False
    cycles: int = 1


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def questions(path: Path, *, labelled: bool) -> list[Question]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        expected = {"id", "prompt", *LETTERS} | ({"answer"} if labelled else set())
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(expected)
            or set(reader.fieldnames) != expected
        ):
            raise ValueError("Unexpected question columns")
        result = []
        for row in reader:
            raw = [row["id"], row["prompt"], *(row[c] for c in LETTERS)]
            if None in row or any(not isinstance(v, str) or not v.strip() for v in raw):
                raise ValueError("Incomplete question")
            answer = None
            if labelled:
                value = row["answer"]
                if value not in list(LETTERS):
                    raise ValueError("Invalid answer")
                answer = LETTERS.index(value)
            result.append(Question(raw[0], raw[1], tuple(raw[2:]), answer))
    if not result or len(result) != len({q.id for q in result}):
        raise ValueError("Empty file or repeated question ID")
    return result


def ranks(y: np.ndarray, values: np.ndarray) -> np.ndarray:
    if values.shape != (len(y), 5) or not np.isfinite(values).all():
        raise ValueError("Invalid option scores")
    if y.shape != (len(y),) or y.dtype.kind not in "iu" or ((y < 0) | (y >= 5)).any():
        raise ValueError("Invalid answer positions")
    order = np.argsort(-values, axis=1, kind="stable")
    return np.argmax(order == y[:, None], axis=1) + 1


def contributions(y: np.ndarray, values: np.ndarray) -> np.ndarray:
    rank = ranks(y, values)
    return np.where(rank <= 3, 1.0 / rank, 0.0)


def score(y: np.ndarray, values: np.ndarray) -> float:
    return float(contributions(y, values).mean())


def prediction_rows(ids: list[str], scores: np.ndarray) -> list[tuple[str, str]]:
    if len(ids) != len(set(ids)) or scores.shape != (len(ids), 5) or not np.isfinite(scores).all():
        raise ValueError("Invalid submission scores or IDs")
    return [
        (row, " ".join(LETTERS[i] for i in order[:3]))
        for row, order in zip(ids, np.argsort(-scores, axis=1, kind="stable"), strict=True)
    ]


def submission(path: Path, sample: Path, rows: list[Question], values: np.ndarray) -> None:
    scored = dict(prediction_rows([q.id for q in rows], values))
    with sample.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["id", "prediction"]:
            raise ValueError("Invalid sample columns")
        ids = [row["id"] for row in reader]
    if len(ids) != len(scored) or set(ids) != set(scored):
        raise ValueError("Sample and question IDs differ")
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("id", "prediction"))
        writer.writerows((key, scored[key]) for key in ids)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(chunks: list[dict]) -> dict:
    postings: dict[str, list[list[int]]] = {}
    lengths = []
    for i, chunk in enumerate(chunks):
        tokens = words(chunk["text"])
        lengths.append(len(tokens))
        for token, freq in Counter(tokens).items():
            postings.setdefault(token, []).append([i, freq])
    if not lengths or sum(lengths) == 0:
        raise ValueError("Empty corpus")
    return {"chunks": chunks, "lengths": lengths, "postings": postings}


def matching_model_hashes(found: Mapping[str, str]) -> None:
    if dict(found) != EXPECTED_MODEL_HASHES:
        raise ValueError("Model asset SHA-256 differs")


def query_text(row: Question, recipe: Recipe) -> str:
    if recipe.options:
        return " ".join((row.prompt, *row.options))
    return row.prompt


def retrieve(index: dict, rows: list[Question], recipe: Recipe) -> list[list[int]]:
    return [search(index, query_text(row, recipe), recipe.hits) for row in rows]


def check_retrieval_rows(hits: list, *, rows: int, cap: int, limit: int) -> None:
    if len(hits) != rows:
        raise ValueError("Retrieval row count differs")
    for row in hits:
        try:
            repeated = len(row) != len(set(row))
        except TypeError:
            repeated = True
        if (
            not isinstance(row, list)
            or len(row) > cap
            or repeated
            or any(type(hit) is not int or hit < 0 or hit >= limit for hit in row)
        ):
            raise ValueError("Retrieval hit is invalid")


def validate_retrieval(
    stored: object,
    index: dict,
    hold_rows: list[Question],
    test_rows: list[Question],
    recipe: Recipe,
) -> None:
    chunks = index.get("chunks")
    if not isinstance(stored, dict) or not isinstance(chunks, list):
        raise ValueError("Retrieval evidence differs")
    if set(stored) != {"holdout", "test"}:
        raise ValueError("Retrieval evidence differs")
    check_retrieval_rows(stored["holdout"], rows=len(hold_rows), cap=recipe.hits, limit=len(chunks))
    check_retrieval_rows(stored["test"], rows=len(test_rows), cap=recipe.hits, limit=len(chunks))
    expected = {
        "holdout": retrieve(index, hold_rows, recipe),
        "test": retrieve(index, test_rows, recipe),
    }
    if stored != expected:
        raise ValueError("Retrieval evidence differs")


def search(index: dict, query: str, count: int) -> list[int]:
    lengths = index["lengths"]
    average = sum(lengths) / len(lengths)
    scores: dict[int, float] = {}
    if count == 0:
        return []
    for token, query_count in sorted(Counter(words(query)).items()):
        hits = index["postings"].get(token, [])
        idf = math.log1p((len(lengths) - len(hits) + 0.5) / (len(hits) + 0.5))
        for i, freq in hits:
            base = 1.2 * (0.25 + 0.75 * lengths[i] / average)
            scores[i] = scores.get(i, 0.0) + query_count * idf * freq * 2.2 / (freq + base)
    return sorted(scores, key=lambda i: (-scores[i], i))[:count]


def tokenizer(path: Path):
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=True)


def prompt_ids(
    tok, q: Question, context: list[list[int]], shift: int
) -> tuple[list[int], list[int]]:
    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    order = [(i + shift) % 5 for i in range(5)]
    fields = [encode(q.prompt), *(encode(text) for text in q.options)]
    prefix = encode("Choose the correct answer from A, B, C, D, E.\nQuestion:")
    labels = [encode(f"\n{letter}:") for letter in LETTERS]
    suffix = [*encode("\nAnswer:"), tok.eos_token_id]
    limit = 320 - len(prefix) - sum(map(len, labels)) - len(suffix)
    while sum(map(len, fields)) > limit:
        max(fields, key=len).pop()
    prompt = prefix + fields[0]
    for label, i in zip(labels, order, strict=True):
        prompt += label + fields[i + 1]
    if context:
        body = encode("\nContext:") + [token for chunk in context for token in chunk]
        prompt += body[: MAX_INPUT - len(prompt) - len(suffix)]
    return prompt + suffix, order


def verify_frozen_weights(model: Any, path: Path, loading: Mapping[str, Any]) -> None:
    """共有入力埋め込みと独立した出力ヘッドが、固定原本のまま載っていることを確かめる。"""
    aliases = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    try:
        missing = set(loading["missing_keys"])
        rejected = bool(
            loading["mismatched_keys"] or loading["unexpected_keys"] or loading["error_msgs"]
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing or mismatched frozen FLAN-T5 weights") from exc
    if missing - aliases or rejected:
        raise ValueError("Missing or mismatched frozen FLAN-T5 weights")
    if getattr(model.config, "tie_word_embeddings", True):
        raise ValueError("Unexpected output weight tying")
    shared = model.get_input_embeddings().weight
    output = model.get_output_embeddings()
    if output is None or output.weight is shared:
        raise ValueError("Unexpected output weight tying")
    if model.encoder.embed_tokens.weight is not shared:
        raise ValueError("Encoder embedding is not shared")
    if model.decoder.embed_tokens.weight is not shared:
        raise ValueError("Decoder embedding is not shared")
    with safe_open(path / "model.safetensors", framework="pt") as handle:
        if not {"shared.weight", "lm_head.weight"} <= set(handle.keys()):
            raise ValueError("Shared embedding differs from checkpoint")
        shared_ckpt = handle.get_tensor("shared.weight")
        head_ckpt = handle.get_tensor("lm_head.weight")
    if not torch.equal(shared.detach().cpu(), shared_ckpt):
        raise ValueError("Shared embedding differs from checkpoint")
    if not torch.equal(output.weight.detach().cpu(), head_ckpt):
        raise ValueError("Output head differs from checkpoint")


class Reader:
    def __init__(self, path: Path) -> None:
        self.tok = tokenizer(path)
        codes = [self.tok.encode(letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(code) != 1 for code in codes) or len({code[0] for code in codes}) != 5:
            raise ValueError("A–E must be distinct single tokens")
        self.codes = [code[0] for code in codes]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, loading = AutoModelForSeq2SeqLM.from_pretrained(
            str(path),
            local_files_only=True,
            use_safetensors=True,
            tie_word_embeddings=False,
            output_loading_info=True,
        )
        # チェックポイントは shared だけを持ち、encoder / decoder の別名はここで接続する。
        model.set_input_embeddings(model.get_input_embeddings())
        verify_frozen_weights(model, path, loading)
        self.model = model.to(self.device).eval()
        self.start = self.model.config.decoder_start_token_id

    @torch.inference_mode()
    def infer(
        self, rows: list[Question], index: dict, recipe: Recipe
    ) -> tuple[np.ndarray, list[list[int]]]:
        predictions = np.zeros((len(rows), 5), dtype=np.float64)
        evidence = retrieve(index, rows, recipe)
        tasks = []
        for i, row in enumerate(rows):
            context = [index["chunks"][hit]["tokens"] for hit in evidence[i]]
            for shift in range(recipe.cycles):
                ids, order = prompt_ids(self.tok, row, context, shift)
                tasks.append((i, ids, order))
        for start in range(0, len(tasks), 16):
            batch = tasks[start : start + 16]
            encoded = self.tok.pad({"input_ids": [p for _, p, _ in batch]}, return_tensors="pt")
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            decoder = torch.full((len(batch), 1), self.start, device=self.device, dtype=torch.long)
            output = self.model(**encoded, decoder_input_ids=decoder)
            logits = output.logits[:, 0, self.codes].float().cpu().numpy()
            for (i, _, order), row_scores in zip(batch, logits, strict=True):
                predictions[i, order] += row_scores
        predictions /= recipe.cycles
        if not np.isfinite(predictions).all():
            raise ValueError("Nonfinite decoder scores")
        return predictions, evidence
