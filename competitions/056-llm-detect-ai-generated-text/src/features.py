"""文字 n-gram、表面統計、凍結した言語モデルのトークン平均 NLL。"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_FEATURES = 20_000
MIN_DF = 5
NGRAM = (3, 5)
NLL_MODEL = "distilgpt2"
NLL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
NLL_MAX_LENGTH = 256
NLL_BATCH = 8
# huggingface.co/distilbert/distilgpt2 の上記 revision から取った、推論に使うファイルの SHA-256。
NLL_FILES = {
    "config.json": "4ec5947c1d59fee6212cdf3b0ec1a53eac02092554c5ff0a733488cbd2c64f3a",
    "generation_config.json": "b90eadacf585a743a30ea51e8b5c88b8d282a2a34dc0c7e556d0987cdbd68805",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
}


def char_matrices(
    train_texts: list[str], valid_texts: list[str], *, min_df: int = MIN_DF
) -> tuple[Any, Any, TfidfVectorizer]:
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=NGRAM,
        min_df=min_df,
        max_features=MAX_FEATURES,
        lowercase=True,
        sublinear_tf=True,
        dtype=np.float64,
    )
    return vectorizer.fit_transform(train_texts), vectorizer.transform(valid_texts), vectorizer


def surface_matrix(texts: list[str]) -> np.ndarray:
    """文字数、文長の標準偏差、タイプトークン比、句読点率。"""
    rows = np.empty((len(texts), 4), dtype=np.float64)
    for index, text in enumerate(texts):
        words = _words(text)
        sentences = [part for part in _split_sentences(text) if part.strip()]
        lengths = [len(part.split()) for part in sentences] or [0]
        punct = sum(not ch.isalnum() and not ch.isspace() for ch in text)
        rows[index] = (
            float(len(text)),
            float(np.std(np.asarray(lengths, dtype=np.float64))),
            (len(set(words)) / len(words)) if words else 0.0,
            punct / len(text) if text else 0.0,
        )
    if not np.isfinite(rows).all():
        raise ValueError("表面統計に非有限値があります")
    return rows


def _words(text: str) -> list[str]:
    return [
        word
        for word in "".join(char.lower() if char.isalnum() else " " for char in text).split()
        if word
    ]


def _split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for index, char in enumerate(text):
        if char in ".!?":
            parts.append(text[start : index + 1])
            start = index + 1
    if start < len(text):
        parts.append(text[start:])
    return parts


def masked_mean_nll(
    logits: np.ndarray, token_ids: np.ndarray, attention_mask: np.ndarray
) -> np.ndarray:
    """次トークンの負の対数確率を、パディングを除いたトークン数で平均する。"""
    if (
        logits.ndim != 3
        or token_ids.shape != attention_mask.shape
        or logits.shape[:2] != token_ids.shape
        or token_ids.shape[1] < 2
    ):
        raise ValueError("NLL には長さ2以上のトークン列と、同じ形のマスクが必要です")
    shifted_logits = logits[:, :-1, :].astype(np.float64, copy=False)
    shifted_ids = token_ids[:, 1:]
    shifted_mask = attention_mask[:, 1:].astype(np.float64, copy=False)
    if shifted_ids.min() < 0 or shifted_ids.max() >= shifted_logits.shape[-1]:
        raise ValueError("トークン番号が語彙の範囲外です")
    center = shifted_logits.max(axis=-1, keepdims=True)
    log_z = np.log(np.exp(shifted_logits - center).sum(axis=-1)) + center[:, :, 0]
    rows = np.arange(shifted_ids.shape[0])[:, None]
    cols = np.arange(shifted_ids.shape[1])[None, :]
    nll = log_z - shifted_logits[rows, cols, shifted_ids]
    counts = shifted_mask.sum(axis=1)
    if not np.isfinite(nll).all() or (counts <= 0).any():
        raise ValueError("トークン NLL を平均できません")
    return (nll * shifted_mask).sum(axis=1) / counts


def text_list_hash(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(hashlib.sha256(text.encode()).digest())
    return digest.hexdigest()


def cached_nll(
    texts: list[str],
    cache: Path,
    compute: Callable[[list[str]], np.ndarray],
) -> np.ndarray:
    digest = text_list_hash(texts)
    values_path = cache / "nll.npy"
    meta_path = cache / "nll.json"
    if values_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cached = np.load(values_path)
        if (
            meta.get("text_hash") == digest
            and meta.get("revision") == NLL_REVISION
            and meta.get("max_length") == NLL_MAX_LENGTH
            and cached.shape == (len(texts),)
            and np.isfinite(cached).all()
        ):
            return cached.astype(np.float64, copy=False)
    values = np.asarray(compute(texts), dtype=np.float64)
    if values.shape != (len(texts),) or not np.isfinite(values).all():
        raise ValueError("凍結 NLL は本文と同じ長さの有限値が必要です")
    cache.mkdir(parents=True, exist_ok=True)
    np.save(values_path, values)
    meta_path.write_text(
        json.dumps(
            {
                "text_hash": digest,
                "revision": NLL_REVISION,
                "max_length": NLL_MAX_LENGTH,
                "model": NLL_MODEL,
            }
        ),
        encoding="utf-8",
    )
    return values


def verify_model_dir(model_dir: Path) -> None:
    """重みディレクトリの各ファイルが、固定した revision のバイト列と一致することを確かめる。"""
    for name, expected in NLL_FILES.items():
        path = model_dir / name
        if not path.is_file():
            raise ValueError(f"distilgpt2 のファイルがありません: {path}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"distilgpt2 のファイルが固定 revision と違います: {name}")


def distilgpt2_nll(texts: list[str], model_dir: Path) -> np.ndarray:
    """重みを更新しない distilgpt2 の、先頭トークンを除いた平均 NLL。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_model_dir(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), NLL_BATCH):
            batch = texts[start : start + NLL_BATCH]
            encoded = tokenizer(
                batch,
                truncation=True,
                max_length=NLL_MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            )
            logits = model(
                input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
            ).logits
            scores.append(
                masked_mean_nll(
                    logits.numpy(),
                    encoded["input_ids"].numpy(),
                    encoded["attention_mask"].numpy(),
                )
            )
            done = min(start + NLL_BATCH, len(texts))
            if done == len(texts) or start % (NLL_BATCH * 20) == 0:
                print(f"nll {done}/{len(texts)}", flush=True)
    return np.concatenate(scores)
