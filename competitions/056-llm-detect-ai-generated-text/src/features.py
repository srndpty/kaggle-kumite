"""文字 n-gram、表面統計、凍結した言語モデルのトークン平均 NLL。"""

import hashlib
import inspect
import io
import json
import platform
import shutil
import tempfile
import time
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
NLL_CACHE_SCHEMA = 2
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
    vectorizer, x_train = fit_char_vectorizer(train_texts, min_df=min_df)
    return x_train, vectorizer.transform(valid_texts), vectorizer


def fit_char_vectorizer(
    train_texts: list[str], *, min_df: int = MIN_DF
) -> tuple[TfidfVectorizer, Any]:
    """語彙は学習側の本文だけで作る。"""
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=NGRAM,
        min_df=min_df,
        max_features=MAX_FEATURES,
        lowercase=True,
        sublinear_tf=True,
        dtype=np.float64,
    )
    return vectorizer, vectorizer.fit_transform(train_texts)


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


def nll_generator_sha256() -> str:
    """トークン化・推論・集計の実装のソースの SHA-256。実装を変えるとキャッシュを使わない。"""
    source = "".join(
        inspect.getsource(function)
        for function in (masked_mean_nll, token_nll, load_pinned_model, distilgpt2_nll)
    )
    return hashlib.sha256(source.encode()).hexdigest()


def nll_contract() -> dict[str, Any]:
    """NLL キャッシュを再利用してよい条件。どれか1つでも違えば計算し直す。"""
    import torch
    import transformers

    return {
        "schema_version": NLL_CACHE_SCHEMA,
        "model": NLL_MODEL,
        "revision": NLL_REVISION,
        "model_files": NLL_FILES,
        "max_length": NLL_MAX_LENGTH,
        "batch": NLL_BATCH,
        "generator_sha256": nll_generator_sha256(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }


def values_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def check_nll_values(values: np.ndarray, n_rows: int) -> None:
    if values.shape != (n_rows,) or values.dtype != np.float64:
        raise ValueError("凍結 NLL は本文と同じ長さの float64 が必要です")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("凍結 NLL は非負の有限値が必要です")


def _replace_atomically(path: Path, payload: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def cached_nll(
    texts: list[str],
    cache: Path,
    compute: Callable[[list[str]], np.ndarray],
    contract: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """本文と生成契約が一致するキャッシュだけを使う。2つ目の戻り値は run の成果物に残す。

    契約が一致して値のハッシュだけが違うキャッシュは、壊れているので例外にする。
    """
    digest = text_list_hash(texts)
    values_path = cache / "nll.npy"
    meta_path = cache / "nll.json"
    if values_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("text_hash") == digest and meta.get("contract") == contract:
            cached = np.load(values_path, allow_pickle=False)
            if values_sha256(cached) != meta.get("values_sha256"):
                raise ValueError(f"NLL キャッシュの値が記録と一致しません: {values_path}")
            check_nll_values(cached, len(texts))
            return cached, {**meta, "cache_hit": True}
    start = time.perf_counter()
    values = np.asarray(compute(texts), dtype=np.float64)
    elapsed = time.perf_counter() - start
    check_nll_values(values, len(texts))
    meta = {
        "text_hash": digest,
        "contract": contract,
        "values_sha256": values_sha256(values),
        "shape": [len(texts)],
        "dtype": "float64",
        "compute_sec": round(elapsed, 3),
    }
    cache.mkdir(parents=True, exist_ok=True)
    # 古い記録を先に消し、値・記録の順に置き換える。途中で止まっても、記録の無い値は使われない。
    meta_path.unlink(missing_ok=True)
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    _replace_atomically(values_path, buffer.getvalue())
    _replace_atomically(meta_path, json.dumps(meta).encode())
    return values, {**meta, "cache_hit": False}


def verify_model_dir(model_dir: Path) -> None:
    """重みディレクトリの各ファイルが、固定した revision のバイト列と一致することを確かめる。"""
    for name, expected in NLL_FILES.items():
        path = model_dir / name
        if not path.is_file():
            raise ValueError(f"distilgpt2 のファイルがありません: {path}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"distilgpt2 のファイルが固定 revision と違います: {name}")


def load_pinned_model(model_dir: Path, workdir: Path) -> tuple[Any, Any]:
    """固定した7ファイルだけを workdir に写して照合し、そこから読む。

    元のディレクトリに別形式の重みや追加の設定があっても、ライブラリに拾わせない。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for name in NLL_FILES:
        shutil.copyfile(model_dir / name, workdir / name)
    verify_model_dir(workdir)
    if sorted(item.name for item in workdir.iterdir()) != sorted(NLL_FILES):
        raise ValueError("distilgpt2 の作業ディレクトリに固定外のファイルがあります")
    tokenizer = AutoTokenizer.from_pretrained(workdir, local_files_only=True)
    loaded: Any = AutoModelForCausalLM.from_pretrained(
        workdir,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        trust_remote_code=False,
    )
    model, loading = loaded
    problems = {key: value for key, value in loading.items() if value}
    if problems:
        raise ValueError(f"distilgpt2 の重みが過不足なく読めません: {problems}")
    if model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr():
        raise ValueError("distilgpt2 の出力層が入力埋め込みと共有されていません")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "right":
        raise ValueError("NLL は右詰めのパディングを前提にしています")
    model.eval()
    return tokenizer, model


def token_nll(
    texts: list[str],
    encode: Callable[[list[str]], tuple[Any, Any]],
    model: Any,
    batch_size: int,
) -> np.ndarray:
    """encode が返す (input_ids, attention_mask) をモデルに通し、文ごとの平均 NLL にする。"""
    import torch

    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            input_ids, attention_mask = encode(texts[start : start + batch_size])
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            scores.append(
                masked_mean_nll(logits.numpy(), input_ids.numpy(), attention_mask.numpy())
            )
            done = min(start + batch_size, len(texts))
            if done == len(texts) or start % (batch_size * 20) == 0:
                print(f"nll {done}/{len(texts)}", flush=True)
    return np.concatenate(scores)


def distilgpt2_nll(texts: list[str], model_dir: Path) -> np.ndarray:
    """重みを更新しない distilgpt2 の、先頭トークンを除いた平均 NLL。"""
    with tempfile.TemporaryDirectory() as folder:
        tokenizer, model = load_pinned_model(model_dir, Path(folder))

        def encode(batch: list[str]) -> tuple[Any, Any]:
            encoded = tokenizer(
                batch,
                truncation=True,
                max_length=NLL_MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            )
            return encoded["input_ids"], encoded["attention_mask"]

        return token_nll(texts, encode, model, NLL_BATCH)
