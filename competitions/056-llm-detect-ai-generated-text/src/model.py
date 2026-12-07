"""文字・表面・凍結 NLL のいずれかを1種類だけ使って、生成文の確率を出す。"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from data import load_training_table, table_sha256
from features import (
    NLL_FILES,
    NLL_MAX_LENGTH,
    NLL_MODEL,
    NLL_REVISION,
    cached_nll,
    char_matrices,
    distilgpt2_nll,
    surface_matrix,
)
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SLUG = "llm-detect-ai-generated-text"
CORPUS_NAME = "daigt-v2-official-prompts.csv"
SEED = 56
LOGISTIC_C = 1.0
BLOCKS = ("char", "surface", "nll")


def binary_labels(y: np.ndarray) -> np.ndarray:
    values = np.asarray(y)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values.astype(float)).all():
        raise ValueError("ラベルは空でない有限な1列が必要です")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("ラベルは 0 と 1 だけが必要です")
    labels = values.astype(np.int64)
    if len(np.unique(labels)) < 2:
        raise ValueError("学習側に両方のクラスが必要です")
    return labels


def check_probabilities(scores: np.ndarray, n_rows: int) -> None:
    if scores.shape != (n_rows,) or scores.dtype.kind not in "fc" or not np.isfinite(scores).all():
        raise ValueError("予測は行数と同じ長さの有限値が必要です")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("予測確率は 0 以上 1 以下が必要です")


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(y)
    check_probabilities(np.asarray(scores, dtype=np.float64), len(labels))
    if labels.shape != (len(labels),) or not np.all((labels == 0) | (labels == 1)):
        raise ValueError("検証ラベルは 0 と 1 の1列が必要です")
    if len(np.unique(labels.astype(np.int64))) < 2:
        raise ValueError("検証 fold に両方のクラスが必要です")
    score = float(roc_auc_score(labels.astype(np.int64), scores))
    if not np.isfinite(score):
        raise ValueError("AUC が非有限値になりました")
    return score


def fit_probabilities(x_train: Any, y: np.ndarray, x_valid: Any) -> np.ndarray:
    predict = fit_predictor(x_train, y)
    scores = predict(x_valid)
    rows = x_valid.shape[0]
    check_probabilities(scores, rows)
    return scores


def fit_predictor(x_train: Any, y: np.ndarray):
    labels = binary_labels(y)
    scaler: StandardScaler | None = None
    train_x: Any = x_train
    if not issparse(x_train):
        scaler = StandardScaler()
        train_x = scaler.fit_transform(np.asarray(x_train, dtype=np.float64))
    classifier = LogisticRegression(
        C=LOGISTIC_C, solver="liblinear", max_iter=1000, random_state=SEED
    )
    classifier.fit(train_x, labels)

    def predict(x_valid: Any) -> np.ndarray:
        values = (
            x_valid if scaler is None else scaler.transform(np.asarray(x_valid, dtype=np.float64))
        )
        proba = classifier.predict_proba(values)
        column = list(classifier.classes_).index(1)
        return np.asarray(proba[:, column], dtype=np.float64)

    return predict


def fold_matrices(
    texts: list[str],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    block: str,
    nll: np.ndarray | None,
    *,
    min_df: int = 5,
) -> tuple[Any, Any]:
    if block not in BLOCKS:
        raise ValueError(f"未知の特徴です: {block}")
    train_texts = [texts[i] for i in train_idx]
    valid_texts = [texts[i] for i in valid_idx]
    if block == "char":
        x_train, x_valid, _ = char_matrices(train_texts, valid_texts, min_df=min_df)
        return x_train, x_valid
    if block == "surface":
        return surface_matrix(train_texts), surface_matrix(valid_texts)
    if nll is None or len(nll) != len(texts):
        raise ValueError("凍結 NLL は全行分が必要です")
    return nll[train_idx].reshape(-1, 1), nll[valid_idx].reshape(-1, 1)


def find_one(root: Path, name: str) -> Path:
    found = sorted(root.rglob(name))
    if len(found) != 1:
        raise ValueError(f"{name} を1件に特定できません: {len(found)}件")
    return found[0]


def nll_features(texts: list[str], cache: Path, model_dir: Path) -> np.ndarray:
    return cached_nll(texts, cache, lambda batch: distilgpt2_nll(batch, model_dir))


def predict_texts(
    train_texts: list[str],
    y: np.ndarray,
    test_texts: list[str],
    block: str,
    cache: Path,
    model_dir: Path,
) -> np.ndarray:
    if block == "char":
        x_train, x_test, _ = char_matrices(train_texts, test_texts)
    elif block == "surface":
        x_train, x_test = surface_matrix(train_texts), surface_matrix(test_texts)
    elif block == "nll":
        x_train = nll_features(train_texts, cache / "train", model_dir).reshape(-1, 1)
        x_test = nll_features(test_texts, cache / "test", model_dir).reshape(-1, 1)
    else:
        raise ValueError(f"未知の特徴です: {block}")
    return fit_probabilities(x_train, y, x_test)


def write_submission(
    competition_dir: Path,
    corpus: Path,
    block: str,
    destination: Path,
    cache: Path,
    model_dir: Path,
    table_hash: str,
) -> pd.DataFrame:
    """CV と同じ学習表（ハッシュで照合）で全量学習し、テストの確率を書く。"""
    table = load_training_table(
        competition_dir / "train_essays.csv",
        competition_dir / "train_prompts.csv",
        corpus,
    )
    if table_sha256(table) != table_hash:
        raise ValueError("学習表が CV のデータと一致しません")
    test = pd.read_csv(competition_dir / "test_essays.csv")
    if "id" not in test.columns or "text" not in test.columns:
        raise ValueError("テストには id と text が必要です")
    if test["id"].isna().any() or not test["id"].is_unique or test["text"].isna().any():
        raise ValueError("テストの id または本文が不正です")
    scores = predict_texts(
        table["text"].astype(str).tolist(),
        table["generated"].to_numpy(),
        test["text"].astype(str).tolist(),
        block,
        cache,
        model_dir,
    )
    check_probabilities(scores, len(test))
    frame = pd.DataFrame({"id": test["id"].tolist(), "generated": scores})
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


def model_settings(block: str, split_version: str) -> dict[str, object]:
    return {
        "block": block,
        "split_version": split_version,
        "seed": SEED,
        "logistic_C": LOGISTIC_C,
        "max_features": 20000,
        "min_df": 5,
        "ngram": [3, 5],
        "lowercase": True,
        "nll_model": NLL_MODEL,
        "nll_revision": NLL_REVISION,
        "nll_max_length": NLL_MAX_LENGTH,
        "nll_weights_sha256": NLL_FILES["model.safetensors"],
    }
