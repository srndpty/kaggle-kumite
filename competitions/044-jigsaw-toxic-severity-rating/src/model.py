"""コメント単位の線形スコア。Notebook でも同じソースを実行する。"""

from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

SEED = 42
SIDES = ("less_toxic", "more_toxic")
TRIALS = frozenset(("E00", "E01", "E02", "E03", "E04"))
SUBMISSION = ["comment_id", "score"]


class TfidfSettings(TypedDict):
    min_df: int
    max_features: int


class LogisticSettings(TypedDict):
    C: float
    solver: str
    max_iter: int
    random_state: int


TFIDF: TfidfSettings = {"min_df": 2, "max_features": 100_000}
SETTINGS: LogisticSettings = {
    "C": 1.0,
    "solver": "liblinear",
    "max_iter": 1000,
    "random_state": SEED,
}


def load_pairs(path: Path) -> pd.DataFrame:
    pairs = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(pairs.columns) != ["worker", *SIDES] or pairs.empty:
        raise ValueError("比較ファイルの形式が不正です")
    if pairs.map(lambda value: not value.strip()).to_numpy().any():
        raise ValueError("比較ファイルに空の注釈者 ID または本文があります")
    return pairs


def fit(pairs: pd.DataFrame, trial: str) -> tuple[FeatureUnion, LogisticRegression]:
    if trial not in TRIALS:
        raise ValueError(f"未知の trial: {trial}")
    unique = pd.unique(pairs[list(SIDES)].to_numpy().ravel()).tolist()
    vectorizers = [("word", TfidfVectorizer(ngram_range=(1, 2), **TFIDF))]
    if trial == "E02":
        vectorizers.append(("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), **TFIDF)))
    features = FeatureUnion(vectorizers)
    encoded = features.fit_transform(unique)
    index = {text: i for i, text in enumerate(unique)}
    less, more = (encoded[pairs[side].map(index).to_numpy(dtype=int)] for side in SIDES)
    if trial == "E01":
        more = more - less
        less = -more
    weights = None
    if trial == "E03":
        counts = pairs.groupby("worker")["worker"].transform("size").to_numpy(dtype=float)
        weights = 1 / counts
        weights = np.tile(weights / weights.mean(), 2)
    if trial == "E04":
        endpoints = pd.concat([pairs[side] for side in SIDES], ignore_index=True)
        counts = endpoints.map(endpoints.value_counts()).to_numpy(dtype=float)
        weights = 1 / counts
        weights /= weights.mean()
    targets = np.repeat([0, 1], len(pairs))
    model = LogisticRegression(**SETTINGS, fit_intercept=trial != "E01")
    model.fit(vstack([less, more], format="csr"), targets, sample_weight=weights)
    return features, model


def scores(fitted: tuple[FeatureUnion, LogisticRegression], comments: list[str]) -> np.ndarray:
    features, model = fitted
    values = np.asarray(model.decision_function(features.transform(comments)), dtype=float)
    if values.shape != (len(comments),) or not np.isfinite(values).all():
        raise ValueError("コメントの予測値が不正です")
    return values


def margins(fitted: tuple[FeatureUnion, LogisticRegression], pairs: pd.DataFrame) -> np.ndarray:
    unique = pd.unique(pairs[list(SIDES)].to_numpy().ravel()).tolist()
    lookup = dict(zip(unique, scores(fitted, unique), strict=True))
    return (pairs[SIDES[1]].map(lookup) - pairs[SIDES[0]].map(lookup)).to_numpy(dtype=float)


def validate_submission(frame: pd.DataFrame, sample: pd.DataFrame) -> None:
    if (
        list(sample.columns) != SUBMISSION
        or list(frame.columns) != SUBMISSION
        or sample.empty
        or not sample["comment_id"].is_unique
        or (sample["comment_id"] == "").any()
        or not frame["comment_id"].equals(sample["comment_id"])
        or not np.isfinite(frame["score"].to_numpy(dtype=float)).all()
    ):
        raise ValueError("提出 CSV の列・ID・順序またはスコアが不正です")


def submission(root: Path, fitted: tuple[FeatureUnion, LogisticRegression]) -> pd.DataFrame:
    sample = pd.read_csv(
        root / "sample_submission.csv", dtype={"comment_id": str}, keep_default_na=False
    )
    test = pd.read_csv(root / "comments_to_score.csv", dtype=str, keep_default_na=False)
    if list(test.columns) != ["comment_id", "text"] or not test["comment_id"].is_unique:
        raise ValueError("推論ファイルの列または ID が不正です")
    comments = test.set_index("comment_id")["text"]
    if set(sample["comment_id"]) != set(comments.index):
        raise ValueError("推論ファイルと公式サンプルの ID 集合が異なります")
    result = sample.assign(score=scores(fitted, comments.loc[sample["comment_id"]].tolist()))
    validate_submission(result, sample)
    return result
