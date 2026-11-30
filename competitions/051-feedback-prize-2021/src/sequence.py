"""作文を単語 BIO タグとして学習・復号する。"""

import csv
import io
import itertools
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

CLASSES = (
    "Claim",
    "Concluding Statement",
    "Counterclaim",
    "Evidence",
    "Lead",
    "Position",
    "Rebuttal",
)
SEED = 42
DIM = 2**17
BATCH = 64
EPOCHS = 5
ALPHA = 1e-5
N_TAGS = 1 + 2 * len(CLASSES)
TAGS = np.arange(N_TAGS)
SPAN_FIELDS = ("id", "class", "predictionstring")
Span = tuple[int, int, int]
TOKEN = re.compile(r"\S+")
PARAGRAPH = re.compile(r"\r?\n[^\S\r\n]*\r?\n")


def word_features(text: str, variant: str) -> Iterator[list[str]]:
    offsets = list(TOKEN.finditer(text))
    words = [item.group().casefold() for item in offsets]
    paragraph_breaks = (
        [bool(PARAGRAPH.search(text[a.end() : b.start()])) for a, b in itertools.pairwise(offsets)]
        if variant == "E03"
        else []
    )
    radius = 1
    for i, word in enumerate(words):
        features = [
            f"word:{delta}:{words[i + delta] if 0 <= i + delta < len(words) else '<boundary>'}"
            for delta in range(-radius, radius + 1)
        ]
        if variant == "E02":
            for n in range(2, min(4, len(word)) + 1):
                features.extend((f"prefix:{n}:{word[:n]}", f"suffix:{n}:{word[-n:]}"))
        if variant == "E03":
            features.append(f"decile:{10 * i // len(words)}")
            if i == 0 or paragraph_breaks[i - 1]:
                features.append("paragraph:start")
            if i == len(words) - 1 or paragraph_breaks[i]:
                features.append("paragraph:end")
        yield features


def featurize(texts: Sequence[str], variant: str):
    return (
        FeatureHasher(n_features=DIM, input_type="string", alternate_sign=False)
        .transform(features for text in texts for features in word_features(text, variant))
        .tocsr()
    )


def fit(matrix, starts: np.ndarray, labels: np.ndarray, essays: np.ndarray) -> SGDClassifier:
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=ALPHA, random_state=SEED)
    rng = np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        order = rng.permutation(essays)
        for pos in range(0, len(order), BATCH):
            rows = np.concatenate(
                [np.arange(int(starts[i]), int(starts[i + 1])) for i in order[pos : pos + BATCH]]
            )
            model.partial_fit(matrix[rows], labels[rows], classes=TAGS)
    return model


class OverlappingAnnotationError(ValueError):
    """単一の BIO 系列で表現できない重複。"""


def test_paths(sample: bytes, directory: Path) -> list[Path]:
    reader = csv.DictReader(io.StringIO(sample.decode("utf-8-sig")))
    if tuple(reader.fieldnames or ()) != SPAN_FIELDS:
        raise ValueError("公式サンプルの列が不正です")
    expected = {row["id"] for row in reader}
    paths = sorted(directory.glob("*.txt"))
    if not paths or {path.stem for path in paths} != expected:
        raise ValueError("公式サンプルとテスト本文の ID が一致しません")
    return paths


def tags_for(size: int, intervals: Sequence[Span]) -> np.ndarray:
    labels = np.zeros(size, dtype=np.int8)
    for kind, start, stop in intervals:
        if not (0 <= kind < len(CLASSES) and 0 <= start < stop <= size):
            raise ValueError("区間のクラスまたは単語範囲が不正です")
        if labels[start:stop].any():
            raise OverlappingAnnotationError("注釈が重複しています")
        labels[start] = 2 * kind + 1
        labels[start + 1 : stop] = 2 * kind + 2
    return labels


def decode_tags(scores: np.ndarray, *, constrained: bool) -> np.ndarray:
    if scores.ndim != 2 or scores.shape[1] != N_TAGS or not np.isfinite(scores).all():
        raise ValueError("単語スコアの形状または有限性が不正です")
    path = scores.argmax(axis=1)
    if constrained and len(scores):
        allowed = np.broadcast_to(TAGS, (N_TAGS, N_TAGS)).copy()
        # 行が遷移先、列が遷移元。
        invalid = (TAGS[:, None] % 2 == 0) & (TAGS[:, None] > 0)
        invalid = invalid & (allowed != TAGS[:, None]) & (allowed != TAGS[:, None] - 1)
        delta = np.where(invalid, -np.inf, 0.0)
        previous = scores[0].copy()
        previous[2::2] = -np.inf
        back = np.empty((len(scores), N_TAGS), dtype=np.int8)
        for i in range(1, len(scores)):
            options = delta + previous
            back[i] = options.argmax(axis=1)
            previous = scores[i] + options[TAGS, back[i]]
        path[-1] = previous.argmax()
        for i in range(len(scores) - 1, 0, -1):
            path[i - 1] = back[i, path[i]]
    return path


def decode(scores: np.ndarray, *, constrained: bool) -> list[Span]:
    path = decode_tags(scores, constrained=constrained)
    spans: list[Span] = []
    for i, tag in enumerate(path):
        if tag == 0:
            continue
        kind = (int(tag) - 1) // 2
        if tag % 2 == 0 and spans and spans[-1][0] == kind and spans[-1][2] == i:
            spans[-1] = kind, spans[-1][1], i + 1
        else:
            spans.append((kind, i, i + 1))
    return spans


def infer_spans(scores: np.ndarray, trial: str) -> list[Span]:
    spans = decode(scores, constrained=trial == "E01")
    if trial != "E04":
        return spans
    singleton = {CLASSES.index(name) for name in ("Lead", "Position", "Concluding Statement")}
    best: dict[int, tuple[float, int]] = {}
    for i, (kind, start, stop) in enumerate(spans):
        if kind in singleton:
            value = float(scores[start:stop].max(axis=1).mean())
            if kind not in best or value > best[kind][0]:
                best[kind] = value, i
    return [
        span for i, span in enumerate(spans) if span[0] not in singleton or best[span[0]][1] == i
    ]
