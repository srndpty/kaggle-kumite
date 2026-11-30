"""公式入力の取り込み、作文グループ分割、区間 F1。"""

import csv
import io
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from sequence import CLASSES, SEED, TOKEN, OverlappingAnnotationError, Span, tags_for
from sklearn.model_selection import StratifiedGroupKFold

SPLIT = "essay-group-v1"
COMP = Path(__file__).resolve().parents[1]
RAW = COMP / "data/raw"


@dataclass(frozen=True)
class Essay:
    key: str
    text: str
    group: str
    spans: list[Span]
    labels: np.ndarray


def essay_group(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode()).hexdigest()


def splits(essays: list[Essay]) -> np.ndarray:
    groups = [item.group for item in essays]
    targets = []
    for item in essays:
        counts = Counter(kind for kind, _, _ in item.spans)
        targets.append(min(counts, key=lambda kind: (-counts[kind], kind)))
    folds = np.full(len(essays), -1, dtype=np.int8)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(splitter.split(folds, targets, groups)):
        folds[valid] = fold
    if set(folds) != {0, 1, 2} or len(set(zip(groups, folds, strict=True))) != len(set(groups)):
        raise ValueError("分割または重複作文の所属が不正です")
    return folds


def read_corpus(raw: Path = RAW) -> tuple[list[Essay], str, dict[str, object]]:
    payload = (raw / "train.csv").read_bytes()
    digest = sha256(payload)
    records = defaultdict(list)
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))):
        records[row["id"]].append(row)
    files = {path.stem: path for path in (raw / "train").glob("*.txt")}
    if set(files) != set(records):
        raise ValueError("学習本文と注釈の ID が一致しません")
    essays = []
    rejected = {}
    disagreements = 0
    for key in sorted(records):
        content = files[key].read_bytes()
        digest.update(key.encode() + b"\0" + sha256(content).digest())
        text = content.decode("utf-8")
        words = list(TOKEN.finditer(text))
        spans = []
        for row in records[key]:
            try:
                idx = [int(word) for word in row["predictionstring"].split()]
                if not idx or any(word != idx[0] + i for i, word in enumerate(idx)):
                    raise ValueError("空または非連続の区間")
                start, stop = idx[0], idx[-1] + 1
                if not 0 <= start < stop <= len(words):
                    raise ValueError("単語番号が範囲外です")
                kind = CLASSES.index(row["discourse_type"])
                char_start = int(float(row["discourse_start"]))
                char_stop = int(float(row["discourse_end"]))
                disagreements += int(
                    (words[start].start(), words[stop - 1].end()) != (char_start, char_stop)
                )
            except (KeyError, AttributeError, OverflowError, ValueError) as error:
                raise ValueError(f"{key}: 不正な注釈: {error}") from error
            spans.append((kind, start, stop))
        spans.sort(key=lambda span: span[1])
        try:
            labels = tags_for(len(words), spans)
        except OverlappingAnnotationError as error:
            rejected[key] = str(error)
            continue
        essays.append(Essay(key, text, essay_group(text), spans, labels))
    lengths = [stop - start for item in essays for _, start, stop in item.spans]
    summary: dict[str, object] = {
        "essays": len(essays),
        "rejected": rejected,
        "rejected_by_reason": dict(Counter(rejected.values())),
        "duplicates": len(essays) - len({item.group for item in essays}),
        "character_boundary_disagreements": disagreements,
        "word_count_quantiles": np.quantile(
            [len(item.labels) for item in essays], [0, 0.5, 0.9, 1]
        ).tolist(),
        "span_length_quantiles": np.quantile(lengths, [0, 0.5, 0.9, 1]).tolist(),
        "class_counts": dict(
            Counter(CLASSES[kind] for item in essays for kind, _, _ in item.spans)
        ),
    }
    return essays, digest.hexdigest(), summary


def pairs(truth: list[Span], predicted: list[Span]) -> set[tuple[int, int]]:
    candidates = []
    for t, (kind, start, stop) in enumerate(truth):
        for p, (pkind, pstart, pstop) in enumerate(predicted):
            if kind != pkind:
                continue
            overlap = min(stop, pstop) - max(start, pstart)
            if 2 * overlap >= max(stop - start, pstop - pstart):
                first, second = sorted((overlap / (stop - start), overlap / (pstop - pstart)))
                candidates.append((-second, -first, t, p))
    used_truth, used_prediction, result = set(), set(), set()
    for _, _, t, p in sorted(candidates):
        if t not in used_truth and p not in used_prediction:
            used_truth.add(t)
            used_prediction.add(p)
            result.add((t, p))
    return result


def counts(truth: list[Span], predicted: list[Span]) -> np.ndarray:
    result = np.zeros((len(CLASSES), 3), dtype=np.int64)
    for kind, _, _ in truth:
        result[kind, 2] += 1
    for kind, _, _ in predicted:
        result[kind, 1] += 1
    for t, _ in pairs(truth, predicted):
        result[truth[t][0]] += (1, -1, -1)
    return result


def macro_f1(matrix: np.ndarray) -> float:
    tp, fp, fn = matrix.T
    denominator = 2 * tp + fp + fn
    scores = np.divide(2 * tp, denominator, out=np.zeros(len(CLASSES)), where=denominator != 0)
    return float(scores.mean())
