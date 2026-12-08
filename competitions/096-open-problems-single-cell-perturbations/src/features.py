"""#096 の fold-local 特徴量変換（One-Hot + SMILES char n-gram TF-IDF）。

pickle に依存せず、JSON + NumPy のみで完全にシリアライズ・再ロード再現できる。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class FeatureSpec:
    use_smiles_tfidf: bool = False
    smiles_ngram_min: int = 2
    smiles_ngram_max: int = 5
    smiles_max_features: int = 2048


@dataclass(frozen=True)
class FittedFeatureTransform:
    """学習 fold のみから fit した特徴変換器（厳密再現用に辞書化可能）。"""

    cell_types: tuple[str, ...]
    sm_names: tuple[str, ...]
    use_smiles_tfidf: bool
    smiles_ngram_min: int
    smiles_ngram_max: int
    smiles_vocab: tuple[str, ...]
    smiles_idf: np.ndarray

    @property
    def n_features(self) -> int:
        base = len(self.cell_types) + len(self.sm_names)
        return base + len(self.smiles_vocab) if self.use_smiles_tfidf else base

    def transform(
        self,
        cell_types: Sequence[str],
        sm_names: Sequence[str],
        smiles: Sequence[str],
    ) -> np.ndarray:
        n = len(cell_types)
        if len(sm_names) != n or len(smiles) != n:
            raise ValueError("入力列の長さが一致しません")

        ct_index = {ct: idx for idx, ct in enumerate(self.cell_types)}
        sm_index = {sm: idx for idx, sm in enumerate(self.sm_names)}
        offset_sm = len(self.cell_types)

        x = np.zeros((n, self.n_features), dtype=np.float64)
        for i, (ct, sm) in enumerate(zip(cell_types, sm_names, strict=True)):
            c_idx = ct_index.get(ct)
            if c_idx is not None:
                x[i, c_idx] = 1.0
            s_idx = sm_index.get(sm)
            if s_idx is not None:
                x[i, offset_sm + s_idx] = 1.0

        if self.use_smiles_tfidf and self.smiles_vocab:
            offset_smi = offset_sm + len(self.sm_names)
            vocab_map = {tok: idx for idx, tok in enumerate(self.smiles_vocab)}
            lo = self.smiles_ngram_min
            hi = self.smiles_ngram_max
            idf = self.smiles_idf
            for i, text in enumerate(smiles):
                counts: dict[int, int] = {}
                length = len(text)
                for ng in range(lo, hi + 1):
                    if ng > length:
                        break
                    for pos in range(length - ng + 1):
                        tok_idx = vocab_map.get(text[pos : pos + ng])
                        if tok_idx is not None:
                            counts[tok_idx] = counts.get(tok_idx, 0) + 1
                if not counts:
                    continue
                idxs = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
                tf = 1.0 + np.log(np.fromiter(counts.values(), dtype=np.float64, count=len(counts)))
                vals = tf * idf[idxs]
                norm = float(np.linalg.norm(vals))
                if norm > 0.0:
                    x[i, offset_smi + idxs] = vals / norm

        if not bool(np.isfinite(x).all()):
            raise ValueError("特徴量行列に NaN または Inf が含まれています")
        return x

    def to_metadata(self) -> dict[str, object]:
        return {
            "cell_types": list(self.cell_types),
            "sm_names": list(self.sm_names),
            "use_smiles_tfidf": self.use_smiles_tfidf,
            "smiles_ngram_min": self.smiles_ngram_min,
            "smiles_ngram_max": self.smiles_ngram_max,
            "smiles_vocab": list(self.smiles_vocab),
            "smiles_idf": [float(v) for v in self.smiles_idf.tolist()],
        }

    @classmethod
    def from_metadata(cls, meta: dict[str, object]) -> FittedFeatureTransform:
        cell_types = tuple(str(v) for v in _as_list(meta["cell_types"]))
        sm_names = tuple(str(v) for v in _as_list(meta["sm_names"]))
        use_smiles = bool(meta["use_smiles_tfidf"])
        ng_min = int(_as_int(meta["smiles_ngram_min"]))
        ng_max = int(_as_int(meta["smiles_ngram_max"]))
        vocab = tuple(str(v) for v in _as_list(meta["smiles_vocab"]))
        idf = np.asarray(
            [float(_as_float(v)) for v in _as_list(meta["smiles_idf"])], dtype=np.float64
        )
        if len(vocab) != len(idf):
            raise ValueError("smiles_vocab と smiles_idf の長さが一致しません")
        return cls(
            cell_types=cell_types,
            sm_names=sm_names,
            use_smiles_tfidf=use_smiles,
            smiles_ngram_min=ng_min,
            smiles_ngram_max=ng_max,
            smiles_vocab=vocab,
            smiles_idf=idf,
        )


def _as_list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"list が必要です: {type(value).__name__}")
    return value


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"int が必要です: {value!r}")
    return value


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"float が必要です: {value!r}")
    return float(value)


def fit_feature_transform(
    train_cell_types: Sequence[str],
    train_sm_names: Sequence[str],
    train_smiles: Sequence[str],
    spec: FeatureSpec,
) -> FittedFeatureTransform:
    """学習行のみからカテゴリ語彙と SMILES TF-IDF 語彙・IDF を fit する。"""
    cell_types = tuple(sorted(set(train_cell_types)))
    sm_names = tuple(sorted(set(train_sm_names)))

    if not spec.use_smiles_tfidf:
        return FittedFeatureTransform(
            cell_types=cell_types,
            sm_names=sm_names,
            use_smiles_tfidf=False,
            smiles_ngram_min=spec.smiles_ngram_min,
            smiles_ngram_max=spec.smiles_ngram_max,
            smiles_vocab=(),
            smiles_idf=np.zeros((0,), dtype=np.float64),
        )

    # 化合物ごとに重複を排した一意 SMILES 文書集合で TF-IDF を学習（細胞型件数の偏りを防ぐ）
    unique_smiles = sorted(set(train_smiles))
    vectorizer = TfidfVectorizer(
        analyzer="char",
        lowercase=False,
        ngram_range=(spec.smiles_ngram_min, spec.smiles_ngram_max),
        max_features=spec.smiles_max_features,
        sublinear_tf=True,
        norm="l2",
    )
    vectorizer.fit(unique_smiles)
    vocab_items = sorted(vectorizer.vocabulary_.items(), key=lambda kv: kv[1])
    vocab = tuple(tok for tok, _ in vocab_items)
    idf = np.asarray(vectorizer.idf_, dtype=np.float64).copy()
    return FittedFeatureTransform(
        cell_types=cell_types,
        sm_names=sm_names,
        use_smiles_tfidf=True,
        smiles_ngram_min=spec.smiles_ngram_min,
        smiles_ngram_max=spec.smiles_ngram_max,
        smiles_vocab=vocab,
        smiles_idf=idf,
    )
