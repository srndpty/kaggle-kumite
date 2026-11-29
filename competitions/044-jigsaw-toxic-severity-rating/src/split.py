"""同じコメントを共有する比較ペアを連結成分単位で分割する。"""

import unicodedata

import numpy as np
import pandas as pd
from model import SEED, SIDES
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def comment_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def pair_keys(pairs: pd.DataFrame) -> pd.DataFrame:
    return pairs[list(SIDES)].map(comment_key)


def assign_folds(keys: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    codes, unique = pd.factorize(keys.to_numpy().ravel(), sort=True)
    less, more = codes.reshape(-1, 2).T
    graph = csr_matrix((np.ones(len(less)), (less, more)), shape=(len(unique), len(unique)))
    n, component = connected_components(graph, directed=False)
    groups = component[less]
    if n < 3 or not np.array_equal(groups, component[more]):
        raise ValueError("連結成分で３分割できません")
    counts = np.bincount(groups, minlength=n)
    rng = np.random.default_rng(SEED)
    order = np.lexsort((rng.permutation(n), -counts))
    totals = np.zeros(3, dtype=int)
    mapping = np.empty(n, dtype=int)
    for group in order:
        fold = int(totals.argmin())
        mapping[group] = fold
        totals[fold] += counts[group]
    folds = mapping[groups]
    boundary = pd.DataFrame({"key": keys.to_numpy().ravel(), "fold": np.repeat(folds, 2)})
    if (boundary.groupby("key")["fold"].nunique() != 1).any():
        raise ValueError("同じコメントが複数の fold に含まれています")
    return folds, groups
