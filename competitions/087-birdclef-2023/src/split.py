"""#087 BirdCLEF 2023 の録音者・音声ハッシュ連結グループ分割と不変条件検査。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold


def build_connected_groups(
    authors: Sequence[str],
    audio_hashes: Sequence[str],
) -> list[str]:
    """同一 author または同一 audio_sha256 を結んだ連結成分 ID を返す。"""
    n = len(authors)
    if len(audio_hashes) != n:
        raise ValueError(f"authors length {n} != audio_hashes length {len(audio_hashes)}")
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    author_first: dict[str, int] = {}
    hash_first: dict[str, int] = {}
    for idx, (author, digest) in enumerate(zip(authors, audio_hashes, strict=True)):
        norm_author = author.strip()
        if not norm_author:
            raise ValueError(f"Empty author at row {idx}")
        if not digest:
            raise ValueError(f"Empty audio hash at row {idx}")
        if norm_author in author_first:
            union(idx, author_first[norm_author])
        else:
            author_first[norm_author] = idx
        if digest in hash_first:
            union(idx, hash_first[digest])
        else:
            hash_first[digest] = idx

    return [f"grp_{find(idx):06d}" for idx in range(n)]


def build_author_group_splits(
    primary_labels: Sequence[str],
    authors: Sequence[str],
    audio_hashes: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[list[tuple[NDArray[np.int64], NDArray[np.int64]]], list[str]]:
    """author + 音声ハッシュ連結成分で StratifiedGroupKFold を構築する。"""
    n = len(primary_labels)
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    groups = build_connected_groups(authors, audio_hashes)
    unique_groups = len(set(groups))
    if unique_groups < n_splits:
        raise ValueError(f"Not enough connected groups ({unique_groups}) for n_splits={n_splits}")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    x_dummy = np.zeros(n, dtype=np.int8)
    y_arr = np.asarray(primary_labels)
    g_arr = np.asarray(groups)
    splits: list[tuple[NDArray[np.int64], NDArray[np.int64]]] = []
    for tr_idx, va_idx in splitter.split(x_dummy, y_arr, g_arr):
        splits.append((tr_idx.astype(np.int64), va_idx.astype(np.int64)))

    verify_author_and_audio_disjoint(splits, authors, audio_hashes)
    return splits, groups


def verify_author_and_audio_disjoint(
    splits: Sequence[tuple[NDArray[np.int64], NDArray[np.int64]]],
    authors: Sequence[str],
    audio_hashes: Sequence[str],
) -> dict[str, int]:
    """全 fold で author と audio_sha256 が学習・検証を跨がないことと OOF 網羅性を検証する。"""
    n = len(authors)
    if len(audio_hashes) != n:
        raise ValueError(f"authors length {n} != audio_hashes length {len(audio_hashes)}")
    if not splits:
        raise ValueError("splits must not be empty")

    val_counts = np.zeros(n, dtype=np.int64)
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr = np.asarray(tr_idx, dtype=np.int64)
        va = np.asarray(va_idx, dtype=np.int64)
        if tr.size == 0 or va.size == 0:
            raise ValueError(f"Fold {fold_idx} has empty train or val indices")
        if tr.min() < 0 or tr.max() >= n or va.min() < 0 or va.max() >= n:
            raise ValueError(f"Fold {fold_idx} has out-of-range indices")
        tr_set: set[int] = {int(x) for x in tr.tolist()}
        va_set: set[int] = {int(x) for x in va.tolist()}
        if len(tr_set) != tr.size or len(va_set) != va.size:
            raise ValueError(f"Fold {fold_idx} contains duplicate indices")
        if tr_set & va_set:
            raise ValueError(f"Fold {fold_idx} overlaps between train and val indices")

        tr_authors = {authors[i].strip() for i in tr_set}
        va_authors = {authors[i].strip() for i in va_set}
        author_overlap = tr_authors & va_authors
        if author_overlap:
            sample = sorted(author_overlap)[:5]
            raise ValueError(
                f"Fold {fold_idx} leaks authors across train/val ({len(author_overlap)}): {sample}"
            )

        tr_hashes = {audio_hashes[i] for i in tr_set}
        va_hashes = {audio_hashes[i] for i in va_set}
        hash_overlap = tr_hashes & va_hashes
        if hash_overlap:
            sample = sorted(hash_overlap)[:5]
            raise ValueError(
                f"Fold {fold_idx} leaks audio hashes across train/val ({len(hash_overlap)}): {sample}"
            )
        val_counts[va] += 1

    if not np.all(val_counts == 1):
        missing = int(np.sum(val_counts == 0))
        duplicated = int(np.sum(val_counts > 1))
        raise ValueError(
            f"Validation splits must cover every row exactly once (missing={missing}, dup={duplicated})"
        )

    return {
        "n_rows": n,
        "n_splits": len(splits),
        "n_unique_authors": len({a.strip() for a in authors}),
        "n_unique_audio_hashes": len(set(audio_hashes)),
    }
