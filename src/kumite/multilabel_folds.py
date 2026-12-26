"""1 行 1 単位（症例・患者など）の多ラベルデータを、決定論的に層化分割する。

Sechidis et al. (2011) の iterative stratification。希少なラベルから順に、
そのラベルを最も必要としている fold へ割り当てるので、陽性が少ないラベルでも
fold 間の件数が揃いやすい。seed を固定すれば結果は決定論的である。

同じ単位の行が train と val に跨らないことは `validate_unit_folds` が検査する。
1 単位が複数行を持つ場合（1 患者に複数系列など）は、単位ごとに 1 行へまとめてから使う。

### #065 との重複について

このアルゴリズムは #065（RSNA 2022 Cervical Spine）の `src/folds.py` が初出である。
AGENTS.md は「2 つ以上のコンペで使うコードは `src/kumite` に移す」としているが、
**#065 側は旧実装のまま据え置き、重複を承知で残している**。理由は次のとおり。

- #065 は完了済みで、`analysis/p7_analysis_v1.json` / `v2.json` の `code_files` に
  `src/folds.py` の SHA-256（`2a0df8f5…`）が記録されている。移行するとこの値が変わり、
  完了済みの再監査契約が崩れる。AGENTS.md は「既存証跡の検証は読み取り専用」としている。
- 置き換えて新しい監査記録（v3）を作る案も検討したが、#065 の `analyze.py verify` は
  この変更の前後いずれでも派生資産の生成契約不一致で落ちるため（原因は切り分けていない）、
  v3 を生成できない。

したがって、新しいコンペはこのモジュールを使い、#065 は触らない。
3 つ目以降のコンペでも同じ方針を取る。
"""

import numpy as np

from kumite.crossfit import Split, split_roles
from kumite.provenance import array_sha256

N_SPLITS = 5
SPLIT_SEED = 42


def validate_binary_label_matrix(labels: np.ndarray) -> None:
    """層化に使うラベルが 2 次元の厳密な 0/1 行列であることを検査する。

    これを通さないと割り当てが終わらない。残余陽性数は `labels.sum()` で数える一方、
    割り当て対象は `labels == 1` の行に限るので、たとえば値が 2 だけの列があると
    「陽性ラベルはあるのに対象行が無い」状態になり、未割当が減らず無限ループになる。
    """
    if labels.ndim != 2:
        raise ValueError(f"ラベルは 2 次元が必要です: ndim={labels.ndim}")
    if labels.shape[1] < 1:
        raise ValueError("ラベル列が 1 列もありません")
    as_float = labels.astype(np.float64, copy=False)
    if not np.isfinite(as_float).all():
        raise ValueError("ラベルに NaN / Inf が含まれます")
    if not np.isin(as_float, (0.0, 1.0)).all():
        bad = np.unique(as_float[~np.isin(as_float, (0.0, 1.0))])
        raise ValueError(f"ラベルは厳密な 0/1 が必要です: {bad[:5].tolist()}")


def iterative_multilabel_stratified_folds(
    labels: np.ndarray,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
) -> np.ndarray:
    """Sechidis et al. (2011) の決定論的 iterative stratification で多ラベル fold を割り当てる。"""
    if n_splits < 2:
        raise ValueError(f"n_splits は 2 以上が必要です: {n_splits}")
    validate_binary_label_matrix(labels)
    n_samples, _ = labels.shape
    if n_samples < n_splits:
        raise ValueError(f"行数 ({n_samples}) が n_splits ({n_splits}) より少ないです")

    rng = np.random.default_rng(seed)
    folds = np.full(n_samples, -1, dtype=np.int64)
    unassigned = np.ones(n_samples, dtype=bool)

    desired_per_fold = np.full(n_splits, n_samples / n_splits, dtype=np.float64)
    desired_label_per_fold = np.outer(
        np.full(n_splits, 1.0 / n_splits, dtype=np.float64),
        labels.sum(axis=0).astype(np.float64),
    )

    while unassigned.any():
        before = int(unassigned.sum())
        remaining_idx = np.flatnonzero(unassigned)
        remaining_counts = labels[remaining_idx].sum(axis=0)
        positive_labels = np.flatnonzero(remaining_counts > 0)

        if len(positive_labels) == 0:
            # 残余の全陰性行は残余容量が最大の fold へ割り当てる
            order = rng.permutation(remaining_idx)
            for idx in order:
                max_cap = float(desired_per_fold.max())
                candidates = np.flatnonzero(np.isclose(desired_per_fold, max_cap, atol=1e-9))
                chosen = int(rng.choice(candidates)) if len(candidates) > 1 else int(candidates[0])
                folds[idx] = chosen
                unassigned[idx] = False
                desired_per_fold[chosen] -= 1.0
            break

        # 残余陽性数が最少のラベルを優先する（タイは番号昇順）
        min_count = int(remaining_counts[positive_labels].min())
        target_label = int(positive_labels[remaining_counts[positive_labels] == min_count][0])
        label_examples = remaining_idx[labels[remaining_idx, target_label] == 1]
        for idx in rng.permutation(label_examples):
            col_desire = desired_label_per_fold[:, target_label]
            max_desire = float(col_desire.max())
            candidates = np.flatnonzero(np.isclose(col_desire, max_desire, atol=1e-9))
            if len(candidates) > 1:
                sub_cap = desired_per_fold[candidates]
                max_cap = float(sub_cap.max())
                candidates = candidates[np.isclose(sub_cap, max_cap, atol=1e-9)]
            chosen = int(rng.choice(candidates)) if len(candidates) > 1 else int(candidates[0])
            folds[idx] = chosen
            unassigned[idx] = False
            desired_per_fold[chosen] -= 1.0
            desired_label_per_fold[chosen] -= labels[idx]

        # 入力検査を通れば起きないが、1 周して未割当が減らなければ無限ループなので止める。
        if int(unassigned.sum()) >= before:
            raise RuntimeError(f"fold の割り当てが進みません（未割当 {before} 行）")

    return folds


def build_unit_folds(
    labels: np.ndarray,
    unit_ids: np.ndarray,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
    unit_name: str = "単位",
) -> tuple[np.ndarray, list[Split], str]:
    """層化分割を作って検証し、`(fold_ids, splits, split_hash)` を返す。"""
    if len(unit_ids) != len(labels):
        raise ValueError(f"単位 ID と行数が一致しません（{len(unit_ids)}, {len(labels)}）")
    if len(np.unique(unit_ids)) != len(unit_ids):
        raise ValueError(f"{unit_name} に重複があります")
    fold_ids = iterative_multilabel_stratified_folds(labels, n_splits=n_splits, seed=seed)

    splits: list[Split] = []
    all_idx = np.arange(len(labels), dtype=np.int64)
    for fold in range(n_splits):
        splits.append((all_idx[fold_ids != fold], all_idx[fold_ids == fold]))

    validate_unit_folds(unit_ids, fold_ids, splits, n_splits=n_splits, unit_name=unit_name)
    return fold_ids, splits, array_sha256(split_roles(len(labels), splits))


def validate_unit_folds(
    unit_ids: np.ndarray,
    fold_ids: np.ndarray,
    splits: list[Split],
    *,
    n_splits: int = N_SPLITS,
    unit_name: str = "単位",
) -> None:
    """分割の排他性・網羅性・単位の跨ぎ禁止を厳密に検査する。"""
    n_rows = len(unit_ids)
    if len(fold_ids) != n_rows:
        raise ValueError(f"fold_ids の長さが不正です: {len(fold_ids)} != {n_rows}")
    if len(splits) != n_splits:
        raise ValueError(f"splits 数が不正です: {len(splits)} != {n_splits}")
    if {int(x) for x in np.unique(fold_ids)} != set(range(n_splits)):
        raise ValueError(f"fold_ids の値域が 0..{n_splits - 1} と一致しません")

    seen_val: set[int] = set()
    for fold, (tr, va) in enumerate(splits):
        if tr.ndim != 1 or va.ndim != 1:
            raise ValueError(f"fold {fold} の train/val インデックスは 1 次元配列が必要です")
        if not np.issubdtype(tr.dtype, np.integer) or not np.issubdtype(va.dtype, np.integer):
            raise ValueError(f"fold {fold} の train/val インデックスは整数型が必要です")
        if len(tr) == 0 or len(va) == 0:
            raise ValueError(f"fold {fold} の train/val が空です")
        if (
            int(tr.min()) < 0
            or int(tr.max()) >= n_rows
            or int(va.min()) < 0
            or int(va.max()) >= n_rows
        ):
            raise ValueError(f"fold {fold} の train/val インデックスが範囲外 [0, {n_rows}) です")
        if len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va):
            raise ValueError(f"fold {fold} の train/val インデックスに重複があります")
        if len(np.intersect1d(tr, va)) > 0:
            raise ValueError(f"fold {fold} で train と val の行が重複しています")
        overlap = set(unit_ids[tr]).intersection(set(unit_ids[va]))
        if overlap:
            raise ValueError(
                f"fold {fold} で同一 {unit_name} が train/val に跨っています: {len(overlap)} 件"
            )
        if not np.array_equal(np.sort(tr), np.flatnonzero(fold_ids != fold)):
            raise ValueError(
                f"fold {fold} の train_idx が fold_ids != {fold} の補集合と一致しません"
            )
        if not np.array_equal(va, np.flatnonzero(fold_ids == fold)):
            raise ValueError(f"fold {fold} の val_idx が fold_ids == {fold} と一致しません")
        seen_val.update(int(i) for i in va)

    if len(seen_val) != n_rows:
        raise ValueError(f"OOF 被覆が不完全です: {len(seen_val)} != {n_rows}")
