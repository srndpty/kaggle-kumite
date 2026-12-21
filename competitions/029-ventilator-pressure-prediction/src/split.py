"""#029 の検証分割（README の P2 で確定）。

1 breath は 80 時刻の連続した系列で、同じ breath の時刻は強く依存する。分割の単位は breath とし、
行（時刻）単位では分けない。train と test の breath_id は 0〜125,749 の中で交互に混ざっており（EDA）、
主催者は breath を無作為に train / test に振り分けたとみられる。時間順の分割は再現する対象がないので、
breath 単位の層化 5-fold（層は R×C の 9 組）にする。

分割は breath の添字（`Breaths` の先頭次元）で表す。学習・推論は breath 単位の配列で行うので、
breath が学習と検証に割れることは構造上起こらない。それでも分割を外から受け取る経路があるので、
`verify_breath_group_split` で正規の分割と一致することを確かめる。
"""

from __future__ import annotations

import numpy as np
from data import Breaths
from sklearn.model_selection import StratifiedKFold

from kumite.crossfit import Split

SPLIT_VERSION = "breath-rc-strat5-s42-v1"
N_FOLDS = 5
SEED = 42


def rc_strata(b: Breaths) -> np.ndarray:
    """層化に使う R×C の組の番号。"""
    return b.r * 1000 + b.c


def build_splits(b: Breaths) -> list[Split]:
    n = len(b.breath_id)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    splits: list[Split] = []
    for tr, va in skf.split(np.zeros(n), rc_strata(b)):
        splits.append((np.sort(tr).astype(np.int64), np.sort(va).astype(np.int64)))
    return splits


def _check_index_array(idx: np.ndarray, n: int, label: str) -> None:
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise ValueError(f"{label}: 1 次元の整数配列ではありません")
    if len(idx) == 0:
        raise ValueError(f"{label}: 空です")
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"{label}: breath の添字が範囲外です")
    if not (np.diff(idx) > 0).all():
        raise ValueError(f"{label}: 添字が狭義の昇順ではありません（重複または逆順）")


def verify_breath_group_split(b: Breaths, splits: list[Split]) -> dict[str, object]:
    """不変条件 `split_breath_group_disjoint`。学習に使う分割そのものを検査する。

    - 正規の分割（`build_splits`）と添字まで完全に一致する
    - 各 fold で学習と検証の breath_id が交わらず、合わせて全 breath を覆う
    - 全 fold の検証を合わせると、各 breath がちょうど 1 回ずつ検証される
    - 各 fold の R×C の構成比が全体と 1 ポイント以内で一致する
    監査用の要約を返す。
    """
    n = len(b.breath_id)
    if len(splits) != N_FOLDS:
        raise ValueError(f"fold 数が {len(splits)} で、想定の {N_FOLDS} と違います")
    for k, (tr, va) in enumerate(splits):
        _check_index_array(tr, n, f"fold {k} の学習")
        _check_index_array(va, n, f"fold {k} の検証")
    for k, ((tr, va), (etr, eva)) in enumerate(zip(splits, build_splits(b), strict=True)):
        if not (np.array_equal(tr, etr) and np.array_equal(va, eva)):
            raise ValueError(f"fold {k}: 正規の分割と一致しません")

    strata = rc_strata(b)
    groups, overall = np.unique(strata, return_counts=True)
    overall_share = overall / n
    seen = np.zeros(n, dtype=np.int64)
    folds: list[dict[str, object]] = []
    for k, (tr, va) in enumerate(splits):
        if len(np.intersect1d(b.breath_id[tr], b.breath_id[va])) > 0:
            raise ValueError(f"fold {k}: 同じ breath_id が学習と検証にあります")
        if len(tr) + len(va) != n or len(np.union1d(tr, va)) != n:
            raise ValueError(f"fold {k}: 学習と検証で全 breath を覆っていません")
        seen[va] += 1
        share = np.array([(strata[va] == g).mean() for g in groups])
        worst = float(np.abs(share - overall_share).max())
        if worst > 0.01:
            raise ValueError(f"fold {k}: R×C の構成比が全体から {worst:.3f} ずれています")
        folds.append(
            {"fold": k, "train": len(tr), "valid": len(va), "max_rc_share_gap": round(worst, 5)}
        )
    if not (seen == 1).all():
        raise ValueError("検証が各 breath ちょうど 1 回になっていません")
    return {"split_version": SPLIT_VERSION, "n_breaths": n, "folds": folds}
