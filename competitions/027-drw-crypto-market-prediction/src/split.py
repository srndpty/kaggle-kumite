"""#027 の検証分割（README の P2 で確定）。

test は train の後の期間で、時刻を消して並べ替えてある。1 つのモデルで先の期間を予測する状況を再現するため、
train 末尾の 60 日ずつ 3 窓を検証し、各窓はそれより前の全期間で学習する（expanding window）。
label は隣り合う分で強く相関する（1 分差 0.98、240 分差 0.03）。窓の直前 1 日（1,440 分）を学習から外す。
label の算出期間は公開されていないので、1 日は保守的な仮定である。感度分析用に 3 日の分割も用意する
（検証窓は同じで、学習の末尾だけが 2 日短くなる）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kumite.crossfit import Split
from kumite.timesplit import check_time_order, expanding_window_splits

SPLIT_VERSION = "time-60d-x3-gap1d-v1"
DIAGNOSTIC_SPLIT = "time-60d-x3-gap3d-v1"
GAP_DAYS_BY_SPLIT = {SPLIT_VERSION: 1, DIAGNOSTIC_SPLIT: 3}
HORIZON_DAYS = 60
N_WINDOWS = 3
GAP_DAYS = GAP_DAYS_BY_SPLIT[SPLIT_VERSION]


def build_splits(time: pd.Series, split_version: str = SPLIT_VERSION) -> list[Split]:
    days = time.dt.floor("D")
    series = pd.Series("all", index=time.index)
    gap_days = GAP_DAYS_BY_SPLIT[split_version]
    return expanding_window_splits(
        days, series, ["all"], HORIZON_DAYS, N_WINDOWS, gap_days=gap_days
    )


def _check_index_array(idx: np.ndarray, n_rows: int, label: str) -> None:
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise ValueError(f"{label}: 1 次元の整数配列ではありません")
    if len(idx) == 0:
        raise ValueError(f"{label}: 行が空です")
    if idx.min() < 0 or idx.max() >= n_rows:
        raise ValueError(f"{label}: 行番号が範囲外です")
    if not (np.diff(idx) > 0).all():
        raise ValueError(f"{label}: 行番号が狭義の昇順ではありません（重複または逆順）")


def verify_time_order_with_embargo(
    time: pd.Series, splits: list[Split], split_version: str = SPLIT_VERSION
) -> dict[str, object]:
    """不変条件 `split_time_order_with_embargo`。学習に使う分割そのものを検査する。

    分割は時刻だけから決まるので、まず `build_splits` で作り直した正規の分割と行番号まで完全に一致する
    ことを求める（fold の欠落・重複行・学習行の抜け・短い検証窓などはここで拒否される）。そのうえで、
    時間順、分割ごとの日数以上の embargo、検証期間の連続性と fold 間の非重複を確かめ、監査用の要約を返す。
    """
    n_rows = len(time)
    if len(splits) != N_WINDOWS:
        raise ValueError(f"fold 数が {len(splits)} で、想定の {N_WINDOWS} と違います")
    for k, (tr, va) in enumerate(splits):
        _check_index_array(tr, n_rows, f"fold {k} の学習行")
        _check_index_array(va, n_rows, f"fold {k} の検証行")
    gap_days = GAP_DAYS_BY_SPLIT[split_version]
    expected = build_splits(time, split_version)
    for k, ((tr, va), (exp_tr, exp_va)) in enumerate(zip(splits, expected, strict=True)):
        if not np.array_equal(tr, exp_tr):
            raise ValueError(f"fold {k}: 学習行が正規の分割と一致しません")
        if not np.array_equal(va, exp_va):
            raise ValueError(f"fold {k}: 検証行が正規の分割と一致しません")

    check_time_order(time.dt.floor("D"), splits, gap_days)
    folds: list[dict[str, object]] = []
    previous_end: pd.Timestamp | None = None
    for k, (tr, va) in enumerate(splits):
        if len(np.intersect1d(tr, va)) > 0:
            raise ValueError(f"fold {k}: 学習と検証に同じ行があります")
        if not np.array_equal(va, np.arange(va[0], va[-1] + 1)):
            raise ValueError(f"fold {k}: 検証行が連続した期間ではありません")
        train_end, valid_start, valid_end = time.iloc[tr.max()], time.iloc[va[0]], time.iloc[va[-1]]
        gap_minutes = (valid_start - train_end) / pd.Timedelta(minutes=1)
        if gap_minutes < gap_days * 1440:
            raise ValueError(f"fold {k}: embargo が {gap_minutes:.0f} 分しかありません")
        if previous_end is not None and not previous_end < valid_start:
            raise ValueError(f"fold {k}: 検証期間が前の fold と重なります")
        previous_end = valid_end
        folds.append(
            {
                "fold": k,
                "train_rows": len(tr),
                "valid_rows": len(va),
                "train_end": str(train_end),
                "valid_start": str(valid_start),
                "valid_end": str(valid_end),
                "gap_minutes": gap_minutes,
            }
        )
    covered = int(sum(len(va) for _, va in splits))
    return {
        "split_version": split_version,
        "gap_days": gap_days,
        "matches_canonical": True,
        "validated_rows": covered,
        "validated_share": covered / n_rows,
        "folds": folds,
    }
