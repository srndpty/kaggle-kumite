"""Phase 4E の読取専用検査。モデル学習・run 予約なし。"""

import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from cv import HORIZON_DAYS, SPLITS
from dataset import DATA_FILES
from features import BASE_COLUMNS, GAP_COLUMNS, Calendar
from pipeline import STORE, Data, Experiment, fold_inputs, load_data, rmspe
from train import EXPERIMENTS

from kumite.crossfit import Split, split_roles
from kumite.provenance import array_sha256, file_sha256, files_sha256
from kumite.timesplit import expanding_window_splits, windows

E09 = EXPERIMENTS["E09"]
PLAN = Path(__file__).with_name("audit_inputs.json")
LOG = "2d934a9e3227c4bd783e5934ec9ef93e03750cf0e339aeb9c854d870875ef32e"


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def inner(data: Data, outer: Split) -> list[Split]:
    tr, va = outer
    dates = data.train.Date
    end = dates.iloc[va].min() - pd.Timedelta(days=1)
    splits = expanding_window_splits(
        dates, data.train.Store, data.test.Store.unique(), HORIZON_DAYS, 2, end
    )
    for (a, b), (start, stop) in zip(splits, windows(end, HORIZON_DAYS, 2), strict=True):
        require(
            len(a)
            and len(b)
            and dates.iloc[b].min() == start
            and dates.iloc[b].max() == stop
            and np.isin(np.concatenate([a, b]), tr).all(),
            "内側窓の範囲",
        )
    return splits


def matrices(data: Data, split: Split, exp: Experiment):
    """売上を渡さず、検証末尾より先を除去。query は未使用。"""
    tr, va = split
    end = data.train.Date.iloc[va].max()
    n = int(data.train.Date.searchsorted(end, side="right"))
    keys = data.train[["Store", "Date"]].iloc[:n]
    x = data.x_train.iloc[:n]
    limited = Data(keys, keys.iloc[va], x, x.iloc[va], data.calendar.until(end))
    require(limited.calendar.end == end and exp.supervised is None, "予定の上限")
    a, b, _ = fold_inputs(exp, limited, np.empty(0), tr, va)
    require(list(a) == list(b) == BASE_COLUMNS + GAP_COLUMNS, "列")
    return a, b


def identity(data: Data, split: Split) -> dict[str, Any]:
    tr, va = split
    dates = data.train.Date
    return dict(
        start=str(dates.iloc[va].min().date()),
        end=str(dates.iloc[va].max().date()),
        train_end=str(dates.iloc[tr].max().date()),
        train=len(tr),
        valid=len(va),
        stores=int(data.train.Store.iloc[va].nunique()),
        tr=array_sha256(tr),
        va=array_sha256(va),
    )


def fingerprint(x: pd.DataFrame) -> str:
    return files_digest([f"{c}/{x[c].dtype}/{array_sha256(x[c].to_numpy())}" for c in x])


def files_digest(items: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def schedule_delta(data: Data, split: Split, x: pd.DataFrame) -> int:
    """診断のみ。予測期間中の予定を test 店舗に限った場合の学習行差。"""
    tr, va = split
    start = data.train.Date.iloc[va].min()
    end = data.train.Date.iloc[va].max()
    timeline = data.calendar.timeline
    observed = (timeline.Date < start) | timeline.Store.isin(data.test.Store)
    restricted = Calendar(timeline[observed].reset_index(drop=True))
    gaps = E09.gaps
    if gaps is None:
        raise ValueError("E09のgap欠落")
    limited = restricted.gaps_for(data.train.iloc[tr], gaps, end)
    return int(np.any(x[GAP_COLUMNS].to_numpy() != limited, axis=1).sum())


def inspect(data: Data) -> dict[str, Any]:
    require(file_sha256(STORE.log_path) == LOG, "旧ログ")
    r = STORE.record("E09")
    splits = data.splits("time")
    y = data.y
    roles = split_roles(len(y), splits)
    require(
        files_sha256(DATA_FILES) == r.data_hash and array_sha256(roles) == r.split_hash,
        "原本・分割",
    )
    require(
        r.split_version == SPLITS["time"][0]
        and r.model == E09.model
        and r.params == E09.params
        and r.data_version == E09.data_version
        and r.seed == 42
        and r.metric == "rmspe"
        and not r.greater_is_better,
        "E09条件",
    )
    folder = STORE.runs_dir / "E09"
    for name, digest in r.artifacts.items():
        require(file_sha256(folder / name) == digest, name)
    oof = STORE.load_array("E09", "oof.npy")
    mask = (roles == 2).any(axis=0)
    require(
        oof.shape == y.shape and np.isnan(oof[~mask]).all() and np.isfinite(oof[mask]).all(),
        "対象行",
    )
    scores = [rmspe(y[v], oof[v]) for _, v in splits] + [rmspe(y[mask], oof[mask])]
    require(np.allclose(scores, [*r.fold_scores, r.oof_score], rtol=0, atol=1e-14), "保存OOF")
    groups = [[*inner(data, s), s] for s in splits]
    details = {}
    schedule = {}
    for group in groups:
        for s in group:
            tr, va = s
            info = identity(data, s)
            if info["start"] in details:
                require(
                    details[info["start"]]["va"] == info["va"]
                    and details[info["start"]]["tr"] == info["tr"],
                    "窓の対応",
                )
                continue
            a, b = matrices(data, s, E09)
            orig_a, orig_b, _ = fold_inputs(E09, data, y, tr, va)
            require(a.equals(orig_a) and b.equals(orig_b), "E09と打ち切り暦の差")
            schedule[info["start"]] = schedule_delta(data, s, a)
            details[info["start"]] = dict(**info, x_train=fingerprint(a), x_valid=fingerprint(b))
    keys = np.column_stack(
        [
            data.train.Date.to_numpy(dtype="datetime64[D]").astype("int64"),
            data.train.Store.to_numpy(dtype="int64"),
        ]
    )
    return dict(
        log=LOG,
        data=r.data_hash,
        raw={p.name: file_sha256(p) for p in DATA_FILES},
        split=r.split_hash,
        keys=array_sha256(keys),
        target=array_sha256(y),
        valid=array_sha256(np.flatnonzero(mask)),
        rows=len(y),
        evaluated=int(mask.sum()),
        scores=scores,
        artifacts=r.artifacts,
        folds=json.loads((folder / "fold_info.json").read_bytes()),
        windows=details,
        schedule_delta=schedule,
        groups=[[identity(data, s)["start"] for s in group] for group in groups],
        versions={p: version(p) for p in ["numpy", "pandas", "lightgbm", "scikit-learn"]},
        python=platform.python_version(),
        system=platform.system(),
    )


if __name__ == "__main__":
    result = inspect(load_data())
    print(json.dumps(result, indent=2))
    if PLAN.exists():
        require(result == json.loads(PLAN.read_bytes()), "計画との相違")
