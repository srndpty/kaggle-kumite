"""特徴量の前処理。状態（残す列など）は fold の学習行だけで決める。

- 重複列の除去（全実験で共通）: 学習行で値が完全に一致する列は、先に出た列だけを残す
- ドリフト列の除外（H1）: 学習行を時刻で前半・後半に分け、平均の差を学習行の標準偏差で割った値が
  閾値を超える列を除く
- 市場 5 列の不均衡特徴（H4）: 行の中だけで計算する（他の行・ラベルを使わない）
- 相関クラスタの代表列（P6、1 位解法の着眼点）: 学習行での |相関| が閾値以上の列をまとめ、
  クラスタ内の |相関| の和が最大の列（medoid）だけを残す
- 標準化（線形モデル・MLP 用）: 学習行の平均と標準偏差で標準化し、±5 で切る

どの処理も label を使わない。検証行・test 行の特徴量も使わない。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import numpy as np
from data import FEATURES, MARKET_FEATURES

_EPS = 1e-9
STANDARD_CLIP = 5.0
MARKET_DERIVED = (
    "flow_imbalance",  # (buy - sell) / (buy + sell)
    "book_imbalance",  # (bid - ask) / (bid + ask)
    "buy_share",  # buy / volume
    "log_volume",
    "log_book_depth",  # log1p(bid + ask)
)


@dataclass(frozen=True)
class FeatureSpec:
    drift_threshold: float | None  # None なら除外しない
    add_market_features: bool
    cluster_threshold: float | None = None  # None ならクラスタで絞らない
    standardize: bool = False

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "drift_threshold": self.drift_threshold,
            "add_market_features": self.add_market_features,
        }
        # P6 で足した項目は既定値以外のときだけ出す（P4 の run の計画ハッシュを変えない）
        if self.cluster_threshold is not None:
            out["cluster_threshold"] = self.cluster_threshold
        if self.standardize:
            out["standardize"] = True
        return out


@dataclass(frozen=True)
class Preprocessor:
    keep: np.ndarray  # 残す元の列番号（昇順、int64）
    duplicated: tuple[str, ...]
    drifted: tuple[str, ...]
    add_market_features: bool
    clustered_out: tuple[str, ...] = ()
    mean: np.ndarray | None = None  # 標準化する場合の学習行の平均（transform 後の列順）
    std: np.ndarray | None = None

    @property
    def names(self) -> tuple[str, ...]:
        base = tuple(FEATURES[j] for j in self.keep)
        return base + (MARKET_DERIVED if self.add_market_features else ())

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = x[:, self.keep]
        if self.add_market_features:
            out = np.concatenate([out, market_features(x)], axis=1)
        if self.mean is not None and self.std is not None:
            out = np.clip((out - self.mean) / self.std, -STANDARD_CLIP, STANDARD_CLIP)
        return np.ascontiguousarray(out, dtype=np.float32)

    def state(self) -> dict[str, object]:
        """前処理の状態（監査・不変条件の比較用）。"""
        return {
            "keep": self.keep.tolist(),
            "duplicated": list(self.duplicated),
            "drifted": list(self.drifted),
            "add_market_features": self.add_market_features,
            **({"clustered_out": list(self.clustered_out)} if self.clustered_out else {}),
            **(
                {}
                if self.mean is None or self.std is None
                else {"scaler_sha": _sha(np.concatenate([self.mean, self.std]))}
            ),
        }


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def market_features(x: np.ndarray) -> np.ndarray:
    idx = {name: FEATURES.index(name) for name in MARKET_FEATURES}
    bid, ask = x[:, idx["bid_qty"]].astype(np.float64), x[:, idx["ask_qty"]].astype(np.float64)
    buy, sell = x[:, idx["buy_qty"]].astype(np.float64), x[:, idx["sell_qty"]].astype(np.float64)
    volume = x[:, idx["volume"]].astype(np.float64)
    out = np.stack(
        [
            (buy - sell) / (buy + sell + _EPS),
            (bid - ask) / (bid + ask + _EPS),
            buy / (volume + _EPS),
            np.log1p(np.maximum(volume, 0.0)),
            np.log1p(np.maximum(bid + ask, 0.0)),
        ],
        axis=1,
    )
    if not np.isfinite(out).all():
        raise ValueError("市場特徴に NaN/Inf があります")
    return out.astype(np.float32)


def duplicated_columns(x: np.ndarray) -> np.ndarray:
    """値が先に出た列と完全に一致する列の番号。"""
    seen: dict[bytes, list[int]] = {}
    dup: list[int] = []
    for j in range(x.shape[1]):
        col = np.ascontiguousarray(x[:, j])
        key = col.tobytes()
        candidates = seen.setdefault(key, [])
        if candidates:
            dup.append(j)  # バイト列が一致すれば値も一致する
        else:
            candidates.append(j)
    return np.array(dup, dtype=np.int64)


def drift_scores(x: np.ndarray) -> np.ndarray:
    """学習行（時刻順）を前半・後半に分けた平均の差 / 学習行の標準偏差。"""
    half = len(x) // 2
    first = x[:half].astype(np.float64).mean(0)
    second = x[half:].astype(np.float64).mean(0)
    std = x.astype(np.float64).std(0)
    return np.abs(second - first) / np.where(std > 0, std, 1.0)


def abs_correlation(x: np.ndarray) -> np.ndarray:
    """列どうしの |Pearson 相関|。定数列は他の列と相関 0 とする。"""
    z = x.astype(np.float64)
    z -= z.mean(0)
    norm = np.sqrt((z * z).sum(0))
    z /= np.where(norm > 0, norm, 1.0)
    return np.abs(z.T @ z)


def correlation_medoids(corr: np.ndarray, threshold: float) -> np.ndarray:
    """|相関| >= threshold を辺とする貪欲クラスタリング。各クラスタの medoid の位置（昇順）。

    未割り当ての列のうち、未割り当ての隣接列が最も多い列（同数なら番号の小さい列）を種にし、
    種とその未割り当ての隣接列を 1 つのクラスタにする。medoid はクラスタ内の |相関| の和が最大の列。
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"cluster_threshold {threshold} は (0, 1) の範囲")
    adj = corr >= threshold
    unassigned = np.ones(len(corr), dtype=bool)
    medoids: list[int] = []
    while unassigned.any():
        degree = (adj & unassigned[None, :]).sum(1)
        degree[~unassigned] = -1
        seed = int(np.argmax(degree))
        members = np.flatnonzero(adj[seed] & unassigned)
        members = np.union1d(members, [seed])
        within = corr[np.ix_(members, members)].sum(1)
        medoids.append(int(members[int(np.argmax(within))]))
        unassigned[members] = False
    return np.array(sorted(medoids), dtype=np.int64)


def fit_preprocessor(x_train: np.ndarray, spec: FeatureSpec) -> Preprocessor:
    """x_train は fold の学習行（時刻の昇順）だけを渡す。"""
    n_cols = len(FEATURES)
    if x_train.ndim != 2 or x_train.shape[1] != n_cols:
        raise ValueError(f"学習行の形状 {x_train.shape} が (N, {n_cols}) ではありません")
    dup = duplicated_columns(x_train)
    keep_mask = np.ones(n_cols, dtype=bool)
    keep_mask[dup] = False
    drifted: list[int] = []
    if spec.drift_threshold is not None:
        scores = drift_scores(x_train)
        drifted = [int(j) for j in np.flatnonzero(keep_mask) if scores[j] > spec.drift_threshold]
        keep_mask[drifted] = False
    clustered_out: list[int] = []
    if spec.cluster_threshold is not None:
        cand = np.flatnonzero(keep_mask)
        medoids = cand[
            correlation_medoids(abs_correlation(x_train[:, cand]), spec.cluster_threshold)
        ]
        clustered_out = [int(j) for j in cand if j not in set(medoids.tolist())]
        keep_mask[clustered_out] = False
    pre = Preprocessor(
        keep=np.flatnonzero(keep_mask).astype(np.int64),
        duplicated=tuple(FEATURES[j] for j in dup),
        drifted=tuple(FEATURES[j] for j in drifted),
        add_market_features=spec.add_market_features,
        clustered_out=tuple(FEATURES[j] for j in clustered_out),
    )
    if not spec.standardize:
        return pre
    raw = pre.transform(x_train).astype(np.float64)
    std = raw.std(0)
    return replace(pre, mean=raw.mean(0), std=np.where(std > 0, std, 1.0))
