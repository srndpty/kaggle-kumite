"""breath 内で閉じた特徴量と、学習 breath だけで fit する標準化。

特徴量はどれも、その breath の入力（R, C, time_step, u_in, u_out）だけから作る。pressure は使わず、
他の breath の値も使わない。test でも breath の全 80 時刻の入力が与えられるので、breath 内の
未来の時刻の入力（後方ラグ・breath 全体の統計）を使ってよい。採点に使うのは pressure の予測だけである。

標準化（系列モデル用）の平均と標準偏差は、fold の学習 breath だけで決める。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from data import STEPS, Breaths

LAGS = (1, 2, 3)

FEATURE_NAMES: tuple[str, ...] = (
    "R",
    "C",
    "time_step",
    "u_in",
    "u_out",
    "step_index",
    "u_in_volume",  # u_in の時間積分（breath 内の累積）。容積の代理
    "u_in_cumsum",
    "u_in_diff",
    *(f"u_in_lag{k}" for k in LAGS),
    *(f"u_in_lead{k}" for k in LAGS),
    "u_in_breath_mean",
    "u_in_breath_max",
    "u_in_insp_mean",  # 吸気区間（u_out == 0）の u_in の平均
    "insp_steps",  # 吸気区間の時刻数
)


def _shift(v: np.ndarray, k: int) -> np.ndarray:
    """breath 内で k 時刻ずらす（k > 0 で過去の値）。端は端の値で埋める。"""
    out = np.empty_like(v)
    if k > 0:
        out[:, k:] = v[:, :-k]
        out[:, :k] = v[:, :1]
    else:
        out[:, :k] = v[:, -k:]
        out[:, k:] = v[:, -1:]
    return out


RC_ONEHOT_NAMES: tuple[str, ...] = ("R_5", "R_20", "R_50", "C_10", "C_20", "C_50")


def feature_names(rc_onehot: bool = False) -> tuple[str, ...]:
    """rc_onehot なら、数値の R・C の 2 列を one-hot の 6 列に置き換える（P6、上位解法の着眼点）。"""
    return (*RC_ONEHOT_NAMES, *FEATURE_NAMES[2:]) if rc_onehot else FEATURE_NAMES


def build_features(b: Breaths, rc_onehot: bool = False) -> np.ndarray:
    """(n_breath, STEPS, len(feature_names(rc_onehot))) の float32 配列。各 breath の入力だけから作る。"""
    n = len(b.breath_id)
    dt = np.diff(b.time_step, axis=1, prepend=0.0)
    insp = b.u_out == 0
    insp_steps = insp.sum(1, keepdims=True).astype(np.float64)
    if rc_onehot:
        rc_columns = [
            np.repeat((b.r == v)[:, None], STEPS, 1).astype(np.float64) for v in (5, 20, 50)
        ] + [np.repeat((b.c == v)[:, None], STEPS, 1).astype(np.float64) for v in (10, 20, 50)]
        if (
            not (np.stack(rc_columns[:3]).sum(0) == 1).all()
            or not (np.stack(rc_columns[3:]).sum(0) == 1).all()
        ):
            raise ValueError("R・C が想定のカテゴリ（R 5/20/50、C 10/20/50）以外の値を含みます")
    else:
        rc_columns = [
            np.repeat(b.r[:, None], STEPS, 1).astype(np.float64),
            np.repeat(b.c[:, None], STEPS, 1).astype(np.float64),
        ]
    columns: list[np.ndarray] = [
        *rc_columns,
        b.time_step,
        b.u_in,
        b.u_out.astype(np.float64),
        np.broadcast_to(np.arange(STEPS, dtype=np.float64), (n, STEPS)),
        np.cumsum(b.u_in * dt, axis=1),
        np.cumsum(b.u_in, axis=1),
        b.u_in - _shift(b.u_in, 1),
        *(_shift(b.u_in, k) for k in LAGS),
        *(_shift(b.u_in, -k) for k in LAGS),
        np.repeat(b.u_in.mean(1, keepdims=True), STEPS, 1),
        np.repeat(b.u_in.max(1, keepdims=True), STEPS, 1),
        np.repeat((b.u_in * insp).sum(1, keepdims=True) / insp_steps, STEPS, 1),
        np.repeat(insp_steps, STEPS, 1),
    ]
    x = np.stack(columns, axis=-1).astype(np.float32)
    if x.shape[-1] != len(feature_names(rc_onehot)):
        raise AssertionError("feature_names と特徴量の列数が一致しません")
    if not np.isfinite(x).all():
        raise ValueError("特徴量に NaN/Inf があります")
    return x


@dataclass(frozen=True)
class Standardizer:
    """学習 breath の全時刻で求めた列ごとの平均と標準偏差。"""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x_train: np.ndarray) -> Standardizer:
        flat = x_train.reshape(-1, x_train.shape[-1]).astype(np.float64)
        std = flat.std(0)
        return cls(mean=flat.mean(0), std=np.where(std > 0, std, 1.0))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.mean.astype(np.float64).tobytes())
        h.update(self.std.astype(np.float64).tobytes())
        return h.hexdigest()
