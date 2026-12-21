"""pressure の格子への丸め（H3）と、丸める前の生予測の検査。

EDA で、train の pressure は間隔 0.0703 の等間隔格子に乗る 950 個の値だけを取ることを確かめた。
格子（原点・間隔・最小・最大）は fold の学習 breath の pressure だけから求める。検証 breath と test の
pressure は使わない。採用する後処理 `snap` は、学習値の範囲に収めてから最も近い格子点へ移す。
H3 で clip と丸めの効果を切り分けるため、`clip`（範囲だけ）と `round_only`（丸めだけ）も用意する。

適用順序（P3 で固定）: fold モデルの生予測を平均してから丸める（丸めてから平均しない）。OOF は各 fold の
生予測を、その fold の学習 breath で求めた格子で丸める。test は fold 平均の生予測を、train 全 breath の
格子で丸める（5 fold の格子が一致することは P2 の監査で確認済み）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID_TOLERANCE = 1e-6  # 学習値が格子からずれてよい相対誤差（間隔に対する比）


@dataclass(frozen=True)
class PressureGrid:
    origin: float
    step: float
    n_points: int

    @classmethod
    def fit(cls, pressure_train: np.ndarray) -> PressureGrid:
        """学習 breath の pressure から格子を求める。等間隔に乗らなければ ValueError にする。"""
        values = np.unique(pressure_train)
        if len(values) < 2:
            raise ValueError("格子を決めるには 2 種類以上の pressure が必要です")
        step = float(np.median(np.diff(values)))
        origin = float(values[0])
        pos = (values - origin) / step
        offgrid = float(np.abs(pos - np.round(pos)).max())
        if offgrid > GRID_TOLERANCE:
            raise ValueError(
                f"学習の pressure が等間隔の格子に乗りません（最大のずれ {offgrid:.2e}）"
            )
        return cls(origin=origin, step=step, n_points=int(np.round(pos.max())) + 1)

    @property
    def low(self) -> float:
        return self.origin

    @property
    def high(self) -> float:
        return self.origin + (self.n_points - 1) * self.step

    def clip(self, pred: np.ndarray) -> np.ndarray:
        """学習値の範囲 [low, high] に収めるだけ（格子には丸めない）。H3 の切り分け用。"""
        return np.clip(pred, self.low, self.high)

    def round_only(self, pred: np.ndarray) -> np.ndarray:
        """最も近い格子点へ丸めるだけ（範囲外は範囲外の格子点のまま）。H3 の切り分け用。"""
        return self.origin + np.round((pred - self.origin) / self.step) * self.step

    def snap(self, pred: np.ndarray) -> np.ndarray:
        """採用する後処理: 範囲に収めてから最も近い格子点へ丸める（clip と丸めの合成）。"""
        idx = np.clip(np.round((pred - self.origin) / self.step), 0, self.n_points - 1)
        return self.origin + idx * self.step

    def to_dict(self) -> dict[str, float | int]:
        return {"origin": self.origin, "step": self.step, "n_points": self.n_points}


def check_raw_predictions(pred: np.ndarray, u_out: np.ndarray) -> dict[str, object]:
    """不変条件 `pre_postprocess`。丸める前の生予測を検査する。

    丸めは範囲外の値を端の格子点に寄せて隠すので、その前に確かめる。
    - 全時刻: 形状と有限性（採点されない呼気区間も NaN/Inf を許さない）
    - 採点対象（u_out == 0）の時刻: 物理的に起こらない値 [-20, 100] を外れない
    吸気区間だけで学習するモデル（H1）は呼気区間の出力が最適化されないので、範囲の検査は採点対象だけにする。
    """
    if pred.shape != u_out.shape or pred.ndim != 2:
        raise ValueError(f"生予測の形状 {pred.shape} が u_out {u_out.shape} と違います")
    if not np.isfinite(pred).all():
        raise ValueError("生予測に NaN/Inf があります")
    scored = pred[u_out == 0]
    lo, hi = float(scored.min()), float(scored.max())
    if lo < -20.0 or hi > 100.0:
        raise ValueError(
            f"採点対象の生予測が想定の範囲 [-20, 100] を外れています: [{lo:.2f}, {hi:.2f}]"
        )
    return {"scored_min": lo, "scored_max": hi}


def clip_counts(pred: np.ndarray, u_out: np.ndarray, grid: PressureGrid) -> dict[str, int]:
    """採点対象の生予測のうち、snap の clip で値が動く件数（範囲の下・上）。"""
    scored = pred[u_out == 0]
    half = grid.step / 2
    return {
        "below": int((scored < grid.low - half).sum()),
        "above": int((scored > grid.high + half).sum()),
        "scored": int(scored.size),
    }


# --- P 制御の照合（P6、1 位・2 位の着眼点の最も単純な形） ---

# 1 位・2 位の writeup にある P 制御器の係数の候補（2 位は 0.01 を含めて 20 個）と目標圧力の候補
P_COEFS = (
    0.01,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
)
P_TARGETS = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0)
MATCH_TOLERANCE = 1e-8  # 格子の位置（間隔を単位にした値）からのずれの合計


P_CANDIDATES = tuple(
    (kt, kp) for kt in P_TARGETS for kp in P_COEFS
)  # 照合する順（先に一致した方を使う）


def p_match_region(u_out: np.ndarray) -> np.ndarray:
    """照合する時刻: 吸気区間の 2 時刻目から最後の吸気時刻まで。"""
    insp_len = (u_out == 0).sum(1)
    steps = np.arange(u_out.shape[1])[None, :]
    return (steps >= 1) & (steps < insp_len[:, None])


def p_control_positions(u_in: np.ndarray, kt: float, kp: float, grid: PressureGrid) -> np.ndarray:
    """P 制御 `pressure = kt - u_in / kp` の値を、格子の位置（間隔を単位にした値）で表したもの。"""
    return (kt - u_in / kp - grid.origin) / grid.step


def p_controller_hits(u_in: np.ndarray, u_out: np.ndarray, grid: PressureGrid) -> np.ndarray:
    """(len(P_CANDIDATES), n_breath) の真偽。候補 (kt, kp) の式が照合区間のすべてで格子に厳密に乗るか。"""
    region = p_match_region(u_out)
    hits = np.zeros((len(P_CANDIDATES), u_in.shape[0]), dtype=bool)
    for j, (kt, kp) in enumerate(P_CANDIDATES):
        pos = p_control_positions(u_in, kt, kp, grid)
        off = np.where(region, np.abs(pos - np.round(pos)), 0.0).sum(1)
        inside = np.where(region, (pos > -0.5) & (pos < grid.n_points - 0.5), True).all(1)
        hits[j] = (off < MATCH_TOLERANCE) & inside & (region.sum(1) > 0)
    return hits


def p_control_values(
    u_in: np.ndarray, u_out: np.ndarray, grid: PressureGrid, candidate: np.ndarray
) -> np.ndarray:
    """breath ごとに選んだ候補（P_CANDIDATES の添字。-1 は照合なし）の照合値。照合しない要素は NaN。"""
    region = p_match_region(u_out)
    values = np.full(u_in.shape, np.nan)
    for j in np.unique(candidate[candidate >= 0]):
        rows = candidate == j
        kt, kp = P_CANDIDATES[int(j)]
        pos = p_control_positions(u_in[rows], kt, kp, grid)
        values[rows] = np.where(region[rows], grid.origin + np.round(pos) * grid.step, np.nan)
    return values


def p_controller_match(
    u_in: np.ndarray, u_out: np.ndarray, grid: PressureGrid
) -> tuple[np.ndarray, np.ndarray]:
    """P 制御 `pressure = kt - u_in / kp` が吸気区間の 2 時刻目以降で格子に厳密に乗る breath を探す。

    pressure は使わない（u_in・u_out と、学習 breath から求めた格子だけを使う）。見つかった breath では、
    吸気区間の 2 時刻目から最後の吸気時刻までの値を、その式の値（格子点）で置き換える。最初の時刻は
    制御器の出力と同時の観測ではないので照合しない（1 位の writeup と同じ扱い）。複数の候補が一致する
    breath は P_CANDIDATES の順で先の候補を使う（一致の重なりは analyze.py の --pmatch で数える）。

    戻り値: (置き換える値。照合しなかった要素は NaN, 置き換える要素の真偽)
    """
    hits = p_controller_hits(u_in, u_out, grid)
    candidate = np.where(hits.any(0), hits.argmax(0), -1)
    values = p_control_values(u_in, u_out, grid, candidate)
    return values, np.isfinite(values)


def postprocess_predictions(
    raw: np.ndarray, u_in: np.ndarray, u_out: np.ndarray, grid: PressureGrid, mode: str
) -> tuple[np.ndarray, dict[str, object]]:
    """後処理の共通入口（CV の OOF・test・export のすべてで同じ関数を使う）。

    - none: 生予測のまま
    - snap: 範囲に収めて格子へ丸める
    - pmatch_snap: snap の後、P 制御の照合で見つかった時刻を照合値で置き換える
    """
    if mode == "none":
        return raw.copy(), {"mode": mode}
    if mode not in ("snap", "pmatch_snap"):
        raise ValueError(f"未知の後処理: {mode}")
    out = grid.snap(raw)
    info: dict[str, object] = {"mode": mode, "clip_counts": clip_counts(raw, u_out, grid)}
    if mode == "pmatch_snap":
        values, replace_mask = p_controller_match(u_in, u_out, grid)
        out[replace_mask] = values[replace_mask]
        scored = u_out == 0
        info["pmatch"] = {
            "breaths": int(replace_mask.any(1).sum()),
            "replaced_scored": int((replace_mask & scored).sum()),
            "scored": int(scored.sum()),
        }
    return out, info
