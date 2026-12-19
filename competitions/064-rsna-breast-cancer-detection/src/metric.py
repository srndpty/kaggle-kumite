"""#064 公式評価指標 probabilistic F1 (pF1) と補助指標、集約、閾値契約、グループ bootstrap。"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from folds import validate_patient_folds
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from kumite.provenance import array_sha256


@dataclass(frozen=True)
class MetricBundle:
    """pF1（主指標）および順位・較正の補助指標。"""

    pf1: float
    roc_auc: float
    pr_auc: float
    brier: float
    n_samples: int
    n_positives: int

    def to_dict(self) -> dict[str, float | int | str | None]:
        out: dict[str, float | int | str | None] = {
            "pf1": self.pf1,
            "roc_auc": None if math.isnan(self.roc_auc) else self.roc_auc,
            "pr_auc": None if math.isnan(self.pr_auc) else self.pr_auc,
            "brier": self.brier,
            "n_samples": self.n_samples,
            "n_positives": self.n_positives,
        }
        if self.n_positives == 0 or self.n_positives == self.n_samples:
            out["reason"] = "single_class"
        return out


def validate_binary_targets(y_true: np.ndarray) -> np.ndarray:
    """二値正解（0/1）の形状・型・値を検証して float64 配列を返す。"""
    arr = np.asarray(y_true)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"1 次元の非空正解配列が必要です: shape={arr.shape}")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError("正解ラベルは 0 または 1 のみ許可されます")
    return arr.astype(np.float64)


def validate_probabilities(y_pred: np.ndarray) -> np.ndarray:
    """予測確率の有限性と [0, 1] 範囲を検証して float64 配列を返す（クリップ前境界）。"""
    arr = np.asarray(y_pred, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"1 次元の非空予測配列が必要です: shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("予測確率に NaN または Inf が含まれます")
    if (arr < 0.0).any() or (arr > 1.0).any():
        raise ValueError(
            f"予測確率が [0, 1] の範囲外です: min={float(arr.min()):.6g}, max={float(arr.max()):.6g}"
        )
    return arr


def probabilistic_f1(y_true: np.ndarray, y_pred: np.ndarray, *, beta: float = 1.0) -> float:
    """RSNA Breast Cancer Detection 公式 probabilistic F1 (pF1) を計算する。

    pTP = sum(y_true * y_pred), pFP = sum((1 - y_true) * y_pred), cTP = sum(y_true).
    beta=1 のとき pF1 = 2 * pTP / (cTP + sum(y_pred))。分母が 0 の場合は 0.0。
    """
    if beta <= 0.0:
        raise ValueError(f"beta は正の数が必要です: {beta}")
    t = validate_binary_targets(y_true)
    p = validate_probabilities(y_pred)
    if t.shape != p.shape:
        raise ValueError(f"正解と予測の形が一致しません: {t.shape} vs {p.shape}")

    c_tp = float(t.sum())
    if c_tp == 0.0:
        return 0.0
    p_tp = float(np.dot(t, p))
    pred_sum = float(p.sum())
    if pred_sum == 0.0 or p_tp == 0.0:
        return 0.0
    p_prec = p_tp / pred_sum
    p_rec = p_tp / c_tp
    beta_sq = beta * beta
    denom = beta_sq * p_prec + p_rec
    if denom == 0.0:
        return 0.0
    return float((1.0 + beta_sq) * (p_prec * p_rec) / denom)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> MetricBundle:
    """pF1 に加え、順位指標（ROC-AUC / PR-AUC）と較正指標（Brier）を計算する。"""
    t = validate_binary_targets(y_true)
    p = validate_probabilities(y_pred)
    if t.shape != p.shape:
        raise ValueError(f"正解と予測の形が一致しません: {t.shape} vs {p.shape}")
    pf1 = probabilistic_f1(t, p)
    n_pos = int(t.sum())
    if n_pos == 0 or n_pos == len(t):
        roc = float("nan")
        pr = float("nan")
    else:
        roc = float(roc_auc_score(t, p))
        pr = float(average_precision_score(t, p))
    brier = float(brier_score_loss(t, p))
    return MetricBundle(
        pf1=pf1,
        roc_auc=roc,
        pr_auc=pr,
        brier=brier,
        n_samples=len(t),
        n_positives=n_pos,
    )


def aggregate_by_prediction_id(
    prediction_ids: np.ndarray,
    scores: np.ndarray,
    *,
    method: str = "mean",
    expected_ids: np.ndarray | None = None,
    patient_ids: np.ndarray | None = None,
    image_ids: np.ndarray | None = None,
    expected_metadata: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """画像単位確率を `prediction_id` 単位へ集約し、昇順 ID と集約値（float64）を返す。

    集約前に全画像スコアが有限かつ `[0, 1]` の範囲内であることを強制する（不正値の相殺防止）。
    `patient_ids` / `image_ids` / `expected_metadata` を渡した場合、`(patient_id, image_id)` の
    重複・欠損および `prediction_id` 対応が正本メタデータと完全一致することも検証する。
    """
    ids = np.asarray(prediction_ids)
    vals = validate_probabilities(scores)
    if ids.ndim != 1 or ids.shape != vals.shape:
        raise ValueError(f"prediction_ids と scores の形が不正です: {ids.shape} vs {vals.shape}")
    if method not in ("mean", "max"):
        raise ValueError(f"未対応の集約方法です: {method!r}")

    if expected_metadata is not None:
        if patient_ids is None or image_ids is None:
            raise ValueError("expected_metadata 指定時は patient_ids と image_ids も必須です")
        p_arr = np.asarray(patient_ids)
        i_arr = np.asarray(image_ids)
        if p_arr.shape != vals.shape or i_arr.shape != vals.shape:
            raise ValueError("patient_ids / image_ids と scores の形が一致しません")
        actual_triples = list(zip(p_arr.tolist(), i_arr.tolist(), ids.tolist(), strict=True))
        if len(actual_triples) != len(set((p, i) for p, i, _ in actual_triples)):
            raise ValueError("入力画像 (patient_id, image_id) に重複があります")

        req_cols = {"patient_id", "image_id", "prediction_id"}
        if not req_cols.issubset(expected_metadata.columns):
            raise ValueError(f"expected_metadata に必須列が不足しています: {sorted(req_cols)}")
        exp_triples = list(
            zip(
                expected_metadata["patient_id"].tolist(),
                expected_metadata["image_id"].tolist(),
                expected_metadata["prediction_id"].astype(str).tolist(),
                strict=True,
            )
        )
        if len(exp_triples) != len({(p, i) for p, i, _ in exp_triples}):
            raise ValueError("正本 expected_metadata の (patient_id, image_id) に重複があります")
        if set(actual_triples) != set(exp_triples):
            missing = len(set(exp_triples) - set(actual_triples))
            extra = len(set(actual_triples) - set(exp_triples))
            raise ValueError(
                f"画像メタデータ対応が正本と一致しません（ビュー欠損・余剰・ID不一致）: "
                f"missing={missing}, extra={extra}"
            )
        if expected_ids is None:
            expected_ids = expected_metadata["prediction_id"].astype(str).unique()

    frame = pd.DataFrame({"prediction_id": ids, "score": vals})
    grouped = frame.groupby("prediction_id", sort=True)["score"]
    agg = grouped.mean() if method == "mean" else grouped.max()
    out_ids = agg.index.to_numpy()
    out_vals = agg.to_numpy(dtype=np.float64)

    if expected_ids is not None:
        exp = np.sort(np.asarray(expected_ids))
        if len(exp) != len(np.unique(exp)):
            raise ValueError("expected_ids に重複があります")
        if out_ids.shape != exp.shape or not np.array_equal(out_ids, exp):
            missing_ids = set(exp.tolist()) - set(out_ids.tolist())
            extra_ids = set(out_ids.tolist()) - set(exp.tolist())
            raise ValueError(
                f"集約後の prediction_id が一致しません: missing={len(missing_ids)}, extra={len(extra_ids)}"
            )
    return out_ids, out_vals


def aggregate_strict_prediction_id(
    prediction_ids: np.ndarray,
    scores: np.ndarray,
    *,
    patient_ids: np.ndarray,
    image_ids: np.ndarray,
    expected_metadata: pd.DataFrame,
    method: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """本番 CV・再採点・Export 用の厳密集約ラッパー（正本メタデータ必須）。"""
    return aggregate_by_prediction_id(
        prediction_ids,
        scores,
        method=method,
        patient_ids=patient_ids,
        image_ids=image_ids,
        expected_metadata=expected_metadata,
    )


def find_best_pf1_threshold(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """二値化（`y_pred >= threshold`）pF1 を最大化する閾値を $O(n \\log n)$ で厳密探索する。

    - 全陰性予測（`threshold = nextafter(1.0, 2.0)` → F1=0.0）および全陽性予測を含む。
    - 同一予測値はまとめて陽性化する。
    - 同点（tie-break）は **より大きい閾値**（より保守的・偽陽性が少ない側）を優先する。
    """
    t = validate_binary_targets(y_true)
    p = validate_probabilities(y_pred)
    if t.shape != p.shape:
        raise ValueError(f"正解と予測の形が一致しません: {t.shape} vs {p.shape}")

    total_pos = float(t.sum())
    all_neg_th = float(np.nextafter(1.0, 2.0))
    if total_pos == 0.0:
        return all_neg_th, 0.0

    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    t_sorted = t[order]
    cum_tp = np.cumsum(t_sorted, dtype=np.float64)

    # 同一予測値ブロックの末尾位置
    change = np.flatnonzero(np.diff(p_sorted) != 0.0)
    ends = np.append(change, len(p_sorted) - 1)

    best_score = 0.0
    best_th = all_neg_th
    for end in ends:
        k = float(end + 1)
        tp = float(cum_tp[end])
        score = (2.0 * tp) / (k + total_pos) if tp > 0.0 else 0.0
        th = float(p_sorted[end])
        # 降順走査のため、厳密に上回る場合のみ更新すれば tie-break は自動的に「より大きい閾値」
        if score > best_score:
            best_score = score
            best_th = th
    return best_th, best_score


def _records_sha256(rows: list[str]) -> str:
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ThresholdFitEvidence:
    """外側学習側・乳房単位 OOF のみでの閾値決定証跡（`threshold_fit_train_only` 再監査用）。"""

    fold: int
    aggregation: str
    threshold: float
    inner_pf1: float
    n_train_patients: int
    n_train_breasts: int
    n_train_images: int
    outer_split_hash: str
    inner_split_hash: str
    image_oof_records_sha256: str
    breast_oof_records_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "fold": self.fold,
            "aggregation": self.aggregation,
            "threshold": self.threshold,
            "inner_pf1": self.inner_pf1,
            "n_train_patients": self.n_train_patients,
            "n_train_breasts": self.n_train_breasts,
            "n_train_images": self.n_train_images,
            "outer_split_hash": self.outer_split_hash,
            "inner_split_hash": self.inner_split_hash,
            "image_oof_records_sha256": self.image_oof_records_sha256,
            "breast_oof_records_sha256": self.breast_oof_records_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ThresholdFitEvidence:
        return cls(
            fold=int(str(data["fold"])),
            aggregation=str(data["aggregation"]),
            threshold=float(str(data["threshold"])),
            inner_pf1=float(str(data["inner_pf1"])),
            n_train_patients=int(str(data["n_train_patients"])),
            n_train_breasts=int(str(data["n_train_breasts"])),
            n_train_images=int(str(data["n_train_images"])),
            outer_split_hash=str(data["outer_split_hash"]),
            inner_split_hash=str(data["inner_split_hash"]),
            image_oof_records_sha256=str(data["image_oof_records_sha256"]),
            breast_oof_records_sha256=str(data["breast_oof_records_sha256"]),
        )


def fit_fold_threshold_train_only(
    *,
    fold: int,
    train_df: pd.DataFrame,
    outer_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    outer_fold_ids: np.ndarray,
    inner_oof_df: pd.DataFrame,
    aggregation: str = "mean",
) -> ThresholdFitEvidence:
    """外側学習行の正本メタデータと内側 OOF を一体照合し、乳房単位で閾値を確定する。

    `inner_oof_df` 必須列: `patient_id`, `image_id`, `prediction_id`, `inner_fold`, `raw_prob`。
    """
    validate_patient_folds(train_df, list(outer_splits), outer_fold_ids)
    if not (0 <= fold < len(outer_splits)):
        raise ValueError(f"fold が範囲外です: {fold}")
    tr_idx, va_idx = outer_splits[fold]
    outer_train_df = train_df.iloc[tr_idx].copy()
    if "prediction_id" not in outer_train_df.columns:
        outer_train_df["prediction_id"] = (
            outer_train_df["patient_id"].astype(str)
            + "_"
            + outer_train_df["laterality"].astype(str)
        )
    outer_val_patients = set(train_df.iloc[va_idx]["patient_id"].tolist())

    required_oof = {"patient_id", "image_id", "prediction_id", "inner_fold", "raw_prob"}
    missing_oof = required_oof - set(inner_oof_df.columns)
    if missing_oof:
        raise ValueError(f"inner_oof_df に必須列が不足しています: {sorted(missing_oof)}")
    if len(inner_oof_df) != len(outer_train_df):
        raise ValueError(
            f"inner_oof_df の行数が外側 train と一致しません: {len(inner_oof_df)} != {len(outer_train_df)}"
        )

    oof_patients = set(inner_oof_df["patient_id"].tolist())
    if oof_patients & outer_val_patients:
        raise ValueError(
            f"fold {fold} の内側 OOF に外側検証患者が混入しています: {len(oof_patients & outer_val_patients)} 件"
        )

    breast_ids, breast_pred = aggregate_strict_prediction_id(
        inner_oof_df["prediction_id"].astype(str).to_numpy(),
        inner_oof_df["raw_prob"].to_numpy(dtype=np.float64),
        patient_ids=inner_oof_df["patient_id"].to_numpy(),
        image_ids=inner_oof_df["image_id"].to_numpy(),
        expected_metadata=outer_train_df,
        method=aggregation,
    )

    inner_sorted = inner_oof_df.sort_values(
        ["patient_id", "image_id"], kind="mergesort"
    ).reset_index(drop=True)
    outer_sorted = outer_train_df.sort_values(
        ["patient_id", "image_id"], kind="mergesort"
    ).reset_index(drop=True)
    inner_fold_arr = inner_sorted["inner_fold"].to_numpy()
    if inner_fold_arr.dtype == np.bool_ or not np.issubdtype(inner_fold_arr.dtype, np.integer):
        raise ValueError(f"inner_fold は整数型が必要です: {inner_fold_arr.dtype}")
    unique_inner = sorted(int(v) for v in np.unique(inner_fold_arr))
    if len(unique_inner) < 2 or unique_inner != list(range(len(unique_inner))):
        raise ValueError(f"inner_fold は 0..K-1（K>=2）の連番が必要です: {unique_inner}")
    inner_splits = [
        (np.flatnonzero(inner_fold_arr != k), np.flatnonzero(inner_fold_arr == k))
        for k in unique_inner
    ]
    validate_patient_folds(outer_sorted, inner_splits, inner_fold_arr.astype(np.int32))
    inner_split_hash = array_sha256(inner_fold_arr.astype(np.int32))

    inconsistent = outer_sorted.groupby("prediction_id")["cancer"].nunique()
    if (inconsistent > 1).any():
        raise ValueError("同一 prediction_id 内に異なる cancer ラベルが存在します")
    breast_y_series = outer_sorted.groupby("prediction_id", sort=True)["cancer"].first()
    if not np.array_equal(breast_y_series.index.astype(str).to_numpy(), breast_ids.astype(str)):
        raise ValueError("乳房単位の予測 ID と正解 ID の順序が一致しません")
    breast_y = breast_y_series.to_numpy(dtype=np.float64)

    th, score = find_best_pf1_threshold(breast_y, breast_pred)
    image_records = [
        f"{p}:{i}:{pid}:{f}:{prob:.17g}"
        for p, i, pid, f, prob in zip(
            inner_sorted["patient_id"].tolist(),
            inner_sorted["image_id"].tolist(),
            inner_sorted["prediction_id"].astype(str).tolist(),
            inner_fold_arr.tolist(),
            inner_sorted["raw_prob"].to_numpy(dtype=np.float64).tolist(),
            strict=True,
        )
    ]
    breast_records = [
        f"{pid}:{int(y)}:{prob:.17g}"
        for pid, y, prob in zip(
            breast_ids.astype(str).tolist(), breast_y.tolist(), breast_pred.tolist(), strict=True
        )
    ]
    return ThresholdFitEvidence(
        fold=fold,
        aggregation=aggregation,
        threshold=th,
        inner_pf1=score,
        n_train_patients=len(oof_patients),
        n_train_breasts=len(breast_ids),
        n_train_images=len(inner_sorted),
        outer_split_hash=array_sha256(outer_fold_ids),
        inner_split_hash=inner_split_hash,
        image_oof_records_sha256=_records_sha256(image_records),
        breast_oof_records_sha256=_records_sha256(breast_records),
    )


def verify_threshold_fit_evidence(
    evidence: ThresholdFitEvidence,
    *,
    train_df: pd.DataFrame,
    outer_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    outer_fold_ids: np.ndarray,
    inner_oof_df: pd.DataFrame,
) -> None:
    """保存済み `ThresholdFitEvidence` を正本メタデータと内側 OOF から再計算照合する。"""
    recomputed = fit_fold_threshold_train_only(
        fold=evidence.fold,
        train_df=train_df,
        outer_splits=outer_splits,
        outer_fold_ids=outer_fold_ids,
        inner_oof_df=inner_oof_df,
        aggregation=evidence.aggregation,
    )
    if recomputed != evidence:
        raise ValueError(f"fold {evidence.fold} の閾値証跡が再計算結果と一致しません")


INNER_OOF_COLUMNS = ("patient_id", "image_id", "prediction_id", "inner_fold", "raw_prob")


def inner_oof_relpath(fold: int) -> str:
    """run 成果物ディレクトリ内の内側 OOF 保存パス（CV Gate 互換のフラット名）を返す。"""
    return f"threshold_fold_{fold}_inner_oof.csv"


def write_inner_oof_table(path: Path, inner_oof_df: pd.DataFrame) -> Path:
    """内側 OOF テーブルを IEEE-754 往復精度（`%.17g`）で CSV 保存する。"""
    missing = set(INNER_OOF_COLUMNS) - set(inner_oof_df.columns)
    if missing:
        raise ValueError(f"inner_oof_df に必須列が不足しています: {sorted(missing)}")
    out = inner_oof_df.loc[:, list(INNER_OOF_COLUMNS)].sort_values(
        ["patient_id", "image_id"], kind="mergesort"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    return path


def load_inner_oof_table(path: Path, *, reference_df: pd.DataFrame) -> pd.DataFrame:
    """保存済み内側 OOF CSV を正本メタデータと互換な型で読み込む。

    Pandas のバージョン間で浮動小数点パーサーの挙動差（特に 2.x の既定パーサーで
    `%.17g` が 1 ULP ずれる問題）を回避するため、`raw_prob` は文字列として読み込み、
    Python 組込 `float()`（David Gay の exact round-trip strtod）でビット完全復元する。
    """
    if not path.is_file():
        raise FileNotFoundError(f"内側 OOF ファイルが見つかりません: {path}")
    df = pd.read_csv(
        path,
        dtype={"prediction_id": str, "inner_fold": np.int32, "raw_prob": str},
    )
    missing = set(INNER_OOF_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"内側 OOF ファイルに必須列が不足しています: {sorted(missing)} ({path})")
    if df["raw_prob"].isna().any():
        raise ValueError(f"内側 OOF ファイルの raw_prob に欠損があります: {path}")
    df["raw_prob"] = np.fromiter(
        (float(s) for s in df["raw_prob"].tolist()), dtype=np.float64, count=len(df)
    )
    for col in ("patient_id", "image_id"):
        df[col] = df[col].astype(reference_df[col].dtype)
    return df


def audit_threshold_inner_oof(
    evidence: ThresholdFitEvidence,
    *,
    train_df: pd.DataFrame,
    outer_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    outer_fold_ids: np.ndarray,
    inner_oof_path: Path,
    raw_oof_breast: np.ndarray,
    oof_breast: np.ndarray,
    breast_fold_ids: np.ndarray,
) -> None:
    """保存済み内側 OOF から内側分割・ID 対応・乳房集約・最適閾値・外側 OOF 適用を独立再監査する。"""
    inner_df = load_inner_oof_table(inner_oof_path, reference_df=train_df)
    verify_threshold_fit_evidence(
        evidence,
        train_df=train_df,
        outer_splits=outer_splits,
        outer_fold_ids=outer_fold_ids,
        inner_oof_df=inner_df,
    )
    va_mask = breast_fold_ids == evidence.fold
    expected_outer = (raw_oof_breast[va_mask] >= evidence.threshold).astype(np.float64)
    if not np.array_equal(expected_outer, oof_breast[va_mask]):
        raise ValueError(
            f"fold {evidence.fold} の外側 OOF 二値化結果が閾値 {evidence.threshold:.17g} と一致しません"
        )


def paired_group_bootstrap_pf1_diff(
    groups: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """`groups`（`patient_id`）単位の paired bootstrap で `pF1(cand) - pF1(base)` の 95% CI を返す。"""
    g = np.asarray(groups)
    t = validate_binary_targets(y_true)
    pb = validate_probabilities(pred_base)
    pc = validate_probabilities(pred_cand)
    if not (g.shape == t.shape == pb.shape == pc.shape):
        raise ValueError("入力配列の形が一致しません")

    unique_groups, inverse = np.unique(g, return_inverse=True)
    n_groups = len(unique_groups)
    g_ctp = np.bincount(inverse, weights=t, minlength=n_groups)
    g_ptp_b = np.bincount(inverse, weights=t * pb, minlength=n_groups)
    g_sum_b = np.bincount(inverse, weights=pb, minlength=n_groups)
    g_ptp_c = np.bincount(inverse, weights=t * pc, minlength=n_groups)
    g_sum_c = np.bincount(inverse, weights=pc, minlength=n_groups)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        draw = rng.integers(0, n_groups, size=n_groups)
        counts = np.bincount(draw, minlength=n_groups).astype(np.float64)
        ctp = float(np.dot(counts, g_ctp))
        if ctp == 0.0:
            diffs[i] = 0.0
            continue
        ptp_b = float(np.dot(counts, g_ptp_b))
        sum_b = float(np.dot(counts, g_sum_b))
        ptp_c = float(np.dot(counts, g_ptp_c))
        sum_c = float(np.dot(counts, g_sum_c))
        f_b = (2.0 * ptp_b / (sum_b + ctp)) if (sum_b > 0.0 and ptp_b > 0.0) else 0.0
        f_c = (2.0 * ptp_c / (sum_c + ctp)) if (sum_c > 0.0 and ptp_c > 0.0) else 0.0
        diffs[i] = f_c - f_b

    observed = probabilistic_f1(t, pc) - probabilistic_f1(t, pb)
    return {
        "observed_diff": float(observed),
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_improved": float((diffs > 0.0).mean()),
    }
