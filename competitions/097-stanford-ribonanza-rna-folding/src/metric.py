"""#097 の公式評価指標（Clipped MAE）、生予測境界検査、クラスタ単位 bootstrap。"""

from __future__ import annotations

import numpy as np

METRIC_NAME = "clipped_mae"
HIGHER_IS_BETTER = False


def compute_eval_mask(reactivity: np.ndarray, sn_filter: np.ndarray) -> np.ndarray:
    """評価対象マスク (N, L, 2) bool: SN_filter == 1 かつ reactivity が有限値の位置。"""
    r = np.asarray(reactivity)
    sn = np.asarray(sn_filter)
    if r.ndim != 3 or r.shape[2] != 2:
        raise ValueError(f"reactivity は (N, L, 2) 形状が必要です: {r.shape}")
    if sn.shape != (r.shape[0], 2):
        raise ValueError(f"sn_filter は ({r.shape[0]}, 2) 形状が必要です: {sn.shape}")
    return (sn[:, None, :] == 1) & np.isfinite(r)


def check_raw_predictions_pre_postprocess(
    raw_preds: np.ndarray,
    expected_shape: tuple[int, ...],
) -> dict[str, float | int]:
    """[0, 1] クリップ適用前の生予測境界を検査する（pre_postprocess）。"""
    arr = np.asarray(raw_preds)
    if arr.shape != expected_shape:
        raise ValueError(f"生予測形状が不一致です: got={arr.shape}, expected={expected_shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("生予測に NaN または Inf が含まれています")
    return {
        "n_elements": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "below_zero_rate": float((arr < 0.0).mean()),
        "above_one_rate": float((arr > 1.0).mean()),
    }


def apply_clip_postprocess(raw_preds: np.ndarray) -> np.ndarray:
    """公式評価仕様に従い予測値を [0, 1] にクリップする（float32）。"""
    return np.clip(np.asarray(raw_preds, dtype=np.float32), 0.0, 1.0)


def clipped_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_mask: np.ndarray,
) -> float:
    """[0, 1] クリップ付き MAE（有効位置全体の平均絶対誤差、低いほど良い）。"""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.asarray(eval_mask, dtype=np.bool_)
    if yt.shape != yp.shape or yt.shape != mask.shape:
        raise ValueError(f"形状不一致: y_true={yt.shape}, y_pred={yp.shape}, mask={mask.shape}")
    if not np.any(mask):
        raise ValueError("評価マスクに有効位置が 1 つもありません")
    pred_vals = yp[mask]
    if not np.all(np.isfinite(pred_vals)):
        raise ValueError("評価対象位置の予測に NaN/Inf が含まれています")
    true_vals = np.clip(yt[mask], 0.0, 1.0)
    pred_clipped = np.clip(pred_vals, 0.0, 1.0)
    return float(np.mean(np.abs(true_vals - pred_clipped)))


def evaluate_oof_predictions(
    *,
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    eval_mask: np.ndarray,
    eval_splits: list[tuple[np.ndarray, np.ndarray]],
    seq_len: np.ndarray,
) -> dict[str, object]:
    """fold 別・全体・プローブ別・配列長別の Clipped MAE を一括算出する。"""
    fold_scores: list[float] = []
    for _, va_local in eval_splits:
        fold_scores.append(clipped_mae(y_true[va_local], oof_pred[va_local], eval_mask[va_local]))

    overall = clipped_mae(y_true, oof_pred, eval_mask)
    dms_mae = clipped_mae(y_true[:, :, 0:1], oof_pred[:, :, 0:1], eval_mask[:, :, 0:1])
    two_a3_mae = clipped_mae(y_true[:, :, 1:2], oof_pred[:, :, 1:2], eval_mask[:, :, 1:2])

    by_len: dict[str, float] = {}
    lens = np.asarray(seq_len, dtype=np.int32)
    for length in sorted(int(v) for v in np.unique(lens)):
        sel = lens == length
        if np.any(eval_mask[sel]):
            by_len[str(length)] = clipped_mae(y_true[sel], oof_pred[sel], eval_mask[sel])

    return {
        "fold_scores": fold_scores,
        "oof_score": overall,
        "dms_mae": dms_mae,
        "two_a3_mae": two_a3_mae,
        "by_length": by_len,
    }


def group_paired_bootstrap_diff(
    *,
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    eval_mask: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """クラスタ単位のペア bootstrap で (MAE_b - MAE_a) の 95% 信頼区間を算出する。

    負の値は pred_b が pred_a より優れていることを意味する。
    """
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, 1.0)
    pa = np.clip(np.asarray(pred_a, dtype=np.float64), 0.0, 1.0)
    pb = np.clip(np.asarray(pred_b, dtype=np.float64), 0.0, 1.0)
    mask = np.asarray(eval_mask, dtype=np.bool_)
    cids = np.asarray(cluster_ids, dtype=np.int32)

    err_a = np.where(mask, np.abs(yt - pa), 0.0).sum(axis=(1, 2))
    err_b = np.where(mask, np.abs(yt - pb), 0.0).sum(axis=(1, 2))
    cnt = mask.sum(axis=(1, 2)).astype(np.float64)

    _, inv = np.unique(cids, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    g_err_a = np.bincount(inv, weights=err_a, minlength=n_clusters)
    g_err_b = np.bincount(inv, weights=err_b, minlength=n_clusters)
    g_cnt = np.bincount(inv, weights=cnt, minlength=n_clusters)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        denom = float(g_cnt[draw].sum())
        if denom <= 0.0:
            diffs[b] = 0.0
            continue
        diffs[b] = float((g_err_b[draw].sum() - g_err_a[draw].sum()) / denom)

    point = float((g_err_b.sum() - g_err_a.sum()) / g_cnt.sum())
    return {
        "diff": point,
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
    }
