"""P1 の EDA。README に載せる数値をこのスクリプトの出力から転記する。

uv run python competitions/029-ventilator-pressure-prediction/src/eda.py
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
from data import Breaths, load_dataset
from metric import masked_mae


def rc_counts(b: Breaths) -> dict[str, int]:
    counts = Counter(f"R{r}_C{c}" for r, c in zip(b.r, b.c, strict=True))
    return dict(sorted(counts.items()))


def u_out_shape(b: Breaths) -> dict[str, object]:
    """u_out が「0 が続いた後に 1 が続く」形か、0 の時刻数の分布。"""
    switches = np.abs(np.diff(b.u_out, axis=1)).sum(1)
    monotone = (np.diff(b.u_out, axis=1) >= 0).all(1)
    n_insp = (b.u_out == 0).sum(1)
    return {
        "inspiratory_share": round(float((b.u_out == 0).mean()), 4),
        "monotone_0_then_1_share": round(float(monotone.mean()), 4),
        "switch_count_hist": {
            int(k): int(v) for k, v in zip(*np.unique(switches, return_counts=True), strict=True)
        },
        "inspiratory_steps_min_median_max": [
            int(n_insp.min()),
            int(np.median(n_insp)),
            int(n_insp.max()),
        ],
        "u_in_zero_share_when_u_out0": round(float((b.u_in[b.u_out == 0] == 0).mean()), 4),
    }


def main() -> None:
    data = load_dataset()
    tr, te, p = data.train, data.test, data.pressure
    out: dict[str, object] = {"data_hash": data.data_hash, "file_hashes": data.file_hashes}

    out["size"] = {"train_breaths": len(tr.breath_id), "test_breaths": len(te.breath_id)}
    overlap = np.intersect1d(tr.breath_id, te.breath_id)
    both = np.concatenate([tr.breath_id, te.breath_id])
    out["breath_id"] = {
        "train_min_max": [int(tr.breath_id.min()), int(tr.breath_id.max())],
        "test_min_max": [int(te.breath_id.min()), int(te.breath_id.max())],
        "overlap": len(overlap),
        "union_is_contiguous": bool(len(np.unique(both)) == both.max() - both.min() + 1),
        "train_sorted": bool((np.diff(tr.breath_id) > 0).all()),
    }
    out["rc"] = {"train": rc_counts(tr), "test": rc_counts(te)}
    out["u_out"] = {"train": u_out_shape(tr), "test": u_out_shape(te)}
    dt = np.diff(tr.time_step, axis=1)
    out["time_step"] = {
        "dt_quantiles_0_1_50_99_100": np.percentile(dt, [0, 1, 50, 99, 100]).round(5).tolist(),
        "last_step_median": round(float(np.median(tr.time_step[:, -1])), 4),
    }

    insp = tr.u_out == 0
    values = np.unique(p)
    gaps = np.diff(values)
    out["pressure"] = {
        "min_max": [round(float(p.min()), 4), round(float(p.max()), 4)],
        "inspiratory_quantiles_1_50_99": np.percentile(p[insp], [1, 50, 99]).round(3).tolist(),
        "n_unique": len(values),
        "gap_min_median_max": [float(gaps.min()), float(np.median(gaps)), float(gaps.max())],
        # 一意値が等間隔の格子に乗るかを、中央値の間隔で割った余りで見る
        "max_offgrid_relative": float(
            np.max(
                np.abs(
                    (values - values[0]) / np.median(gaps)
                    - np.round((values - values[0]) / np.median(gaps))
                )
            )
        ),
    }

    # 参考値（train 全体の in-sample。CV ではない）: 定数と、R・C・時刻ごとの中央値
    const = np.full_like(p, np.median(p[insp]))
    rc_step = np.empty_like(p)
    for r, c in {(int(a), int(b)) for a, b in zip(tr.r, tr.c, strict=True)}:
        rows = (tr.r == r) & (tr.c == c)
        block = np.where(insp[rows], p[rows], np.nan)
        scored = ~np.isnan(block).all(0)  # 吸気が一度も来ない時刻は採点されないので埋めるだけ
        step_median = np.full(block.shape[1], float(np.median(p[insp])))
        step_median[scored] = np.nanmedian(block[:, scored], axis=0)
        rc_step[rows] = step_median
    out["in_sample_reference_mae"] = {
        "inspiratory_median": round(masked_mae(p, const, tr.u_out), 4),
        "rc_step_median": round(masked_mae(p, rc_step, tr.u_out), 4),
    }
    # 吸気区間で pressure と強く関係しそうな量: u_in の累積（容積の代理）との相関
    cum = np.cumsum(tr.u_in * np.diff(tr.time_step, axis=1, prepend=0.0), axis=1)
    out["inspiratory_corr"] = {
        "u_in": round(float(np.corrcoef(tr.u_in[insp], p[insp])[0, 1]), 4),
        "u_in_cumulative_volume": round(float(np.corrcoef(cum[insp], p[insp])[0, 1]), 4),
        "time_step": round(float(np.corrcoef(tr.time_step[insp], p[insp])[0, 1]), 4),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
