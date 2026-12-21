"""保存 OOF の再採点、ペア比較（breath 単位の bootstrap）、エラー分析。

主指標は pooled OOF masked MAE。行（採点時刻）ごとの絶対誤差を breath でまとめて復元抽出し、
同じ抽出を比べる 2 つの run に使う（ペア比較）。

    uv run python competitions/029-ventilator-pressure-prediction/src/analyze.py --pairs E00:E01 E01:E02
    ... --pairs E00:E01 --write p4-bootstrap        # analysis/p4-bootstrap.json に保存
    ... --pairs E00:E01 --audit p4-bootstrap        # 保存した集計を再生成して照合
    ... --errors E04 --write p7-errors               # R×C 別・時刻別・breath 別の誤差
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from data import Dataset, load_dataset
from experiment import COMPETITION_DIR
from metric import pooled_mae, scored_target
from split import SPLIT_VERSION, build_splits

from kumite.bootstrap import group_bootstrap_diff
from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.crossfit import split_roles
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

ANALYSIS_CODE_FILES = tuple(
    f"competitions/029-ventilator-pressure-prediction/src/{name}"
    for name in ("analyze.py", "data.py", "metric.py", "split.py")
)
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42


def load_oof(store: RunStore, run_id: str, data: Dataset) -> np.ndarray:
    """記録のデータ・分割ハッシュを照合し、保存 OOF から fold スコアと pooled を独立に再計算する。"""
    splits = build_splits(data.train)
    record = store.record(run_id)
    if record.data_hash != data.data_hash:
        raise ValueError(f"{run_id}: data_hash が一致しません")
    if record.split_hash != array_sha256(split_roles(len(data.pressure), splits)):
        raise ValueError(f"{run_id}: split_hash が一致しません")
    oof = store.load_array(run_id, "oof.npy")
    y = scored_target(data.pressure, data.train.u_out)
    folds = [pooled_mae(y[va], oof[va]) for _, va in splits]
    if not np.allclose(folds, record.fold_scores, rtol=0.0, atol=1e-12):
        raise ValueError(f"{run_id}: 再計算した fold スコアが記録と一致しません")
    if abs(pooled_mae(y, oof) - record.oof_score) > 1e-12:
        raise ValueError(f"{run_id}: 再計算した pooled が記録と一致しません")
    return oof


def row_losses(data: Dataset, oof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """採点時刻ごとの絶対誤差と、その時刻の breath_id。"""
    mask = data.train.u_out == 0
    groups = np.repeat(data.train.breath_id[:, None], oof.shape[1], axis=1)
    return np.abs(data.pressure - oof)[mask], groups[mask]


def compute_pairs(store: RunStore, data: Dataset, pairs: Sequence[str]) -> dict[str, object]:
    cache: dict[str, np.ndarray] = {}

    def oof(run_id: str) -> np.ndarray:
        if run_id not in cache:
            cache[run_id] = load_oof(store, run_id, data)
        return cache[run_id]

    out: dict[str, object] = {}
    for pair in pairs:
        base_id, other_id = pair.split(":")
        base_loss, groups = row_losses(data, oof(base_id))
        other_loss, _ = row_losses(data, oof(other_id))
        diff = group_bootstrap_diff(
            base_loss,
            other_loss,
            groups,
            transform=lambda m: m,
            n_bootstrap=N_BOOTSTRAP,
            seed=BOOTSTRAP_SEED,
        )
        out[pair] = {
            "base_pooled": float(base_loss.mean()),
            "other_pooled": float(other_loss.mean()),
            "diff": diff.point,
            "ci95": [diff.low, diff.high],
            "share_improved": diff.share_negative,
        }
    return out


def compute_errors(store: RunStore, data: Dataset, run_id: str) -> dict[str, object]:
    """R×C 別・吸気内の時刻別・breath 別・breath_id の範囲別の誤差（P7 のエラー分析）。"""
    oof = load_oof(store, run_id, data)
    b = data.train
    mask = b.u_out == 0
    err = np.abs(data.pressure - oof)
    rc: dict[str, object] = {}
    for r in (5, 20, 50):
        for c in (10, 20, 50):
            rows = (b.r == r) & (b.c == c)
            rc[f"R{r}_C{c}"] = {
                "breaths": int(rows.sum()),
                "mae": float(err[rows][mask[rows]].mean()),
            }
    step: dict[str, float] = {}
    for t in range(33):
        cell = mask[:, t]
        if cell.any():
            step[str(t)] = float(err[cell, t].mean())
    breath_mae = np.array([err[i][mask[i]].mean() for i in range(len(b.breath_id))])
    breath_sum = np.array([err[i][mask[i]].sum() for i in range(len(b.breath_id))])
    order = np.argsort(-breath_sum)
    top1 = order[: max(1, len(order) // 100)]
    bins = np.quantile(b.breath_id, np.linspace(0, 1, 6))
    id_bins: dict[str, float] = {}
    for lo, hi in pairwise(bins):
        rows = (b.breath_id >= lo) & (b.breath_id <= hi)
        id_bins[f"{int(lo)}-{int(hi)}"] = float(err[rows][mask[rows]].mean())
    return {
        "run": run_id,
        "pooled": float(err[mask].mean()),
        "by_rc": rc,
        "by_inspiratory_step": step,
        "breath_mae_quantiles_50_90_99_max": np.quantile(
            breath_mae, [0.5, 0.9, 0.99, 1.0]
        ).tolist(),
        "top1pct_breaths_error_share": float(breath_sum[top1].sum() / breath_sum.sum()),
        "by_breath_id_quintile": id_bins,
        "first_step_mae": float(err[:, 0][mask[:, 0]].mean()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pairs", nargs="+", help="base:other の組")
    group.add_argument("--errors", metavar="RUN_ID")
    parser.add_argument("--write", metavar="ANALYSIS_ID")
    parser.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)

    data = load_dataset()
    store = RunStore(COMPETITION_DIR)
    if args.pairs:
        run_ids = sorted({r for p in args.pairs for r in p.split(":")})

        def compute() -> dict[str, object]:
            return compute_pairs(store, data, args.pairs)

        params: dict[str, object] = {
            "pairs": list(args.pairs),
            "n_bootstrap": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        }
    else:
        run_ids = [args.errors]

        def compute() -> dict[str, object]:
            return compute_errors(store, data, args.errors)

        params = {"errors": args.errors}
    analysis_id = args.write or args.audit
    if analysis_id is None:
        print(json.dumps(compute(), ensure_ascii=False, indent=1))
        return 0
    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "029",
        "input_runs": {
            rid: {"oof.npy": file_sha256(store.artifact_path(rid, "oof.npy"))} for rid in run_ids
        },
        "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in ANALYSIS_CODE_FILES},
        "parameters": {**params, "split_version": SPLIT_VERSION, "data_hash": data.data_hash},
        "external_outputs": {},
    }
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if args.write:
        if path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {path}")
        results = compute()
        path.parent.mkdir(exist_ok=True)
        write_analysis_bundle(path, AnalysisManifest(**contract, results=results))
        print(json.dumps(results, ensure_ascii=False, indent=1))
        print(f"written: {path}")
        return 0
    report = audit_analysis_bundle(
        path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=lambda _m: compute(),
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"audited: {path} level={report.level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
