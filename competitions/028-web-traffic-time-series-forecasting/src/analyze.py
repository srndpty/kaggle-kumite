"""保存 OOF の再採点、ペア比較（記事単位の bootstrap）、エラー分析。

主指標は pooled SMAPE。採点セルごとの SMAPE 項を記事でまとめて復元抽出し、同じ抽出を比べる 2 つの run に
使う。差は (other − base) で、負が改善。記事間の相関（同じ日の出来事）と時期の違いは区間に入らない。

    uv run python competitions/028-web-traffic-time-series-forecasting/src/analyze.py \
        --pairs E00:E01 --write p4-bootstrap
    ... --pairs E00:E01 --audit p4-bootstrap     # 保存した集計を再生成して照合
    ... --errors E04 --write p7-errors-E04
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Sequence

import numpy as np
from data import HORIZON_DAYS, load_train
from data import data_hash as cv_data_hash
from experiment import COMPETITION_DIR, block_splits, stacked_target
from features import ACCESSES, AGENTS, PROJECTS, base_level, page_codes
from metric import pooled_smape, smape_terms
from split import SPLIT_VERSION, build_origins, history_view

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

CODE_FILES = tuple(
    f"competitions/028-web-traffic-time-series-forecasting/src/{name}"
    for name in ("analyze.py", "data.py", "features.py", "metric.py", "split.py")
)
N_BOOTSTRAP = 1000
SEED = 42
LEVEL_EDGES = (0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0)
STEP_EDGES = (3, 10, 17, 31, 45, 65)


class Scorer:
    """正解と分割を 1 度だけ作り、run の OOF を記録と照合してからセルごとの SMAPE 項にする。"""

    def __init__(self) -> None:
        self.series = load_train()
        self.origins = build_origins()
        self.n = len(self.series.pages)
        self.y = stacked_target(self.series, self.origins)
        self.splits = block_splits(self.n, len(self.origins))
        self.split_hash = array_sha256(split_roles(len(self.y), self.splits))
        self.store = RunStore(COMPETITION_DIR)
        self.mask = ~np.isnan(self.y)
        self.pages = np.repeat(np.tile(np.arange(self.n), len(self.origins) + 1), HORIZON_DAYS)

    def terms(self, run_id: str) -> np.ndarray:
        """(期間ブロック × 記事, 62) の SMAPE 項。採点しないセルは NaN。"""
        record = self.store.record(run_id)
        if record.data_hash != cv_data_hash() or record.split_hash != self.split_hash:
            raise ValueError(f"{run_id}: data_hash か split_hash が一致しません")
        oof = self.store.load_array(run_id, "oof.npy")
        folds = [pooled_smape(self.y[va], oof[va]) for _, va in self.splits]
        if not np.allclose(folds, record.fold_scores, rtol=0.0, atol=1e-12):
            raise ValueError(f"{run_id}: 再計算した fold スコアが記録と一致しません")
        out = np.full(self.y.shape, np.nan)
        out[self.mask] = smape_terms(self.y[self.mask], oof[self.mask])
        if abs(float(out[self.mask].mean()) - record.oof_score) > 1e-9:
            raise ValueError(f"{run_id}: 再計算した pooled が記録と一致しません")
        return out


def compute_pairs(s: Scorer, pairs: Sequence[str]) -> dict[str, object]:
    cache = {r: s.terms(r) for r in sorted({r for p in pairs for r in p.split(":")})}
    flat = s.mask.reshape(-1)
    groups = s.pages[flat]
    out: dict[str, object] = {}
    for pair in pairs:
        base, other = (cache[r].reshape(-1)[flat] for r in pair.split(":"))
        diff = group_bootstrap_diff(
            base, other, groups, transform=lambda m: m, n_bootstrap=N_BOOTSTRAP, seed=SEED
        )
        a, b = (cache[r] for r in pair.split(":"))
        out[pair] = {
            "base_pooled": float(base.mean()),
            "other_pooled": float(other.mean()),
            "diff": diff.point,
            "ci95": [diff.low, diff.high],
            "fold_diffs": {
                o.name: float(np.nanmean(b[va]) - np.nanmean(a[va]))
                for o, (_, va) in zip(s.origins, s.splits, strict=True)
            },
        }
    return out


def _mean_by(terms: np.ndarray, labels: np.ndarray, names: Sequence[str]) -> dict[str, object]:
    """行（記事 × 起点）のラベルごとの、採点セル数の割合・SMAPE・誤差の合計に占める割合。"""
    total, count = np.nansum(terms), (~np.isnan(terms)).sum()
    out: dict[str, object] = {}
    for i, name in enumerate(names):
        part = terms[labels == i]
        cells = int((~np.isnan(part)).sum())
        if cells:
            out[name] = {
                "cell_share": round(cells / count, 4),
                "smape": round(float(np.nansum(part) / cells), 4),
                "error_share": round(float(np.nansum(part) / total), 4),
            }
    return out


def compute_errors(s: Scorer, run_id: str) -> dict[str, object]:
    terms = s.terms(run_id)[s.n :]
    y = s.y[s.n :]
    codes = np.tile(page_codes(s.series.pages), (len(s.origins), 1))
    level = np.concatenate([base_level(history_view(s.series, o).values) for o in s.origins])
    level_names = [f"[{a:g}, {b:g})" for a, b in itertools.pairwise(LEVEL_EDGES)]
    steps = np.arange(3, 3 + HORIZON_DAYS)
    weekdays = np.stack([np.asarray(o.valid_days().day_of_week) for o in s.origins])
    weekday_rows = np.repeat(weekdays, s.n, axis=0)
    observed = terms[~np.isnan(terms)]
    edges = list(itertools.pairwise(STEP_EDGES))
    return {
        "run": run_id,
        "pooled": float(observed.mean()),
        "by_origin": {
            o.name: float(np.nanmean(terms[k * s.n : (k + 1) * s.n]))
            for k, o in enumerate(s.origins)
        },
        "by_level_56d_median": _mean_by(
            terms,
            np.searchsorted(LEVEL_EDGES, level, side="right") - 1,
            [*level_names, f">= {LEVEL_EDGES[-1]:g}"],
        ),
        "by_project": _mean_by(terms, codes[:, 0], PROJECTS),
        "by_access": _mean_by(terms, codes[:, 1], ACCESSES),
        "by_agent": _mean_by(terms, codes[:, 2], AGENTS),
        "by_step": {
            f"{a}-{b - 1}": float(np.nanmean(terms[:, (steps >= a) & (steps < b)]))
            for a, b in edges
        },
        "by_weekday_mon0": {str(d): float(np.nanmean(terms[weekday_rows == d])) for d in range(7)},
        "zero_target": {
            "cell_share": float((y == 0).sum() / len(observed)),
            "smape": float(terms[y == 0].mean()),
            "error_share": float(terms[y == 0].sum() / observed.sum()),
        },
        "cells_over_100": {
            "cell_share": float((observed > 100).mean()),
            "error_share": float(observed[observed > 100].sum() / observed.sum()),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pairs", nargs="+", help="base:other の組")
    group.add_argument("--errors", metavar="RUN_ID")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--write", metavar="ANALYSIS_ID")
    target.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    s = Scorer()

    params: dict[str, object]
    if args.pairs:
        run_ids = sorted({r for p in args.pairs for r in p.split(":")})
        params = {"pairs": list(args.pairs), "n_bootstrap": N_BOOTSTRAP, "seed": SEED}
    else:
        run_ids = [args.errors]
        params = {"errors": args.errors}

    def compute() -> dict[str, object]:
        return compute_pairs(s, args.pairs) if args.pairs else compute_errors(s, args.errors)

    analysis_id = args.write or args.audit
    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "028",
        "input_runs": {
            r: {"oof.npy": file_sha256(s.store.artifact_path(r, "oof.npy"))} for r in run_ids
        },
        "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES},
        "parameters": {**params, "split_version": SPLIT_VERSION, "data_hash": cv_data_hash()},
        "external_outputs": {},
    }
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if args.write:
        if path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {path}")
        results = compute()
        write_analysis_bundle(path, AnalysisManifest(**contract, results=results))
        print(json.dumps(results, ensure_ascii=False, indent=1))
        return 0
    report = audit_analysis_bundle(
        path,
        cv_store=s.store,
        repo_root=REPO_ROOT,
        recompute=lambda _m: compute(),
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"audited: {path} level={report.level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
