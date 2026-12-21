"""保存した OOF の再採点と、小さい差の確認（日単位ブロック bootstrap）。

主指標は fold ごとの Pearson の平均なので、bootstrap でも同じ量を再計算する。各 fold の検証窓の中で
日を復元抽出し、同じ抽出を比べる 2 つの run に使う（ペア比較）。日ごとの Pearson の平均や、fold を
混ぜた相関の差は計算しない。

    uv run python competitions/027-drw-crypto-market-prediction/src/analyze.py --base E00 --runs E01 E02
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from data import Dataset, load_dataset
from experiment import COMPETITION_DIR
from metric import pearson
from split import SPLIT_VERSION, build_splits

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.crossfit import Split, split_roles
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, file_sha256
from kumite.runs import RunStore

_STAT_NAMES = ("n", "sy", "sp", "syy", "spp", "syp")
VARIANCE_RTOL = 1e-10
MIN_VALID_SHARE = 0.99


@dataclass(frozen=True)
class FoldBlocks:
    """1 fold の検証窓を日ごとに集計した十分統計量（行: 日、列: _STAT_NAMES）。"""

    base: np.ndarray
    other: np.ndarray


def _day_stats(y: np.ndarray, p: np.ndarray, day_codes: np.ndarray, n_days: int) -> np.ndarray:
    # 平均を引いてから集計し、大きな値どうしの差で桁落ちしないようにする
    yc, pc = y - y.mean(), p - p.mean()
    cols = [np.ones_like(yc), yc, pc, yc * yc, pc * pc, yc * pc]
    return np.stack([np.bincount(day_codes, weights=c, minlength=n_days) for c in cols], axis=1)


def _corr_from_stats(s: np.ndarray) -> np.ndarray:
    """s: (..., 6) の和から Pearson。分散が 0 とみなせる組（定数の日だけを引いた標本など）は NaN にする。

    平均を引いた値の平方和に対する分散の比が VARIANCE_RTOL 以下なら 0 とみなす（桁落ちの残りを分散と
    取り違えない）。
    """
    n, sy, sp, syy, spp, syp = (s[..., i] for i in range(6))
    cov = syp - sy * sp / n
    vy = syy - sy * sy / n
    vp = spp - sp * sp / n
    defined = (vy > VARIANCE_RTOL * syy) & (vp > VARIANCE_RTOL * spp)
    out = np.full(np.shape(cov), np.nan)
    np.divide(cov, np.sqrt(np.where(defined, vy * vp, 1.0)), out=out, where=defined)
    return out


def fold_blocks(
    y: np.ndarray, base: np.ndarray, other: np.ndarray, time: pd.Series, splits: Sequence[Split]
) -> list[FoldBlocks]:
    blocks: list[FoldBlocks] = []
    days = time.dt.floor("D").to_numpy()
    for _, va in splits:
        codes, uniques = pd.factorize(days[va])
        blocks.append(
            FoldBlocks(
                base=_day_stats(y[va], base[va], codes, len(uniques)),
                other=_day_stats(y[va], other[va], codes, len(uniques)),
            )
        )
    return blocks


def mean_fold_bootstrap_diff(
    blocks: Sequence[FoldBlocks],
    n_bootstrap: int = 2000,
    seed: int = 42,
    min_valid_share: float = MIN_VALID_SHARE,
) -> dict[str, float]:
    """(other − base) の fold 平均 Pearson の差。各 fold の日を復元抽出する。

    点推定が未定義なら停止する。復元抽出の標本は、どれかの fold で相関が未定義なら無効として除き、
    有効な標本だけで区間と正の割合を出す。有効な標本の割合が min_valid_share 未満なら停止する。
    """
    rng = np.random.default_rng(seed)
    diffs = np.zeros(n_bootstrap)
    point = 0.0
    for i, b in enumerate(blocks):
        p_other, p_base = _corr_from_stats(b.other.sum(0)), _corr_from_stats(b.base.sum(0))
        if not (np.isfinite(p_other) and np.isfinite(p_base)):
            raise ValueError(f"fold {i}: 検証窓全体の Pearson が定義できません（分散 0）")
        point += float(p_other - p_base)
        n_days = len(b.base)
        draws = rng.integers(0, n_days, size=(n_bootstrap, n_days))
        diffs += _corr_from_stats(b.other[draws].sum(axis=1)) - _corr_from_stats(
            b.base[draws].sum(axis=1)
        )
    valid = np.isfinite(diffs)
    n_valid = int(valid.sum())
    if n_valid < min_valid_share * n_bootstrap:
        raise ValueError(
            f"相関が定義できる bootstrap 標本が {n_valid}/{n_bootstrap} で、"
            f"必要な割合 {min_valid_share} に足りません"
        )
    kept = diffs[valid] / len(blocks)
    low, high = np.percentile(kept, [2.5, 97.5])
    return {
        "point": point / len(blocks),
        "low": float(low),
        "high": float(high),
        "share_positive": float((kept > 0).mean()),
        "n_valid": n_valid,
    }


def load_oof(store: RunStore, run_id: str, data: Dataset, splits: Sequence[Split]) -> np.ndarray:
    """記録のデータ・分割ハッシュを照合し、保存 OOF から fold スコアを独立に再計算する。"""
    record = store.record(run_id)
    split_hash = array_sha256(split_roles(len(data.y), splits))
    if record.data_hash != data.data_hash:
        raise ValueError(f"{run_id}: data_hash が一致しません")
    if record.split_hash != split_hash:
        raise ValueError(f"{run_id}: split_hash が一致しません")
    oof = store.load_array(run_id, "oof.npy")
    valid = np.zeros(len(oof), dtype=bool)
    for _, va in splits:
        valid[va] = True
    if not (np.isfinite(oof[valid]).all() and np.isnan(oof[~valid]).all()):
        raise ValueError(f"{run_id}: OOF の被覆が検証窓と一致しません")
    scores = [pearson(data.y[va], oof[va]) for _, va in splits]
    if not np.allclose(scores, record.fold_scores, rtol=0.0, atol=1e-12):
        raise ValueError(f"{run_id}: 再計算した fold スコアが記録と一致しません")
    return oof


def summarize(data: Dataset, splits: Sequence[Split], oof: np.ndarray) -> dict[str, object]:
    scores = [pearson(data.y[va], oof[va]) for _, va in splits]
    valid = np.concatenate([va for _, va in splits])
    return {
        "mean_fold": float(np.mean(scores)),
        "folds": scores,
        "worst_fold": float(np.min(scores)),
        "pooled": pearson(data.y[valid], oof[valid]),
    }


ANALYSIS_CODE_FILES = tuple(
    f"competitions/027-drw-crypto-market-prediction/src/{name}"
    for name in ("analyze.py", "data.py", "metric.py", "split.py")
)
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42


def compute(
    store: RunStore, data: Dataset, base_id: str, run_ids: Sequence[str], split_version: str
) -> dict[str, object]:
    splits = build_splits(data.time, split_version)
    base = load_oof(store, base_id, data, splits)
    out: dict[str, object] = {base_id: summarize(data, splits, base)}
    for run_id in run_ids:
        other = load_oof(store, run_id, data, splits)
        out[run_id] = {
            **summarize(data, splits, other),
            "diff_vs_base": mean_fold_bootstrap_diff(
                fold_blocks(data.y, base, other, data.time, splits), N_BOOTSTRAP, BOOTSTRAP_SEED
            ),
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default=SPLIT_VERSION)
    parser.add_argument("--write", metavar="ANALYSIS_ID", help="analysis/<ID>.json に保存する")
    parser.add_argument("--audit", metavar="ANALYSIS_ID", help="保存した集計を再生成して照合する")
    args = parser.parse_args(argv)

    data = load_dataset()
    store = RunStore(COMPETITION_DIR)
    analysis_id = args.write or args.audit
    if analysis_id is None:
        result = compute(store, data, args.base, args.runs, args.split)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0

    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "027",
        "input_runs": {
            rid: {"oof.npy": file_sha256(store.artifact_path(rid, "oof.npy"))}
            for rid in (args.base, *args.runs)
        },
        "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in ANALYSIS_CODE_FILES},
        "parameters": {
            "base": args.base,
            "runs": list(args.runs),
            "split_version": args.split,
            "data_hash": data.data_hash,
            "n_bootstrap": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        },
        "external_outputs": {},
    }
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if args.write:
        if path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {path}")
        results = compute(store, data, args.base, args.runs, args.split)
        path.parent.mkdir(exist_ok=True)
        write_analysis_bundle(path, AnalysisManifest(**contract, results=results))
        print(f"written: {path}")
        return 0
    report = audit_analysis_bundle(
        path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=lambda _m: compute(store, data, args.base, args.runs, args.split),
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"audited: {path} level={report.level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
