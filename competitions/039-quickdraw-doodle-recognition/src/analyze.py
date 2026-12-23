"""保存 OOF の再採点、ペア比較（同じ絵をまとめた bootstrap）、エラー分析。

差は (other − base) の MAP@3。正が改善。

    uv run python .../src/analyze.py --pairs E00:E01 E00:E02 --write p4-bootstrap
    ... --pairs E00:E01 E00:E02 --audit p4-bootstrap    # 保存した集計を再生成して照合
    ... --errors E05 --write p7-errors
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from itertools import pairwise

import experiment
import numpy as np
from data import load_dataset
from experiment import DEFAULT_PLAN, Evaluation, load_plan, make_assess, make_evaluation
from metric import row_ap3, top_classes
from split import SPLIT_VERSION

from kumite.bootstrap import group_bootstrap_diff
from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

CODE_ROOT = "competitions/039-quickdraw-doodle-recognition/src"
# 分析が（直接・間接に）読み込むコンペ側のコードと、数値を計算する共通コード
ANALYSIS_CODE_FILES = (
    "analyze.py",
    "data.py",
    "experiment.py",
    "metric.py",
    "models.py",
    "pipeline.py",
    "render.py",
    "split.py",
)
SHARED_CODE_FILES = ("src/kumite/bootstrap.py", "src/kumite/ranking.py")
GATE_CODE = "src/kumite/quality_gates.py"  # 選定・export の検証を使う分析で追加する
CONFIG_FILES = (DEFAULT_PLAN, "source_files.json")  # 分割・採点の設定と、原本の一覧
INPUT_ARTIFACTS = (
    "cv_evidence.json",
    "oof_prob.npy",
    "oof_rows.npy",
    "states.json",
    "test_prob.npy",
)
EXPORT_ARTIFACTS = ("export_evidence.json", "selection.json", "submission.csv", "test_prob.npy")
EXPORT_DIR = "outputs/exports"
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
POINT_EDGES = (0, 20, 30, 45, 70, 128, 10**9)


def load_scored(store: RunStore, ev: Evaluation, run_id: str) -> np.ndarray:
    """保存 OOF を正本と照合・再採点し、スコアが実験ログと一致した確率だけを返す。"""
    record = store.record(run_id)
    folds, pooled = make_assess(ev)(lambda name: store.artifact_path(run_id, name), record)
    if folds != record.fold_scores or pooled != record.oof_score:
        raise ValueError(f"{run_id}: 再計算したスコアが記録と一致しません")
    return store.load_array(run_id, "oof_prob.npy")


def compare(base: np.ndarray, other: np.ndarray, groups: np.ndarray) -> dict[str, object]:
    diff = group_bootstrap_diff(
        1 - base, 1 - other, groups, lambda m: m, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )
    return {
        "rows": len(base),
        "base": float(base.mean()),
        "other": float(other.mean()),
        "diff": -diff.point,
        "ci95": [-diff.high, -diff.low],
    }


def compute_pairs(store: RunStore, ev: Evaluation, pairs: Sequence[str]) -> dict[str, object]:
    ap = {
        run_id: row_ap3(ev.label, top_classes(load_scored(store, ev, run_id)))
        for run_id in sorted({r for p in pairs for r in p.split(":")})
    }
    groups = ev.data.digest[ev.rows]
    good = ev.data.recognized[ev.rows]
    out: dict[str, object] = {}
    for pair in pairs:
        base, other = (ap[r] for r in pair.split(":"))
        out[pair] = {
            "all": compare(base, other, groups),
            "recognized": compare(base[good], other[good], groups[good]),
            "unrecognized": compare(base[~good], other[~good], groups[~good]),
            "repeat_diffs": [float((other[a:b] - base[a:b]).mean()) for a, b in ev.bounds],
        }
    return out


def confusion_counts(label: np.ndarray, predicted: np.ndarray, n: int) -> np.ndarray:
    """行が正解、列が予測の件数。label は int16 なので、n を掛ける前に広げる。"""
    cell = label.astype(np.int64) * n + predicted
    return np.bincount(cell, minlength=n * n).reshape(n, n)


def compute_errors(store: RunStore, ev: Evaluation, run_id: str) -> dict[str, object]:
    data = ev.data
    top = top_classes(load_scored(store, ev, run_id))
    ap = row_ap3(ev.label, top)
    n = len(data.classes)
    by_class = np.bincount(ev.label, weights=ap, minlength=n) / np.bincount(ev.label, minlength=n)
    order = np.argsort(by_class)
    wrong = top[:, 0] != ev.label
    confusion = confusion_counts(ev.label[wrong], top[wrong, 0], n)
    both = np.triu(confusion + confusion.T, 1)
    worst = np.argsort(-both, axis=None)[:15]
    good = data.recognized[ev.rows]
    points = np.diff(data.train.offsets)[ev.rows]
    country = data.country[ev.rows]
    common = np.argsort(-np.bincount(country[country >= 0], minlength=len(data.countries)))[:10]
    first = top[:, 0] == ev.label
    return {
        "run": run_id,
        "pooled": float(ap.mean()),
        "accuracy": float(first.mean()),
        "hit_rank_2": float((top[:, 1] == ev.label).mean()),
        "hit_rank_3": float((top[:, 2] == ev.label).mean()),
        "missed": float((ap == 0).mean()),
        "recognized": float(ap[good].mean()),
        "unrecognized": float(ap[~good].mean()),
        "share_of_lost_score_from_unrecognized": float((1 - ap[~good]).sum() / (1 - ap).sum()),
        "worst_classes": {data.classes[i]: float(by_class[i]) for i in order[:15]},
        "best_classes": {data.classes[i]: float(by_class[i]) for i in order[-5:]},
        "class_map3_quantiles_10_50_90": np.quantile(by_class, [0.1, 0.5, 0.9]).tolist(),
        "confused_pairs": {
            f"{data.classes[i // n]} / {data.classes[i % n]}": int(both.flat[i])
            for i in worst.tolist()
        },
        "share_of_errors_in_top15_pairs": float(both.flat[worst].sum() / wrong.sum()),
        "by_points": {
            f"{lo + 1}-{hi}" if hi < POINT_EDGES[-1] else f"{lo + 1}-": {
                "rows": int(((points > lo) & (points <= hi)).sum()),
                "map3": float(ap[(points > lo) & (points <= hi)].mean()),
            }
            for lo, hi in pairwise(POINT_EDGES)
        },
        "by_country": {
            data.countries[i]: {
                "rows": int((country == i).sum()),
                "map3": float(ap[country == i].mean()),
            }
            for i in common.tolist()
        },
        "map3_by_class_vs_train_rows_correlation": float(
            np.corrcoef(by_class, np.bincount(data.label, minlength=n))[0, 1]
        ),
    }


def write_or_audit(
    analysis_id: str,
    ev: Evaluation,
    store: RunStore,
    run_ids: Sequence[str],
    params: dict[str, object],
    compute: Callable[[], dict[str, object]],
    *,
    audit: bool,
    extra_code: tuple[str, ...] = (),
    shared_code: tuple[str, ...] = (),
    config_files: tuple[str, ...] = (),
    exports: tuple[str, ...] = (),
) -> None:
    """集計を入力・コード・設定のハッシュと結び付けて保存する。audit なら作り直して照合する。

    `extra_code` はコンペの src/、`shared_code` はリポジトリの根からの相対パス。
    """
    root = experiment.COMPETITION_DIR
    export_store = RunStore(root / EXPORT_DIR)
    code = [f"{CODE_ROOT}/{name}" for name in (*ANALYSIS_CODE_FILES, *extra_code)]
    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "039",
        "input_runs": {
            **{
                r: {n: file_sha256(store.artifact_path(r, n)) for n in INPUT_ARTIFACTS}
                for r in run_ids
            },
            **{
                f"export:{e}": {
                    n: file_sha256(export_store.artifact_path(e, n)) for n in EXPORT_ARTIFACTS
                }
                for e in exports
            },
        },
        "code_files": {
            rel: file_sha256(REPO_ROOT / rel)
            for rel in sorted({*code, *SHARED_CODE_FILES, *shared_code})
        },
        "parameters": {
            **params,
            "split_version": SPLIT_VERSION,
            "split_hash": ev.split_hash,
            "data_hash": ev.data.data_hash,
            "config_files": {
                name: file_sha256(root / name) for name in sorted({*CONFIG_FILES, *config_files})
            },
        },
        "external_outputs": {},
    }
    path = root / "analysis" / f"{analysis_id}.json"
    if audit:
        report = audit_analysis_bundle(
            path,
            cv_store=store,
            export_store=export_store,
            repo_root=REPO_ROOT,
            recompute=lambda _m: compute(),
            require_level="analysis_reproduced",
            expected_inputs=contract,
        )
        print(f"audited: {path.name} level={report.level}")
        return
    if path.exists():
        raise FileExistsError(f"既存の分析は上書きしません: {path}")
    results = compute()
    write_analysis_bundle(path, AnalysisManifest(**contract, results=results))
    print(json.dumps(results, ensure_ascii=False, indent=1))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#039 の分析")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pairs", nargs="+", help="base:other の組")
    group.add_argument("--errors", metavar="RUN_ID")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="ANALYSIS_ID")
    action.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)

    ev = make_evaluation(load_dataset(), load_plan(experiment.COMPETITION_DIR))
    store = RunStore(experiment.COMPETITION_DIR)

    def compute() -> dict[str, object]:
        if args.pairs:
            return compute_pairs(store, ev, args.pairs)
        return compute_errors(store, ev, args.errors)

    if args.pairs:
        run_ids = sorted({r for p in args.pairs for r in p.split(":")})
        params: dict[str, object] = {
            "pairs": list(args.pairs),
            "n_bootstrap": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        }
    else:
        run_ids, params = [args.errors], {"errors": args.errors}
    write_or_audit(
        args.write or args.audit, ev, store, run_ids, params, compute, audit=bool(args.audit)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
