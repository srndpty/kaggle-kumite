"""1 位解法の後処理: 1 位候補のクラス件数が均等になるように、クラスごとの係数を確率に掛ける。

test 全体をまとめて使う（1 枚の予測が他の test の絵に依存する）うえ、「test はクラス均等」という仮定に頼る。
通常の推論とは分けて扱い、モデル選定にも export にも使わない。

    uv run python .../src/balance.py --runs E05 P04 --write p6-balance-r4
    ... --runs E05 P04 --audit p6-balance-r4
    ... --reference F00 outputs/late/F00-balanced.csv --write p7-reference-r2   # 既存の参考提出を照合して記録
    ... --reference F00 outputs/late/NEW.csv --create --write NEW_ID          # 参考提出を新しく作って記録
"""

from __future__ import annotations

import argparse
import math
import tempfile
from collections.abc import Sequence
from pathlib import Path

import experiment
import numba
import numpy as np
from analyze import EXPORT_DIR, GATE_CODE, load_scored, write_or_audit
from data import Dataset, load_dataset, read_submission, write_submission
from experiment import Evaluation, load_plan, make_evaluation
from metric import check_probabilities, row_ap3, top_classes

from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import audit_export
from kumite.runs import RunStore

START_ALPHA, MIN_ALPHA = 0.01, 0.0001
ITERATIONS = 3000
SUBSAMPLE_SEED = 42
PROCEDURE = {"alpha_range": [START_ALPHA, MIN_ALPHA], "iterations": ITERATIONS}
REFERENCE_DIR = "outputs/late"


@numba.njit(cache=True)
def _search(
    prob: np.ndarray, coef: np.ndarray, alpha: float, iterations: int
) -> tuple[np.ndarray, float]:
    n, k = prob.shape
    coef = coef.copy()
    top = np.empty(n, np.int64)
    count = np.zeros(k, np.int64)
    for i in range(n):
        top[i] = np.argmax(prob[i] * coef)
        count[top[i]] += 1
    target = n / k
    best, best_gap = coef.copy(), np.abs(count - target).sum()
    for _ in range(iterations):
        c = np.argmax(count)
        coef[c] -= alpha
        for i in range(n):
            if top[i] != c:
                continue
            new, value = 0, prob[i, 0] * coef[0]
            for j in range(1, k):
                candidate = prob[i, j] * coef[j]
                if candidate > value:
                    new, value = j, candidate
            if new != c:
                top[i] = new
                count[c] -= 1
                count[new] += 1
        gap = np.abs(count - target).sum()
        if gap < best_gap:
            best, best_gap = coef.copy(), gap
    return best, best_gap


def class_coefficients(prob: np.ndarray, iterations: int = ITERATIONS) -> np.ndarray:
    """クラスごとに確率へ掛ける係数。1 位の公開コード（predictions_balancing/run.py）と同じ手順。

    1 位に最も多く選ばれたクラスの係数を alpha 下げる操作を繰り返し、件数の偏りが最小の係数を残す。
    偏りが減らなくなったら alpha を半分にする。公開コードと同じく係数の下限は設けない
    （0 以下になると、そのクラスは候補からほぼ消える。分析では個数を記録し、提出では拒否する）。
    """
    check_probabilities(prob, *prob.shape)
    values = prob.astype(np.float64)
    coef = np.ones(prob.shape[1])
    counts = np.bincount(np.argmax(values, axis=1), minlength=len(coef))
    last = float(np.abs(counts - len(prob) / len(coef)).sum())
    alpha = START_ALPHA
    while alpha >= MIN_ALPHA:
        coef, gap = _search(values, coef, alpha, iterations)
        if gap >= last:
            alpha *= 0.5
        last = gap
    return coef


def natural_rows(ev: Evaluation, start: int, stop: int) -> np.ndarray:
    """検証の 1 組から、クラス件数の比が train と同じになるように抜き出した行の位置。"""
    counts = np.bincount(ev.data.label, minlength=len(ev.data.classes))
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    kept: list[np.ndarray] = []
    for c in range(len(counts)):
        rows = start + np.flatnonzero(ev.label[start:stop] == c)
        size = max(1, round(len(rows) * counts[c] / counts.max()))
        kept.append(rng.choice(rows, size, replace=False))
    return np.sort(np.concatenate(kept))


def compute(store: RunStore, ev: Evaluation, run_ids: Sequence[str]) -> dict[str, object]:
    """検証の 1 組を「test 全体」に見立てて、仮定が正しい場合と外れた場合の効果を測る。"""
    out: dict[str, object] = {}
    n_classes = len(ev.data.classes)
    for run_id in run_ids:
        prob = load_scored(store, ev, run_id)
        result: dict[str, object] = {}
        for name in ("uniform", "train_frequency"):
            repeats: list[dict[str, object]] = []
            for start, stop in ev.bounds:
                rows = (
                    np.arange(start, stop) if name == "uniform" else natural_rows(ev, start, stop)
                )
                label, plain = ev.label[rows], top_classes(prob[rows])
                coef = class_coefficients(prob[rows])
                balanced = top_classes(prob[rows] * coef)
                before = float(row_ap3(label, plain).mean())
                after = float(row_ap3(label, balanced).mean())
                predicted = np.bincount(plain[:, 0], minlength=n_classes)
                truth = np.bincount(label, minlength=n_classes)
                fixed = np.bincount(balanced[:, 0], minlength=n_classes)
                repeats.append(
                    {
                        "rows": len(rows),
                        "before": before,
                        "after": after,
                        "diff": after - before,
                        "coef_min": float(coef.min()),
                        "nonpositive_coefs": int((coef <= 0).sum()),
                        "hit_rate_by_rank_before": (plain == label[:, None]).mean(0).tolist(),
                        "hit_rate_by_rank_after": (balanced == label[:, None]).mean(0).tolist(),
                        "label_count_min_max": [int(truth.min()), int(truth.max())],
                        "top1_count_min_max_before": [int(predicted.min()), int(predicted.max())],
                        "top1_count_min_max_after": [int(fixed.min()), int(fixed.max())],
                    }
                )
            result[name] = {
                "mean_diff": math.fsum(float(str(r["diff"])) for r in repeats) / len(repeats),
                "repeats": repeats,
            }
        out[run_id] = result
    return out


def reference_path(path: Path) -> Path:
    """参考提出を置ける場所は outputs/late の直下だけ。正式な run・export の成果物は指定できない。"""
    resolved = path.resolve()
    if resolved.parent != (experiment.COMPETITION_DIR / REFERENCE_DIR).resolve():
        raise ValueError(f"参考提出は {REFERENCE_DIR} の直下だけに置けます: {resolved}")
    if resolved.suffix != ".csv":
        raise ValueError(f"参考提出は .csv だけです: {resolved.name}")
    return resolved


def build_reference(export_id: str, data: Dataset) -> tuple[np.ndarray, dict[str, object]]:
    """証跡を検証した export の確率に後処理を適用し、候補と来歴を返す。"""
    exports = RunStore(experiment.COMPETITION_DIR / EXPORT_DIR)
    report = audit_export(exports, export_id)
    record = report.record
    if record.data_hash != data.data_hash:
        raise ValueError(f"{export_id}: export のデータが、いまのデータと違います")
    prob = exports.load_array(export_id, "test_prob.npy")
    check_probabilities(prob, len(data.test), len(data.classes))
    coef = class_coefficients(prob)
    if (coef <= 0).any():
        raise ValueError("係数が 0 以下になり、確率の順位が壊れます")
    plain, top = top_classes(prob), top_classes(prob * coef)

    def top1_range(values: np.ndarray) -> list[int]:
        counts = np.bincount(values[:, 0], minlength=len(data.classes))
        return [int(counts.min()), int(counts.max())]

    return top, {
        "export": export_id,
        "data_hash": record.data_hash,
        "input_sha256": {
            n: record.artifacts[n]
            for n in ("export_evidence.json", "selection.json", "submission.csv", "test_prob.npy")
        },
        "procedure": PROCEDURE,
        "coefficients": coef.tolist(),
        "coefficients_sha256": array_sha256(coef),
        "top1_count_min_max_before": top1_range(plain),
        "top1_count_min_max_after": top1_range(top),
        "rows_with_changed_top3": int((plain != top).any(axis=1).sum()),
    }


def reference_record(export_id: str, path: Path, data: Dataset) -> dict[str, object]:
    """既にある参考提出が、export から作り直した CSV とバイト単位で同じことを確かめ、来歴を返す。"""
    resolved = reference_path(path)
    top, record = build_reference(export_id, data)
    with tempfile.TemporaryDirectory() as tmp:
        again = Path(tmp) / resolved.name
        write_submission(again, data.test_key_id, top, data.classes)
        if again.read_bytes() != resolved.read_bytes():
            raise ValueError(f"{resolved.name}: {export_id} から作り直した参考提出と一致しません")
    return record | {
        "output": {
            "path": f"{REFERENCE_DIR}/{resolved.name}",
            "bytes": resolved.stat().st_size,
            "sha256": file_sha256(resolved),
        }
    }


def write_reference(export_id: str, path: Path, data: Dataset) -> None:
    """参考提出を新しく作る。既にあるファイルには書かない。"""
    resolved = reference_path(path)
    if resolved.exists():
        raise FileExistsError(f"既存の提出ファイルは上書きしません: {resolved}")
    top, _ = build_reference(export_id, data)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.open("x").close()  # 計算中に同じ名前のファイルができていたら、ここで止まる
    write_submission(resolved, data.test_key_id, top, data.classes)
    if not np.array_equal(read_submission(resolved, data.test_key_id, data.classes), top):
        raise ValueError("書き出した提出 CSV が元の候補と一致しません")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#039 クラス件数をそろえる後処理")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--runs", nargs="+", help="検証での効果を測る run")
    target.add_argument("--reference", nargs=2, metavar=("EXPORT_ID", "CSV"))
    parser.add_argument("--create", action="store_true", help="記録の前に参考提出を新しく作る")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="ANALYSIS_ID")
    action.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    if args.create and not (args.reference and args.write):
        parser.error("--create は --reference と --write と一緒に使います")
    data, root = load_dataset(), experiment.COMPETITION_DIR
    ev, store = make_evaluation(data, load_plan(root)), RunStore(root)
    analysis_id, extra_code = args.write or args.audit, ("balance.py",)
    if args.runs:
        write_or_audit(
            analysis_id,
            ev,
            store,
            args.runs,
            {"runs": list(args.runs), **PROCEDURE, "subsample_seed": SUBSAMPLE_SEED},
            lambda: compute(store, ev, args.runs),
            audit=bool(args.audit),
            extra_code=extra_code,
        )
        return 0
    export_id, path = args.reference[0], Path(args.reference[1])
    if args.create:
        write_reference(export_id, path, data)
    write_or_audit(
        analysis_id,
        ev,
        store,
        [],
        {"reference": f"{REFERENCE_DIR}/{path.name}", **PROCEDURE},
        lambda: reference_record(export_id, path, data),
        audit=bool(args.audit),
        extra_code=extra_code,
        shared_code=(GATE_CODE,),
        exports=(export_id,),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
