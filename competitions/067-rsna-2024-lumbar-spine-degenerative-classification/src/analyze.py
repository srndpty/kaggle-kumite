"""#067 の報告書用の集計（再採点・study 単位のペア bootstrap・勝者の誤差分析・Late Submission）。

    uv run python analyze.py --write ../analysis-p7.json [--export-id F00 --late-csv ../outputs/late.csv]
    uv run python analyze.py --verify ../analysis-p8.json --export-id F00 --late-csv ../outputs/late.csv

公式指標は条件群ごとの重み付き平均なので、行損失の平均を前提にした kumite.bootstrap は使わず、
study を再標本化して公式の score をそのまま計算する。--verify は既存の JSON を書き換えない。
保存済みの JSON は見ずに、実行設定（RUNS・CODE・引数の export と Late CSV）と実際の run 記録・ファイルから
期待する入力契約を組み立て、JSON の入力欄（run・成果物・コード・パラメータ・外部出力）と完全一致を確かめてから、
原始成果物から再計算した結果全体を照合する。
"""

import argparse
import csv
import math
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from artifacts import OOF, RAW
from experiment import ROOT, assessor, receipt_file, selection_plan
from inputs import Inputs, audit_input
from labels import GROUP_MASKS, GROUPS, LEVELS, LOCATIONS, MISSING, SEVERITIES
from metric import SAMPLE_WEIGHTS, score

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_selection
from kumite.runs import RunStore

REPO = ROOT.parents[1]
RUNS = ("E00", "E01", "E02", "E03", "E04", "S00", "S01", "S02")
# (比較の名前, 基準, 比較対象)。差は 対象 - 基準 で、負が改善
PAIRS = (
    ("H1 補正", "E00", "E01"),
    ("H1 重み付き損失", "E00", "E02"),
    ("補正と重み付き損失", "E01", "E02"),
    ("H2 切り出し", "E01", "E03"),
    ("H3 全種別", "E03", "E04"),
    ("再実行の揺れ", "E03", "S00"),
    ("P6 左右共有", "S00", "S01"),
    ("P6 脊柱管後処理", "S00", "S02"),
)
RESAMPLES = 2000
BOOTSTRAP_SEED = 67
CODE = ("analyze", "experiment", "metric", "labels", "inputs")


def pair_bootstrap(grades: np.ndarray, base: np.ndarray, other: np.ndarray) -> dict[str, object]:
    """study を復元抽出し、総合スコアと条件群ごとのスコアの差 (other - base) の 95% 区間を求める。"""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    keys = ("overall", *score(grades, base).groups)
    draws = {k: np.empty(RESAMPLES) for k in keys}
    for i in range(RESAMPLES):
        idx = rng.integers(0, len(grades), len(grades))
        a, b = score(grades[idx], base[idx]), score(grades[idx], other[idx])
        draws["overall"][i] = b.overall - a.overall
        for g in a.groups:
            draws[g][i] = b.groups[g] - a.groups[g]
    full_a, full_b = score(grades, base), score(grades, other)
    point = {"overall": full_b.overall - full_a.overall}
    point.update({g: full_b.groups[g] - full_a.groups[g] for g in full_a.groups})
    out: dict[str, object] = {}
    for k in keys:
        low, high = np.percentile(draws[k], [2.5, 97.5])
        out[k] = {
            "point": float(point[k]),
            "low": float(low),
            "high": float(high),
            "share_negative": float((draws[k] < 0).mean()),
        }
    return out


def location_losses(grades: np.ndarray, probs: np.ndarray) -> dict[str, dict[str, float]]:
    """部位ごとの重み付き LogLoss（指標と同じ重み・欠損除外）。誤差分析用で、指標の再現ではない。"""
    out: dict[str, dict[str, float]] = {}
    for j, location in enumerate(LOCATIONS):
        g = grades[:, j]
        keep = g != MISSING
        w = SAMPLE_WEIGHTS[g[keep]]
        p = np.clip(probs[keep, j, g[keep]], np.finfo(np.float64).eps, 1.0)
        out[location] = {
            "loss": float((w * -np.log(p)).sum() / w.sum()),
            "n": int(keep.sum()),
            "severe_rate": float((g[keep] == 2).mean()),
            "mean_severe_prob": float(probs[keep, j, 2].mean()),
        }
    return out


def level_table(losses: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """条件群 × レベルの平均損失（左右は平均）。"""
    table: dict[str, dict[str, float]] = {}
    for group in GROUPS:
        members = [loc for loc, m in zip(LOCATIONS, GROUP_MASKS[group], strict=True) if m]
        table[group] = {
            level: float(np.mean([losses[loc]["loss"] for loc in members if loc.endswith(level)]))
            for level in (lv.lower().replace("/", "_") for lv in LEVELS)
        }
    return table


def confusion(grades: np.ndarray, probs: np.ndarray) -> dict[str, list[list[int]]]:
    """条件群ごとの正解 × 予測（確率最大のクラス）の件数。"""
    out: dict[str, list[list[int]]] = {}
    for group in GROUPS:
        g = grades[:, GROUP_MASKS[group]].ravel()
        p = probs[:, GROUP_MASKS[group]].reshape(-1, 3).argmax(-1)
        keep = g != MISSING
        matrix = np.zeros((3, 3), dtype=int)
        np.add.at(matrix, (g[keep], p[keep]), 1)
        out[group] = matrix.tolist()
    return out


def read_late(path: Path, export_id: str) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [
            r for r in csv.DictReader(stream) if r["description"] == f"kumite 067 {export_id} final"
        ]
    if len(rows) != 1:
        raise ValueError(f"{export_id} の Late Submission が 1 件ではありません: {len(rows)}")
    (row,) = rows
    public, private = float(row["publicScore"]), float(row["privateScore"])
    if row["status"] != "SubmissionStatus.COMPLETE" or not all(
        math.isfinite(s) and s > 0 for s in (public, private)
    ):
        raise ValueError("Late Submission の採点結果が不正です")
    return {"export_id": export_id, "date": row["date"], "public": public, "private": private}


def compute(inputs: Inputs, store: RunStore) -> dict[str, object]:
    grades = inputs.labels.grades
    assess = assessor(inputs)
    p4 = verify_selection(store, selection_plan("p4"), receipt_file("p4"), assess)
    p6 = verify_selection(store, selection_plan("p6"), receipt_file("p6"), assess)
    oof = {r: np.load(store.artifact_path(r, OOF), allow_pickle=False) for r in RUNS}
    raw = {r: np.load(store.artifact_path(r, RAW), allow_pickle=False) for r in RUNS}
    runs: dict[str, object] = {}
    for r in RUNS:
        s = score(grades, oof[r])
        if abs(s.overall - store.record(r).oof_score) > 1e-12:
            raise ValueError(f"{r} の再採点値が記録と一致しません")
        runs[r] = {"oof": s.overall, "groups": dict(s.groups)}
    winner = p6.winner
    losses = location_losses(grades, oof[winner])
    results: dict[str, object] = {
        "p4_winner": p4.winner,
        "p6_winner": winner,
        "runs": runs,
        "pairs": {
            name: {"base": a, "other": b, **pair_bootstrap(grades, oof[a], oof[b])}
            for name, a, b in PAIRS
        },
        "winner_error": {
            "levels": level_table(losses),
            "locations": losses,
            "confusion": confusion(grades, oof[winner]),
            "uncorrected_mean_probs": {
                group: dict(
                    zip(
                        SEVERITIES,
                        raw[winner][:, GROUP_MASKS[group]].reshape(-1, 3).mean(0).tolist(),
                        strict=True,
                    )
                )
                for group in GROUPS
            },
        },
    }
    return results


def contract_for(
    inputs: Inputs, export_id: str | None, late_csv: Path | None
) -> AnalysisInputContract:
    """集計が読む入力の契約を、実行設定と実際の run 記録・ファイルから組み立てる（保存済みの JSON は読まない）。

    compute は RUNS の OOF と RAW、export があればその submission.csv と Late CSV、CODE の集計コードを読む。
    """
    if (export_id is None) != (late_csv is None):
        raise ValueError("--export-id と --late-csv は両方指定するか、両方省略してください")
    store = RunStore(ROOT)
    used: dict[str, dict[str, str]] = {
        f"cv:{r}": {name: store.record(r).artifacts[name] for name in (OOF, RAW)} for r in RUNS
    }
    external: dict[str, str] = {}
    if export_id is not None and late_csv is not None:
        exported = RunStore(ROOT / "outputs" / "exports").record(export_id)
        used[f"export:{export_id}"] = {"submission.csv": exported.artifacts["submission.csv"]}
        external[late_csv.resolve().relative_to(REPO).as_posix()] = file_sha256(late_csv)
    code = [ROOT / "src" / f"{m}.py" for m in CODE]
    return {
        "analysis_id": "067-final" if export_id else "067-cv",
        "competition_id": "067",
        "input_runs": used,
        "code_files": {path.relative_to(REPO).as_posix(): file_sha256(path) for path in code},
        "parameters": {
            "data_sha256": inputs.data_hash,
            "split_sha256": inputs.split_hash,
            "resamples": RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "runs": list(RUNS),
            "export_id": export_id,
        },
        "external_outputs": external,
    }


def results_for(inputs: Inputs, export_id: str | None, late_csv: Path | None) -> dict[str, object]:
    results = compute(inputs, RunStore(ROOT))
    if export_id is not None and late_csv is not None:
        results["late_submission"] = read_late(late_csv, export_id)
    return results


def manifest_for(inputs: Inputs, export_id: str | None, late_csv: Path | None) -> AnalysisManifest:
    contract = contract_for(inputs, export_id, late_csv)
    return AnalysisManifest(**contract, results=results_for(inputs, export_id, late_csv))


def verify_bundle(
    path: Path,
    expected: AnalysisInputContract,
    recompute: Callable[[AnalysisManifest], Mapping[str, object]],
) -> None:
    """入力契約を先に照合し、そのあと結果全体を再計算して照合する（analysis_reproduced 水準）。"""
    audit_analysis_bundle(
        path,
        cv_store=RunStore(ROOT),
        repo_root=REPO,
        export_store=RunStore(ROOT / "outputs" / "exports"),
        external_root=REPO,
        recompute=recompute,
        require_level="analysis_reproduced",
        expected_inputs=expected,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--export-id")
    parser.add_argument("--late-csv", type=Path)
    args = parser.parse_args()
    inputs = audit_input()
    if args.write is not None:
        if args.write.exists():
            parser.error("既存の分析を保全するため新しい出力先を指定してください")
        write_analysis_bundle(args.write, manifest_for(inputs, args.export_id, args.late_csv))
        print(args.write)
        return
    # 期待値も再計算も引数と実入力だけから作る（保存済みの JSON の値は使わない）
    expected = contract_for(inputs, args.export_id, args.late_csv)
    verify_bundle(
        args.verify, expected, lambda _: results_for(inputs, args.export_id, args.late_csv)
    )
    print("analysis_reproduced")


if __name__ == "__main__":
    main()
