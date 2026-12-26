"""P4 の run 間の差を、患者単位の bootstrap で見る。

**`metric.py` には触らない。** あれは E00・E01 の `SourceSpec` に入っているので、
公開済み run の照合対象を後から書き換えないため、分析用の分解はここに置く。

### 患者ごとの寄与

RSNA Trauma Metric は 6 項目（5 群 + any_injury）の単純平均で、各項目は
`Σ_i w_i (−log p_i) / Σ_i w_i` である。よって患者 i の全体への寄与は

    c_i = (1/6) Σ_g w_{i,g} (−log p_{i,g}) / W_g        （W_g = Σ_j w_{j,g}）

で、`Σ_i c_i` は pooled スコアに一致する（`test_p4_analysis066.py` で検査する）。

### bootstrap を 2 通りで出す

患者を再標本化するとき、分母 `W_g`（重みの総和）をどう扱うかで 2 通りある。

- **近似版**: `W_g` を元の全患者から計算した値で固定する。「同じ患者集合に対する
  2 つの run の差」という比較の意味がはっきりする
- **厳密版**: 再標本ごとに分子と分母を両方計算し直す。公式 weighted log loss そのものの
  差に対する bootstrap になる（レビュー指摘の改善提案①）

両方を出して併記する。どちらか一方だけを信じる理由がないので、結論が食い違わないことを
確かめるために 2 つ並べる。
"""

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from data import COMPETITION_DIR, COMPETITION_SLUG, load_labels
from folds import N_SPLITS, SPLIT_VERSION
from inputs import REPO_ROOT
from metric import any_injury_labels, group_weights, normalize_to_one
from split_report import verify_split
from targets import ALL_GROUPS, ANY_INJURY_WEIGHTS, group_columns
from targets import target_columns as all_target_columns

from kumite.bootstrap import group_bootstrap_diff
from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.runs import RunStore

ANALYSIS_CODE_FILES = (
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/p4_analysis.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/metric.py",
    "competitions/066-rsna-2023-abdominal-trauma-detection/src/targets.py",
)
TRACKED_RUN_ARTIFACTS = ("oof.csv",)

ANALYSIS_ID = "p4_run_comparison_v1"
EPS = 1e-15
ANY_INJURY_POSITIVE_WEIGHT = float(ANY_INJURY_WEIGHTS[1])
ANY_INJURY_NEGATIVE_WEIGHT = float(ANY_INJURY_WEIGHTS[0])


@dataclass(frozen=True)
class Contributions:
    """患者ごとの寄与と、その合計（= pooled スコア）。"""

    per_patient: np.ndarray
    total: float
    per_item: dict[str, np.ndarray]


def patient_contributions(solution: pd.DataFrame, submission: pd.DataFrame) -> Contributions:
    """患者ごとの寄与へ分解する。合計は `trauma_score` の pooled と一致する。"""
    n_items = len(ALL_GROUPS) + 1
    per_patient = np.zeros(len(solution), dtype=np.float64)
    per_item: dict[str, np.ndarray] = {}

    for group in ALL_GROUPS:
        columns = group_columns(group)
        probs = normalize_to_one(submission[list(columns)].to_numpy(dtype=np.float64))
        truth = solution[list(columns)].to_numpy(dtype=np.float64)
        weights = group_weights(solution, group)
        picked = (probs * truth).sum(axis=1)
        losses = -np.log(np.clip(picked, EPS, None))
        share = weights * losses / (weights.sum() * n_items)
        per_item[group] = share
        per_patient += share

    any_truth = any_injury_labels(solution).astype(np.float64)
    any_pred = np.zeros(len(solution), dtype=np.float64)
    for group in ALL_GROUPS:
        columns = group_columns(group)
        probs = normalize_to_one(submission[list(columns)].to_numpy(dtype=np.float64))
        any_pred = np.maximum(any_pred, 1.0 - probs[:, 0])
    any_weights = np.where(any_truth == 1.0, ANY_INJURY_POSITIVE_WEIGHT, ANY_INJURY_NEGATIVE_WEIGHT)
    clipped = np.clip(any_pred, EPS, 1.0 - EPS)
    any_losses = np.where(any_truth == 1.0, -np.log(clipped), -np.log(1.0 - clipped))
    share = any_weights * any_losses / (any_weights.sum() * n_items)
    per_item["any_injury"] = share
    per_patient += share

    return Contributions(per_patient=per_patient, total=float(per_patient.sum()), per_item=per_item)


def load_oof(store: RunStore, run_id: str) -> pd.DataFrame:
    """公開 run の OOF を読む（読み取り専用。成果物は書き換えない）。"""
    frame = pd.read_csv(store.artifact_path(run_id, "oof.csv"))
    missing = [column for column in all_target_columns() if column not in frame.columns]
    if missing:
        raise ValueError(f"{run_id} の OOF に列が足りません: {missing}")
    return frame


def exact_bootstrap_diff(
    solution: pd.DataFrame,
    base: pd.DataFrame,
    other: pd.DataFrame,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """再標本ごとに分子と分母を両方計算し直す bootstrap。

    近似版（`compare`）は重み和 `W_g` を全患者で固定するが、ここでは再標本に含まれる
    患者だけで `W_g` を計算し直す。公式 weighted log loss の差そのものを再標本化した
    ことになる（レビュー指摘の改善提案①）。

    患者 i・項目 g ごとの「重み付き損失」と「重み」を別々に持ち、再標本では
    `Σ w·loss / Σ w` を項目ごとに出して 6 項目を平均する。
    """
    base_parts = weighted_parts(solution, base)
    other_parts = weighted_parts(solution, other)
    keys = sorted(base_parts)
    n_patients = len(solution)
    rng = np.random.default_rng(seed)

    def pooled(parts: dict[str, tuple[np.ndarray, np.ndarray]], rows: np.ndarray) -> float:
        total = 0.0
        for key in keys:
            weighted_loss, weight = parts[key]
            denominator = weight[rows].sum()
            if denominator <= 0.0:
                raise ValueError(f"{key} の重み和が 0 になりました")
            total += weighted_loss[rows].sum() / denominator
        return total / len(keys)

    everyone = np.arange(n_patients)
    point = pooled(other_parts, everyone) - pooled(base_parts, everyone)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        rows = rng.integers(0, n_patients, size=n_patients)
        draws[index] = pooled(other_parts, rows) - pooled(base_parts, rows)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "point_diff": float(point),
        "ci_low": float(low),
        "ci_high": float(high),
        "share_negative": float((draws < 0.0).mean()),
    }


def weighted_parts(
    solution: pd.DataFrame, submission: pd.DataFrame
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """項目ごとに (重み × 損失, 重み) を患者単位で返す。厳密版 bootstrap が使う。"""
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for group in ALL_GROUPS:
        columns = group_columns(group)
        probs = normalize_to_one(submission[list(columns)].to_numpy(dtype=np.float64))
        truth = solution[list(columns)].to_numpy(dtype=np.float64)
        weights = group_weights(solution, group)
        picked = (probs * truth).sum(axis=1)
        losses = -np.log(np.clip(picked, EPS, None))
        parts[group] = (weights * losses, weights)

    any_truth = any_injury_labels(solution).astype(np.float64)
    any_pred = np.zeros(len(solution), dtype=np.float64)
    for group in ALL_GROUPS:
        columns = group_columns(group)
        probs = normalize_to_one(submission[list(columns)].to_numpy(dtype=np.float64))
        any_pred = np.maximum(any_pred, 1.0 - probs[:, 0])
    any_weights = np.where(any_truth == 1.0, ANY_INJURY_POSITIVE_WEIGHT, ANY_INJURY_NEGATIVE_WEIGHT)
    clipped = np.clip(any_pred, EPS, 1.0 - EPS)
    any_losses = np.where(any_truth == 1.0, -np.log(clipped), -np.log(1.0 - clipped))
    parts["any_injury"] = (any_weights * any_losses, any_weights)
    return parts


def compare(
    solution: pd.DataFrame, base: pd.DataFrame, other: pd.DataFrame, *, seed: int = 42
) -> dict[str, object]:
    """2 つの run の差を、患者単位の bootstrap で見る。"""
    base_c = patient_contributions(solution, base)
    other_c = patient_contributions(solution, other)
    patients = solution["patient_id"].to_numpy()
    # 寄与は「合計すると pooled」なので、平均ではなく合計の差を見たい。
    # group_bootstrap_diff は平均の差を返すので、患者数を掛けて合計の差に直す。
    diff = group_bootstrap_diff(
        base_c.per_patient,
        other_c.per_patient,
        patients,
        transform=lambda values: values,
        n_bootstrap=2000,
        seed=seed,
    )
    scale = float(len(patients))
    return {
        "base_total": base_c.total,
        "other_total": other_c.total,
        "observed_diff": other_c.total - base_c.total,
        "bootstrap_point_diff": float(diff.point) * scale,
        "bootstrap_ci_low": float(diff.low) * scale,
        "bootstrap_ci_high": float(diff.high) * scale,
        "bootstrap_share_negative": float(diff.share_negative),
        "bootstrap_note": (
            "患者単位の再標本化 2,000 回。各項目の重み和 W_g は元の全患者で固定した近似。"
        ),
        "bootstrap_exact": exact_bootstrap_diff(solution, base, other, seed=seed),
        "bootstrap_exact_note": (
            "再標本ごとに分子と分母を両方計算し直した版。公式 weighted log loss の"
            "差そのものを再標本化している"
        ),
        "per_item_diff": {
            key: float(other_c.per_item[key].sum() - base_c.per_item[key].sum())
            for key in sorted(base_c.per_item)
        },
    }


def compute_analysis(
    store: RunStore, runs: list[str], *, analysis_id: str = ANALYSIS_ID
) -> dict[str, object]:
    """基準 run（最初の 1 件）に対する各 run の差をまとめる。

    `analysis_id` は呼び出し側から渡す。既存の
    `p7_final_vs_constant_v1.json` / `p7_e06_vs_e08_v1.json` は、ここが固定値
    `p4_run_comparison_v1` だったため、`results.analysis_id` がマニフェスト外側の
    `analysis_id` と食い違っている。既存の証跡は書き換えず、以後のものから直す。
    """
    solution = load_labels()
    frames = {run_id: load_oof(store, run_id) for run_id in runs}
    base_id = runs[0]
    for run_id, frame in frames.items():
        if frame["patient_id"].tolist() != solution["patient_id"].tolist():
            raise ValueError(f"{run_id} の患者 ID が正解表と並びごと一致しません")

    totals: dict[str, float] = {}
    for run_id, frame in frames.items():
        contributions = patient_contributions(solution, frame)
        totals[run_id] = contributions.total

    comparisons = {
        run_id: compare(solution, frames[base_id], frames[run_id]) for run_id in runs[1:]
    }
    return {
        "analysis_id": analysis_id,
        "metric": "rsna_trauma_metric",
        "greater_is_better": False,
        "base_run": base_id,
        "runs": runs,
        "pooled_from_contributions": totals,
        "comparisons": comparisons,
        "note": (
            "患者ごとの寄与へ分解して再標本化した。寄与の合計は trauma_score の pooled と一致する"
            "（test_p4_analysis066.py で検査）。"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--analysis-id", default=ANALYSIS_ID)
    parser.add_argument("--runs", nargs="+", default=["E00", "E01"])
    args = parser.parse_args()

    split_record = verify_split()
    store = RunStore(COMPETITION_DIR)
    runs = list(args.runs)

    input_runs = {
        run_id: {
            artifact: file_sha256(store.artifact_path(run_id, artifact))
            for artifact in TRACKED_RUN_ARTIFACTS
        }
        for run_id in runs
    }
    code_hashes = {rel: file_sha256(REPO_ROOT / rel) for rel in ANALYSIS_CODE_FILES}
    params: dict[str, object] = {
        "runs": runs,
        "base_run": runs[0],
        "n_bootstrap": 2000,
        "bootstrap_seed": 42,
        "split_version": SPLIT_VERSION,
        "split_hash": str(split_record["split_hash"]),
        "data_hash": str(split_record["data_hash"]),
        "n_splits": N_SPLITS,
    }
    contract: AnalysisInputContract = {
        "analysis_id": args.analysis_id,
        "competition_id": COMPETITION_SLUG,
        "input_runs": input_runs,
        "code_files": code_hashes,
        "parameters": params,
        "external_outputs": {},
    }
    out_path = COMPETITION_DIR / "analysis" / f"{args.analysis_id}.json"

    if args.action == "write":
        if out_path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {out_path}")
        results = compute_analysis(store, runs, analysis_id=args.analysis_id)
        json.dumps(results, allow_nan=False)
        write_analysis_bundle(
            out_path,
            AnalysisManifest(
                analysis_id=args.analysis_id,
                competition_id=COMPETITION_SLUG,
                input_runs=input_runs,
                code_files=code_hashes,
                parameters=params,
                results=results,
            ),
        )
        print(f"written: {out_path}")
        print(json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        report = audit_analysis_bundle(
            out_path,
            cv_store=store,
            repo_root=REPO_ROOT,
            expected_inputs=contract,
            recompute=lambda _: compute_analysis(store, runs, analysis_id=args.analysis_id),
            require_level="analysis_reproduced",
        )
        print(json.dumps({"level": report.level, "unverified": report.unverified_aspects}))


if __name__ == "__main__":
    main()
