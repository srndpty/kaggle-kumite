"""P4（自力の仮説）と P6（上位解法の再現）の選定を検証し、最終採用を決める。

2 段階に分けるのは、**自力で得た結論と上位解法を再現した結論を区別する**ため
（README の P5 節に書いた手順からの逸脱に対する代替保証でもある）。
P6 の勝者は、P4 の勝者を許容差 `DEFAULT_TIE_TOLERANCE` を超えて下回ったときだけ採用する。

記録は追記のみ。既に記録があれば**書き換えず、再計算結果との一致を要求する**。
検証は読み取り専用で、訂正や追加監査は別 ID に記録する。

実行（リポジトリの根で）:
`uv run python competitions/066-rsna-2023-abdominal-trauma-detection/src/final_selection.py p4`
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from baseline import build_oof, fold_constants
from data import COMPETITION_DIR, load_labels
from experiment import METRIC, normalize_groups
from folds import N_SPLITS, UNIT_COLUMN
from inputs import DEFAULT_TIE_TOLERANCE, build_selection_plan
from metric import check_patient_ids, check_predictions, trauma_score
from split_report import load_fold_ids, verify_split

from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import (
    AssessOOF,
    Selection,
    SelectionPlan,
    select_runs,
    selection_plan_hash,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

Stage = Literal["p4", "p6"]
RECEIPTS: dict[Stage, Path] = {
    "p4": Path("outputs") / "selection_p4.json",
    "p6": Path("outputs") / "selection_p6.json",
}
FINAL_SELECTION_REL = Path("outputs") / "final_selection.json"


CONSTANT_RUNS = frozenset({"E00"})
IMAGE_RUNS = frozenset({"E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08"})


def reconstruct_constant_oof(
    get_path: Callable[[str], Path],
    labels: pd.DataFrame,
    fold_ids: np.ndarray,
    oof: pd.DataFrame,
    record: ExperimentRecord,
) -> dict[str, Any]:
    """定数 run: 学習 fold の加重出現割合から OOF を組み直して照合する。

    `fold_constants.json` に記録された定数が、その fold の**学習側**ラベルだけから
    再現できること、そしてその定数を並べたものが `oof.csv` と一致することを見る。
    定数の作り方（`prior`）は封印済みの `params` から取る。
    """
    prior = record.params.get("prior")
    if not isinstance(prior, str):
        raise ValueError(f"定数 run に prior が記録されていません: {record.run_id}")
    stored = json.loads(get_path("fold_constants.json").read_text(encoding="utf-8"))
    rebuilt_constants = fold_constants(labels, fold_ids, prior=prior)
    if rebuilt_constants != stored:
        raise ValueError("fold ごとの定数が学習ラベルから再現できません")
    rebuilt_oof = build_oof(labels, fold_ids, prior=prior)
    columns = [c for c in oof.columns if c != UNIT_COLUMN]
    if not np.allclose(
        oof[columns].to_numpy(dtype=np.float64),
        rebuilt_oof[columns].to_numpy(dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("定数 OOF が再構成と一致しません")
    return {"kind": "constant", "prior": prior, "folds": len(stored)}


def reconstruct_image_oof(get_path: Callable[[str], Path], oof: pd.DataFrame) -> dict[str, Any]:
    """画像 run: 封印済みの生予測から群内正規化を組み直して照合する。

    後処理が群内正規化だけであることを、選定の時点でもう一度確かめる。
    """
    raw = np.load(get_path("raw_patient_probs.npy"))
    columns = [c for c in oof.columns if c != UNIT_COLUMN]
    values = oof[columns].to_numpy(dtype=np.float64)
    if raw.shape != values.shape:
        raise ValueError(f"生予測の形が OOF と違います: {raw.shape} != {values.shape}")
    rebuilt = normalize_groups(raw)
    if not np.allclose(values, rebuilt, atol=1e-12, rtol=0.0):
        raise ValueError("OOF が生予測の群内正規化と一致しません")
    return {"kind": "image", "rows": int(raw.shape[0])}


def make_selection_assess(labels: pd.DataFrame, fold_ids: np.ndarray) -> AssessOOF:
    """選定で使う採点。保存 `oof.csv` の再採点に加え、**run 固有の再構成**まで行う。

    以前は全 run に共通する再採点だけだった。成果物の構成が違う run を同じ計画で
    比べられるようにしたためだが、検証内容まで削る必要はなかった（レビュー指摘 P2-2）。
    run の種類で振り分け、**知らないレシピは落とす**（fail-closed）。

    | 対象 | 選定時の再構成 |
    |---|---|
    | E00 | 学習 fold の加重出現割合から定数を再構成 |
    | E01〜E08 | 生予測から群内正規化を再構成 |
    | 全 run | 患者 ID・確率の範囲・fold score・pooled score |
    """
    solution = labels.copy()

    def _assess(
        get_path: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        oof = pd.read_csv(get_path("oof.csv"))
        check_predictions(oof)
        check_patient_ids(solution, oof)

        run_id = record.run_id.split("-", 1)[0]
        if run_id in CONSTANT_RUNS:
            reconstruct_constant_oof(get_path, labels, fold_ids, oof, record)
        elif run_id in IMAGE_RUNS:
            reconstruct_image_oof(get_path, oof)
        else:
            raise ValueError(
                f"選定時の再構成の仕方が決まっていない run です: {record.run_id}"
                "（新しいレシピを足したら、この振り分けにも足すこと）"
            )

        fold_scores = [
            trauma_score(solution.loc[fold_ids == fold], oof.loc[fold_ids == fold]).score
            for fold in range(N_SPLITS)
        ]
        return fold_scores, trauma_score(solution, oof).score

    return _assess


def stage_plan(stage: Stage, split_hash: str) -> SelectionPlan:
    """各段階の事前固定 `SelectionPlan`（学習時に封印した計画と同一）を返す。"""
    return build_selection_plan(
        {
            "metric": METRIC,
            "greater_is_better": False,
            "score_basis": "pooled",
            "split_version": "mlskf_patient_v1",
            "split_hash": split_hash,
        },
        stage=stage,
    )


def select_or_verify(
    store: RunStore,
    stage: Stage,
    assess: AssessOOF,
    split_hash: str,
    *,
    root: Path = COMPETITION_DIR,
) -> tuple[Selection, str]:
    """選定記録が無ければ再採点して書き、あれば独立再検証する。記録の SHA-256 も返す。"""
    plan = stage_plan(stage, split_hash)
    receipt = root / RECEIPTS[stage]
    if not receipt.is_file():
        write_selection(receipt, select_runs(store, plan, assess))
    return verify_selection(store, plan, receipt, assess), file_sha256(receipt)


@dataclass(frozen=True)
class FinalDecision:
    """P4・P6 選定の独立検証に基づく最終採用決定。"""

    p4: Selection
    p4_receipt_sha256: str
    p6: Selection
    p6_receipt_sha256: str
    required_improvement: float
    observed_improvement: float
    final_winner: str
    adopted_stage: Stage
    p4_plan_hash: str
    p6_plan_hash: str

    @property
    def adopted_selection(self) -> Selection:
        return self.p4 if self.adopted_stage == "p4" else self.p6

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "metric": METRIC,
            "score_basis": "pooled",
            "greater_is_better": False,
            "rule": (
                "P6（上位解法の再現）の勝者は、P4（自力の仮説）の勝者を "
                f"{self.required_improvement} を超えて下回ったときだけ採用する"
            ),
            "p4_plan_hash": self.p4_plan_hash,
            "p4_winner": self.p4.winner,
            "p4_scores": {k: float(v) for k, v in sorted(self.p4.scores.items())},
            "p4_receipt_sha256": self.p4_receipt_sha256,
            "p6_plan_hash": self.p6_plan_hash,
            "p6_winner": self.p6.winner,
            "p6_scores": {k: float(v) for k, v in sorted(self.p6.scores.items())},
            "p6_receipt_sha256": self.p6_receipt_sha256,
            "required_improvement": self.required_improvement,
            "observed_improvement": self.observed_improvement,
            "final_winner": self.final_winner,
            "adopted_stage": self.adopted_stage,
        }


def decide_final(
    p4: Selection,
    p4_sha: str,
    p6: Selection,
    p6_sha: str,
    *,
    p4_plan_hash: str,
    p6_plan_hash: str,
    required_improvement: float = DEFAULT_TIE_TOLERANCE,
) -> FinalDecision:
    """小さいほど良い指標で、P6 勝者の改善量が許容差を超えた場合のみ P6 を採用する。"""
    if required_improvement < 0.0:
        raise ValueError(f"required_improvement は非負が必要です: {required_improvement}")
    improvement = float(p4.scores[p4.winner]) - float(p6.scores[p6.winner])
    adopted: Stage = "p6" if improvement > required_improvement else "p4"
    return FinalDecision(
        p4=p4,
        p4_receipt_sha256=p4_sha,
        p6=p6,
        p6_receipt_sha256=p6_sha,
        required_improvement=required_improvement,
        observed_improvement=improvement,
        final_winner=p6.winner if adopted == "p6" else p4.winner,
        adopted_stage=adopted,
        p4_plan_hash=p4_plan_hash,
        p6_plan_hash=p6_plan_hash,
    )


def final_decision(
    store: RunStore, assess: AssessOOF, split_hash: str, *, root: Path = COMPETITION_DIR
) -> FinalDecision:
    """両段階の選定を検証し、最終採用記録を書く（既存記録は再計算との一致を要求する）。"""
    p4, p4_sha = select_or_verify(store, "p4", assess, split_hash, root=root)
    p6, p6_sha = select_or_verify(store, "p6", assess, split_hash, root=root)
    decision = decide_final(
        p4,
        p4_sha,
        p6,
        p6_sha,
        p4_plan_hash=selection_plan_hash(stage_plan("p4", split_hash)),
        p6_plan_hash=selection_plan_hash(stage_plan("p6", split_hash)),
    )
    path = root / FINAL_SELECTION_REL
    doc = json.dumps(decision.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.is_file():
        if path.read_text(encoding="utf-8") != doc:
            raise ValueError("最終採用記録が再計算結果と一致しません")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(doc)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("p4", "p6", "final"))
    args = parser.parse_args()

    split_record = verify_split()
    split_hash = str(split_record["split_hash"])
    labels = load_labels()
    fold_ids = load_fold_ids()
    store = RunStore(COMPETITION_DIR)
    assess = make_selection_assess(labels, fold_ids)

    if args.stage == "final":
        decision = final_decision(store, assess, split_hash)
        print(json.dumps(decision.to_dict(), indent=2, ensure_ascii=False, sort_keys=True))
        return

    stage: Stage = "p4" if args.stage == "p4" else "p6"
    selection, digest = select_or_verify(store, stage, assess, split_hash)
    print(f"{stage} winner={selection.winner} sha256={digest}")
    for run_id, score in sorted(selection.scores.items()):
        print(f"  {run_id}: {float(score):.6f}")


if __name__ == "__main__":
    main()
