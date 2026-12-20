"""#065 の P4→P6 最終採用規則の機械的決定・証跡保存・独立再検証。

- 候補集合（P4: `E00..E04`、P6: `P6A, P6B`）と許容差（`DEFAULT_TIE_TOLERANCE=0.005`）はコードに固定する。
- P4・P6 の各選定記録（`outputs/selection_p4.json` / `outputs/selection_p6.json`）は `write_selection` で書き、
  再実行時は `verify_selection()` で独立再検証する（既存記録は上書きしない）。
- 最終採用規則（P6 学習前に固定）: P6 勝者の pooled OOF Weighted LogLoss が P4 勝者より
  `DEFAULT_TIE_TOLERANCE` を超えて小さい場合のみ P6 勝者を採用し、それ以外は P4 勝者を採用する。
- Late Submission のスコアはこの決定に使わない。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from experiment import build_selection_plan_for_recipe, make_assess_oof
from folds import build_study_folds
from inputs import (
    COMPETITION_DIR,
    DEFAULT_TIE_TOLERANCE,
    P4_SELECTION_CANDIDATES,
    P6_SELECTION_CANDIDATES,
    load_verified_tables,
)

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

Phase = Literal["p4", "p6"]
RECEIPTS: dict[Phase, Path] = {
    "p4": Path("outputs") / "selection_p4.json",
    "p6": Path("outputs") / "selection_p6.json",
}
FINAL_SELECTION_REL = Path("outputs") / "final_selection.json"


def phase_plan(phase: Phase) -> SelectionPlan:
    """各段階の事前固定 `SelectionPlan`（学習時に封印した計画と同一）を返す。"""
    first = P4_SELECTION_CANDIDATES[0] if phase == "p4" else P6_SELECTION_CANDIDATES[0]
    return build_selection_plan_for_recipe(first)


def select_or_verify(
    store: RunStore, phase: Phase, assess: AssessOOF, *, root: Path = COMPETITION_DIR
) -> tuple[Selection, str]:
    """選定記録が無ければ再採点して書き、あれば独立再検証する。記録の SHA-256 も返す。"""
    plan = phase_plan(phase)
    receipt = root / RECEIPTS[phase]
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
    adopted_phase: Phase

    @property
    def adopted_selection(self) -> Selection:
        return self.p4 if self.adopted_phase == "p4" else self.p6

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "metric": "weighted_multilabel_logloss",
            "score_basis": "pooled",
            "greater_is_better": False,
            "rule": (
                "P6 winner adopted only if its pooled OOF logloss is lower than the P4 winner's "
                f"by more than {self.required_improvement}"
            ),
            "p4_plan_hash": selection_plan_hash(phase_plan("p4")),
            "p4_winner": self.p4.winner,
            "p4_scores": {k: float(v) for k, v in sorted(self.p4.scores.items())},
            "p4_receipt_sha256": self.p4_receipt_sha256,
            "p6_plan_hash": selection_plan_hash(phase_plan("p6")),
            "p6_winner": self.p6.winner,
            "p6_scores": {k: float(v) for k, v in sorted(self.p6.scores.items())},
            "p6_receipt_sha256": self.p6_receipt_sha256,
            "required_improvement": self.required_improvement,
            "observed_improvement": self.observed_improvement,
            "final_winner": self.final_winner,
            "adopted_phase": self.adopted_phase,
        }


def decide_final(
    p4: Selection,
    p4_sha: str,
    p6: Selection,
    p6_sha: str,
    required_improvement: float = DEFAULT_TIE_TOLERANCE,
) -> FinalDecision:
    """小さいほど良い指標で、P6 勝者の改善量が許容差を超えた場合のみ P6 を採用する。"""
    if required_improvement < 0.0:
        raise ValueError(f"required_improvement は非負が必要です: {required_improvement}")
    improvement = float(p4.scores[p4.winner]) - float(p6.scores[p6.winner])
    adopted: Phase = "p6" if improvement > required_improvement else "p4"
    return FinalDecision(
        p4=p4,
        p4_receipt_sha256=p4_sha,
        p6=p6,
        p6_receipt_sha256=p6_sha,
        required_improvement=required_improvement,
        observed_improvement=improvement,
        final_winner=p6.winner if adopted == "p6" else p4.winner,
        adopted_phase=adopted,
    )


def final_decision(
    store: RunStore, assess: AssessOOF, *, root: Path = COMPETITION_DIR
) -> FinalDecision:
    """両段階の選定を検証し、最終採用記録を書く（既存記録は再計算結果との一致を要求する）。"""
    p4, p4_sha = select_or_verify(store, "p4", assess, root=root)
    p6, p6_sha = select_or_verify(store, "p6", assess, root=root)
    decision = decide_final(p4, p4_sha, p6, p6_sha)
    path = root / FINAL_SELECTION_REL
    doc = json.dumps(decision.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.is_file():
        if path.read_text(encoding="utf-8") != doc:
            raise ValueError("最終採用記録が再計算結果と一致しません")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(doc)
    return decision


def default_assess(store: RunStore) -> AssessOOF:
    tables = load_verified_tables()
    _, splits, split_hash = build_study_folds(tables.train)
    return make_assess_oof(tables, splits, split_hash, parent_store=store)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("p4", "p6", "final"))
    args = parser.parse_args()
    store = RunStore(COMPETITION_DIR)
    assess = default_assess(store)
    if args.phase == "final":
        out: dict[str, object] = final_decision(store, assess).to_dict()
    else:
        sel, sha = select_or_verify(store, cast(Phase, args.phase), assess)
        out = {
            "winner": sel.winner,
            "scores": {k: float(v) for k, v in sorted(sel.scores.items())},
            "receipt_sha256": sha,
        }
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
