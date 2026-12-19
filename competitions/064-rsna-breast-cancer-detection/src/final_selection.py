"""#064 の P4→P6 最終採用規則の機械的決定・証跡保存・独立再検証モジュール（P1-1）。

- 候補集合（P4: `E00..E04`、P6: `P6A, P6B`）と許容差（`0.002`）はコードに固定する。
  CLI 引数による候補や許容差の上書きは許可しない。
- P4 選定記録（`outputs/selection_p4.json`）は `verify_selection()` で独立再検証する。
- P6 は、新規 2 候補計画で封印された `outputs/selection_p6.json` があれば
  `verify_selection()` で検証する。既公開 `P6A` / `P6B`（旧 7 候補計画で封印）については、
  既存証跡を改変せず読み取り専用で `verify_cv_run()` + `compare_runs()` +
  封印 `plan_hash` 照合を行い、逸脱事由（`legacy_7cand_sealed_plan_deviation`）を明記する。
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from experiment import (
    build_p4_plan,
    build_p6_legacy_sealed_plan,
    build_p6_plan,
    make_assess_oof,
)
from folds import N_SPLITS, SPLIT_SEED, make_patient_folds
from inputs import (
    COMPETITION_DIR,
    DATA_DIR,
    DEFAULT_TIE_TOLERANCE,
    P4_SELECTION_CANDIDATES,
    P6_SELECTION_CANDIDATES,
    load_verified_tables,
)

from kumite.experiments import ExperimentRecord, compare_runs
from kumite.provenance import file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    Selection,
    SelectionPlan,
    selection_plan_hash,
    verify_cv_run,
    verify_selection,
)
from kumite.runs import RunStore

FINAL_SELECTION_FILE = "final_selection.json"
P4_RECEIPT_REL = Path("outputs") / "selection_p4.json"
P6_RECEIPT_REL = Path("outputs") / "selection_p6.json"
# E00..E04 封印時（P6 VRAM 対策で grad_accum_steps / grad_checkpointing を追加する前）の plan_hash
P4_SEALED_PLAN_HASH = "2afc86bf79d8c3bcfbaddc6486086272df3063447edb42c961cb792b29affcc1"
_P4_LEGACY_ADDED_FIELDS = ("grad_accum_steps", "grad_checkpointing")

P6SelectionMode = Literal["verify_selection", "legacy_7cand_sealed_plan_deviation"]

LEGACY_P6_DEVIATION_REASON = (
    "既公開の P6A / P6B は 7 候補計画 (E00..E04, P6A, P6B) の plan_hash で封印されている一方、"
    "E00..E04 は 5 候補計画 (E00..E04) で封印されているため、既存証跡を改変・再学習せずに "
    "P6 単体の verify_selection() を直接通過できない。代替保証として P6A / P6B の各 run に "
    "verify_cv_run()・compare_runs()・旧 7 候補 plan_hash の厳密一致を検証し、"
    "同一の許容差ルールで P6 勝者を再計算している。"
)


@dataclass(frozen=True)
class FinalAdoptionRule:
    """P4 勝者と P6 勝者から最終採用モデルを決定する事前採用規則（高いほど良い pF1 用）。"""

    required_improvement: float = DEFAULT_TIE_TOLERANCE
    p4_candidates: tuple[str, ...] = P4_SELECTION_CANDIDATES
    p6_candidates: tuple[str, ...] = P6_SELECTION_CANDIDATES


@dataclass(frozen=True)
class FinalSelectionDecision:
    """P4・P6 両選定記録の独立検証に基づく最終採用決定と証跡。"""

    p4_winner: str
    p4_score: float
    p4_scores: dict[str, float]
    p4_receipt_sha256: str
    p4_evidence_sha256: dict[str, str]
    p6_winner: str
    p6_score: float
    p6_scores: dict[str, float]
    p6_selection_mode: P6SelectionMode
    p6_plan_hash: str
    p6_receipt_sha256: str | None
    p6_evidence_sha256: dict[str, str]
    p6_deviation_reason: str | None
    required_improvement: float
    observed_improvement: float
    final_winner: str
    adopted_phase: Literal["p4", "p6"]
    p4_selection: Selection
    p6_selection: Selection | None

    @property
    def active_verified_selection(self) -> Selection | None:
        """`verify_selection()` で直接検証済みの `Selection`（該当しない場合は `None`）。"""
        if self.adopted_phase == "p4":
            return self.p4_selection
        return self.p6_selection

    def to_receipt_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "score_basis": "pooled",
            "metric": "pf1",
            "greater_is_better": True,
            "rule": (
                f"P6 winner beats P4 winner by > required_improvement "
                f"({self.required_improvement}) on pooled OOF pF1"
            ),
            "p4_candidates": list(P4_SELECTION_CANDIDATES),
            "p4_winner": self.p4_winner,
            "p4_score": self.p4_score,
            "p4_scores": dict(sorted(self.p4_scores.items())),
            "p4_receipt_sha256": self.p4_receipt_sha256,
            "p4_evidence_sha256": dict(sorted(self.p4_evidence_sha256.items())),
            "p6_candidates": list(P6_SELECTION_CANDIDATES),
            "p6_winner": self.p6_winner,
            "p6_score": self.p6_score,
            "p6_scores": dict(sorted(self.p6_scores.items())),
            "p6_selection_mode": self.p6_selection_mode,
            "p6_plan_hash": self.p6_plan_hash,
            "p6_receipt_sha256": self.p6_receipt_sha256,
            "p6_evidence_sha256": dict(sorted(self.p6_evidence_sha256.items())),
            "p6_deviation_reason": self.p6_deviation_reason,
            "required_improvement": self.required_improvement,
            "observed_improvement": self.observed_improvement,
            "final_winner": self.final_winner,
            "adopted_phase": self.adopted_phase,
        }


def _select_higher_is_better(
    candidates: tuple[str, ...], scores: dict[str, float], tolerance: float
) -> str:
    best = max(scores[c] for c in candidates)
    return next(c for c in candidates if best - scores[c] <= tolerance)


def decide_final_adoption(
    *,
    p4_selection: Selection,
    p4_receipt_sha256: str,
    p6_winner: str,
    p6_scores: dict[str, float],
    p6_selection_mode: P6SelectionMode,
    p6_plan_hash: str,
    p6_receipt_sha256: str | None,
    p6_evidence_sha256: dict[str, str],
    p6_deviation_reason: str | None,
    p6_selection: Selection | None,
    required_improvement: float = DEFAULT_TIE_TOLERANCE,
) -> FinalSelectionDecision:
    """検証済みの P4・P6 選定結果に事前採用規則を適用して最終勝者を決定する。"""
    if required_improvement < 0.0:
        raise ValueError(f"required_improvement は非負が必要です: {required_improvement}")
    p4_score = float(p4_selection.scores[p4_selection.winner])
    p6_score = float(p6_scores[p6_winner])
    observed_improvement = p6_score - p4_score
    if observed_improvement > required_improvement:
        final_winner = p6_winner
        adopted_phase: Literal["p4", "p6"] = "p6"
    else:
        final_winner = p4_selection.winner
        adopted_phase = "p4"
    return FinalSelectionDecision(
        p4_winner=p4_selection.winner,
        p4_score=p4_score,
        p4_scores={k: float(v) for k, v in p4_selection.scores.items()},
        p4_receipt_sha256=p4_receipt_sha256,
        p4_evidence_sha256=dict(p4_selection.evidence),
        p6_winner=p6_winner,
        p6_score=p6_score,
        p6_scores={k: float(v) for k, v in p6_scores.items()},
        p6_selection_mode=p6_selection_mode,
        p6_plan_hash=p6_plan_hash,
        p6_receipt_sha256=p6_receipt_sha256,
        p6_evidence_sha256=dict(p6_evidence_sha256),
        p6_deviation_reason=p6_deviation_reason,
        required_improvement=required_improvement,
        observed_improvement=observed_improvement,
        final_winner=final_winner,
        adopted_phase=adopted_phase,
        p4_selection=p4_selection,
        p6_selection=p6_selection,
    )


def _read_sealed_plan_hash(cv_store: RunStore, run_id: str) -> str:
    ev_path = cv_store.runs_dir / run_id / CV_EVIDENCE
    if not ev_path.is_file():
        raise FileNotFoundError(f"CV 証跡が見つかりません: {ev_path}")
    doc = cast(dict[str, object], json.loads(ev_path.read_text(encoding="utf-8")))
    plan_hash = doc.get("plan_hash")
    if not isinstance(plan_hash, str) or not plan_hash:
        raise ValueError(f"{run_id}: cv_evidence.json に plan_hash がありません")
    return plan_hash


def resolve_final_selection(
    *,
    cv_store: RunStore,
    assess: Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]],
    root: Path = COMPETITION_DIR,
    rule: FinalAdoptionRule = FinalAdoptionRule(),
) -> FinalSelectionDecision:
    """P4・P6 両方の選定記録を独立検証したうえで最終採用モデルを決定する。"""
    p4_plan = build_p4_plan()
    p4_path = root / P4_RECEIPT_REL
    if not p4_path.is_file():
        raise FileNotFoundError(f"P4 選定記録が見つかりません: {p4_path}")
    # 既公開 E00..E04 は P6 VRAM 対策フィールド追加前の RecipeConfig で封印されているため、
    # 既知の封印 plan_hash と厳密一致する場合のみ当該 2 フィールドを除いた計画で verify_selection する。
    saved_p4 = cast(dict[str, object], json.loads(p4_path.read_text(encoding="utf-8")))
    saved_p4_plan = cast(dict[str, object], saved_p4.get("plan") or {})
    if (
        p4_plan.configuration is not None
        and _read_sealed_plan_hash(cv_store, "E00") == P4_SEALED_PLAN_HASH
    ):
        stripped_cfg = {
            cid: {
                k: v
                for k, v in cast(dict[str, object], c).items()
                if k not in _P4_LEGACY_ADDED_FIELDS
            }
            for cid, c in p4_plan.configuration.items()
        }
        candidate_p4_plan = SelectionPlan(
            candidates=p4_plan.candidates,
            tolerance=p4_plan.tolerance,
            score_basis=p4_plan.score_basis,
            configuration=stripped_cfg,
        )
        if selection_plan_hash(candidate_p4_plan) != P4_SEALED_PLAN_HASH:
            raise ValueError("P4 封印 plan_hash の再構成に失敗しました")
        if saved_p4_plan.get("configuration") == stripped_cfg:
            p4_plan = candidate_p4_plan
    p4_sel = verify_selection(cv_store, p4_plan, p4_path, assess)

    p6_plan = build_p6_plan()
    p6_path = root / P6_RECEIPT_REL
    if p6_path.is_file():
        p6_sel = verify_selection(cv_store, p6_plan, p6_path, assess)
        return decide_final_adoption(
            p4_selection=p4_sel,
            p4_receipt_sha256=file_sha256(p4_path),
            p6_winner=p6_sel.winner,
            p6_scores={k: float(v) for k, v in p6_sel.scores.items()},
            p6_selection_mode="verify_selection",
            p6_plan_hash=selection_plan_hash(p6_plan),
            p6_receipt_sha256=file_sha256(p6_path),
            p6_evidence_sha256=dict(p6_sel.evidence),
            p6_deviation_reason=None,
            p6_selection=p6_sel,
            required_improvement=rule.required_improvement,
        )

    # 既公開 P6A / P6B（旧 7 候補計画で封印）の読み取り専用監査経路
    legacy_plan = build_p6_legacy_sealed_plan()
    expected_legacy_hash = selection_plan_hash(legacy_plan)
    records: list[ExperimentRecord] = []
    p6_scores: dict[str, float] = {}
    p6_evidence: dict[str, str] = {}
    for rid in rule.p6_candidates:
        rec = verify_cv_run(cv_store, rid, assess)
        sealed = _read_sealed_plan_hash(cv_store, rid)
        if sealed != expected_legacy_hash:
            raise ValueError(
                f"{rid}: 封印 plan_hash が旧 7 候補計画と一致しません "
                f"(actual={sealed}, expected={expected_legacy_hash})"
            )
        _, pooled = assess(lambda name, r=rid: cv_store.artifact_path(r, name), rec)  # type: ignore[misc]
        records.append(rec)
        p6_scores[rid] = float(pooled)
        p6_evidence[rid] = rec.artifacts[CV_EVIDENCE]
    for rec in records[1:]:
        compare_runs(records[0], rec)
    p6_winner = _select_higher_is_better(rule.p6_candidates, p6_scores, rule.required_improvement)
    return decide_final_adoption(
        p4_selection=p4_sel,
        p4_receipt_sha256=file_sha256(p4_path),
        p6_winner=p6_winner,
        p6_scores=p6_scores,
        p6_selection_mode="legacy_7cand_sealed_plan_deviation",
        p6_plan_hash=expected_legacy_hash,
        p6_receipt_sha256=None,
        p6_evidence_sha256=p6_evidence,
        p6_deviation_reason=LEGACY_P6_DEVIATION_REASON,
        p6_selection=None,
        required_improvement=rule.required_improvement,
    )


def write_final_selection(out_path: Path, decision: FinalSelectionDecision) -> Path:
    """最終選定証跡を新規ファイルとして原子的に保存する（既存ファイルの上書きは拒否）。"""
    if out_path.exists():
        raise FileExistsError(f"既存の最終選定証跡は上書きしません: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(decision.to_receipt_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=out_path.parent, prefix=".tmp-final-sel-", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(payload.encode("utf-8"))
    try:
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _assert_finite_close(label: str, saved_val: object, expected_val: object) -> None:
    if isinstance(saved_val, bool) or not isinstance(saved_val, (int, float)):
        raise ValueError(f"最終選定証跡の {label} が数値ではありません: {saved_val!r}")
    if isinstance(expected_val, bool) or not isinstance(expected_val, (int, float)):
        raise ValueError(f"期待値 {label} が数値ではありません: {expected_val!r}")
    s_f = float(saved_val)
    e_f = float(expected_val)
    if not math.isfinite(s_f) or not math.isfinite(e_f):
        raise ValueError(
            f"最終選定証跡の {label} に非有限値が含まれます: saved={s_f}, expected={e_f}"
        )
    if abs(s_f - e_f) > 1e-12:
        raise ValueError(
            f"最終選定証跡の {label} が再検証結果と一致しません: saved={s_f}, expected={e_f}"
        )


def _assert_score_map_equal(label: str, saved_map: object, expected_map: object) -> None:
    if not isinstance(saved_map, dict) or not isinstance(expected_map, dict):
        raise ValueError(f"最終選定証跡の {label} が辞書ではありません: {saved_map!r}")
    if set(saved_map.keys()) != set(expected_map.keys()):
        raise ValueError(
            f"最終選定証跡の {label} キー集合が一致しません: "
            f"saved={sorted(saved_map)}, expected={sorted(expected_map)}"
        )
    for k in sorted(expected_map):
        _assert_finite_close(f"{label}[{k!r}]", saved_map[k], expected_map[k])


def verify_final_selection_dict(saved: object, expected: dict[str, object]) -> None:
    """保存済み `final_selection.json` 辞書を期待辞書と厳密照合する（キー集合・型・有限性・全スコア）。"""
    if not isinstance(saved, dict):
        raise ValueError("最終選定証跡のルートは JSON オブジェクトが必要です")
    saved_map = cast(dict[str, object], saved)
    if set(saved_map.keys()) != set(expected.keys()):
        missing = sorted(set(expected) - set(saved_map))
        extra = sorted(set(saved_map) - set(expected))
        raise ValueError(f"最終選定証跡のキー集合が一致しません: missing={missing}, extra={extra}")
    for key in (
        "schema_version",
        "score_basis",
        "metric",
        "greater_is_better",
        "rule",
        "p4_candidates",
        "p4_winner",
        "p4_receipt_sha256",
        "p4_evidence_sha256",
        "p6_candidates",
        "p6_winner",
        "p6_selection_mode",
        "p6_plan_hash",
        "p6_receipt_sha256",
        "p6_evidence_sha256",
        "p6_deviation_reason",
        "final_winner",
        "adopted_phase",
    ):
        if saved_map.get(key) != expected[key] or type(saved_map.get(key)) is not type(
            expected[key]
        ):
            raise ValueError(
                f"最終選定証跡の {key} が再検証結果と一致しません: "
                f"saved={saved_map.get(key)!r}, expected={expected[key]!r}"
            )
    _assert_score_map_equal("p4_scores", saved_map.get("p4_scores"), expected["p4_scores"])
    _assert_score_map_equal("p6_scores", saved_map.get("p6_scores"), expected["p6_scores"])
    for key in ("p4_score", "p6_score", "required_improvement", "observed_improvement"):
        _assert_finite_close(key, saved_map.get(key), expected[key])


def verify_final_selection(
    *,
    cv_store: RunStore,
    assess: Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]],
    receipt_path: Path,
    root: Path = COMPETITION_DIR,
    rule: FinalAdoptionRule = FinalAdoptionRule(),
) -> FinalSelectionDecision:
    """保存済み `final_selection.json` を独立再検証結果と厳密照合する。"""
    if not receipt_path.is_file():
        raise FileNotFoundError(f"最終選定証跡が見つかりません: {receipt_path}")
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    recomputed = resolve_final_selection(cv_store=cv_store, assess=assess, root=root, rule=rule)
    verify_final_selection_dict(raw, recomputed.to_receipt_dict())
    return recomputed


def main() -> None:
    parser = argparse.ArgumentParser(description="#064 P4→P6 最終採用規則の決定・再監査 CLI")
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--out", type=Path, default=COMPETITION_DIR / FINAL_SELECTION_FILE)
    args = parser.parse_args()

    tables = load_verified_tables(DATA_DIR)
    _, fold_ids, _ = make_patient_folds(tables.train, n_splits=N_SPLITS, seed=SPLIT_SEED)
    assess = make_assess_oof(tables, fold_ids)
    cv_store = RunStore(COMPETITION_DIR)

    if args.action == "write":
        decision = resolve_final_selection(cv_store=cv_store, assess=assess, root=COMPETITION_DIR)
        write_final_selection(args.out, decision)
        print(json.dumps(decision.to_receipt_dict(), indent=2, ensure_ascii=False, allow_nan=False))
    else:
        decision = verify_final_selection(
            cv_store=cv_store, assess=assess, receipt_path=args.out, root=COMPETITION_DIR
        )
        print(
            json.dumps(
                {
                    "status": "verified",
                    "final_winner": decision.final_winner,
                    "adopted_phase": decision.adopted_phase,
                    "p6_selection_mode": decision.p6_selection_mode,
                    "observed_improvement": decision.observed_improvement,
                },
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
