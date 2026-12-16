"""#097 の P4→P6 最終採用規則の機械的決定・証跡保存・独立再検証モジュール (P1-1)。"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cache import CACHE_DIR, PROBE_COUNT_PER_BUCKET, load_or_build_cache
from experiment import load_selection_plan, make_assessor, receipt_file
from folds import N_SPLITS, compute_split_hash, make_cluster_splits
from inputs import DATA, MAX_TRAIN_LEN, ROOT, audit_input

from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import Selection, verify_selection
from kumite.runs import RunStore

FINAL_SELECTION_FILE = "final_selection.json"
DEFAULT_REQUIRED_IMPROVEMENT = 0.0005


@dataclass(frozen=True)
class FinalAdoptionRule:
    """P4 勝者と P6 勝者から最終採用モデルを決定する事前採用規則（低いほど良い MAE 用）。"""

    p4_phase: str = "p4"
    p6_phase: str = "p6"
    required_improvement: float = DEFAULT_REQUIRED_IMPROVEMENT


@dataclass(frozen=True)
class FinalSelectionDecision:
    """P4・P6 両選定記録の独立検証に基づく最終採用決定と証跡。"""

    p4_winner: str
    p4_score: float
    p4_receipt_sha256: str
    p6_winner: str
    p6_score: float
    p6_receipt_sha256: str
    required_improvement: float
    observed_improvement: float
    final_winner: str
    adopted_phase: str  # "p4" | "p6"
    p4_selection: Selection
    p6_selection: Selection

    @property
    def active_selection(self) -> Selection:
        return self.p6_selection if self.adopted_phase == "p6" else self.p4_selection

    def to_receipt_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "p4_phase": "p4",
            "p6_phase": "p6",
            "p4_winner": self.p4_winner,
            "p4_score": self.p4_score,
            "p4_receipt_sha256": self.p4_receipt_sha256,
            "p6_winner": self.p6_winner,
            "p6_score": self.p6_score,
            "p6_receipt_sha256": self.p6_receipt_sha256,
            "required_improvement": self.required_improvement,
            "observed_improvement": self.observed_improvement,
            "final_winner": self.final_winner,
            "adopted_phase": self.adopted_phase,
        }


def decide_final_adoption(
    *,
    p4_selection: Selection,
    p6_selection: Selection,
    p4_receipt_sha256: str,
    p6_receipt_sha256: str,
    required_improvement: float = DEFAULT_REQUIRED_IMPROVEMENT,
) -> FinalSelectionDecision:
    """検証済みの P4・P6 選定結果に事前採用規則を適用して最終勝者を決定する。"""
    if required_improvement < 0.0:
        raise ValueError(f"required_improvement は非負が必要です: {required_improvement}")
    p4_score = float(p4_selection.scores[p4_selection.winner])
    p6_score = float(p6_selection.scores[p6_selection.winner])
    # MAE は低いほど良いため、正の値が P6 の改善量を表す
    observed_improvement = p4_score - p6_score
    if observed_improvement >= required_improvement:
        final_winner = p6_selection.winner
        adopted_phase = "p6"
    else:
        final_winner = p4_selection.winner
        adopted_phase = "p4"
    return FinalSelectionDecision(
        p4_winner=p4_selection.winner,
        p4_score=p4_score,
        p4_receipt_sha256=p4_receipt_sha256,
        p6_winner=p6_selection.winner,
        p6_score=p6_score,
        p6_receipt_sha256=p6_receipt_sha256,
        required_improvement=required_improvement,
        observed_improvement=observed_improvement,
        final_winner=final_winner,
        adopted_phase=adopted_phase,
        p4_selection=p4_selection,
        p6_selection=p6_selection,
    )


def resolve_final_selection(
    *,
    cv_store: RunStore,
    assess: Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]],
    root: Path = ROOT,
    rule: FinalAdoptionRule = FinalAdoptionRule(),
) -> FinalSelectionDecision:
    """P4・P6 両方の選定記録を独立に verify_selection したうえで最終採用モデルを決定する。"""
    p4_plan = load_selection_plan(rule.p4_phase, root)
    p6_plan = load_selection_plan(rule.p6_phase, root)
    p4_path = receipt_file(rule.p4_phase, root)
    p6_path = receipt_file(rule.p6_phase, root)
    p4_sel = verify_selection(cv_store, p4_plan, p4_path, assess)
    p6_sel = verify_selection(cv_store, p6_plan, p6_path, assess)
    return decide_final_adoption(
        p4_selection=p4_sel,
        p6_selection=p6_sel,
        p4_receipt_sha256=file_sha256(p4_path),
        p6_receipt_sha256=file_sha256(p6_path),
        required_improvement=rule.required_improvement,
    )


def write_final_selection(
    out_path: Path,
    decision: FinalSelectionDecision,
) -> Path:
    """最終選定証跡を新規ファイルとして原子的に保存する（既存ファイルの上書きは拒否）。"""
    if out_path.exists():
        raise FileExistsError(f"既存の最終選定証跡は上書きしません: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(decision.to_receipt_dict(), indent=2, sort_keys=True) + "\n"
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


def verify_final_selection(
    *,
    cv_store: RunStore,
    assess: Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]],
    receipt_path: Path,
    root: Path = ROOT,
    rule: FinalAdoptionRule = FinalAdoptionRule(),
) -> FinalSelectionDecision:
    """保存済み final_selection.json を P4・P6 両選定記録の独立再検証結果と厳密照合する。"""
    if not receipt_path.is_file():
        raise FileNotFoundError(f"最終選定証跡が見つかりません: {receipt_path}")
    saved = json.loads(receipt_path.read_text(encoding="utf-8"))
    recomputed = resolve_final_selection(cv_store=cv_store, assess=assess, root=root, rule=rule)
    expected = recomputed.to_receipt_dict()
    for key in (
        "p4_winner",
        "p4_receipt_sha256",
        "p6_winner",
        "p6_receipt_sha256",
        "final_winner",
        "adopted_phase",
    ):
        if saved.get(key) != expected[key]:
            raise ValueError(
                f"最終選定証跡の {key} が再検証結果と一致しません: saved={saved.get(key)!r}, expected={expected[key]!r}"
            )
    for key in ("p4_score", "p6_score", "required_improvement", "observed_improvement"):
        s_val = float(saved[key])
        e_val = float(expected[key])  # type: ignore[arg-type]
        if abs(s_val - e_val) > 1e-12:
            raise ValueError(
                f"最終選定証跡の {key} が再検証結果と一致しません: saved={s_val}, expected={e_val}"
            )
    return recomputed


def main() -> None:
    parser = argparse.ArgumentParser(description="#097 P4→P6 最終採用規則の決定・再監査 CLI")
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("--out", default=str(ROOT / FINAL_SELECTION_FILE))
    args = parser.parse_args()

    manifest = audit_input(DATA)
    cached = load_or_build_cache(
        manifest=manifest,
        cache_dir=CACHE_DIR,
        max_train_len=MAX_TRAIN_LEN,
        probe_per_bucket=PROBE_COUNT_PER_BUCKET,
        read_only=True,
    )
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=N_SPLITS)
    split_hash = compute_split_hash(len(cached.tokens), splits)
    assess = make_assessor(
        cached,
        splits,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    cv_store = RunStore(ROOT)
    out_path = Path(args.out)

    if args.action == "write":
        decision = resolve_final_selection(cv_store=cv_store, assess=assess, root=ROOT)
        write_final_selection(out_path, decision)
        print(json.dumps(decision.to_receipt_dict(), indent=2, ensure_ascii=False))
    else:
        decision = verify_final_selection(
            cv_store=cv_store, assess=assess, receipt_path=out_path, root=ROOT
        )
        print(
            json.dumps(
                {
                    "status": "verified",
                    "final_winner": decision.final_winner,
                    "adopted_phase": decision.adopted_phase,
                    "observed_improvement": decision.observed_improvement,
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
