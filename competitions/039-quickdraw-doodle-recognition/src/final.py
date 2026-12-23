"""最終モデルの決定。P4 と P6 の選定記録を検証し直し、事前の規則を適用して、export と照合する。

規則（`selection-p6.toml` の冒頭。P6 の学習前に固定）:
  P6 の選定の勝者を最終モデルにする。ただし、P4 の勝者を 0.001 より大きく上回る P6 の候補が 1 つもなければ、
  P4 の勝者を最終モデルにする。

P6 の選定は P6 の候補どうししか比べないので、この規則はここで適用する。最終モデルの export はこの入口から行う
（`experiment.py --export` は、渡された選定記録の勝者をそのまま使い、P4 との比較はしない）。
P4 の計画は、P6 でコードを変える前の版で監査・学習した。どちらの計画が採用されても、監査した時点の
コードを復元して export する（`audited_source.py`）。

    uv run python .../src/final.py --write p7-final-r2     # 既存の F00 を照合して記録する
    ... --audit p7-final-r2
    ... --export F01                                    # 規則で決まったモデルを export する
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import experiment
import numpy as np
from analyze import EXPORT_DIR, GATE_CODE, load_scored, write_or_audit
from audited_source import (
    Recover,
    changed_files,
    export_with_audited_source,
    recover_from_git,
)
from data import Dataset, load_dataset, read_submission
from experiment import Evaluation, PlanBundle, export_contract, load_plan, make_evaluation
from metric import row_ap3, top_classes

from kumite.provenance import file_sha256
from kumite.quality_gates import Selection, audit_export, verify_selection
from kumite.runs import RunStore

MIN_GAIN = Fraction(1, 1000)
FINAL_EXPORT = "F00"
AP_UNIT = 6  # 1 枚の AP は 1・1/2・1/3・0 なので、6 倍すると整数になる


@dataclass(frozen=True)
class Stage:
    plan_file: str
    receipt: str


FALLBACK = Stage("selection.toml", "outputs/selection-p4.json")
MAIN = Stage("selection-p6.toml", "outputs/selection-p6.json")
CONFIG_FILES = (FALLBACK.plan_file, FALLBACK.receipt, MAIN.plan_file, MAIN.receipt)


@dataclass(frozen=True)
class Decision:
    winner: str
    stage: Stage
    bundle: PlanBundle
    selection: Selection  # verify_selection が返した値（export の照合に使う）
    ev: Evaluation
    record: dict[str, object]


def exact_points(store: RunStore, ev: Evaluation, run_id: str) -> int:
    """全行の AP の合計を 6 倍した整数。しきい値ちょうどの判定を、小数の丸めに左右されないようにする。"""
    ap = row_ap3(ev.label, top_classes(load_scored(store, ev, run_id)))
    return int(np.rint(ap * AP_UNIT).astype(np.int64).sum())


def choose(
    fallback: tuple[str, int], main_winner: str, main_points: Mapping[str, int], rows: int
) -> tuple[str, dict[str, Fraction]]:
    """事前の規則。戻り値は最終モデルと、P6 の各候補が P4 の勝者を上回った幅。"""
    name, base = fallback
    gains = {run: Fraction(points - base, AP_UNIT * rows) for run, points in main_points.items()}
    return (main_winner if max(gains.values()) > MIN_GAIN else name), gains


def _same_conditions(a: PlanBundle, b: PlanBundle) -> None:
    if a.split_config() != b.split_config() or a.common != b.common:
        raise ValueError("P4 と P6 の計画で、分割か共通設定が違います")
    if {a.tolerance, b.tolerance} != {float(MIN_GAIN)}:
        raise ValueError("計画の許容差が、最終決定のしきい値と違います")


def decide(data: Dataset) -> Decision:
    root = experiment.COMPETITION_DIR
    store = RunStore(root)
    bundles = {stage: load_plan(root, stage.plan_file) for stage in (FALLBACK, MAIN)}
    _same_conditions(bundles[FALLBACK], bundles[MAIN])
    ev = make_evaluation(data, bundles[MAIN])
    selections = {
        stage: verify_selection(
            store,
            bundle.to_selection_plan(),
            root / stage.receipt,
            experiment.make_assess(ev),
        )
        for stage, bundle in bundles.items()
    }
    base = selections[FALLBACK].winner
    base_points = exact_points(store, ev, base)
    points = {run: exact_points(store, ev, run) for run in selections[MAIN].scores}
    winner, gains = choose((base, base_points), selections[MAIN].winner, points, len(ev.rows))
    stage = FALLBACK if winner == base else MAIN
    return Decision(
        winner=winner,
        stage=stage,
        bundle=bundles[stage],
        selection=selections[stage],
        ev=ev,
        record={
            "rule": "P6 の勝者。ただし P4 の勝者を min_gain より大きく上回る P6 の候補がなければ P4 の勝者",
            "min_gain": str(MIN_GAIN),
            "rows": len(ev.rows),
            "p4_winner": base,
            "p6_winner": selections[MAIN].winner,
            "points_times_6": {base: base_points, **points},
            "gain_over_p4_winner": {
                run: {"exact": str(gain), "value": float(gain)} for run, gain in gains.items()
            },
            "fallback_applied": stage is FALLBACK,
            "final_model": winner,
        },
    )


def verify_final_export(decision: Decision, export_id: str) -> dict[str, object]:
    """export が、最終決定で採用したモデルと選定記録から作られたことを確かめる。"""
    root, data = experiment.COMPETITION_DIR, decision.ev.data
    exports, store = RunStore(root / EXPORT_DIR), RunStore(root)
    recipe = experiment.recipe_of(decision.winner, decision.bundle)
    components = tuple(decision.bundle.recipes[p] for p in recipe.parents) or (recipe,)
    sealed = json.loads(exports.artifact_path(export_id, "selection.json").read_text("utf-8"))
    if sealed["winner"] != decision.winner:
        raise ValueError(
            f"{export_id}: 選定の勝者 {sealed['winner']} が最終モデル {decision.winner} と違います"
        )
    # 成果物契約の指紋には検証コードの内容が入る。監査後にコードが変わった計画では指紋が合わないので、
    # 意味契約は export 時に監査時点のコードで確かめ（run_export の verify_export）、ここでは封印を照合する。
    contract = export_contract(decision.ev, components, data.test_key_id)
    same_code = not changed_files(decision.stage.plan_file)
    report = audit_export(
        exports,
        export_id,
        artifact_contract=contract if same_code else None,
        require_level="semantic_reverified" if same_code else "sealed_identity",
        expected_selection=decision.selection,
    )
    artifacts = report.record.artifacts
    models = {
        name: digest
        for r in components
        for name, digest in store.record(r.name).artifacts.items()
        if name.startswith("model_")
    }
    if {n: h for n, h in artifacts.items() if n.startswith("model_")} != models:
        raise ValueError(f"{export_id}: モデルが、採用した run の保存モデルと一致しません")
    if artifacts["test_prob.npy"] != store.record(decision.winner).artifacts["test_prob.npy"]:
        raise ValueError(f"{export_id}: test の確率が、採用した run と一致しません")
    top = top_classes(exports.load_array(export_id, "test_prob.npy"))
    path = exports.artifact_path(export_id, "submission.csv")
    if not np.array_equal(read_submission(path, data.test_key_id, data.classes), top):
        raise ValueError(f"{export_id}: 提出 CSV が、保存した確率の上位 3 件と一致しません")
    return {
        "export": export_id,
        "level": report.level,
        "verified_checks": list(report.verified_checks),
        "winner": decision.winner,
        "artifacts": dict(sorted(artifacts.items())),
    }


def export_final(export_id: str, data: Dataset, recover: Recover = recover_from_git) -> Path:
    """規則で決まったモデルを、監査した時点のコードで export し、決定との一致まで確かめる。"""
    decision = decide(data)
    out = export_with_audited_source(
        export_id, decision.stage.plan_file, decision.stage.receipt, recover
    )
    verify_final_export(decision, export_id)
    return out


def compute(data: Dataset, export_id: str = FINAL_EXPORT) -> tuple[Decision, dict[str, object]]:
    decision = decide(data)
    return decision, {
        "decision": decision.record,
        "export": verify_final_export(decision, export_id),
    }


def input_runs() -> list[str]:
    root = experiment.COMPETITION_DIR
    return sorted(
        {c for stage in (FALLBACK, MAIN) for c in load_plan(root, stage.plan_file).candidates}
    )


def check_saved(analysis_id: str, results: Mapping[str, object]) -> str:
    """保存済みの分析記録の結果が、いま作り直した結果と同じこと。記録ファイルのハッシュを返す。"""
    path = experiment.COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    saved = json.loads(path.read_text(encoding="utf-8"))["results"]
    if saved != json.loads(json.dumps(results)):
        raise ValueError(f"{analysis_id}: 保存した記録が、作り直した結果と一致しません")
    return file_sha256(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#039 最終モデルの決定")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="ANALYSIS_ID")
    action.add_argument("--audit", metavar="ANALYSIS_ID")
    action.add_argument("--export", metavar="EXPORT_ID")
    args = parser.parse_args(argv)
    data = load_dataset()
    if args.export:
        print(export_final(args.export, data))
        return 0
    write_or_audit(
        args.write or args.audit,
        make_evaluation(data, load_plan(experiment.COMPETITION_DIR)),
        RunStore(experiment.COMPETITION_DIR),
        input_runs(),
        {"export": FINAL_EXPORT},
        lambda: compute(data)[1],
        audit=bool(args.audit),
        extra_code=("audited_source.py", "final.py"),
        shared_code=(GATE_CODE,),
        config_files=CONFIG_FILES,
        exports=(FINAL_EXPORT,),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
