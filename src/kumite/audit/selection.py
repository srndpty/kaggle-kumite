"""選定文書の対応と封印を検査する。再採点は別プロセスで実施。"""

import math

from kumite.experiments import ExperimentRecord, compare_runs
from kumite.quality_gates import SelectionPlan, selection_plan_hash

from .inventory import (
    FAIL,
    PASS,
    UNKNOWN,
    Audit,
    Doc,
    InvalidEvidence,
    export_inputs,
    numeric,
    valid_hash,
)
from .worker import PINS


def same_plan(plan: Doc, receipt: Doc) -> bool:
    saved = receipt["plan"]
    return all(
        plan.get(k, default) == saved.get(k, default)
        for k, default in (
            ("candidates", None),
            ("configuration", None),
            ("tolerance", None),
            ("score_basis", "pooled"),
        )
    )


def roles(a: Audit, plan: Doc) -> None:
    d = a.directory
    extra = d / "diagnostic-plan.json"
    diag: Doc = a.json(extra) if extra.is_file() else {}
    for entry in a.result["runs"]:
        name = entry["id"]
        row = a.runs[name]
        if name in plan["candidates"]:
            entry.update(eligible=True, role="candidate")
        else:
            entry["eligible"] = False
        if name in plan.get("baseline_only", {}).get("candidates", []):
            entry["role"] = "baseline_submission"
        if name in plan.get("diagnostic_only", {}).get("candidates", []):
            entry["role"] = "diagnostic"
        if row.seed in diag.get("training_seeds", []) and row.params.get("recipe") in diag.get(
            "recipes", []
        ):
            entry["role"] = "additional_seed"
        if a.item.dir_name in PINS and entry["role"] in ("unknown", "candidate"):
            if name in plan["candidates"]:
                entry["role"] = "baseline" if name == plan["candidates"][0] else "comparison"
            elif (
                "追試" in row.hypothesis
                or row.params.get("extension")
                or row.params.get("augmentation")
            ):
                entry["role"] = "diagnostic"
            elif (
                a.item.number == 100
                and name in ("E00", "E00-r2")
                and "公式サンプル" in row.hypothesis
            ):
                entry["role"] = "rerun" if name == "E00-r2" else "dummy"
        if entry["eligible"] and entry["role"] in (
            "diagnostic",
            "additional_seed",
            "baseline_submission",
        ):
            a.mark("eligibility", FAIL, "診断等が候補に混入")


def mapping(value: object) -> bool:
    return isinstance(value, dict)


def saved_winner(a: Audit, doc: Doc) -> str:
    """select_runs の順位規則。入力は保存済みの集計値のみ。"""
    plan = doc.get("plan")
    if not isinstance(plan, dict):
        raise InvalidEvidence("計画形式")
    plan_doc: Doc = doc["plan"]
    names: list[str] = plan_doc["candidates"]
    tol = plan_doc["tolerance"]
    scores: Doc = doc["scores"]
    if (
        type(names) is not list
        or not names
        or not all(type(k) is str and k in a.runs for k in names)
        or len(names) != len(set(names))
        or not mapping(scores)
        or set(names) != set(scores)
        or not numeric(tol)
        or tol < 0
    ):
        raise InvalidEvidence("候補または許容差")
    basis = plan_doc.get("score_basis", "pooled")
    if basis not in ("pooled", "mean_fold"):
        raise InvalidEvidence("選定指標")
    base = a.runs[names[0]]
    values: dict[str, float] = {}
    for name in names:
        r = a.runs[name]
        try:
            compare_runs(base, r)
        except ValueError as exc:
            raise InvalidEvidence("比較条件またはfold数") from exc
        if basis == "mean_fold" and not r.fold_scores:
            raise InvalidEvidence("fold なし")
        value = (
            math.fsum(r.fold_scores) / len(r.fold_scores) if basis == "mean_fold" else r.oof_score
        )
        if not numeric(scores[name]) or not math.isclose(
            value, scores[name], rel_tol=1e-10, abs_tol=1e-12
        ):
            raise InvalidEvidence("保存スコアとログ")
        values[name] = value
    direction = 1 if base.greater_is_better else -1

    def choose(data: Doc) -> str:
        best = max(direction * data[k] for k in names)
        return next(k for k in names if best - direction * data[k] <= tol)

    winner = choose(values)
    if winner != choose(scores):
        raise InvalidEvidence("丸め境界で選定不一致")
    return winner


def cv_link(a: Audit, name: str, expected: object) -> bool:
    if name not in a.runs or not valid_hash(expected):
        raise InvalidEvidence("CV 参照不正")
    registered = a.runs[name].artifacts.get("cv_evidence.json")
    if not valid_hash(registered) or registered != expected:
        raise InvalidEvidence("CV 証跡未登録・不一致")
    path = a.directory / "outputs/runs" / name / "cv_evidence.json"
    if not path.is_file():
        return False
    if not path.stat().st_size or a.digest(path) != expected:
        raise InvalidEvidence("CV 実体不一致")
    return True


def check_receipt(a: Audit, doc: Doc, label: str) -> bool | None:
    try:
        winner = saved_winner(a, doc)
        if doc.get("winner") != winner:
            raise InvalidEvidence("保存スコアからの勝者不一致")
        a.mark(label, PASS, "保存集計値から勝者を再計算（OOF 再採点は別項目）")
        names = doc["plan"]["candidates"]
        hashes: Doc = doc.get("evidence", {})
        if not hashes and a.result.get("contract") == 0:
            a.mark("selection", UNKNOWN, "旧方式で CV 証跡の裏付けなし", required=a.detail)
            return False
        if not mapping(hashes) or set(names) != set(hashes):
            raise InvalidEvidence("候補と証跡の不一致")
        missing = [k for k in names if not cv_link(a, k, hashes[k])]
        if missing:
            a.mark("selection", UNKNOWN, "CV 証跡の実ファイル不足")
            return None
        a.mark(label + "_cv", PASS, "ログ・選定記録・CV 実体の SHA-256 を照合")
        return True
    except InvalidEvidence as exc:
        a.mark("selection", FAIL, str(exc))
        return False


def staged(a: Audit) -> None:
    d = a.directory
    p = d / "outputs/final_selection.json"
    doc = a.json(p)
    winner = doc["final_winner"]
    a.result["selection"] = dict(
        winner=winner,
        path=a.relative(p),
        metric=doc["metric"],
        greater_is_better=doc["greater_is_better"],
        stages=[],
    )
    # #066 src/inputs.py と final_selection.py の規則。境界は厳密な超過。
    threshold = 0.002
    if (
        doc.get("schema_version") != 1
        or doc.get("rule")
        != "P6（上位解法の再現）の勝者は、P4（自力の仮説）の勝者を 0.002 を超えて下回ったときだけ採用する"
    ):
        a.mark("selection", UNKNOWN, "段階選定の規則を確認できない")
        return
    if (
        doc["greater_is_better"] is not False
        or doc["score_basis"] != "pooled"
        or doc["required_improvement"] != threshold
    ):
        raise InvalidEvidence("段階採用条件")
    winners: list[ExperimentRecord] = []
    for stage in ("p4", "p6"):
        path = d / f"outputs/selection_{stage}.json"
        sub = a.json(path)
        if not check_receipt(a, sub, "saved_" + stage):
            return
        plan = sub["plan"]
        names = plan["candidates"]
        r = a.runs[sub["winner"]]
        if (
            r.greater_is_better
            or r.metric != doc["metric"]
            or plan["tolerance"] != threshold
            or plan.get("score_basis", "pooled") != "pooled"
            or plan["configuration"]["stage"] != stage
            or a.digest(path) != doc[stage + "_receipt_sha256"]
            or sub["winner"] != doc[stage + "_winner"]
            or sub["scores"] != doc[stage + "_scores"]
        ):
            raise InvalidEvidence("段階別選定の不一致")
        digest = selection_plan_hash(SelectionPlan(tuple(names), threshold, plan["configuration"]))
        if digest != doc[stage + "_plan_hash"] or any(
            a.json(d / "outputs/runs" / n / "cv_evidence.json").get("plan_hash") != digest
            for n in names
        ):
            raise InvalidEvidence("段階別の封印不一致")
        winners.append(r)
        for entry in a.result["runs"]:
            if entry["id"] in names:
                entry.update(eligible=True, role="candidate")
        a.result["selection"]["stages"].append(
            dict(winner=r.run_id, candidates=names, tolerance=threshold, path=a.relative(path))
        )
    first, second = winners
    try:
        compare_runs(first, second)
    except ValueError as exc:
        raise InvalidEvidence("段階間の比較条件") from exc
    delta = first.oof_score - second.oof_score
    adopted = "p6" if delta > threshold else "p4"
    if (
        delta != doc["observed_improvement"]
        or adopted != doc["adopted_stage"]
        or winner != doc[adopted + "_winner"]
    ):
        raise InvalidEvidence("段階採用違反")
    a.mark("selection", PASS, "両段階の勝者と改善幅から採用段階を照合")


def selection(a: Audit) -> None:
    d = a.directory
    a.result["selection"] = None
    if a.item.slug == "rsna-2023-abdominal-trauma-detection":
        staged(a)
        return
    suffix = "-final" if (d / "selection-final.json").is_file() else ""
    p = d / f"selection{suffix}.json"
    q = d / f"selection-plan{suffix}.json"
    if not p.is_file():
        a.mark("selection", UNKNOWN, "標準選定記録なし。個別方式を確認", required=a.detail)
        return
    doc: Doc = a.json(p)
    if not {"plan", "winner", "scores"} <= doc.keys():
        a.mark("selection", UNKNOWN, "独自選定形式。個別対応が必要", required=a.detail)
        return
    if q.is_file() and mapping(doc["plan"]) and not same_plan(a.json(q), doc):
        a.mark("selection", FAIL, "事前計画と選定候補・条件が不一致")
        return
    linked = check_receipt(a, doc, "saved_winner")
    if linked is False:
        return
    plan: Doc = doc["plan"]
    names = plan["candidates"]
    winner = doc["winner"]
    row = a.runs[winner]
    a.result["selection"] = dict(
        path=a.relative(p),
        plan=a.relative(q) if q.exists() else None,
        candidates=names,
        winner=winner,
        tolerance=plan["tolerance"],
        basis=plan.get("score_basis", "pooled"),
        metric=row.metric,
        greater_is_better=row.greater_is_better,
    )
    for entry in a.result["runs"]:
        entry["eligible"] = entry["id"] in names
        if entry["eligible"]:
            entry["role"] = "candidate"
    if linked is None:
        if q.is_file():
            roles(a, a.json(q))
        return
    if not q.is_file():
        a.mark("selection", UNKNOWN, "別置き事前計画なし。ソース内定義等を確認", required=a.detail)
        return
    before = a.json(q)
    roles(a, before)
    if a.detail:
        definition = SelectionPlan(
            tuple(names),
            plan["tolerance"],
            plan.get("configuration"),
            score_basis=plan.get("score_basis", "pooled"),
        )
        for name in names:
            proof = a.json(d / "outputs/runs" / name / "cv_evidence.json")
            if proof.get("plan_hash") is None:
                a.mark("seal", UNKNOWN, "学習前計画ハッシュの保存なし")
                return
            if (
                proof["plan_hash"] != selection_plan_hash(definition)
                or proof["record"]["run_id"] != name
            ):
                a.mark("seal", FAIL, "事前封印・run が不一致")
                return
        a.mark("seal", PASS, "学習前計画と全候補の封印が一致")
    a.mark("selection", PASS, "保存された候補・計画・参照の照合")


def export_link(a: Audit) -> None:
    sel = a.result.get("selection")
    if not sel or "final" not in a.exports or a.result.get("contract") == 0:
        a.mark(
            "export",
            UNKNOWN,
            "標準 final export との結合未確認",
            required=a.detail and bool(a.exports),
        )
        return
    if not a.detail:
        a.mark("export", UNKNOWN, "export の結合は integrity 以上で確認", required=False)
        return
    record = a.exports["final"]
    path = a.root / sel["path"]
    winner = a.runs[sel["winner"]]
    try:
        inputs = export_inputs(record)
        parents = set(sel.get("candidates", [winner.run_id])) | {
            key.partition("/")[0] for key in inputs
        }
        if [k for k in sorted(parents) if not cv_link(a, k, inputs.get(f"{k}/cv_evidence.json"))]:
            a.mark("export", UNKNOWN, "採用元 CV 証跡なし")
            return
    except InvalidEvidence:
        a.mark("export", FAIL, "export の CV 依存先が不正")
        return
    if (
        record.artifacts.get("selection.json") != a.digest(path)
        or record.params != winner.params
        or record.inputs.get(f"cv:{winner.run_id}/cv_evidence.json")
        != winner.artifacts.get("cv_evidence.json")
    ):
        exported = a.directory / "outputs/exports/outputs/runs/final/selection.json"
        if (
            exported.exists()
            and exported.read_bytes().replace(b"\r\n", b"\n")
            == path.read_bytes().replace(b"\r\n", b"\n")
            and a.digest(exported) != a.digest(path)
        ):
            a.mark(
                "export",
                FAIL,
                "選定文書の SHA-256 不一致。改行を LF に揃えた比較では一致。原本は保持",
            )
        else:
            a.mark("export", FAIL, "final の選定・条件・依存先が不一致")
        return
    a.result["export_winner"] = winner.run_id
    a.mark("export", PASS, "選定ハッシュと勝者の実行条件・参照を照合")
