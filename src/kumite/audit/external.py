"""提出の履歴と、選定済みモデルに結合できたスコアを区別する。"""

import re
from pathlib import Path
from typing import Any

from kumite.late_submissions import match_official

from .inventory import PASS, UNKNOWN, Audit, Doc, Document, InvalidEvidence, numeric


def score(value: Any) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError as exc:
            raise InvalidEvidence("スコア形式") from exc
    if not numeric(value):
        raise InvalidEvidence("非有限スコア")
    return float(value)


def event(role: str, r: Doc) -> Doc:
    if type(r.get("scores", r)) not in (dict, Document):
        raise InvalidEvidence("スコア形式")
    scores = r.get("scores", r)
    public = score(scores.get("public", scores.get("public_score")))
    private = score(scores.get("private", scores.get("private_score")))
    ref = r.get("submission_ref", r.get("submission_id", r.get("ref", r.get("submission"))))
    status = r.get("status")
    if type(ref) is not int or ref <= 0:
        raise InvalidEvidence("提出番号")
    if r.get("error_description") or status in ("ERROR", "FAILED"):
        if public is not None or private is not None:
            raise InvalidEvidence("失敗とスコアが併存")
        outcome = "failed"
    elif (public is not None or private is not None) and status == "COMPLETE":
        outcome = "scored"
    else:
        outcome = "submitted_no_score" if public is None and private is None else "status_unknown"
    return dict(
        role=role,
        id=ref,
        status=status,
        public=public,
        private=private,
        outcome=outcome,
        run=r.get("run_id", r.get("run", r.get("winner"))),
    )


def classify(events: list[Doc], bound: bool) -> str:
    for role, label in [
        ("final", "final_official"),
        ("baseline", "baseline_only"),
        ("dummy", "dummy_only"),
    ]:
        if any(e["role"] == role and e["outcome"] == "scored" for e in events):
            if role == "final" and not bound:
                return "final_unverified"
            return label
    if any(e["outcome"] == "failed" for e in events):
        return "failed"
    return (
        "submitted_no_score"
        if any(e["outcome"] == "submitted_no_score" for e in events)
        else "unknown"
    )


def passed(a: Audit, key: str) -> bool:
    return any(c["item"] == key and c["status"] == PASS for c in a.checks)


def official_history(saved: list[Doc], history: list[Doc]) -> None:
    try:
        match_official(saved, history)
    except ValueError as exc:
        raise InvalidEvidence("公式記録と不一致") from exc


def receipts(a: Audit, events: list[Doc]) -> bool:
    d = a.directory
    doc = a.json(d / "submissions.json")
    rows = doc.get("submissions")
    if rows is None:
        items = doc
    else:
        if doc["competition"] != a.item.slug or len(rows) != 2:
            raise InvalidEvidence("提出の所属")
        items = {v["export"]: v for v in rows}
    if set(items) != {"baseline", "final"}:
        raise InvalidEvidence("提出の過不足")
    for key in ("baseline", "final"):
        r = items[key]
        e = event(key, r)
        events.append(e)
        receipt = d / ("baseline.json" if key == "baseline" else "selection.json")
        winner = a.json(receipt)["winner"]
        if winner != e["run"] or a.digest(receipt) != r["selection_sha256"] or winner not in a.runs:
            raise InvalidEvidence("提出と選定")
        if e["private"] is not None and e["private"] != a.runs[winner].late_score:
            raise InvalidEvidence("公式値と実験ログ")
        if a.detail:
            if key not in a.exports:
                raise FileNotFoundError
            files = a.exports[key].artifacts
            if (
                files["export_evidence.json"] != r["export_evidence_sha256"]
                or files["selection.json"] != r["selection_sha256"]
                or files["submission.csv"] != r.get("local_csv_sha256", r.get("file_sha256"))
            ):
                raise InvalidEvidence("提出とexport")
    if rows is None:
        official_history(list(items.values()), a.json(d / "official.json"))
    return (
        passed(a, "rescore")
        and passed(a, "export")
        and passed(a, "seal")
        and passed(a, "integrity")
    )


def alternative(reason: bool, isolated: bool, replayed: bool) -> str:
    return (
        "alternative_verified" if reason and isolated and replayed else "alternative_insufficient"
    )


def moves(path: Path) -> dict[int, str]:
    # 手順列には区切り文字も引用符もなく、標準 csv の既定長を超える。
    rows: dict[int, str] = {}
    with path.open(encoding="utf8") as stream:
        if stream.readline().strip() != "id,moves":
            raise InvalidEvidence("再生列")
        for line in stream:
            key, _, steps = line.strip().partition(",")
            if not key.isdecimal() or int(key) in rows or not steps or "," in steps:
                raise InvalidEvidence("再生 ID・手順")
            rows[int(key)] = steps
    return rows


def verify_replay(a: Audit, plan: Doc, failures: Doc) -> None:
    d = a.directory
    root = d / "outputs/exports/outputs/runs/final"
    audit = a.json(d / "audit.json")
    out = a.json(root / "holdout.json")
    winner = a.result["export_winner"]
    run = a.runs[winner]
    export = a.exports["final"]
    sample = d / "data/sample_submission.csv"
    if (
        out["winner"] != winner
        or a.result["selection"]["winner"] != winner
        or plan["audit_sha256"] != a.digest(d / "audit.json")
        or plan["boundaries_sha256"] != a.digest(d / "boundaries.json")
        or plan["gate_sha256"] != a.digest(d / "quality-gates.toml")
        or audit["p0_sha256"] != a.digest(d / "p0-submissions.json")
        or not audit["files"]["sample_submission.csv"]
        == failures["local_csv_sha256"]
        == a.digest(sample)
        or not plan["split_hash"] == audit["split_hash"] == run.split_hash == export.split_hash
        or not plan["data_hash"] == audit["data_hash"] == run.data_hash == export.data_hash
        or not plan["split_version"] == run.split_version == export.split_version
        or out["prediction_sha256"] != a.digest(root / "isolated.csv")
        or any(
            export.artifacts.get(k) != a.digest(root / k)
            for k in ("holdout.json", "isolated.csv", "submission.csv")
        )
    ):
        raise InvalidEvidence("計画・分割・再生の参照不一致")
    train = d / "outputs/runs" / winner / "submission.csv"
    if run.artifacts.get("submission.csv") != a.digest(train):
        raise InvalidEvidence("開発側の参照")
    dev, hold, full, original = map(
        moves, (train, root / "isolated.csv", root / "submission.csv", sample)
    )
    if (
        not hold
        or not dev
        or sorted(hold) != sorted(audit["holdout_ids"])
        or dev.keys() & hold.keys()
        or dev | hold != full
        or list(full) != list(original)
        or len(full) != plan["export"]["full_count"]
        or len(dev) != audit["development"]["all"]["n"]
    ):
        raise InvalidEvidence("隔離・開発・全件 ID または件数不一致")
    for key, rows in (("holdout", hold), ("full", full)):
        values = out[key]["all"]
        initial = sum(original[i].count(".") + 1 for i in rows)
        count = sum(v.count(".") + 1 for v in rows.values())
        if (
            not values["n"] == len(rows) == audit[key]["all"]["n"]
            or not values["initial"] == initial == audit[key]["all"]["initial_moves"]
            or values["moves"] != count
            or values["saved"] != initial - count
        ):
            raise InvalidEvidence("再生件数・手数不一致")
    a.result["replay"] = {k: out[k]["all"] for k in ("holdout", "full")}


def santa(a: Audit, events: list[Doc]) -> str:
    conditions = a.result["alternative"] = dict(unavailable=False, isolated=False, replayed=False)
    d = a.directory
    failures = a.json(d / "p0-submissions.json")
    if failures["competition"] != a.item.slug:
        raise InvalidEvidence("別コンペ")
    events.extend(event("dummy", r) for r in failures["submissions"])
    policy = a.result["v3"]
    if a.detail and passed(a, "export"):
        plan = a.json(d / "selection-plan.json")["configuration"]
        if (
            plan["export"]["first_holdout_evaluation"] is not True
            or plan["selection_scope"] != "development"
            or plan["export"]["frozen_development_choice"] is not True
        ):
            raise InvalidEvidence("隔離前の評価")
        verify_replay(a, plan, failures)
        conditions["unavailable"] = bool(
            events
            and policy["external"] == "unavailable"
            and policy["reason"]
            and all(e["outcome"] == "failed" for e in events)
        )
        conditions["isolated"] = bool(
            policy["holdout"]
            and all(passed(a, k) for k in ("selection", "seal", "integrity", "export", "rescore"))
        )
        conditions["replayed"] = passed(a, "rescore")
    return alternative(conditions["unavailable"], conditions["isolated"], conditions["replayed"])


def external(a: Audit) -> None:
    d = a.directory
    events: list[Doc] = []
    result: Doc = dict(
        classification="unknown",
        events=events,
        method="保存記録のみ。API再照会なし",
        official=False,
        conditions=dict(final_scored=False, bound=False, clean=False),
    )
    a.result["external"] = result
    candidate = "alternative_insufficient"
    bound = False
    if (d / "p0-submission.json").is_file():
        p0 = a.json(d / "p0-submission.json")
        if p0["competition"] != a.item.slug:
            raise InvalidEvidence("ダミー所属")
        events.append(event("dummy", p0))
    if (d / "submissions.json").is_file():
        bound = receipts(a, events)
    elif (d / "late_submissions.json").is_file():
        old = a.json(d / "late_submissions.json")
        if old["competition"] != a.item.slug:
            raise InvalidEvidence("別コンペ")
        saved: list[Doc] = []
        if (d / "p0_submission.json").is_file() and not any(
            v["phase"] == "P0" for v in old["submissions"]
        ):
            dummy = a.json(d / "p0_submission.json")
            if dummy["competition"] != a.item.slug:
                raise InvalidEvidence("ダミー所属")
            events.append(event("dummy", dummy))
            saved.append(dummy)
        for row in old["submissions"]:
            role = row.get(
                "role",
                row.get(
                    "purpose",
                    {"P0": "dummy", "P3": "baseline", "P7": "final"}.get(row["phase"], "other"),
                ),
            )
            entry = row.get("kaggle", row)
            events.append(event(role, entry))
            saved.append(entry)
        if old.get("official") == "kaggle_submissions.json":
            history_path = d / "kaggle_submissions.json"
            if old["official_sha256"] != a.digest(history_path):
                raise InvalidEvidence("公式一覧のハッシュ")
            official_history(saved, a.json(history_path)["submissions"])
            a.mark("saved_history", PASS, "保存した公式一覧と提出記録の照合のみ")
    elif a.item.slug == "rsna-2023-abdominal-trauma-detection":
        base = d / "analysis"
        first = a.json(base / "p0-submission.json")
        events.append(
            event(
                "dummy",
                first,
            )
        )
        if first["late_submission_available"] and events[-1]["private"] is not None:
            events[-1]["outcome"] = "scored"
        failure = re.search(
            r"提出 (\d+) は採点されず、.Notebook Threw Exception",
            (d / "README.md").read_text("utf8"),
        )
        if failure:
            events.append(event("model", dict(ref=int(failure[1]), status="ERROR")))
        paths = list(base.glob("p7-submission-*.json"))
        if not paths:
            raise FileNotFoundError
        (p,) = paths
        r = a.json(p)
        events.append(event("final", r))
        if r["competition"] != a.item.slug or first["competition"] != a.item.slug:
            raise InvalidEvidence("提出所属")
        if a.result.get("selection"):
            if (
                r["run_id"] != a.result["selection"]["winner"]
                or r["final_selection_sha256"] != a.digest(d / "outputs/final_selection.json")
                or r["pooled_oof"] != a.runs[r["run_id"]].oof_score
                or r["checkpoint_audit"] != "p7_checkpoint_audit_v1.json"
                or r["checkpoint_audit_sha256"] != a.digest(base / r["checkpoint_audit"])
            ):
                raise InvalidEvidence("段階選定と提出")
            bound = a.detail and passed(a, "selection") and passed(a, "integrity")
    elif a.item.slug == "tlvmc-parkinsons-freezing-gait-prediction":
        history = a.json(d / "submission-evidence.json")
        if history["competition"] != a.item.slug:
            raise InvalidEvidence("提出所属")
        result["reported_winner"] = history["selection"]["run_id"]
        path = d / "outputs/selection.json"
        if path.is_file() and a.json(path) != history["selection"]:
            raise InvalidEvidence("選定と提出が不一致")
        events.extend(event("attempt", v) for v in history["submissions"])
    elif "承認待ち" in a.note:
        result["classification"] = "approval_pending"
    elif a.item.slug == "santa-2023":
        result["classification"] = "alternative_insufficient"
        candidate = santa(a, events)
    if len({e["id"] for e in events}) != len(events):
        raise InvalidEvidence("提出番号重複")
    if result["classification"] == "alternative_insufficient":
        result["classification"] = candidate
    if result["classification"] == "unknown":
        result["classification"] = classify(events, bound)
    clean = a.clean() and (a.level != "analysis" or passed(a, "analysis"))
    result["conditions"].update(
        final_scored=any(e["role"] == "final" and e["outcome"] == "scored" for e in events),
        bound=bound,
        clean=clean,
    )
    result["official"] = result["classification"] == "final_official" and clean
    if result["classification"] == "alternative_verified" and not clean:
        result["classification"] = "alternative_insufficient"
    if result["classification"] == "final_official" and not result["official"]:
        result["classification"] = "final_unverified"
    ok = result["official"] or result["classification"] == "alternative_verified"
    if ok:
        a.mark(
            "external",
            PASS,
            "保存値と選定を照合" if result["official"] else "公式不能・選定隔離・再生を確認",
        )
    else:
        a.mark("external", UNKNOWN, "最終公式採点または代替3条件を個別に確認", required=False)
