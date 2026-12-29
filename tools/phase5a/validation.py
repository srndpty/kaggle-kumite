"""5A.2c 読み取り専用の統合検査。内部利用専用。"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from kumite.contracts import canonical_sha256 as fingerprint
from tools.phase5a.build import BASE, CAT, CLOSE, Row, check, delta, digest, read, table
from tools.phase5a.compare import write_csv
from tools.phase5a.evidence_review import (
    approvals,
    check_export,
    evaluate,
    opposite,
    parent,
    reconcile,
)
from tools.phase5a.readers import attempt, integrate, uid

ROOT = Path("tools/phase5a")
# 通常版のレビュー済み台帳から固定。ファイル所在や現在の再検査状態は別に扱う。
ANCHORS = ROOT / "integration-pins.json"


def unique(items: list[Row], field: str) -> Row:
    out: Row = {}
    for x in items:
        key = x[field]
        check(key not in out, "重複 " + str(key))
        out[key] = x
    return out


def match(a: Any, b: Any, reason: str) -> None:
    if a is None or b is None:
        check(a is b, reason)
    else:
        check(
            all(type(v) in (int, float) and math.isfinite(v) for v in (a, b))
            and math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12),
            reason,
        )


def manifest(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def catalog_check(idx: Row, closure: Row) -> list[str]:
    catalog = unique(table(CAT), "slug")
    names = sorted(f"{int(x['number']):03}-{k}" for k, x in catalog.items())
    check([s[:3] for s in names] == [f"{j:03}" for j in range(1, 101)], "枠")
    check(set(names) == idx["Competition"].keys() == idx["AuditVerdict"].keys(), "旧枠・欠落")
    progress = Path("PROGRESS.md").read_text("utf8").splitlines()
    audit = BASE.read_text("utf8").splitlines()
    check(len(closure["work"]) == 27 and closure["verdict_changes"] == [], "改善判定")
    for n, o in enumerate(names, 1):
        info = idx["Competition"][o]
        verdict = idx["AuditVerdict"][o]
        check(
            info["number"] == n
            and info["slug"] == o[4:]
            and verdict["owner"] == o
            and verdict["work"] == closure["work"].get(o, []),
            "所属",
        )
        (line,) = [s for s in progress if s.startswith(f"| {n:03} |")]
        check(
            f"competitions/{o}/README.md" in line
            and line.split("|")[3].strip()
            == ("完了" if verdict["progress"] == "完了" else "実装・学習完了、外部評価未達"),
            "進捗",
        )
        (row,) = [s for s in audit if s.startswith(f"|[{n:03}]")]
        check(
            f"competitions/{o}/" in row
            and row.split("|")[2:5]
            == [
                verdict["historical"] + "→" + verdict["progress"],
                verdict["verdict"],
                verdict["reached"],
            ],
            "監査",
        )
    return names


def records(idx: Row, names: list[str], closure: Row) -> tuple[Row, Row]:
    raw: Row = {}
    future: Row = {}
    for o in names:
        root = Path("competitions") / o
        log = unique(manifest(root / "experiments.jsonl"), "run_id")
        check(len(log) == idx["AuditVerdict"][o]["phase3b"]["rows"], "3B件数")
        for name, x in log.items():
            raw[uid(o, "legacy", attempt(int(o[:3]), name), name)] = x
        exports: Row = {}
        if idx["Competition"][o]["exports"] == "PRESENT":
            exports = unique(manifest(root / "outputs/exports/experiments.jsonl"), "run_id")
        for d in idx["Competition"][o]["dependencies"]:
            if d["series"] == "phase4e":
                log4 = unique(
                    list(read(Path(closure["diagnostic"]["source"]))["runs"].values()), "run_id"
                )
                check(o == Path(closure["diagnostic"]["source"]).parts[1], "診断の所属")
            else:
                log4 = log
            child = (exports if d["series"] == "export" else log4)[d["child"]]
            key = d["reference"]
            h = child["inputs"][key]
            if d["kind"] == "parent":
                rid, _, file = key.removeprefix("cv:").partition("/")
                check(rid == d["parent"] and rid in log4, "親run")
                actual = log4[rid]["artifacts"].get(file)
                check(
                    (actual == h and d["status"] == "MATCH")
                    or (actual is None and d["status"] == "UNREGISTERED"),
                    "親成果物",
                )
        for name, x in exports.items():
            entry = idx["Export"][uid(o, "export", name)]
            check(set(entry["artifacts"]) == x["artifacts"].keys(), "export所属")
        for k, x in idx["Selection"].items():
            if x["owner"] != o:
                continue
            candidates: list[str] = x.get("candidates") or []
            check(len(candidates) == len(set(candidates)), "候補重複")
            absent = sorted(set(candidates) - log.keys())
            if absent:
                check(x["status"] == "PLAN" and all("repro" in a for a in absent), "選定親")
                future[k] = absent
            if x.get("winner"):
                check(x["winner"] in log and (not candidates or x["winner"] in candidates), "勝者")
    diag = closure["diagnostic"]
    doc = read(Path(diag["source"]))
    own = Path(diag["source"]).parts[1]
    base = raw[uid(own, "legacy", None, doc["reference"])]
    check(
        doc["complete"]
        and set(diag["run_ids"]) == {x["run_id"] for x in doc["runs"].values()}
        and diag["fits"] == 27,
        "4E",
    )
    for x in doc["runs"].values():
        name = x["run_id"]
        raw[uid(own, "phase4e", doc["attempt"], name)] = dict(
            base,
            run_id=name,
            fold_scores=x["fold_scores"],
            oof_score=x["pooled"],
            late_score=None,
            artifacts=x["artifacts"],
        )
    check(
        raw.keys() == idx["Run"].keys()
        and Counter(x["series"] for x in idx["Run"].values()) == {"legacy": 916, "phase4e": 3},
        "全run",
    )
    return raw, future


def positions(idx: Row, raw: Row) -> None:
    ev = idx["Evaluation"]
    for key, e in ev.items():
        check(
            key == uid(*(e[k] for k in ("parent", "metric", "series", "target", "point"))),
            "評価位置",
        )
        check(e["parent"] in idx["Run"] or e["parent"] in idx["SubmissionEvent"], "評価親")
    for key, x in raw.items():
        run = parent(key, key.split("/")[0], idx["Run"])
        check(
            run["original"] == x["competition_id"]
            and run["split"] == x["split_version"]
            and run["folds"] == len(x["fold_scores"])
            and all(run[f] == x[f] for f in ("data_hash", "split_hash", "seed", "late_score")),
            "実験条件",
        )
        folds = x["fold_scores"]
        for label, value in [
            ("pooled" if folds else "logged", x["oof_score"]),
            *((f"fold-{j}", y) for j, y in enumerate(folds)),
        ]:
            e = ev[uid(key, x["metric"], "cv" if folds else "log", label, "recorded")]
            check(e["maximize"] is x["greater_is_better"], "方向")
            match(value, e["value"], "記録値")
    for key, x in idx["SubmissionEvent"].items():
        if x.get("run_key"):
            check(parent(x["run_key"], x["owner"], idx["Run"])["run"] == x["run"], "提出親")
        for side in ("private", "public"):
            match(
                x[side],
                ev[uid(key, "official", side, "leaderboard", "submission")]["value"],
                "採点",
            )
            check(not x.get("error") or x[side] is None, "提出エラー")
        if x["role"] == "final":
            ext = idx["AuditVerdict"][x["owner"]]["external"]
            check(
                x["run"] in (ext["target"], ext["cv"])
                and x.get("ref") == ext["ref"]
                and x["private"] is not None,
                "最終提出",
            )
            for side in ("private", "public"):
                match(x[side], ext[side], "3C最終値")


def links(idx: Row) -> None:
    for table_name in ("Export", "Analysis", "Selection", "UnboundReceipt", "SubmissionEvent"):
        for key, x in idx[table_name].items():
            o = x["owner"]
            check(o in idx["Competition"] and key.startswith(o + "/"), "親所属")
            if table_name == "Export":
                alias = (
                    x["export"] == "replay"
                    and x.get("pilot", {}).get("route") == "local_replay"
                    and x["status"] == "UNVERIFIED"
                )
                check(key == uid(o, "export", "final" if alias else x["export"]), "export ID")
                if x.get("cv"):
                    check(
                        uid(o, "legacy", attempt(int(o[:3]), x["cv"]), x["cv"]) in idx["Run"],
                        "export親",
                    )
            if table_name == "Analysis" and x["status"] == "LINKED":
                check(x["runs"], "分析親なし")
                for ref in x["runs"]:
                    if ref.startswith("export:"):
                        check(
                            idx["Export"][uid(o, "export", ref[7:])]["status"] == "LOG",
                            "分析export",
                        )
                    else:
                        rid = ref.removeprefix("cv:")
                        check(
                            uid(o, "legacy", attempt(int(o[:3]), rid), rid) in idx["Run"], "分析親"
                        )
    for p, e in idx["Evidence"].items():
        if e.get("actual") is not None:
            check(e["actual"] == digest(Path(p)), "証跡指紋 " + p)
        if e.get("expected"):
            status = (
                "UNVERIFIED"
                if not e.get("actual")
                else "MATCH"
                if e["actual"] == e["expected"]
                else "FAIL"
            )
            check(e["status"] == status, "証跡状態")


def compare_row(k: str, x: Row, idx: Row, raw: Row) -> None:
    o = x["owner"]
    check(
        x["id"] == k and x["parents"] == [p["key"] for p in x["pairs"]]
        if "pairs" in x
        else x["id"] == k,
        "比較ID・親",
    )
    special = x["design"] == "balance" and o.startswith("039-") and x["candidate"] == "件数均等化"
    check(len(set(x["parents"])) == len(x["parents"]) == (1 if special else 2), "比較両端")
    for pair in x.get("pairs", []):
        check(
            all(idx["Run"][pair["key"]][f] == val for f, val in pair.items() if f != "key"), "条件"
        )
    if x["series"] == "cv":
        pair = [raw[p] for p in x["parents"]]
        check(len({p["seed"] for p in pair}) == 1, "異なるseed")
        if "seed" in x:
            check(x["seed"] == pair[0]["seed"], "seed差")
        if x["outcome"] != "比較不能":
            for f in ("split_hash", "data_hash", "split_version"):
                check(pair[0][f] == pair[1][f], "比較母集団")
    for j, key in enumerate(x["parents"]):
        parent(key, o, idx["Run"])
        if x["series"] != "cv":
            continue
        a = raw[key]
        check(
            a["metric"] == x["metric"] and a["greater_is_better"] is x["maximize"], "指標・改善方向"
        )
        agg = x["aggregation"]
        value = a["oof_score"]
        if agg == "mean_fold":
            value = fmean(a["fold_scores"])
        elif agg in ("fold", "window"):
            prefix = "F" if agg == "window" else "fold-"
            label = x["target"].split("/")[-1]
            check(label.startswith(prefix), "窓")
            value = a["fold_scores"][int(label[len(prefix) :])]
        else:
            check(agg in ("pooled", "recorded"), "集約")
        match(value, x["values"][j], "集約値")
    check(
        x.get("direction", "max" if x["maximize"] else "min")
        == ("max" if x["maximize"] else "min"),
        "方向",
    )
    if x["outcome"] == "比較不能":
        check(x["reason"] and x.get("gain") is None, "除外根拠")
        return
    result = delta(
        *[
            dict(
                competition=o,
                metric=x["metric"],
                maximize=x["maximize"],
                series=x["series"],
                target=x.get("target", x["aggregation"]),
                seed=x.get("seed"),
                value=value,
            )
            for value in x["values"]
        ]
    )
    check(result["outcome"] == x["outcome"], "方向逆転")
    for field in ("raw", "gain", "relative"):
        match(x[field], result[field], "効果量")


def protected(idx: Row, report: Row) -> Row:
    # 追跡環境で変わる選定照合・保管状態は固定対象外。
    fields = [
        "owner",
        "parents",
        "pairs",
        "design",
        "aggregation",
        "target",
        "populations",
        "metric",
        "maximize",
        "seed",
        "series",
        "period",
        "scale",
        "factor",
        "role",
        "side_order",
        "values",
        "raw",
        "gain",
        "relative",
        "outcome",
        "review_cards",
    ]
    return dict(
        comparison=fingerprint({k: [x.get(f) for f in fields] for k, x in report["rows"].items()}),
        evaluation=fingerprint(idx["Evaluation"]),
        review=fingerprint({k: report[k] for k in ("edges", "coverage", "run_review")}),
        verdict=fingerprint(idx["AuditVerdict"]),
        roles=fingerprint(
            {
                k: [v["owner"], v["run"], v["series"], v["attempt"]]
                for k, v in report["run_index"].items()
            }
        ),
        candidate_ids=fingerprint(sorted(x["id"] for x in report["decisions"] if x["approved"])),
        conditions=fingerprint(
            {
                o: [
                    (x["run_id"], x["params"], x["inputs"], x["data_hash"], x["split_hash"])
                    for x in manifest(Path("competitions") / o / "experiments.jsonl")
                ]
                for o in idx["Competition"]
            }
        ),
    )


def environment(report: Row, tracked: bool) -> None:
    expected = read(ROOT / "environment-policy.json")
    rows = report["rows"]
    decisions = unique(report["decisions"], "id")
    approved = set(expected["approved"])
    missing: set[str] = set(expected["tracked_unverified"]) if tracked else set()
    check(approved | missing <= decisions.keys(), "候補欠落")
    for k, d in decisions.items():
        verified = k not in missing
        check(
            d["approved"] is (k in approved)
            and d["verified"] is verified
            and d["eligible"] is (verified and k in approved),
            f"候補状態 {k}",
        )
        x = rows[k]
        status = None if k in expected["prior"] else "LINKED" if verified else "UNVERIFIED"
        check(
            x.get("policy", {}).get("status") == status
            and x["phase"] == ("selection" if verified else "unknown"),
            f"選定照合 {k}",
        )
    for k in expected["external_diagnostic"]:
        check(rows[k]["purposes"]["diagnostic"] is (not tracked), f"外部診断 {k}")


def verify_exceptions(path: Path, rows: Row) -> None:
    check(
        unique(table(path), "id").keys() == {k for k, x in rows.items() if opposite(x)},
        "数値例外集合",
    )


def acceptance(idx: Row, report: Row, tracked: bool) -> None:
    cards, rows = report["cards"], report["rows"]
    check(len(cards) == 113 and cards.keys() == idx["KnowledgeCard"].keys(), "カード")
    check(
        Counter(c["state"]["index"] for c in cards.values())
        == {"仮説": 89, "再現": 14, "条件付き": 10},
        "一覧",
    )
    reconcile(cards, rows)
    check(
        {(x["card"], x["owner"]) for x in report["coverage"]}
        == {(k, o) for k, x in cards.items() for o in x["owners"]},
        "主張欠落",
    )
    check(
        len({(e["card"], e["comparison"]) for e in report["edges"]})
        == len(report["edges"])
        == sum(len(c["comparison_ids"]) for c in cards.values()),
        "関連重複",
    )
    for ref in report["references"]:
        check_export(dict(references=[ref], verified=ref["verified"]))
    for e in report["edges"]:
        check(
            e["card"] in rows[e["comparison"]]["review_cards"]
            and rows[e["comparison"]]["owner"] == e["owner"],
            "関連所属",
        )
    check(
        unique(report["decisions"], "id") == unique(approvals(rows, tracked), "id"), "未承認の昇格"
    )
    environment(report, tracked)
    check(sum(d["approved"] for d in report["decisions"]) == 20, "候補")
    check(cards["K028"]["competitions"] == 2 and cards["K028"]["families"] == ["M5"], "共有")
    check(
        sum(d["approved"] and d["id"].startswith("030-") for d in report["decisions"]) == 2,
        "商品平均2対照",
    )

    def series(cid: str, design: str) -> list[Row]:
        return [rows[k] for k in cards[cid]["comparison_ids"] if rows[k]["design"] == design]

    check(
        {x["outcome"] for x in series("K112", "band-angle") if x["series"] == "cv"}
        == {"改善", "悪化"},
        "seed反転",
    )
    check(
        Counter(x["outcome"] for x in series("K113", "stopping") if x["role"] == "window")
        == {"改善": 1, "悪化": 2}
        and [x["gain"] for x in series("K113", "refit")] == [0] * 4,
        "停止診断",
    )
    check(
        {x["series"]: x["gain"] for x in series("K110", "portfolio")}
        == {"development": 278, "holdout": 0}
        and all(x["role"] == "diagnostic" for x in series("K110", "replay")),
        "隔離",
    )
    for cid in ("K073", "K104", "K077", "K090", "K036"):
        check(
            {"改善", "悪化"} <= {rows[k]["outcome"] for k in cards[cid]["comparison_ids"]},
            "反例 " + cid,
        )
    check({o[:3] for o in cards["K063"]["owners"]} == {"071", "078", "079", "080"}, "対象")
    check(
        {"019", "024"} <= {k.removeprefix("K001/")[:3] for k in cards["K001"]["semantic_counters"]},
        "平均の反例",
    )
    check(
        any(
            x["relation"] == "context" and x["owner"].startswith("060-") and x["card"] == "K001"
            for x in report["edges"]
        ),
        "近傍平均",
    )
    events = list(idx["SubmissionEvent"].values())
    bird = [x for x in events if x["owner"].startswith("088-")]
    check(
        len(bird) == 2
        and {x["role"]: x["private"] for x in bird} == {"dummy": 0.5, "pending": None},
        "ダミー",
    )
    failures = [x for x in events if x["owner"].startswith("091-")]
    check(
        len(failures) == 6
        and all(
            x.get("error")
            and x["status"] == "COMPLETE"
            and x["private"] is None
            and x["public"] is None
            for x in failures
        ),
        "形式エラー",
    )
    check(
        any(
            x["role"] == "final"
            and x["owner"].startswith("099-")
            and x["private"] == 0
            and x["public"] == 0
            for x in events
        ),
        "実スコア0",
    )


def metrics(idx: Row, closure: Row) -> Row:
    audit = idx["AuditVerdict"]
    groups: dict[str, set[str]] = defaultdict(set)
    for o, x in audit.items():
        e = x["external"]
        if x["progress"] == "完了":
            groups["progress"].add(o)
        if x["historical"] == "完了":
            groups["historical"].add(o)
        if e["private"] is not None:
            check(x["verdict"] == "公式記録" and e["route"] == "reported", "公式")
            groups["private"].add(o)
        if e["level"] in ("receipt", "export_csv"):
            groups["receipt"].add(o)
        if e["level"] == "export_csv":
            groups["csv"].add(o)
        if e["verification"] == "final_official":
            groups["strict"].add(o)
        if e["verification"] == "alternative_verified":
            groups["alternative"].add(o)
        if x["verdict"] == "完了・再審議":
            groups["pending"].add(o)
        if x["verdict"] == "外部未達":
            groups["unscored"].add(o)
        if x["missing"]:
            groups["gaps"].add(o)
        for f in x["retained_failures"]:
            groups[f].add(o)
    for run in idx["Run"].values():
        if run["series"] == "legacy" and run["folds"]:
            groups["experiments"].add(run["owner"])
    expected = dict(
        experiments=100,
        historical=97,
        progress=98,
        private=93,
        receipt=30,
        csv=6,
        strict=2,
        alternative=1,
        pending=4,
        unscored=2,
        R1=2,
        R3=7,
        gaps=15,
    )
    check({k: len(s) for k, s in groups.items()} == expected, "監査集計")
    check(
        groups["csv"] <= groups["receipt"] <= groups["private"]
        and groups["strict"] <= groups["receipt"],
        "証拠の包含",
    )
    check(
        groups["private"] | groups["alternative"] | groups["pending"]
        == groups["progress"]
        == set(audit) - groups["unscored"],
        "重複",
    )
    check(
        sum(x["missing"] for x in audit.values()) == 575
        and sum(x["legacy"] for x in audit.values()) == 17,
        "保存物",
    )
    check(set(closure["work"]) == {o for o, x in audit.items() if x["work"]}, "4期対象")
    final = [x["owner"] for x in idx["SubmissionEvent"].values() if x["role"] == "final"]
    check(len(final) == len(set(final)) and set(final) == groups["private"], "提出の重複")
    return {
        k: dict(numerator=len(s), denominator=len(audit), members=sorted(s))
        for k, s in sorted(groups.items())
    }


def snapshot(idx: Row, report: Row, tracked: bool) -> Row:
    closure = read(CLOSE)
    names = catalog_check(idx, closure)
    raw, future = records(idx, names, closure)
    positions(idx, raw)
    links(idx)
    for key, row in report["rows"].items():
        compare_row(key, row, idx, raw)
    acceptance(idx, report, tracked)
    counts = metrics(idx, closure)
    core = protected(idx, report)
    check(core == read(ANCHORS), "レビュー基準の指紋差")
    run_review = unique(report["run_review"], "id")
    check(report["run_index"].keys() == raw.keys() and set(run_review) <= set(raw), "run対応")
    membership: dict[str, set[str]] = defaultdict(set)
    for key, x in report["rows"].items():
        for p in x["parents"]:
            membership[p].add(key)
    roles: Row = {}
    for key, x in report["run_index"].items():
        parent(key, idx["Run"][key]["owner"], report["run_index"])
        check(
            len(x["comparisons"]) == len(membership[key])
            and set(x["comparisons"]) == membership[key],
            "比較逆引き",
        )
        role = run_review.get(key)
        state = (
            "recorded"
            if role is None
            else "unresolved"
            if role["role"] == "auxiliary"
            else "proposed"
        )
        roles[key] = dict(
            id=key,
            state=state,
            proposal=role,
            observed=x["roles"],
            review_state=state,
            current_role_evidence="unavailable" if x["roles"] == ["未解決"] else "observed",
            owner=x["owner"],
            comparisons=sorted(membership[key]),
        )
    check(
        Counter(x["state"] for x in roles.values())
        == {"recorded": 713, "proposed": 133, "unresolved": 73},
        "役割数",
    )
    coverage: Row = {}
    for o in names:
        entries = [x for x in report["rows"].values() if x["owner"] == o]
        check(entries, "対象外")
        coverage[o] = dict(
            **idx["AuditVerdict"][o],
            runs=dict(Counter(x["series"] for x in idx["Run"].values() if x["owner"] == o)),
            roles=dict(Counter(x["state"] for x in roles.values() if x["owner"] == o)),
            rows=len(entries),
            designs=sorted({x["design"] for x in entries}),
            card_ids=sorted(k for k, c in report["cards"].items() if o in c["owners"]),
            records={
                name: dict(
                    Counter(
                        str(x.get("status") or x.get("role"))
                        for x in idx[name].values()
                        if x["owner"] == o
                    )
                )
                for name in ["Analysis", "Selection", "Export", "SubmissionEvent"]
            },
        )
    receipts = {
        k: x
        for k, x in idx["Evidence"].items()
        if x.get("expected") and k.startswith(("competitions/079-", "competitions/083-"))
    }
    check(
        any(
            k.startswith("competitions/083-")
            and x["status"] == ("UNVERIFIED" if tracked else "MATCH")
            for k, x in receipts.items()
        ),
        "083参照",
    )
    for k, x in receipts.items():
        if k.startswith("competitions/079-"):
            check(x["status"] == "MATCH" or x.get("diagnosis") == "CRLF/LF", "079改行")
    exports = [
        x for x in idx["Export"].values() if x["owner"].startswith("055-") and x["export"] == "F00"
    ]
    if not tracked:
        check(
            len(exports) == 1
            and exports[0]["cv"] == "E03-r2"
            and (
                exports[0]["selection_bytes"].get("diagnosis") == "CRLF/LF"
                or exports[0]["selection_bytes"]["status"] == "MATCH"
            ),
            "055初回",
        )
    receipts["055/F00"] = (
        exports[0]["selection_bytes"]
        if exports and "selection_bytes" in exports[0]
        else dict(status="UNVERIFIED")
    )
    for x in exports:
        selection = x["selection_bytes"]
        check(
            selection["actual"] == digest(Path(selection["file"]))
            and (selection["actual"] == selection["expected"]) == (selection["status"] == "MATCH"),
            "選定原本",
        )
    reverse_links: Row = {}
    for k, c in report["cards"].items():
        items = [x for x in report["coverage"] if x["card"] == k]
        reverse_links[k] = dict(
            id=k,
            title=c["title"],
            state=c["decision"],
            owners=c["owners"],
            coverage=dict(Counter(x["status"] for x in items)),
            review=dict(Counter(x["relation"] for x in items)),
            units=[x["unit"] for x in items],
            limitations=c["reason"],
        )
    return dict(
        schema="kumite.internal/5a2c-1",
        tracked_only=tracked,
        protected=core,
        inputs=dict(
            index=fingerprint(idx),
            review=fingerprint(report),
            code={p.name: digest(p) for p in sorted(ROOT.glob("*.py"))},
            pins=digest(ANCHORS),
            progress=digest(Path("PROGRESS.md")),
        ),
        metrics=counts,
        roles=roles,
        competitions=coverage,
        cards=reverse_links,
        planning_only=future,
        environment=receipts,
    )


def dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        "utf8",
        newline="\n",
    )


def generate(out: Path, tracked: bool, reverse: bool = False) -> None:
    check(not out.exists(), "出力名再利用")
    index = integrate(not tracked)["index"]
    if reverse:
        index = {k: dict(reversed(list(v.items()))) for k, v in reversed(list(index.items()))}
    idx = {k: dict(sorted(v.items())) for k, v in sorted(index.items())}
    report = evaluate(idx, tracked)
    result = snapshot(idx, report, tracked)
    out.mkdir()
    for name in ("competitions", "roles", "cards"):
        write_csv(out / (name + ".csv"), list(result[name].values()))
    for name in ("coverage", "decisions", "proposals", "edges"):
        write_csv(out / (name + ".csv"), report[name])
    write_csv(
        out / "unresolved.csv", [x for x in result["roles"].values() if x["state"] == "unresolved"]
    )
    write_csv(
        out / "exceptions.csv",
        [
            x
            for x in report["coverage"]
            if x["relation"] in ("counterexample", "incomparable", "conditional")
        ],
    )
    write_csv(
        out / "numeric-exceptions.csv",
        [x for x in report["rows"].values() if opposite(x)],
    )
    verify_exceptions(out / "numeric-exceptions.csv", report["rows"])
    for filename, obj in (("index", idx), ("report", report), ("validation", result)):
        dump(out / (filename + ".json"), obj)
    dump(out / "complete.json", {p.name: digest(p) for p in sorted(out.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--tracked-only", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    generate(args.output, args.tracked_only, args.reverse)
