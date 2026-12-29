"""5A.2b-1 内部レビュー用。評価単位と選定単位を分離する。"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from kumite.contracts import canonical_sha256
from tools.phase5a import proof
from tools.phase5a.build import Row, check, delta, digest, read, scope
from tools.phase5a.readers import MAP, integrate, uid

PLAN = Path(__file__).with_name("designs.json")
# seed・反例・両端・要因分類を含むレビュー範囲。設計変更時に差分を審議する。
COVERAGE = "0db4c7a0e747ceca582f40275a229d4e81c4cb0d859622c53dbc40f8a4d7d13f"
SIDES = ("baseline", "candidate")
KEYS = (
    "owner",
    "series",
    "attempt",
    "run",
    "seed",
    "folds",
    "split",
    "split_hash",
    "data_hash",
    "source",
)


def validate_pair(owner: str, parents: list[str], runs: Row, invalid: bool = False) -> None:
    check(len(set(parents)) == 2, "同一run")
    a, b = [runs[k] for k in parents]
    for k, r in zip(parents, (a, b), strict=True):
        check(r["owner"] == owner and uid(*(r[f] for f in KEYS[:4])) == k, "親キー")
    for field in ("series", "attempt", "seed", "data_hash", "folds", "split", "split_hash"):
        if invalid and field in ("split", "split_hash", "folds"):
            continue
        check(a[field] == b[field], field)
        if field in ("data_hash", "split_hash"):
            check(a[field], field)


def observations(idx: Row, owner: str, s: Row, pair: Row) -> list[Row]:
    parents = [uid(owner, "legacy", pair[k][1], pair[k][0]) for k in SIDES]
    invalid = s["factor"] == "invalid"
    validate_pair(owner, parents, idx["Run"], invalid)
    report = f"competitions/{owner}/report.md"
    check(digest(Path(report)) == idx["Evidence"][report]["actual"], report)
    lines = Path(report).read_text("utf8").splitlines()
    check(int(s["lines"].split("-")[-1]) <= len(lines), "報告書行")
    result: list[Row] = []

    def emit(
        values: list[Any],
        method: str,
        target: str,
        source: str,
        series: str = "cv",
        metric: str | None = None,
    ):
        result.append(
            dict(
                parents=parents,
                values=values,
                aggregation=method,
                target=target,
                source=source,
                series=series,
                metric=metric or s["metric"],
            )
        )

    scores: list[list[float]] = []
    for parent in parents:
        r = idx["Run"][parent]
        check(pair["seed"] == r["seed"], "seed")

        def value(target: str, parent: str = parent) -> float:
            key = uid(parent, s["metric"], "cv", target, "recorded")
            e = idx["Evaluation"].get(key)
            check(
                e
                and e["parent"] == parent
                and e["metric"] == s["metric"]
                and e["target"] == target
                and e["series"] == "cv"
                and e["point"] == "recorded"
                and e["maximize"] is s["maximize"],
                "評価条件",
            )
            return e["value"]

        scores.append([value("pooled"), *(value(f"fold-{n}") for n in range(r["folds"]))])
    loc = report + "#L" + s["lines"]
    for method in [s["selection"]] + (["pooled"] if s.get("also_pooled") else []):
        check(method in ("pooled", "mean_fold", "recorded"), "集約方法")
        emit(
            [v[0] if method != "mean_fold" else fmean(v[1:]) for v in scores],
            method,
            s["population"],
            loc,
        )
    if not invalid:
        for j in range(1, len(scores[0])):
            emit([v[j] for v in scores], "fold", f"{s['population']}/fold-{j - 1}", loc)
    ids = [pair[k][0] for k in SIDES]
    if "level_line" in s:
        (path,) = [p for p in idx["Evidence"] if p.startswith("knowledge/" + s["cards"][0] + "-")]
        check(digest(Path(path)) == idx["Evidence"][path]["actual"], "カード指紋")
        n = int(s["level_line"])
        values = proof.hierarchy(
            Path(path).read_text("utf8").splitlines(), owner, s["metric"], ids, n
        )
        emit(values, "mean_fold", "商品×店舗", path + "#L" + str(n), "subgroup")
    for tag, label in [("old_labels", "旧正解"), ("class_lines", "StartHesitation")]:
        if tag in s:
            values = proof.supplement(lines, tag, ids, s["metric"], s[tag])
            emit(
                values,
                "pooled",
                label,
                report + "#L" + str(s[tag][0]),
                "subgroup",
                "AP" if tag == "class_lines" else None,
            )
            result[-1]["citation"] = proof.cite(report, "table", *s[tag])
    if "external_lines" in s:
        check(s["external_lines"] == [57, 58], "列")
        scores_ext, notes = proof.dropout(idx, owner, lines, ids, s["metric"])
        for side, n, values in zip(
            ("public", "private"), s["external_lines"], scores_ext, strict=True
        ):
            check(idx["AuditVerdict"][owner]["external"][side] == values[1], "公式値")
            emit(values, "official", "提出", report + "#L" + str(n), side)
            result[-1]["external_blocks"] = notes
    spec = s.get("external_diagnostic")
    if spec and ids == spec["cv"]:
        oof, pub, priv = proof.diagnostic(lines, spec)
        actual = [
            next(k for k, v in idx["Run"].items() if v["owner"] == owner and v["run"] == rid)
            for rid in spec["runs"]
        ]
        for key, x, v in zip(actual, oof, scores, strict=True):
            val = idx["Evaluation"][uid(key, s["metric"], "cv", "pooled", "recorded")]["value"]
            check(round(val, 5) == x == round(v[0], 5), "診断OOF")
        for side, values in [("public", pub), ("private", priv)]:
            check(idx["AuditVerdict"][owner]["external"][side] == values[1], "公式値")
            emit(values, "official", "選定後診断", report + "#L28-L36", side)
            result[-1].update(
                parents=actual,
                external_blocks=["別run再学習・選定外診断"],
                diagnostic_link=spec,
                cv_parents=parents,
            )
    return result


def restrictions(idx: Row, owner: str, parents: list[str], s: Row) -> list[str]:
    audit = idx["AuditVerdict"][owner]
    reasons: list[str] = []
    if s.get("block"):
        reasons.append(s["block"])
    runs = [idx["Run"][p] for p in parents]
    if audit["missing"] and (
        not any(v["phase4_missing"] for v in idx["Run"].values() if v["owner"] == owner)
        or any(v["phase4_missing"] for v in runs)
    ):
        reasons.append("保存物不足・対象範囲は監査表参照")
    edges = idx["Competition"][owner]["dependencies"]
    seen = {r["run"] for r in runs}
    while True:
        more = {e["parent"] for e in edges if e["child"] in seen and e.get("parent")}
        if more <= seen:
            break
        seen.update(more)
    reasons.extend(
        f"{e['kind']} {e['status']}" for e in edges if e["child"] in seen and e["status"] != "MATCH"
    )
    return sorted(set(reasons))


def mapped(idx: Row, owner: str, s: Row) -> list[Row]:
    rows: list[Row] = []
    for j, pair in enumerate(s["pairs"]):
        for obs in observations(idx, owner, s, pair):
            source = obs["source"]
            base = obs["aggregation"] == s["selection"] and obs["series"] == "cv"
            role = s.get("role", "main") if base and not j else "sensitivity"
            phase = s.get("phase", "selection")
            if obs["series"] in ("public", "private"):
                role = "external"
            if obs["aggregation"] == "fold":
                role = "window"
            if obs["series"] == "subgroup":
                role = "context"
            if j and pair["seed"] == s["pairs"][0]["seed"]:
                role = "retry"
            if obs.get("diagnostic_link"):
                role, phase = "external", "after_external"
            spec = dict(s, role=role, phase=phase, basis=source)
            args = dict(
                competition=owner,
                metric=obs["metric"],
                target=obs["target"],
                series=obs["series"],
                maximize=s["maximize"],
                seed=pair["seed"],
            )
            effect = delta(*(dict(args, value=x) for x in obs["values"]))
            if s["factor"] == "invalid":
                effect = dict(outcome="比較不能", reason=s.get("other") or "分割・母集団が異なる")
            scoped = scope(spec, effect, 0)
            blockers = restrictions(idx, owner, obs["parents"], s)
            blocked_sources = [
                p
                for p in {
                    source.split("#")[0],
                    f"competitions/{owner}/report.md",
                    *(idx["Run"][k]["source"] for k in obs["parents"]),
                }
                if idx["Evidence"].get(p, {}).get("status") not in ("OBSERVED", "MATCH")
            ]
            blockers.extend(obs.get("external_blocks", []))
            if blocked_sources:
                blockers.append("原資料未確認")
                for purpose in scoped["purposes"]:
                    scoped["purposes"][purpose] = False
            if blockers:
                scoped["single_effect_exclusions"].extend(blockers)
                for purpose in ("single_effect_candidate", "transfer_pair", "diagnostic"):
                    scoped["purposes"][purpose] = False
            if role == "external" and "external_blocks" not in obs:
                scoped["purposes"]["transfer_pair"] = False
            path, line = source.split("#L")
            nums = list(map(int, line.replace("L", "").split("-")))
            obs.setdefault(
                "citation",
                proof.cite(
                    path, "report" if obs["series"] == "cv" else "display", nums[0], end=nums[-1]
                ),
            )
            obs["precision"] = "logged" if obs["series"] == "cv" else "display"
            obs["source"] = path
            key = uid(
                owner,
                s["design"],
                *obs["parents"],
                obs["series"],
                obs["aggregation"],
                obs["target"],
            )
            rows.append(
                dict(
                    id=key,
                    design=s["design"],
                    maximize=s["maximize"],
                    principle=s.get("principle", s["design"]),
                    phase=phase,
                    role=role,
                    seed=pair["seed"],
                    cards=s["cards"],
                    change=s["change"],
                    other=s["other"],
                    limits=s["limits"],
                    period=s["period"],
                    family=s.get("family", owner),
                    selection_metric=s["metric"],
                    selection_basis=s["selection"],
                    blocks=blockers,
                    populations=[s["population"], s["different_split"]]
                    if s.get("different_split")
                    else [obs["target"]] * 2,
                    **obs,
                    **effect,
                    **scoped,
                )
            )
    policy = s.get("policy") or proof.rule(idx, owner, s, rows)
    for item in rows:
        item["policy"] = policy
        item["seed_use"] = "selection" if policy.get("seeds") else "unconfirmed"
        if policy.get("seeds") and item["role"] == "sensitivity":
            item["role"] = "selection_seed"
            item["single_effect_exclusions"] = [
                t.replace("sensitivity/", "selection_seed/")
                for t in item["single_effect_exclusions"]
            ]
    return rows


def pilot_location(owner: str, loc: str, source: str) -> Row:
    path, fragment = loc.split("#")
    root = f"competitions/{owner}/"
    if source != path:
        return proof.cite(root + source, "json", pointer="")
    if fragment.startswith("L"):
        a, b = fragment[1:].split("-")
        return proof.cite(root + path, "report", int(a), end=int(b))
    return proof.cite(root + path, "json", pointer="/" + fragment)


def pilot(idx: Row, x: Row, location: str) -> Row:
    ev = [idx["Evaluation"][x[k]] for k in SIDES]
    owner = x["competition"]
    parents = [e["parent"] for e in ev]
    validate_pair(owner, parents, idx["Run"])
    for e in ev:
        check(e["target"] == x["target"] and e["series"] == x["series"], "母集団")
    if x["numeric"]:
        effect = delta(*(dict(e, competition=owner, seed=x["seed"]) for e in ev))
        check(effect["gain"] == x["gain"], "既存差分")
    method = {
        "development": "total",
        "holdout": "total",
        "public": "official",
        "private": "official",
    }.get(x["series"], "pooled" if x["target"] == "pooled" else "window")
    return dict(
        x,
        parents=parents,
        values=[e["value"] for e in ev],
        metric=ev[0]["metric"],
        aggregation=method,
        selection_metric=ev[0]["metric"],
        selection_basis="development_total" if method == "total" else "pooled",
        citation=pilot_location(owner, location, x["source"]),
        precision="recorded",
        seed_use="post_selection" if x["role"] == "sensitivity" else "pilot",
        period=x["target"] if method == "window" else None,
        family=owner,
        populations=[x["target"]] * 2,
        blocks=x["single_effect_exclusions"],
        maximize=ev[0]["maximize"],
    )


def assemble(idx: Row, plan: Row, *, additional: Row | None = None) -> Row:
    check(canonical_sha256(plan) == COVERAGE, "対応表の欠落・重複・変更")
    pilots = [k for v in plan.values() for k in v.get("pilot", [])]
    check(sorted(pilots) == sorted(idx["Comparison"]), "代表比較の被覆")
    if additional:
        check(not (plan.keys() & additional.keys()), "重複枠")
        plan = {**plan, **additional}
    links: dict[str, list[str]] = defaultdict(list)
    comparisons: Row = {}
    contexts: Row = {}
    for owner, entry in plan.items():
        audit = idx["AuditVerdict"][owner]

        def subset(kind: str, owner: str = owner) -> Row:
            return {k: v for k, v in idx[kind].items() if v["owner"] == owner}

        exports = {v["export"]: v for v in subset("Export").values()}
        for eid, (rid, role, line) in entry["exports"].items():
            check(
                uid(
                    owner,
                    "legacy",
                    next(v["attempt"] for v in subset("Run").values() if v["run"] == rid),
                    rid,
                )
                in idx["Run"],
                "export親",
            )
            exp = exports.get(eid, {})
            check(exp.get("cv") in (None, rid), "export不一致")
            exports[eid] = dict(
                exp,
                reported_run=rid,
                role=role,
                line=line,
                log_status=exp.get("status", "UNVERIFIED"),
            )
        # 5A.2aの全体注意フラグとは別に、提出対象のexportだけを照合する。
        event_links: Row = {}
        for key, event in subset("SubmissionEvent").items():
            rid = event.get("run")
            related = {
                k: v.get("selection_bytes", {}).get("status", "UNVERIFIED")
                for k, v in exports.items()
                if rid and rid in (v.get("cv"), v.get("reported_run"))
            }
            event_links[key] = dict(
                selection_bytes=related,
                scored=not event.get("error")
                and not event["issues"]
                and any(event.get(t) is not None for t in ("public", "private")),
                role=event["role"],
            )
        contexts[owner] = dict(
            event_links=event_links,
            audit=audit,
            evidence={
                path: v
                for path, v in idx["Evidence"].items()
                if path.startswith("competitions/" + owner + "/")
            },
            receipt=idx["Competition"][owner]["receipt"],
            dependencies=idx["Competition"][owner]["dependencies"],
            events=subset("SubmissionEvent"),
            exports=exports,
            selection=subset("Selection"),
            analysis=subset("Analysis"),
        )
        rows = [
            pilot(idx, idx["Comparison"][k], entry["locations"]) for k in entry.get("pilot", [])
        ]
        for s in entry["designs"]:
            rows.extend(mapped(idx, owner, s))
        check(set(entry["run_notes"]) <= {r["run"] for r in subset("Run").values()}, "注記の親run")
        for row in rows:
            key = row["id"]
            check(key not in comparisons and key.startswith(owner + "/"), "比較キー")
            check(set(row["cards"]) <= idx["KnowledgeCard"].keys(), "カード")
            parents = row["parents"]
            check(all(idx["Run"][p]["owner"] == owner for p in parents), "計画外の親")
            check(
                not row["purposes"]["single_effect_candidate"]
                or (
                    row["factor"] == "single"
                    and row["mapping"]["status"] == "linked"
                    and row["numeric"]
                    and not row["blocks"]
                    and row["role"] == "main"
                    and row["phase"] == "selection"
                ),
                "単独効果の誤昇格",
            )
            for p in parents:
                links[p].append(key)
            comparisons[key] = dict(
                row,
                owner=owner,
                slug=owner[4:],
                direction="max" if row["maximize"] else "min",
                period=entry.get("periods", {}).get(row["target"], row["period"]),
                scale=row["metric"],
                side_order=SIDES,
                selection_point=audit["external"]["cv"],
                uncertainty=row.get(
                    "uncertainty", "記述差。原資料の表示桁またはログ精度。独立試行数ではない"
                ),
                reason=row.get("reason", ""),
                audit_constraints=audit["constraints"],
                pairs=[dict(key=p, **{k: idx["Run"][p][k] for k in KEYS}) for p in parents],
                usage={
                    k: (
                        "候補"
                        if active
                        else (
                            "・".join(row["single_effect_exclusions"])
                            if k == "single_effect_candidate"
                            else "・".join(row["blocks"])
                            or {
                                "diagnostic": "数値診断の条件外",
                                "transfer_pair": "外部対応の確認条件外",
                                "descriptive_main": "主比較の記述条件外",
                            }[k]
                        )
                    )
                    for k, active in row["purposes"].items()
                },
            )
    recorded: dict[str, list[Row]] = defaultdict(list)
    for observation in idx["Evaluation"].values():
        if observation["point"] == "recorded":
            recorded[observation["parent"]].append(observation)
    usage: Row = {}
    for key, r in idx["Run"].items():
        owner = r["owner"]
        if owner not in plan:
            continue
        rid = r["run"]
        ctx = contexts[owner]
        refs = links.get(key, [])
        roles = sorted({comparisons[c]["role"] for c in refs})
        note = plan[owner]["run_notes"].get(rid)
        ex = [i for i, v in ctx["exports"].items() if rid in (v.get("cv"), v.get("reported_run"))]
        events = [i for i, v in ctx["events"].items() if v.get("run") == rid]
        if rid == ctx["audit"]["external"]["cv"]:
            roles.append("監査の最終対象")
        if any(rid in (v.get("candidates") or []) for v in ctx["selection"].values()):
            roles.append("選定候補記載")
        if ex or events:
            roles.append("提出関連")
        if r["series"] == "phase4e":
            roles.append("選定後診断")
        if note:
            roles.append(note)
        reason = (
            ""
            if refs
            else (
                note or ("提出対応のみ" if ex or events else "今回の対応表に比較根拠未登録・保留")
            )
        )
        usage[key] = dict(
            owner=owner,
            run=rid,
            series=r["series"],
            attempt=r["attempt"],
            roles=roles or ["未解決"],
            recorded=recorded[key],
            reason=reason,
            comparisons=refs,
            exports=ex,
            events=events,
            missing=r["phase4_missing"],
            competition_missing=ctx["audit"]["missing"],
            source=r["source"],
        )
    for item in comparisons.values():
        item["opposites"] = [
            v["id"]
            for v in comparisons.values()
            if (v["owner"], v["design"]) == (item["owner"], item["design"])
            and v.get("gain", 0) * item.get("gain", 0) < 0
        ]
    return dict(comparisons=comparisons, runs=usage, contexts=contexts)


def write_csv(path: Path, rows: list[Row]) -> None:
    fields = sorted({k for row in rows for k in row})
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tracked-only", action="store_true")
    args = parser.parse_args()
    idx = integrate(not args.tracked_only)["index"]
    result = assemble(idx, read(PLAN))
    out: Path = args.out
    out.mkdir(exist_ok=False)
    rows = list(result["comparisons"].values())
    write_csv(out / "comparisons.csv", rows)
    write_csv(out / "runs.csv", [dict(key=k, **v) for k, v in result["runs"].items()])
    write_csv(
        out / "principles.csv",
        [
            dict(
                principle=x["principle"],
                card=card,
                id=x["id"],
                basis=x["citation"],
            )
            for x in rows
            for card in x["cards"] or [None]
        ],
    )
    write_csv(
        out / "exceptions.csv",
        [
            x
            for x in rows
            if x["outcome"] != "改善" or x["single_effect_exclusions"] or x["opposites"]
        ],
    )
    write_csv(
        out / "events.csv",
        [dict(key=k, **v) for c in result["contexts"].values() for k, v in c["events"].items()],
    )
    write_csv(
        out / "unconfirmed.csv",
        [dict(key=k, **v) for k, v in result["runs"].items() if not v["comparisons"]],
    )
    result["inputs"] = dict(
        index=canonical_sha256(idx),
        designs=digest(PLAN),
        pilot=digest(MAP),
        script=digest(Path(__file__)),
        tracked_only=args.tracked_only,
    )
    (out / "review.json").write_text(
        json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        "utf8",
        newline="\n",
    )
    (out / "complete.json").write_text(
        json.dumps({p.name: digest(p) for p in sorted(out.iterdir())}, indent=2), "utf8"
    )


if __name__ == "__main__":
    main()
