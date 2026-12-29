"""5A.2b-3 の内部審議資料。正本・保存物は更新しない。"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

from kumite.contracts import canonical_sha256
from tools.phase5a.all_mappings import ROOT, build_all, enrich
from tools.phase5a.build import Row, check, delta, digest, read
from tools.phase5a.compare import write_csv
from tools.phase5a.readers import integrate, uid

PINS = {
    "observations": "01b21fc13d71c8e249f5d7cac1da2c43a1711e90013c9117e14db2dbdfd9af2b",
    "claims": "fbfd6ddc6f2baedc5e47578fbc7edab3a44f8c556087d541a705eea51f07fe4a",
    "candidate-policy": "ab6cef2699d1feaa09c9a78400313b57386093952f4faebdb1c97980049c9c9b",
    "card-pairs": "de4a75232933d5b27bc5c35b66f7159c064fd5c64a41389dd8ac1dab0a26bab3",
    "crosswalk": "103d8ade3ade2513bba411d117ca0c1d1283d1779c41da44994a888ccafaefdf",
    "card-decisions": "1ed6868a3fbb6738390816872bece88a07c49a3d854f4aabeef8697682db2ec4",
    "proposal-decisions": "9427d785c66841bbac8a770c9460ea211b7c88757e6900b8ba1faf895b18180f",
    "supplements": "4db29a59e370c1d500fe287180abc521df85b99a25ca84a48b08434f11daca57",
    "run-decisions": "adbb7f9b34ce4d3633f532e4c8f2445ad69d5ba38111ddfb25fcfd8804c09e57",
    "associations": "4fa0bec9ca5a34ee5103d0bc3ce685f59d298fefa75cc62fb1b342a529f85105",
}
BASE = "d3e01c5d0c0766665b4868df67aa1b56479d9beff8ea22f75116f46c9a0727f6"
FIELDS = (
    "parents",
    "cards",
    "factor",
    "values",
    "role",
    "outcome",
    "opposites",
    "series",
    "target",
)
LABELS = {
    "base": "基準・動作確認",
    "diagnostic": "診断",
    "initial": "初期経路",
    "replay": "再生",
    "submission": "提出用",
    "retry": "再試行関連",
    "auxiliary": "変更記録のみ・対応保留",
    "supplement": "追加対照",
    "sensitivity": "seed感度",
}


def load_plan(name: str) -> Row:
    data = read(ROOT / (name + ".json"))
    check(canonical_sha256(data) == PINS[name], name)
    return data


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def locate(ref: list[Any]) -> Row:
    p, n, h = ref
    text = Path(p).read_text("utf8").splitlines()
    check(1 <= n <= len(text) and sha(text[int(n) - 1]) == h, "出典変更 " + p)
    return dict(path=p, line=n, sha256=h)


def count_units(owners: list[str]) -> Row:
    families = sorted({"M5" if o[:3] in ("021", "022") else o for o in owners})
    return dict(competitions=len(set(owners)), data_groups=len(families), families=families)


def check_base(rows: Row) -> None:
    check(
        canonical_sha256({k: [v.get(f) for f in FIELDS] for k, v in rows.items()}) == BASE,
        "基準比較の欠落・変更",
    )
    check(sum(x["purposes"]["single_effect_candidate"] for x in rows.values()) == 4, "未承認候補")
    for x in rows.values():
        if x["purposes"]["single_effect_candidate"]:
            check(x["role"] == "main" and x["factor"] == "single" and not x["blocks"], "用途混入")


def logs(idx: Row) -> Row:
    result: Row = {}
    for owner in idx["Competition"]:
        file = Path("competitions") / owner / "experiments.jsonl"
        for n, line in enumerate(file.read_text("utf8").splitlines(), 1):
            obj = json.loads(line)
            key = uid(owner, obj["run_id"])
            check(key not in result, "重複run")
            result[key] = dict(obj, line=n, path=file.as_posix(), sha256=sha(line))
    return result


def parent(key: str, owner: str, runs: Row) -> Row:
    x = runs[key]
    check(
        x["owner"] == owner and uid(owner, x["series"], x["attempt"], x["run"]) == key,
        "別枠・別試行",
    )
    return x


def logged(key: str, owner: str, runs: Row, raw: Row) -> Row:
    run = parent(key, owner, runs)
    check(run["series"] == "legacy", "歴史系列外")
    return raw[uid(owner, run["run"])]


def supplement(key: str, s: Row, runs: Row, raw: Row) -> Row:
    owner = s["owner"]
    a, b = [logged(p, owner, runs, raw) for p in s["parents"]]
    check(
        key == owner + "/" + a["run_id"] + "--" + b["run_id"] and a["run_id"] != b["run_id"],
        "補遺両端",
    )
    check(all(a[f] == b[f] for f in ("metric", "greater_is_better", "seed")), "条件差")
    different = any(a[f] != b[f] for f in ("split_hash", "split_version"))
    check(
        different == s["different_split"] and s["method"] in ("mean_fold", "pooled"), "分割・集約"
    )
    check((a["data_hash"] != b["data_hash"]) == bool(s.get("data_change")), "入力差")
    different = different or bool(s.get("data_change"))
    vals = [
        fmean(v["fold_scores"]) if s["method"] == "mean_fold" else v["oof_score"] for v in (a, b)
    ]
    args = dict(
        competition=owner,
        metric=a["metric"],
        maximize=a["greater_is_better"],
        series="cv",
        target=s["method"],
        seed=a["seed"],
    )
    effect = delta(*(dict(args, value=v) for v in vals))
    folds = (
        []
        if different
        else [y - x for x, y in zip(a["fold_scores"], b["fold_scores"], strict=True)]
    )
    if different:
        effect = dict(
            outcome="比較不能",
            reason=s.get("data_change") or "分割診断。保存値を並記するが手法差は計算しない",
        )
    return dict(
        id="supplement/" + key,
        owner=owner,
        parents=s["parents"],
        cards=[s["card"]] if s["card"] else [],
        design=key.split("/")[-1],
        change=s["change"],
        factor="diagnostic",
        metric=a["metric"],
        maximize=a["greater_is_better"],
        aggregation=s["method"],
        values=vals,
        source=locate(s["basis"]),
        runs=[
            dict(
                path=v["path"],
                line=v["line"],
                sha256=v["sha256"],
                split=v["split_version"],
                seed=v["seed"],
            )
            for v in (a, b)
        ],
        fold_delta=folds,
        role="diagnostic",
        series="cv",
        review="pending",
        single_effect_candidate=False,
        **effect,
    )


def candidate(x: Row, decl: Row) -> None:
    check(
        x["parents"] == decl["parents"]
        and decl["factor"] == x["factor"]
        and decl["category"] in ("A", "B", "C", "D", "E"),
        "提案",
    )
    check(
        x["mapping"]["status"] == "pending" and not x["purposes"]["single_effect_candidate"],
        "未承認",
    )
    if decl["category"] == "A":
        check(
            x["factor"] == "single"
            and x["numeric"]
            and x["role"] == "main"
            and x["series"] == "cv"
            and not x["blocks"]
            and x["phase"] == "selection"
            and x["policy"]["status"] == "LINKED",
            "推薦要件",
        )


def proposals(data: Row, raw: Row, tracked: bool) -> list[Row]:
    plan = load_plan("proposal-decisions")
    rows = data["comparisons"]
    check(
        set(plan)
        == {k for k, v in rows.items() if v.get("former_proposal") and v["role"] == "main"},
        "58件の被覆",
    )
    out: list[Row] = []
    for key, decl in plan.items():
        x = rows[key]
        owner = x["owner"]
        pair = [logged(k, owner, data["runs"], raw) for k in decl["parents"]]
        a, b = pair
        check(
            all(
                a[f] == b[f] for f in ("seed", "data_hash", "split_hash", "split_version", "metric")
            ),
            "条件差",
        )
        params = sorted(
            k
            for k in set(a["params"]) | set(b["params"])
            if a["params"].get(k) != b["params"].get(k)
        )
        ctx = data["contexts"][owner]
        available = (
            x["policy"]["status"] == "LINKED" and not x["blocks"] and x["phase"] == "selection"
        )
        decision = dict(decl)
        if tracked and not available and decl["category"] == "A":
            decision.update(category="E", note="簡易版で同一計画の実体を確認できない")
        candidate(x, decision)
        check(decl["category"] != "A" or available or tracked, "通常版の証跡不足")
        conditions = [
            dict(
                run=v["run_id"],
                change=v["changed_one_thing"],
                model=v["model"],
                runtime=v["runtime_sec"],
                split=v["split_version"],
                data=v["data_hash"],
                seed=v["seed"],
                folds=len(v["fold_scores"]),
                controls={
                    p: w
                    for p, w in v["params"].items()
                    if re.search(
                        "epoch|steps|batch|size|learning_rate|threshold|stopping|checkpoint|round|weight|sample|iterations|features",
                        p,
                    )
                    and type(w) in (bool, int, float, str)
                },
                inputs=sorted(str(p) for p in v["inputs"]),
            )
            for v in pair
        ]
        out.append(
            dict(
                id=key,
                owner=owner,
                **decision,
                original_proposal=decl["category"],
                current_queue=x["factor"] == "single" and available,
                recommended=decision["category"] == "A",
                approved=False,
                conditions=conditions,
                param_changes=params,
                scope="ログ上の条件と明記された対照。記録のない容量・更新回数・閾値・停止規則は未確認",
                opposites=x["opposites"],
                principle=x["principle_id"],
                cards=x["cards"],
                evidence=x["references"],
                phase=x["phase"],
                selection=x["policy"],
                blocks=x["blocks"],
                audit=ctx["audit"]["constraints"],
                missing=ctx["audit"]["missing"],
                dependencies=ctx["dependencies"],
            )
        )
    return out


def run_review(data: Row, raw: Row, extra: Row, tracked: bool) -> list[Row]:
    plan = load_plan("run-decisions")
    if not tracked:
        check(
            set(plan) == {k for k, v in data["runs"].items() if v["roles"] == ["未解決"]},
            "通常版の未解決集合",
        )
    out: list[Row] = []
    for k, v in plan.items():
        owner = k.split("/")[0]
        obj = logged(k, owner, data["runs"], raw)
        source = locate(v["source"])
        check(obj["line"] == source["line"] and obj["path"] == source["path"], "別ログ")
        check(set(v["refs"]) == {m for m, x in extra.items() if k in x["parents"]}, "補遺対応漏れ")
        status = LABELS[v["role"]]
        if v["refs"]:
            status += "・対照あり"
        out.append(
            dict(
                id=k,
                owner=owner,
                source=source,
                role=v["role"],
                change=obj["changed_one_thing"],
                hypothesis=obj["hypothesis"],
                before="通常版意味未解決",
                after=status,
                reason="比較元と統制条件の根拠を追加確認"
                if v["role"] == "auxiliary"
                else "ログの変更内容・仮説に限定した役割案。採択は保留",
                comparisons=[extra[m]["id"] for m in v["refs"]],
                missing=data["runs"][k]["missing"],
            )
        )
    return out


def check_card(card: Row, decision: Row) -> None:
    s = card["state"]
    check(
        s["original"] == decision["original"] and s["index"] == decision["index"],
        "原文か一覧の変更",
    )
    check(s["candidate"] == decision["proposed"], "未審議の状態差")
    check(all(x["status"] == "exists" for x in card["links"]), "リンク切れ")


def check_export(facts: Row) -> None:
    if facts["verified"]:
        check(any(r.get("export_checks") for r in facts["references"]), "exportなし")
    for ref in facts["references"]:
        for e in ref.get("export_checks", {}).values():
            if (
                e.get("artifacts") != "MATCH"
                or e.get("log") != "LOG"
                or e.get("selection_bundle") != "MATCH"
            ):
                check(not facts["verified"], "未確認export")


def sections(file: Path) -> Row:
    fields: Row = {}
    name = ""
    for n, line in enumerate(file.read_text("utf8").splitlines(), 1):
        if line.startswith("## "):
            name = line[3:]
            fields[name] = dict(start=n, end=n, items=[])
        elif name and line.strip():
            fields[name]["end"] = n
            fields[name]["items"].append(n)
    return fields


def references(idx: Row, k: str, card: Row, owners: list[str]) -> list[Row]:
    result: list[Row] = []
    for v in card["references"]:
        check(set(v["explicit"]) <= set(owners), "旧枠または別コンペ")
        export = v.get("export_checks", {})
        linked = [
            p
            for p, x in idx["Run"].items()
            if v.get("owner") == x["owner"] and x["run"] in v["tokens"]
        ]
        reason = {
            "export_unverified": "export台帳または保存物の確認未達",
            "unparsed": "出典説明・同上など。前行の親を自動継承しない",
            "multiple": "複数対象。対照の向きは比較表で審議",
            "ambiguous": "参照先が複数。補助目的と細粒度教師を分ける",
            "unresolved_run": "構成名。保存IDは別記",
            "located": "単一表記の所在のみ",
        }[v["status"]]
        if v["status"] == "unparsed":
            line = Path(card["source"]).read_text("utf8").splitlines()[int(v["line"]) - 1]
            if "同上" in line:
                reason = "行ごとの所属候補を別表crosswalkに保存。原文解析結果は維持"
            elif k in ("K019", "K066"):
                reason = "構成比・寄与の診断または出典。独立したrun間比較としない"
            elif k in ("K061", "K008"):
                reason = "時点・分割条件の記述。run IDへの自動結合なし"
            else:
                reason = "報告書・実験ログ・外部着眼点等の参照行。単独で対照を確定しない"
        row = dict(
            card=k,
            **v,
            parents=linked,
            review=reason,
            export_level="保存物未確認" if export else "対象外",
            verified=False,
        )
        row["verified"] = bool(export) and all(
            e.get("log") == "LOG"
            and e.get("artifacts") == "MATCH"
            and e.get("selection_bundle") == "MATCH"
            for e in export.values()
        )
        if row["verified"]:
            row["export_level"] = "ログ・選定・保存物一致"
        check_export(dict(references=[row], verified=row["verified"]))
        result.append(row)
    return result


def section_excerpt(path: Path, parts: Row, label: str) -> str:
    lines = path.read_text("utf8").splitlines()
    for k, v in parts.items():
        if label in k:
            return " ".join(lines[int(n) - 1].strip() for n in v["items"])[:260]
    return "原文参照"


def review_cards(idx: Row, data: Row, rows: Row) -> tuple[Row, list[Row]]:
    decisions = load_plan("card-decisions")
    cards = idx["KnowledgeCard"]
    check(set(cards) == set(decisions) == {f"K{i:03}" for i in range(1, 114)}, "カード被覆")
    links = load_plan("associations")
    used: set[str] = set()
    for x in rows.values():
        design = x["owner"] + "/" + x["design"]
        if design in links:
            used.add(design)
        x["review_cards"] = sorted(set(x["cards"]) | set(links.get(design, [])))
        for cid in x["review_cards"]:
            check(x["owner"] in decisions[cid]["owners"], "カードと比較の所属")
        for p in x["parents"]:
            parent(p, x["owner"], data["runs"])
    check(used == set(links), "対応表の無効ID")
    report: Row = {}
    citations: list[Row] = []
    listing = Path("knowledge/README.md").read_text("utf8").splitlines()
    for k, v in decisions.items():
        card = cards[k]
        check_card(card, v)
        p = Path(card["source"])
        text = p.read_text("utf8")
        check(sha(text) == v["sha256"], "カード本文の変更")
        owners = v["owners"]
        check(set(owners) <= set(idx["Competition"]), "過去枠")
        sections_by_name = sections(p)
        evidence = references(idx, k, card, owners)
        citations.extend(evidence)
        refs = [x for x in rows.values() if k in x["review_cards"]]
        ids = [x["id"] for x in refs]
        counter = [x["id"] for x in refs if opposite(x)]
        supporting = [
            x["id"]
            for x in refs
            if x["outcome"] == "改善" and x["role"] not in ("context", "invalid")
        ]
        notes = [
            dict(
                line=n,
                number=num,
                kind="観測" if any(o.startswith(num + "-") for o in owners) else "参照のみ・非計上",
            )
            for n, line in enumerate(text.splitlines(), 1)
            for num in re.findall(r"#(\d{3})(?!\d)", line)
            if int(num) in range(1, 101)
        ]
        unresolved = [
            x["line"]
            for x in evidence
            if x["status"] in ("unparsed", "ambiguous", "unresolved_run")
        ]
        limits = {
            o: {
                f: data["contexts"][o]["audit"][f]
                for f in ("missing", "constraints", "retained_failures", "verdict")
            }
            for o in owners
        }
        report[k] = dict(
            id=k,
            title=card["title"],
            source=p.as_posix(),
            index_line=next(n for n, line in enumerate(listing, 1) if f"[{k}](" in line),
            state=card["state"],
            decision=v["proposed"],
            reason=v["note"],
            sections=sections_by_name,
            claim=section_excerpt(p, sections_by_name, "仮説"),
            conditions=section_excerpt(p, sections_by_name, "適用条件"),
            observations=section_excerpt(p, sections_by_name, "観測"),
            open_question=section_excerpt(p, sections_by_name, "未検証"),
            owners=owners,
            mentions=notes,
            **count_units(owners),
            evidence=evidence,
            limits=limits,
            unresolved_lines=unresolved,
            comparison_ids=ids,
            favorable=supporting,
            counterexamples=counter,
            not_comparable=[
                x["id"] for x in refs if not x.get("numeric", x["outcome"] != "比較不能")
            ],
            unlinked_reason="" if refs else "単一経路の分布・露出量・閾値診断。独立run対を作らない",
            sha256=v["sha256"],
        )
    for label, match in load_plan("crosswalk").items():
        cid, ln = label.split("/")
        owner = match["owner"]
        check(owner in report[cid]["owners"], "観測欄の所属")
        for pkey in match["ids"]:
            parent(pkey, owner, data["runs"])
        report[cid].setdefault("crosswalk", []).append(
            dict(
                line=int(ln),
                ids=match["ids"],
                note=match["note"],
                sources=[locate(a) for a in match["anchors"]],
            )
        )
    reconcile(report, rows)
    return report, citations


def reconcile(cards: Row, rows: Row) -> None:
    for cid, c in cards.items():
        expected = {k for k, x in rows.items() if cid in x["review_cards"]}
        check(expected == set(c["comparison_ids"]), "比較参照")
        check(set(c["counterexamples"]) == {k for k in expected if opposite(rows[k])}, "反例欠落")
    for x in rows.values():
        check(set(x["review_cards"]) <= set(cards), "カード欠落")


def opposite(x: Row) -> bool:
    return bool(
        x["outcome"] in ("悪化", "同値", "比較不能")
        or x.get("opposites")
        or (x.get("fold_delta") and min(x["fold_delta"]) < 0 < max(x["fold_delta"]))
    )


def mechanism_index(rows: Row, cards: Row) -> Row:
    result: Row = {}
    for key, x in rows.items():
        pid = x.get("principle_id")
        if not pid:
            continue
        item = result.setdefault(
            pid,
            dict(
                id=pid,
                name=pid.split("/")[-1],
                evidence=[],
                favorable=[],
                counterexamples=[],
                cards=[],
                tasks=[],
                limit="探索用の関連語。機構の同一性・独立再現を仮定しない",
            ),
        )
        item["evidence"].append(
            dict(
                comparison=key,
                definition=x["change"],
                conditions=x["limits"],
                role=x["role"],
                factor=x["factor"],
                blocks=x["blocks"],
            )
        )
        item["tasks"] = sorted(set(item["tasks"]) | {x["owner"]})
        item["cards"] = sorted(set(item["cards"]) | set(x["review_cards"]))
        if opposite(x):
            item["counterexamples"].append(key)
        if x["outcome"] == "改善" and x["role"] not in ("invalid", "context"):
            item["favorable"].append(key)
    for left, right, note in [
        ("flip-train", "flip-tta", "同じ反転でも学習時と推論時を区別"),
        ("threshold", "calibration", "意思決定境界と確率補正を区別"),
        ("recent", "multi-window", "直近の履歴と複数期間の統合を区別"),
        ("class-weight", "weighting", "クラス別重みは一般の再重み付けの下位候補"),
        ("pairwise-ranking", "rerank", "順位損失と再順位付けの段階を区別"),
    ]:
        for a, b in ((left, right), (right, left)):
            result["candidate/" + a].setdefault("related", {})["candidate/" + b] = note
    for value in result.values():
        value["claims"] = [Path(cards[k]["source"]).stem[5:] for k in value["cards"]]
    return result


def graph(report: Row) -> str:
    lines = [
        "# 原理と観測の関係",
        "",
        "矢印は関連する原理を示す。効果や再現性の同一性は未確認。カード番号は principles.csv の主張、T は mechanisms.csv の検索語に対応。",
        "",
        "```mermaid",
        "graph LR",
    ]
    for i, (tag, v) in enumerate(sorted(report["mechanisms"].items())):
        lines.append(f'T{i}["{tag}"]')
        lines.extend(f"T{i} --> {k}" for k in v["cards"])
    positions = {tag: i for i, tag in enumerate(sorted(report["mechanisms"]))}
    for tag, i in positions.items():
        for peer in report["mechanisms"][tag].get("related", {}):
            if peer > tag:
                lines.append(f"T{i} -.- T{positions[peer]}")
    for k, c in report["cards"].items():
        lines.append(f'{k}["{k} {Path(c["source"]).stem[5:]}"]')
    lines.extend(
        [
            "K004 -.検証ラベルの流入.-> K113",
            "K008 -.情報境界.-> K113",
            "K009 -.目的変数の尺度.-> K113",
            "K063 -.境界と閾値は別要因.-> K079",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def summarize(rows: Row, cards: Row) -> tuple[Row, list[Row]]:
    concepts: Row = {}
    edges: list[Row] = []
    for card, c in cards.items():
        pid = "claim/" + Path(c["source"]).stem[5:]
        check(pid not in concepts, "原理重複")
        ids = c["comparison_ids"]
        related = sorted(
            {other for ref in ids for other in rows[ref]["review_cards"] if other != card}
        )
        labels = sorted(
            {rows[ref].get("principle_id") for ref in ids if rows[ref].get("principle_id")}
        )
        concepts[pid] = dict(
            id=pid,
            name=c["title"],
            definition=c["claim"],
            tasks=c["owners"],
            conditions=c["conditions"],
            cards=[card, *related],
            tags=labels,
            comparisons=ids,
            favorable=c["favorable"],
            counterexamples=c["counterexamples"],
            limitations=[c["reason"], c["open_question"]],
        )
        for ref in ids:
            row = rows[ref]
            edges.append(
                dict(
                    principle=pid,
                    card=card,
                    owner=row["owner"],
                    comparison=ref,
                    design=row["design"],
                    tag=row.get("principle_id"),
                    outcome=row["outcome"],
                )
            )
    return concepts, edges


def reference_review(data: Row) -> list[Row]:
    anchors: set[tuple[str, int]] = set()
    rows: list[Row] = []
    for item in data["comparisons"].values():
        refs: list[Row] = [item.get("citation") or {}, *item.get("references", [])]
        for ref in refs:
            for n in ref.get("lines", list[int]()):
                anchors.add((ref["path"], n))
    for v in load_plan("supplements").values():
        anchors.add((v["basis"][0], v["basis"][1]))
    for ctx in data["contexts"].values():
        for hit in ctx["review_index"]["hits"]:
            ref = hit["citation"]
            used = (ref["path"], ref["lines"][0]) in anchors
            rows.append(
                dict(
                    owner=hit["owner"],
                    citation=ref,
                    tags=hit["tags"],
                    references=hit["references"],
                    scope="出典の始点に対応" if used else "検索のみ・精読未確定",
                )
            )
    return rows


def approvals(rows: Row, tracked: bool) -> list[Row]:
    out: list[Row] = []
    for key, d in load_plan("candidate-policy").items():
        x = rows[key]
        prior = d["group"] == "prior"
        check(
            x["factor"] == "single"
            and x["role"] == "main"
            and x["numeric"]
            and x["series"] == d["scope"],
            "候補条件",
        )
        check(prior == x["purposes"]["single_effect_candidate"], "旧候補の変更")
        linked = prior or (x["policy"]["status"] == "LINKED" and x["phase"] == "selection")
        verified = bool(linked and not x["blocks"])
        accepted = d["group"] != "hold"
        check(not accepted or verified or tracked, "通常版の再確認失敗")
        out.append(
            dict(
                id=key,
                group=d["group"],
                reason=d["reason"],
                scope=d["scope"],
                sources=[locate(a) for a in d["sources"]],
                approved=accepted,
                verified=verified,
                eligible=accepted and verified,
                parents=x["parents"],
                outcome=x["outcome"],
                constraints=x["limits"],
                blocks=x["blocks"],
            )
        )
    return out


def annotate(rows: Row, cards: Row, edges: list[Row]) -> list[Row]:
    rules = load_plan("claims")
    observed = load_plan("observations")
    used: set[str] = set()
    coverage: list[Row] = []
    for e in edges:
        x = rows[e["comparison"]]
        key = "/".join([e["card"], e["owner"], e["design"]])
        label = key + "/" + x["series"]
        if label not in rules:
            label = key + "/*"
        c = cards[e["card"]]
        status = "unreviewed"
        reason = "設計との関連のみ。個別の主張は未審議"
        src = dict(path=c["source"], sections=c["sections"])
        if x["outcome"] == "比較不能":
            status = "incomparable"
            reason = x["reason"]
        elif label in rules and x["role"] not in (
            "window",
            "retry",
            "selection_seed",
            "sensitivity",
        ):
            used.add(label)
            rule = rules[label]
            status = rule["relation"]
            reason = rule["reason"]
            src = locate(rule["source"])
            check(src["path"] == c["source"], "別カード")
        e.update(relation=status, reason=reason, source=src)
        coverage.append(
            dict(
                card=e["card"],
                owner=e["owner"],
                unit=e["comparison"],
                status="背景情報"
                if status == "context"
                else "未審議"
                if status == "unreviewed"
                else "診断のみ"
                if x["role"] == "diagnostic"
                else "対応比較あり",
                relation=status,
                reason=reason,
                sources=[src],
            )
        )
    check(used == set(rules), "根拠対応欠落")
    for key, d in observed.items():
        k, o, _ = key.split("/")
        check(o in cards[k]["owners"], "別枠")
        coverage.append(
            dict(
                card=k,
                owner=o,
                unit=key,
                status="診断のみ",
                relation=d["relation"],
                reason=d["reason"],
                sources=[locate(a) for a in d["sources"]],
            )
        )
    for k, c in cards.items():
        found = [x for x in coverage if x["card"] == k]
        c["support"] = [x["unit"] for x in found if x["relation"] == "support"]
        c["semantic_counters"] = [x["unit"] for x in found if x["relation"] == "counterexample"]
        for owner in c["owners"]:
            if any(x["owner"] == owner for x in found):
                continue
            status = (
                "独立比較不要"
                if k in ("K048", "K070", "K108")
                else "背景情報"
                if k in ("K008", "K061", "K004")
                else "証跡不足"
                if c["limits"][owner]["missing"]
                else "未審議"
            )
            coverage.append(
                dict(
                    card=k,
                    owner=owner,
                    unit=k + "/" + owner + "/claim",
                    status=status,
                    relation="unreviewed",
                    reason=c["reason"] + " 対照IDへの対応なし。",
                    sources=[
                        dict(
                            path=c["source"],
                            lines=[m["line"] for m in c["mentions"] if m["number"] == owner[:3]],
                            sections=c["sections"],
                        )
                    ],
                )
            )
    return coverage


def evaluate(idx: Row, tracked: bool) -> Row:
    data = build_all(idx)
    enrich(idx, data)
    rows = data["comparisons"]
    check_base(rows)
    raw = logs(idx)
    extra = {k: supplement(k, x, data["runs"], raw) for k, x in load_plan("supplements").items()}
    pending = run_review(data, raw, extra, tracked)
    proposals_review = proposals(data, raw, tracked)
    for k, x in load_plan("card-pairs").items():
        check(k not in extra, "補遺重複")
        extra[k] = supplement(k, x, data["runs"], raw)
    hits = reference_review(data)
    for v in extra.values():
        check(v["id"] not in rows, "比較重複")
        rows[v["id"]] = v
    cards, citations = review_cards(idx, data, rows)
    for proposal in proposals_review:
        proposal["review_cards"] = rows[proposal["id"]]["review_cards"]
    principles, edges = summarize(rows, cards)
    coverage = annotate(rows, cards, edges)
    decisions = approvals(rows, tracked)
    principals = {e["comparison"] for e in edges}
    unbound = [k for k in rows if k not in principals]
    check(len(data["coverage"]) == 100 and len(data["runs"]) == 919, "台帳被覆")
    return dict(
        coverage=coverage,
        decisions=decisions,
        cards=cards,
        references=citations,
        rows=rows,
        mechanisms=mechanism_index(rows, cards),
        principles=principles,
        edges=edges,
        unbound=unbound,
        proposals=proposals_review,
        run_review=pending,
        hits=hits,
        run_index={
            k: dict(
                owner=v["owner"],
                run=v["run"],
                attempt=v["attempt"],
                series=v["series"],
                roles=v["roles"],
                comparisons=v["comparisons"]
                + [x["id"] for x in extra.values() if k in x["parents"]],
            )
            for k, v in data["runs"].items()
        },
        summary=dict(
            tracked=tracked,
            owners=len(data["coverage"]),
            runs=Counter(x["series"] for x in data["runs"].values()),
            supplements=len(extra),
            approved=sum(x["approved"] for x in decisions),
            verified_approved=sum(x["eligible"] for x in decisions),
            relations=Counter(x["relation"] for x in edges),
            card_owner_pairs=len({(x["card"], x["owner"]) for x in coverage}),
            cards=len(cards),
            roles=Counter(x["role"] for x in pending),
            queue=Counter(x["category"] for x in proposals_review if x["current_queue"]),
            proposals=Counter(x["category"] for x in proposals_review),
            scope=Counter(x["scope"] for x in hits),
            variants=sum(x["state"]["variant"] for x in cards.values()),
            unbound=len(unbound),
            unlinked=[k for k, v in cards.items() if not v["comparison_ids"]],
        ),
        inputs=dict(
            index=canonical_sha256(idx),
            files={
                p.name: digest(p) for p in sorted(ROOT.iterdir()) if p.suffix in (".py", ".json")
            },
            plans=PINS,
            baseline=BASE,
        ),
    )


def write(report: Row, out: Path) -> None:
    out.mkdir(exist_ok=False)
    cards = list(report["cards"].values())
    (out / "graph.md").write_text(graph(report), "utf8", newline="\n")
    for name in ("cards", "principles", "mechanisms", "rows", "run_index"):
        write_csv(out / (name + ".csv"), [dict(v, key=k) for k, v in report[name].items()])
    for name in ("coverage", "decisions", "references", "edges", "run_review", "proposals", "hits"):
        write_csv(out / (name + ".csv"), report[name])
    write_csv(
        out / "unclassified.csv",
        [
            dict(
                id=k, role=report["rows"][k]["role"], reason="関連原理を確定できない外部経路・診断"
            )
            for k in report["unbound"]
            if not report["rows"][k].get("principle_id")
        ],
    )
    write_csv(out / "variants.csv", [v for v in cards if v["state"]["variant"]])
    write_csv(
        out / "additions.csv", [v for k, v in report["rows"].items() if k.startswith("supplement/")]
    )
    write_csv(
        out / "exceptions.csv",
        [
            v
            for v in report["rows"].values()
            if v["outcome"] != "改善" or v.get("opposites") or v.get("blocks")
        ],
    )
    for name, obj in (("review", report), ("summary", report["summary"])):
        (out / (name + ".json")).write_text(
            json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
            "utf8",
            newline="\n",
        )
    (out / "complete.json").write_text(
        json.dumps({p.name: digest(p) for p in sorted(out.iterdir())}, indent=2),
        "utf8",
        newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tracked-only", action="store_true")
    args = parser.parse_args()
    write(evaluate(integrate(not args.tracked_only)["index"], args.tracked_only), args.out)
