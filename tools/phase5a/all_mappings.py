"""全件の比較対応案。確定済みの監査結果と人手審議を分離する。"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import cast

from kumite.contracts import canonical_sha256
from tools.phase5a import endpoints
from tools.phase5a.build import Row, check, digest, read
from tools.phase5a.compare import PLAN, assemble, write_csv
from tools.phase5a.proof import cite
from tools.phase5a.readers import integrate, uid

ROOT = Path(__file__).parent
PINS = [
    "5c4ef73f27eaa2b3148da4fc5a9aeebc0dc8c6019bf4baa0ff1ffbfb5d45f460",
    "e625881a75eb4b7ef31a7feaedf90481e23a60d4d2c4d6245239e31ea21c80ce",
    "a48bfbb3c16550639269882c2f63229ba0ddcd777ad413e9ed14c9f92fad7536",
]


def declarations(idx: Row, limit: int) -> Row:
    old = read(PLAN)
    owners = set(idx["Competition"])
    check(
        len(owners) == 100 and {k[:3] for k in owners} == {f"{i:03}" for i in range(1, 101)},
        "現行枠",
    )
    out: Row = {}
    for n, h in enumerate(PINS[:limit], 1):
        data = read(ROOT / f"batch{n}.json")
        check(canonical_sha256(data) == h, "バッチの被覆")
        for k, designs in data.items():
            check(k in owners - old.keys() - out.keys() and designs, "旧枠・重複・空")
            check(len({v["id"] for v in designs}) == len(designs), "重複設計")
            out[k] = dict(batch=n, designs=designs)
    if limit == 3:
        check(set(out) == owners - old.keys(), "欠落")
    return out


def declaration(idx: Row, owner: str, item: Row) -> Row:
    a, b = item["baseline"], item["candidate"]
    r, t = [idx["Run"][uid(owner, "legacy", attempt, rid)] for rid, attempt in (a, b)]
    check(item["review"] == "pending" and r["split"] == item["population"], "対応状態")
    invalid = item["factor"] == "invalid"
    records = [
        x
        for x in idx["Selection"].values()
        if x["owner"] == owner
        and (
            b[0] in (x.get("candidates") or [])
            or (item.get("relation") == "stage" and a[0] in (x.get("candidates") or []))
        )
    ]
    policy = endpoints.selection(records, a[0], b[0], item)
    phase = item["phase"]
    if phase == "unknown" and policy["status"] in ("LINKED", "STAGE"):
        phase = "selection" if policy["status"] == "LINKED" else "staged"
    audit = idx["AuditVerdict"][owner]
    blocks = [x["status"] for x in records if x["status"] in ("FAIL", "UNVERIFIED")]
    if item.get("block"):
        blocks.append(item["block"])
    if audit["legacy"]:
        blocks.append("旧形式参照未確認")
    if item.get("seed_rule"):
        file, n, quote = item["seed_rule"]
        path = Path("competitions") / owner / file
        check(quote in path.read_text("utf8").splitlines()[n - 1], "選定条件")
        policy.update(rule=quote, source=cite(path.as_posix(), "seed", n), sha256=digest(path))
    policy["seed_use"] = item.get("seed_use", "未確認")
    if item["basis"] == "recorded":
        blocks.append("集約の意味未確認")
    return dict(
        design=item["id"],
        principle=item["principle"],
        cards=item["cards"],
        pairs=[dict(baseline=a, candidate=b, seed=item["seed"])],
        factor=item["factor"],
        change=item["change"],
        other=item["other"],
        lines=item["lines"],
        metric=item["metric"],
        maximize=item["maximize"],
        population=item["population"],
        period=item["period"],
        selection=item["basis"],
        limits=audit["constraints"] + " " + item.get("constraint", ""),
        review=item["review"],
        phase="excluded" if invalid else phase,
        role="invalid" if invalid else "diagnostic" if item["factor"] == "diagnostic" else "main",
        different_split=t["split"],
        policy=policy,
        block="・".join(blocks),
        family=item.get("family", owner),
    )


def build_all(idx: Row, limit: int = 3) -> Row:
    extra = declarations(idx, limit)
    extensions = {
        k: dict(
            run_notes=dict[str, str](),
            exports=dict[str, Row](),
            designs=[declaration(idx, k, x) for x in v["designs"]],
        )
        for k, v in extra.items()
    }
    result = assemble(idx, read(PLAN), additional=extensions)
    rows = result["comparisons"]
    check(sum(x["purposes"]["single_effect_candidate"] for x in rows.values()) == 4, "候補増減")
    check(
        all(
            not x["purposes"]["single_effect_candidate"] and x["mapping"]["status"] == "pending"
            for x in rows.values()
            if x["owner"] in extra
        ),
        "新規昇格",
    )
    if limit == 3:
        check(set(result["runs"]) == set(idx["Run"]), "run被覆")
        check(
            Counter(x["series"] for x in result["runs"].values()) == {"legacy": 916, "phase4e": 3},
            "系列",
        )
    check(all(v["reason"] or v["comparisons"] for v in result["runs"].values()), "未記録")
    return result


TRACK = ROOT / "followups.json"
CUE = re.compile(
    "反転|逆転|失敗|逆向|不一致|改善しな|劣化|悪化|下回|低下|同値|同点|採用しな|採用せず|無効|未確認|選定外|楽観|未達|限界|失われ|過大|改善なし"
)
RULE = re.compile("採用|選定|許容差|同点幅|同点なら|事前規則")
PUBLIC = re.compile("Private|Public|隔離|提出失敗|採点不能|外部評価")


def scan(idx: Row, owner: str, context: Row) -> Row:
    """本文を丸ごと複製せず、再確認できる相対位置を残す。"""
    paths: dict[str, str] = {}
    hits: list[Row] = []

    def collect(path: Path, kind: str) -> None:
        key = path.as_posix()
        paths[key] = digest(path)
        for n, line in enumerate(path.read_text("utf8").splitlines(), 1):
            text = line
            if kind == "run":
                r = json.loads(line)
                text = " ".join(
                    str(r.get(k) or "")
                    for k in ("conclusion", "next_experiment", "hypothesis", "changed_one_thing")
                )
            if kind == "card" and "#" + owner[:3] not in line:
                continue
            tags = [
                tag
                for pattern, tag in ((CUE, "要確認"), (RULE, "選定"), (PUBLIC, "外部"))
                if pattern.search(text)
            ]
            if tags:
                hits.append(
                    dict(
                        owner=owner,
                        tags=tags,
                        citation=cite(key, kind, n),
                        references=sorted(
                            set(re.findall(r"\b(?:[BEPFSR]\d\d[A-Z]?(?:-[a-zA-Z0-9]+)*)\b", text))
                        ),
                        review="原文候補・未解釈",
                    )
                )

    root = Path("competitions") / owner
    for file, kind in (
        ("README.md", "readme"),
        ("report.md", "report"),
        ("experiments.jsonl", "run"),
    ):
        collect(root / file, kind)
    for card in idx["KnowledgeCard"].values():
        p = Path(card["source"])
        if "#" + owner[:3] in p.read_text("utf8"):
            collect(p, "card")
    analyses: Row = {}
    for rec in context["analysis"].values():
        p = Path(rec["source"])
        doc = read(p)
        paths[p.as_posix()] = digest(p)
        values = doc.get("results")
        analyses[p.as_posix()] = dict(
            status=rec["status"],
            keys=sorted(cast(Row, values)) if isinstance(values, dict) else [],
            runs=rec["runs"],
        )
    return dict(hits=hits, hashes=paths, analyses=analyses)


def followups(idx: Row, owners: dict[int, str]) -> list[Row]:
    out: list[Row] = []
    for num, a, b, start, end, principle, comment, method in read(TRACK):
        owner = owners[num]
        path = Path("competitions") / owner / "report.md"
        check(1 <= start <= end <= len(path.read_text("utf8").splitlines()), "補遺位置")
        pair = [
            next(
                k
                for k, r in idx["Run"].items()
                if r["owner"] == owner and r["run"] == rid and r["series"] == "legacy"
            )
            for rid in (a, b)
        ]
        data: Row = dict(
            owner=owner,
            parents=pair,
            principle=principle,
            comment=comment,
            citation=cite(path.as_posix(), "report", start, end=end),
            review="pending",
            role="supplement",
            single_effect_candidate=False,
        )
        if method in ("pooled", "mean_fold"):
            from statistics import fmean

            from tools.phase5a.compare import validate_pair

            validate_pair(owner, pair, idx["Run"])
            obs: list[Row] = []
            for p in pair:
                by_target = {
                    e["target"]: e
                    for e in idx["Evaluation"].values()
                    if e["parent"] == p and e["point"] == "recorded" and e["series"] == "cv"
                }
                folds = [by_target[f"fold-{j}"]["value"] for j in range(idx["Run"][p]["folds"])]
                obs.append(
                    dict(
                        by_target["pooled"],
                        fold_values=folds,
                        aggregate=fmean(folds)
                        if method == "mean_fold"
                        else by_target["pooled"]["value"],
                    )
                )
            check(all(obs[0][k] == obs[1][k] for k in ("metric", "maximize")), "補遺指標")
            from tools.phase5a.build import delta

            effect = delta(
                *(
                    dict(
                        e,
                        competition=owner,
                        seed=idx["Run"][p]["seed"],
                        value=e["aggregate"],
                        target=method,
                    )
                    for p, e in zip(pair, obs, strict=True)
                )
            )
            data.update(observations=obs, method=method, **effect)
        else:
            data["reason"] = method
        out.append(data)
    return out


def enrich(idx: Row, result: Row) -> None:
    mapping = declarations(idx, 3)
    owners = {int(k[:3]): k for k in idx["Competition"]}
    endpoints.bind(idx, result, set(mapping))
    anchors = read(ROOT / "anchors.json")
    seen: set[str] = set()
    result["followups"] = followups(idx, owners)
    series = read(ROOT / "series.json")
    seeds: list[Row] = []
    statuses: Row = {}
    by_owner: dict[str, list[Row]] = {k: [] for k in owners.values()}
    for x in result["comparisons"].values():
        owner = x["owner"]
        if owner in mapping:
            path_key = owner + "/" + x["design"]
            if path_key in anchors:
                seen.add(path_key)
                proof = anchors[path_key]
                x["references"] = [endpoints.anchored(owner, a)[0] for a in proof["refs"]]
                x["former_proposal"] = proof["proposal"]
                x["previous_design"] = proof["before"]
            x["seed_use"] = x["policy"]["seed_use"]
            if x["seed_use"] == "selection" and x["role"] == "diagnostic":
                x["role"] = "selection_seed"
        by_owner[owner].append(x)
    for owner, c in result["contexts"].items():
        rows = by_owner[owner]
        c["review_index"] = scan(idx, owner, c)
        positions: dict[str, int] = {}
        p = Path("competitions") / owner / "experiments.jsonl"
        for n, line in enumerate(p.read_text("utf8").splitlines(), 1):
            positions[json.loads(line)["run_id"]] = n
        uses = [r for r in result["runs"].values() if r["owner"] == owner]
        notes: Row = {}
        report = p.with_name("report.md")
        for n, term, attempt, note, names in series["attempts"].get(owner[:3], []):
            check(term in report.read_text("utf8").splitlines()[n - 1], "試行根拠")
            for name in names.split():
                check(name not in notes and name in positions, "試行対象")
                notes[name] = dict(
                    attempt=attempt, note=note, source=cite(report.as_posix(), "report", n)
                )
        for r in uses:
            r["attempt_evidence"] = notes.get(r["run"])
            if r["attempt_evidence"] and r["roles"] == ["未解決"]:
                r["roles"] = [notes[r["run"]]["note"]]
            if r["series"] == "legacy":
                r["log_line"] = positions[r["run"]]
            if owner in mapping and r["comparisons"]:
                r["roles"] = sorted(
                    ({result["comparisons"][k]["role"] for k in r["comparisons"]})
                    | {v for v in r["roles"] if not v.isascii()}
                )
        for x in rows:
            x["log_lines"] = [
                positions[r["run"]] if r["series"] == "legacy" else None for r in x["pairs"]
            ]
            principle = (
                x["principle"] if owner in mapping else series["principles"][owner[:3]][x["design"]]
            )
            x["attempt_evidence"] = [notes.get(v["run"]) for v in x["pairs"]]
            x["principle_id"] = "candidate/" + principle
            if x["principle"] == "unknown":
                x["principle_id"] = None
            x["review_scope"] = "追加" if owner in mapping else "既存19件"
            check(all(r["owner"] == owner for r in x["pairs"]), "所属")
        for designs in series["seeds"].get(owner[:3], []):
            group = [v for v in rows if v["design"] in designs and v["aggregation"] != "fold"]
            check(
                len(group) == len(designs) == len({v["seed"] for v in group})
                and {v["design"] for v in group} == set(designs),
                "seed欠落",
            )
            for key in ("metric", "aggregation", "maximize"):
                check(len({v[key] for v in group}) == 1, "seed条件")
            outcomes = {str(v["seed"]): v["outcome"] for v in group}
            seeds.append(
                dict(
                    owner=owner,
                    ids=[v["id"] for v in group],
                    outcomes=outcomes,
                    reversal={"改善", "悪化"} <= set(outcomes.values()),
                )
            )
        audit = c["audit"]
        count = sum(v["numeric"] and v["aggregation"] != "fold" for v in rows)
        reasons = sorted({t for v in rows for t in v["blocks"]})
        status = (
            "比較不能"
            if not count
            else "記述のみ"
            if audit["missing"] or all(v["blocks"] for v in rows)
            else "比較可能"
        )
        statuses[owner] = dict(
            owner=owner,
            batch=mapping.get(owner, {}).get("batch", 0),
            status=status,
            designs=len({x["design"] for x in rows}),
            rows=len(rows),
            runs=len(uses),
            unresolved=sum(v["roles"] == ["未解決"] for v in uses),
            basis=sorted({v["selection_basis"] for v in rows if v["selection_basis"]}),
            reason=reasons,
            verdict=audit["verdict"],
            constraints=audit["constraints"],
            missing=audit["missing"],
            final_cv=audit["external"]["cv"],
            external=audit["external"],
            review="意味審議と公式確認を分離",
        )
    check(seen == set(anchors), "出典の対応")
    result["coverage"] = statuses
    result["seeds"] = seeds


def output(idx: Row, out: Path, tracked: bool) -> None:
    result = build_all(idx)
    enrich(idx, result)
    out.mkdir(exist_ok=False)
    rows = list(result["comparisons"].values())

    def csv(name: str, items: list[Row]) -> None:
        write_csv(out / (name + ".csv"), items)

    csv(
        "attempts",
        [
            dict(owner=v["owner"], run=v["run"], **v["attempt_evidence"])
            for v in result["runs"].values()
            if v["attempt_evidence"]
        ],
    )
    csv("seeds", result["seeds"])
    csv("external-review", result["external_review"])
    csv("proposal-review", [v for v in rows if v.get("former_proposal") and v["role"] == "main"])
    csv("coverage", list(result["coverage"].values()))
    csv("comparisons", rows)
    csv("runs", [dict(key=k, **v) for k, v in result["runs"].items()])
    csv(
        "principles",
        [
            dict(
                owner=x["owner"],
                principle=x["principle_id"],
                design=x["design"],
                card=card,
                id=x["id"],
                source=x["citation"],
                card_file=idx["KnowledgeCard"][card]["source"] if card else None,
            )
            for x in rows
            for card in x["cards"] or [None]
        ],
    )
    csv("followups", result["followups"])
    csv(
        "exceptions",
        [
            x
            for x in rows
            if x["outcome"] != "改善" or x["opposites"] or x["blocks"] or x["factor"] != "single"
        ],
    )
    csv("unresolved", [dict(key=k, **v) for k, v in result["runs"].items() if not v["comparisons"]])
    csv(
        "source-review", [x for v in result["contexts"].values() for x in v["review_index"]["hits"]]
    )
    csv(
        "events",
        [dict(key=k, **v) for c in result["contexts"].values() for k, v in c["events"].items()],
    )
    csv(
        "proposals",
        [
            dict(
                id=x["id"],
                owner=x["owner"],
                change=x["change"],
                basis=x["citation"],
                decision="未承認・人手で統制条件を確認",
            )
            for x in rows
            if x["review_scope"] == "追加"
            and x["numeric"]
            and x["role"] == "main"
            and x["factor"] == "single"
            and not x["blocks"]
            and x["policy"]["status"] == "LINKED"
            and x["phase"] == "selection"
        ],
    )
    result["inputs"] = dict(
        index=canonical_sha256(idx),
        tracked=tracked,
        pins=PINS,
        files={p.name: digest(p) for p in sorted(ROOT.iterdir()) if p.suffix in (".py", ".json")},
    )
    result["roles"] = Counter(x["role"] for x in rows)
    (out / "review.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
        "utf8",
        newline="\n",
    )
    (out / "complete.json").write_text(
        json.dumps({p.name: digest(p) for p in sorted(out.iterdir())}, indent=2), "utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tracked-only", action="store_true")
    args = parser.parse_args()
    output(integrate(not args.tracked_only)["index"], args.out, args.tracked_only)
