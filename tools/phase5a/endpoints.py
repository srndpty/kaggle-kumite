"""選定両端と外部観測を原資料に照合する。"""

import hashlib
import json
import re
from pathlib import Path
from statistics import fmean
from typing import Any

from kumite.contracts import canonical_sha256
from tools.phase5a.build import Row, check, delta, digest, read
from tools.phase5a.compare import KEYS, SIDES
from tools.phase5a.proof import cite
from tools.phase5a.readers import uid

ROOT = Path(__file__).parent


def anchored(owner: str, ref: list[Any]) -> tuple[Row, str]:
    name, n, h = ref
    p = Path("competitions") / owner / name
    line = p.read_text("utf8").splitlines()[n - 1]
    check(
        line.strip() and hashlib.sha256(line.encode()).hexdigest() == h,
        "出典変更 " + str(p) + str(n),
    )
    return dict(
        cite(
            p.as_posix(),
            "run"
            if name.endswith("jsonl")
            else "receipt"
            if name.endswith(".json")
            else "document",
            n,
        ),
        sha256=h,
    ), line


def selection(records: list[Row], a: str, b: str, item: Row) -> Row:
    linked = [v for v in records if v["status"] == "LINKED" and v.get("basis")]
    left = [v for v in linked if a in v["candidates"]]
    right = [v for v in linked if b in v["candidates"]]
    both = [v for v in left if b in v["candidates"]]
    stage = bool(item.get("relation") == "stage" and any(x["winner"] == a for x in left) and right)
    same = bool(both)
    used = both or (left + right if stage else [])
    for v in used:
        check(v["basis"] == item["basis"], "選定集約")
    relation = (
        ("rerun" if item.get("relation") == "rerun" else "same_plan")
        if same
        else "stage"
        if stage
        else "posthoc"
        if item["phase"] in ("after", "after_external")
        else "unconfirmed"
    )
    return dict(
        status="LINKED" if same else "STAGE" if stage else "UNVERIFIED",
        relation=relation,
        registered=[bool(left), bool(right)],
        aggregation="LINKED" if used else "UNVERIFIED",
        intent="pending",
        adoption="UNVERIFIED",
        reason={
            "rerun": "再計測した両端が同一計画",
            "same_plan": "同一計画の両端と集約を照合",
            "stage": "前段勝者と後段候補。段階の採否規則は別審議",
            "posthoc": "事後診断",
            "unconfirmed": "両端の選定記録未確認",
        }[relation],
        evidence=[
            {
                k: v.get(k)
                for k in ("source", "status", "basis", "tolerance", "winner", "candidates")
            }
            for v in records
        ],
    )


def decimals(text: str) -> list[float]:
    return [float(s) for s in re.findall(r"(?<![\d.])\d+\.\d+", text)]


def bind(idx: Row, result: Row, owners: set[str]) -> None:
    routes = read(ROOT / "external.json")
    check(
        set(routes) == owners
        and canonical_sha256(routes)
        == "26c5cb1658a647588b7c747798d2c8ca1d91010b06520f832b4e85534dbc4663",
        "外部対応",
    )
    coverage: list[Row] = []
    for owner, route in routes.items():
        ctx = result["contexts"][owner]
        audit = ctx["audit"]
        events = ctx["event_links"]
        evidence = route["note"] or (
            "外部の構成差。CVと同一条件とは限らない"
            if route["pairs"]
            else "ダミー・エラー等を除き、提出両端の対応根拠を確定できず"
        )
        source = Path("competitions") / owner / "report.md"
        review = dict(
            owner=owner,
            status=route["status"],
            note=evidence,
            route=audit["external"]["route"],
            scored=[k for k, v in events.items() if v["scored"]],
            source=source.as_posix(),
            sha256=digest(source),
            comparisons=[],
        )
        coverage.append(review)
        for spec in route["pairs"]:
            refs, texts = zip(*(anchored(owner, a) for a in spec["anchors"]), strict=True)
            for side, columns in spec["columns"].items():
                values: list[float] = [
                    decimals(str(t))[int(n)] for t, n in zip(texts, columns, strict=True)
                ]
                add(idx, result, review, spec["runs"], side, values, list(refs))
        if "balance" in route:
            refs2, lines = zip(*(anchored(owner, a) for a in route["balance"]), strict=True)
            p = source.parent / "analysis/p6-balance-r4.json"
            data = read(p)["results"]["P04"]["uniform"]
            means = [fmean(v[key] for v in data["repeats"]) for key in ("before", "after")]
            check(
                abs(means[1] - means[0] - data["mean_diff"]) < 1e-12
                and round(data["mean_diff"], 5) == -decimals(lines[2])[0],
                "均等化",
            )
            citations = [
                *refs2,
                dict(
                    path=p.as_posix(),
                    pointer="/results/P04/uniform",
                    kind="analysis",
                    sha256=digest(p),
                ),
            ]
            for side, values in (
                ("subgroup", means),
                ("private", [decimals(t)[1] for t in lines[:2]]),
            ):
                add(idx, result, review, ["P04"], side, values, citations)
    result["external_review"] = coverage


def add(
    idx: Row,
    result: Row,
    review: Row,
    rids: list[str],
    side: str,
    values: list[float],
    refs: list[Row],
) -> None:
    owner = review["owner"]
    ctx = result["contexts"][owner]
    audit = ctx["audit"]
    keys = [uid(owner, "legacy", None, rid) for rid in rids]
    runs = [idx["Run"][p] for p in keys]
    balance = len(keys) == 1
    check(len(set(keys)) == len(keys) and all(v["owner"] == owner for v in runs), "外部所属")
    file = Path("competitions") / owner / "experiments.jsonl"
    log = {v["run_id"]: v for v in map(json.loads, file.read_text("utf8").splitlines())}
    metric = log[rids[0]]["metric"]
    maximize = log[rids[0]]["greater_is_better"]
    for rid, value in zip(rids, values, strict=not balance):
        check(
            log[rid]["metric"] == metric and log[rid]["greater_is_better"] == maximize, "提出指標"
        )
        ext = audit["external"]
        if side in ("public", "private") and ext["cv"] == rid:
            check(value == ext[side], "公式値 " + owner)
        if ext["late"] == side and log[rid]["late_score"] is not None:
            check(value == log[rid]["late_score"], "提出値 " + owner)
    design = "balance" if balance else "external-" + "--".join(rids)
    key = uid(owner, design, side)
    check(key not in result["comparisons"], "外部重複")
    target = "uniform" if side == "subgroup" else side
    args = dict(
        competition=owner, metric=metric, series=side, target=target, maximize=maximize, seed=None
    )
    effect = delta(*(dict(args, value=v) for v in values))
    related = [
        v
        for v in result["comparisons"].values()
        if v["owner"] == owner
        and v["parents"] == keys
        and v["series"] == "cv"
        and v["aggregation"] != "fold"
    ]
    note = "件数均等化。誤実装の初版を除きr4使用。F00の選定外診断" if balance else review["note"]
    blocks = [note, "両端のexport同一性・採用条件は未承認"]
    if audit["missing"]:
        blocks.append("保存物不足")
    if ctx["receipt"] == "FAIL":
        blocks.append("提出証跡不一致")
    purpose = dict.fromkeys(
        ["single_effect_candidate", "diagnostic", "transfer_pair", "descriptive_main"], False
    )
    item: Row = dict(
        id=key,
        owner=owner,
        competition=owner,
        slug=owner[4:],
        family=owner,
        design=design,
        principle="balance" if balance else "unknown",
        cards=["K104"] if balance else sorted({c for row in related for c in row["cards"]}),
        role="diagnostic" if side == "subgroup" else "external",
        phase="after_external",
        series=side,
        target=target,
        metric=metric,
        scale=metric,
        selection_metric=None,
        selection_basis=None,
        selection_point=audit["external"]["cv"],
        direction="max" if maximize else "min",
        maximize=maximize,
        values=values,
        seed=None,
        period=None,
        aggregation="repeat_mean" if side == "subgroup" else "official",
        precision="analysis" if side == "subgroup" else "display",
        parents=keys,
        pairs=[dict(key=p, **{k: idx["Run"][p][k] for k in KEYS}) for p in keys],
        side_order=SIDES,
        baseline="F00" if balance and side == "private" else rids[0],
        candidate="件数均等化" if balance else rids[-1],
        change="件数均等化" if balance else "提出構成間の記述差",
        other=note,
        limits=note,
        blocks=blocks,
        audit_constraints=audit["constraints"],
        factor="diagnostic" if balance else "unknown",
        policy=dict(status="UNVERIFIED", seed_use="未確認"),
        mapping=dict(status="pending", basis=refs),
        populations=[target, target],
        numeric=True,
        source=refs[0]["path"],
        citation=refs[0],
        references=refs,
        uncertainty="記述比較のみ",
        reason=note,
        cv_links=[x["id"] for x in related],
        purposes=purpose,
        usage=dict.fromkeys(purpose, note),
        single_effect_exclusions=blocks,
        opposites=[],
        **effect,
    )
    for row in related + [
        v for v in result["comparisons"].values() if v["owner"] == owner and v["design"] == design
    ]:
        if {row["outcome"], item["outcome"]} == {"改善", "悪化"}:
            row["opposites"].append(key)
            item["opposites"].append(row["id"])
    result["comparisons"][key] = item
    review["comparisons"].append(key)
    for p in keys:
        run = result["runs"][p]
        run["comparisons"].append(key)
        if run["roles"] == ["未解決"]:
            run["roles"] = []
        run["reason"] = ""
