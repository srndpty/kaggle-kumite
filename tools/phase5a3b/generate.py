"""通常版から内部レビュー用の候補を作る。外部送信なし。"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from tools.phase5a3b.check import FILE, SCHEMA, Row, encode, inspect, need, sha, validate

BOOK = Path("tools/phase5a3b/copy.json")
COPY = "24e8db384295641a25f48eb0c1be64bb5e79b903cf8bdf5b4db330b66168b7c2"
BASE = "dbf35f246a3f78dd2d667cf2f806a563003bb3eb9909831e361db7cccebc584f"
LABELS = {
    "experiments": "適格な実験と分割記録がある課題",
    "progress": "進捗完了（代替1件と再審議4件を含む）",
    "private": "最終公式Privateの保存記録（公式への再照会なし）",
    "cards": "知見カード（仮説・条件付きの観測を含む）",
}
HIGH = {
    "AUC",
    "Dice",
    "mean_dice",
    "Open Images AP@0.60",
    "dice-hd3d-local-v1",
    "image mean AP IoU",
    "map@3",
}
LOW = {
    "rmspe",
    "rmsle",
    "multi_logloss",
    "smape",
    "masked_mae",
    "LogLoss",
    "weighted_multilabel_logloss",
    "total_moves",
    "RSNA 2024 weighted log loss",
    "mrrmse",
    "rsna_trauma_metric",
}


def load_data(root: Path) -> tuple[Row, Row]:
    manifest = (root / "complete.json").read_bytes()
    need(sha(manifest) == BASE, "通常版の差")
    raw = (root / "findings.json").read_bytes()
    need(sha(raw) == json.loads(manifest)["findings.json"], "内部台帳の差")
    text = BOOK.read_text("utf8")
    need(sha(text.encode()) == COPY, "文章辞書の差")
    return json.loads(raw), json.loads(text)


def evidence_for(x: Row, a: Row) -> tuple[str, Row]:
    c = a["comparisons"].get(x["comparison"], {})
    sources = list(x["source"])
    if c.get("citation"):
        sources.append(c["citation"])
    sources.extend(c.get("runs", []))
    locations: list[Row] = []
    for ref in sources:
        path = Path(ref["path"])
        locations.append(dict(record=ref, file_sha256=sha(path.read_bytes())))
    series = x["series"]
    if c.get("aggregation") == "official":
        need(
            series in ("private", "public")
            and c["series"] == series
            and c["citation"]["path"].startswith("competitions/" + x["owner"] + "/"),
            "公式出典",
        )
        if c["citation"]["kind"] == "json":
            receipt = json.loads(Path(c["citation"]["path"]).read_bytes())
            field = series + "_score"
            for idx, role in enumerate(("baseline", "final")):
                need(
                    receipt[role]["run_id"] == x["runs"][idx].split("/")[-1]
                    and receipt[role][field] == x["values"][idx],
                    "提出値",
                )
                locations.append(
                    dict(
                        record=dict(path=c["citation"]["path"], pointer=f"/{role}/{field}"),
                        file_sha256=sha(Path(c["citation"]["path"]).read_bytes()),
                    )
                )
        kind = "official"
    elif series == "note" and x["position"] in ("Public", "Private"):
        ref = sources[0]
        need(
            x["owner"].startswith("027-")
            and x["claim"] == "F07"
            and ref["path"] == a["claims"]["K001"]["source"]
            and ref["line"] == 30
            and x["runs"] == ["E01-p6", "F00"]
            and x["metric"] == "Pearson",
            "注記出典",
        )
        line = Path(ref["path"]).read_text("utf8").splitlines()[29]
        need(all(f"{x['position']} {s:.5f}" in line for s in x["values"]), "注記数値")
        report = Path("competitions") / x["owner"] / "report.md"
        locations.append(
            dict(
                record=dict(path=report.as_posix(), lines=[9, 13]),
                file_sha256=sha(report.read_bytes()),
            )
        )
        kind = "official"
    elif series in ("development", "holdout"):
        need(
            x["owner"].startswith("100-") and c["aggregation"] == "total" and c["series"] == series,
            "代替出典",
        )
        kind = "alternative" if series == "holdout" else "development"
    else:
        need(series in ("note", "cv", "subgroup") and bool(locations), "診断出典")
        kind = "cv" if series == "cv" else "diagnostic"
    return kind, dict(citation=x, evaluation=kind, locations=locations)


def claim_trace(a: Row, plan: Row, items: list[Row]) -> Row:
    path = Path("docs/phase5a-findings.md")
    h = sha(path.read_bytes())
    need(h == a["inputs"][path.as_posix()], "原稿指紋")
    n: int = plan["line"]
    columns = path.read_text("utf8").splitlines()[n - 1].strip("|").split("|")
    need(
        columns
        == [
            plan["id"],
            str(plan["theme"]),
            plan["card"],
            plan["level"],
            plan["claim"],
            plan["limit"],
            plan["action"],
        ],
        "原稿行",
    )
    card = Path(plan["source"])
    need(
        card.name.startswith(plan["card"] + "-") and sha(card.read_bytes()) == plan["sha256"],
        "カード指紋",
    )
    ids = sorted(x["id"] for x in items if x["claim"] == plan["id"])
    need(bool(ids), "掲載観測")
    return dict(
        manuscript=dict(path=path.as_posix(), line=n, sha256=h),
        knowledge_card=dict(id=plan["card"], path=plan["source"], sha256=plan["sha256"]),
        observations=ids,
    )


def observation(x: Row, origin: int = 0, *, evaluation: str = "cv") -> Row:
    metric = x["metric"]
    note = x["series"] == "note"
    delta = x["delta"]
    p = x["precision"]
    runs = [s.split("/")[-1] for s in x["runs"]]
    if x["claim"] == "F17" and not note:
        need(runs == ["P04"], "均等化")
        runs = ["P04", "P04 補正後"]
    if not note:
        need(metric in HIGH | LOW and x["maximize"] is (metric in HIGH), "改善方向")
        need(len(runs) == 2 and runs[0] != runs[1], "両端")
    values = x["values"]
    left, right = values if len(values) == 2 else [None, values[0]]
    if delta is not None and not origin:
        assert left is not None and right is not None
        need(abs((right - left) - delta) < 1e-12, "差")
    if origin:
        left = right = None
    position = x["position"]
    if not note and position not in {"F0", "F1", "F2", "318", "80", "uniform", "選定後診断"}:
        position = (
            "ランダム"
            if position.startswith("random")
            else "時系列"
            if position.startswith("ts3-")
            else "全体"
        )
    if origin:
        position = f"起点{origin}"
    direction = "none" if note else "max" if metric in HIGH else "min"
    if evaluation == "official":
        if note:
            if left is None or right is None:
                raise ValueError("注記の両端")
            delta = right - left
            p = 4
            direction = "max"
        left = right = None
    form = (
        "difference"
        if origin or evaluation == "official"
        else "reported"
        if note
        else "incomparable"
        if x.get("relation") == "incomparable"
        else "pair"
    )
    zero = (
        "na"
        if delta is None
        else "exact"
        if delta == 0
        else "rounded"
        if round(delta, p) == 0
        else "nonzero"
    )
    effect = (
        "記載のみ"
        if delta is None
        else "同値"
        if delta == 0
        else "改善"
        if (delta > 0) == (direction == "max")
        else "悪化"
    )
    c = "C" + x["owner"][:3]
    series = "origin" if origin else x["series"]
    uid = (
        "O"
        + sha(
            encode(
                dict(
                    claim=x["claim"],
                    competition=c,
                    runs=runs,
                    series=series,
                    position=position,
                    metric=metric,
                    seed=x["seed"],
                )
            )
        )[:12]
    )
    return dict(
        id=uid,
        competition=c,
        source="S" + c,
        claim=x["claim"],
        role=x["role"],
        series=series,
        position=position,
        metric=metric,
        direction=direction,
        precision=p,
        seed=x["seed"],
        baseline=runs[0] if len(runs) == 2 else None,
        candidate=runs[-1] if runs else None,
        left=round(left, p) if left is not None else None,
        right=round(right, p) if right is not None else None,
        delta=round(delta, p) if delta is not None else None,
        effect=effect,
        form=form,
        evaluation=evaluation,
        zero=zero,
    )


def project(a: Row, book: Row) -> tuple[Row, Row]:
    data: Row = {k: [] for k in SCHEMA}
    data.update(stage="review_only", schema_version="1.1", snapshot="review-02")
    trace: Row = {}
    held: Row = {}

    def source(k: str, label: str, ref: Any) -> str:
        sid = "S" + k
        data["sources"].append(dict(id=sid, label=label))
        trace[sid] = ref
        return sid

    for x in a["citations"]:
        if x["role"] == "掲載対象外" or not x["values"]:
            held[x["id"]] = (
                "原稿対象外"
                if x["role"] == "掲載対象外"
                else "本文の背景・条件のみ。独立した効果量を置かない"
            )
            continue
        kind, refs = evidence_for(x, a)
        obs = observation(x, evaluation=kind)
        data["observations"].append(obs)
        trace[obs["id"]] = refs
        if x["claim"] == "F10":
            for i, d in enumerate(a["comparisons"][x["comparison"]]["fold_delta"], 1):
                detail = observation(dict(x, delta=d, role="反例" if d > 0 else "条件"), i)
                data["observations"].append(detail)
                trace[detail["id"]] = dict(
                    parent=obs["id"], origin=i, delta=d, locations=refs["locations"]
                )
    counts = a["counts"]
    m = counts["metrics"]
    groups = {k: set(x["members"]) for k, x in m.items()}
    for k, g in groups.items():
        need(len(g) == m[k]["numerator"] and g <= groups["experiments"], "対象集合")
    need(
        groups["private"] | groups["pending"] | groups["alternative"] == groups["progress"], "進捗"
    )
    need(
        groups["strict"] <= groups["receipt"] <= groups["private"]
        and groups["csv"] <= groups["receipt"],
        "証拠水準",
    )
    detailed = {o["competition"] for o in data["observations"]}
    # 公式値は全件の公開を避け、明示された0点の受け入れ例だけを掲載する。
    for owner in sorted(groups["experiments"]):
        cid = "C" + owner[:3]
        (status,) = [
            label
            for k, label in [
                ("private", "公式記録"),
                ("alternative", "代替承認"),
                ("pending", "完了・再審議"),
                ("unscored", "外部未達"),
            ]
            if owner in groups[k]
        ]
        data["competitions"].append(
            dict(
                id=cid,
                title=book["competitions"][cid],
                detail="事例あり" if cid in detailed else "詳細未審議",
                status=status,
                reason={"C088": "外部登録の承認待ち", "C091": "提出形式エラーで採点なし"}.get(cid),
                private=None,
                source=source(cid, cid + " 評価記録", owner),
            )
        )
    for k, title in book["cards"].items():
        plan = a["claims"].get(k)
        data["knowledge_cards"].append(
            dict(
                id=k,
                title=title,
                detail="文案あり" if plan else "詳細未審議",
                claim=plan["id"] if plan else None,
                source=source(k, k + " 知見カード", plan["source"] if plan else k),
            )
        )
    for fid, x in book["claims"].items():
        card = x["card"]
        plan = a["claims"][card]
        need(
            (fid, x["statement"], x["limit"], x["action"], x["level"])
            == (plan["id"], plan["claim"], plan["limit"], plan["action"], plan["level"]),
            "文案",
        )
        topic = "T" + fid[1:]
        data["taxonomy"].append(
            dict(id=topic, theme=x["topic"], task=x["task"], method=x["method"], caution=x["level"])
        )
        data["findings"].append(
            dict(
                id=fid,
                card=card,
                topic=topic,
                statement=x["statement"],
                limit=x["limit"],
                action=x["action"],
                level=x["level"],
                featured=fid in {"F03", "F04", "F07", "F09", "F12", "F19"},
                source="S" + card,
            )
        )
        trace[fid] = claim_trace(a, plan, data["observations"])
    audit = source("A", "実施状況と監査記録", "docs/audit-verdict-inventory.md")
    for k, label in LABELS.items():
        data["indicators"].append(
            dict(
                id=k,
                label=label,
                numerator=counts["cards"] if k == "cards" else m[k]["numerator"],
                denominator=None if k == "cards" else m[k]["denominator"],
                source=audit,
            )
        )
    for key in SCHEMA:
        table: list[Row] = data[key]
        table.sort(key=lambda row: row["id"])
    return data, dict(
        trace=trace,
        held=held,
        internal=counts,
        proposed=data["indicators"],
        omitted=sorted(set(m) - set(LABELS)),
        inputs=a["inputs"],
        dictionary=COPY,
        base=BASE,
    )


def generate(root: Path, validation: Path, out: Path, reverse: bool = False) -> None:
    a, book = load_data(root)
    manifest = (validation / "complete.json").read_bytes()
    raw = (validation / "validation.json").read_bytes()
    need(
        sha(manifest) == a["base"] and sha(raw) == json.loads(manifest)["validation.json"],
        "監査原本",
    )
    ledger = json.loads(raw)
    if reverse:
        a["citations"].reverse()
        for k in book:
            book[k] = dict(reversed(list(book[k].items())))
    data, internal = project(a, book)
    for item in data["competitions"]:
        owner = internal["trace"][item["source"]]
        verdict = ledger["competitions"][owner]
        need(item["status"] == verdict["verdict"], "判定")
        if item["id"] == "C099":
            item["private"] = verdict["external"]["private"]
    validate(data)
    out.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as stage:
        folder = Path(stage) / "candidate"
        folder.mkdir()
        (folder / FILE).write_bytes(encode(data))
        inspect(folder)
        (out / "internal.json").write_bytes(encode(internal))
        folder.rename(out / "candidate")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ["findings", "validation", "output"]:
        cli.add_argument(key, type=Path)
    cli.add_argument("--reverse", action="store_true")
    args = cli.parse_args()
    generate(args.findings, args.validation, args.output, args.reverse)
