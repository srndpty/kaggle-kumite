"""Phase 3D.1 の判定資料を作る。決裁・進捗更新・率の算出は行わない。"""

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from kumite.audit.cli import catalog, progress
from kumite.audit.external import score
from kumite.audit.worker import PINS
from kumite.provenance import file_sha256

Doc = dict[str, Any]
BASE = "7a83dbd5ec2d75697331c58072eb010d15d8202169443f277af6d77d4f0d4ae0"
REQUIRED = ("integrity", "selection", "export", "rescore", "analysis", "external")


def check(ok: object, msg: str):
    if not ok:
        raise ValueError(msg)


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def validate(folder: Path):
    m = load(folder / "complete.json")
    check(set(m["outputs"]) == {"index.json", "summary.json", "inventory.md"}, "未完成")
    for f, h in m["outputs"].items():
        check(file_sha256(folder / f) == h, "出力変更")
    paths = [
        Path("PROGRESS.md"),
        Path("catalog/kaggle100_catalog.csv"),
        *[Path("tools/phase3c") / f for f in ("audit.py", "bindings.jsonl", "sources.csv")],
    ]
    check({p.name: file_sha256(p) for p in paths} == m["inputs"], "監査入力変更")


ROUTES = {
    "reported": {"unverified", "final_official"},
    "local_replay": {"unverified", "alternative_verified"},
    **{
        key: {"unverified"}
        for key in ("runtime", "public_labels", "cli_only", "approval_pending", "failed")
    },
}


def external(c: Doc) -> Doc:
    route, kind = c["route"], c["verification"]
    check(
        isinstance(route, str)
        and isinstance(kind, str)
        and route in ROUTES
        and kind in ROUTES[route],
        "経路と確認水準",
    )
    public, private = score(c.get("public")), score(c.get("private"))
    reported = route == "reported"
    check(private is not None if reported else public is None and private is None, "公式値の有無")
    if kind == "unverified":
        check(
            c.get("external", {}).get("classification")
            not in ("final_official", "alternative_verified"),
            "確認水準の矛盾",
        )
        return {}
    ext: Doc = c["external"]
    cond: Doc = ext["conditions"]
    check(
        ext["classification"] == kind
        and ext["official"] is reported
        and cond["clean"] is True
        and cond["bound"] is reported
        and cond["final_scored"] is reported,
        "外部判定の矛盾",
    )
    checks = {x["item"]: x["status"] for x in c["checks"]}
    check(
        len(checks) == len(c["checks"])
        and all(checks.get(k) == "PASS" for k in (*REQUIRED, "seal"))
        and not {"FAIL", "ERROR"}.intersection(checks.values()),
        "共通確認未達",
    )
    binding: Doc = c["binding"]
    run = c["run"]
    check(
        run
        and binding["number"] == c["number"]
        and binding["role"] == "cv"
        and binding["cv"] == binding["run"] == run,
        "選定run",
    )
    events: list[Doc] = ext["events"]
    ids = [e["id"] for e in events]
    check(
        ids and all(type(i) is int and i > 0 for i in ids) and len(ids) == len(set(ids)),
        "イベントID",
    )
    proof: Doc = {"selected": run}
    if reported:
        (final,) = [e for e in events if e["role"] == "final"]
        receipt: Doc = c["receipt"]
        check(
            final["run"] == run
            and final["outcome"] == "scored"
            and final["status"] == receipt["status"] == "COMPLETE"
            and not final.get("error_description"),
            "最終イベント",
        )
        check(
            type(receipt["id"]) is int
            and final["id"] == receipt["id"]
            and c.get("ref") in (None, "", str(final["id"])),
            "提出ID",
        )
        check(
            score(final.get("public")) == public and score(final["private"]) == private,
            "公式スコア",
        )
        proof.update(submission_id=final["id"], public=public, private=private)
    else:
        check(
            all(
                e["outcome"] == "failed"
                and e["status"] in ("ERROR", "FAILED")
                and score(e.get("public")) is None
                and score(e.get("private")) is None
                for e in events
            )
            and not c.get("receipt")
            and c.get("ref") in ("", None),
            "採点不能根拠",
        )
    # Phase 3C が固定した監査時点の台帳から、集約時に省かれた個別条件を取得する。
    path = Path("tmp/audits") / f"phase3b-{int(c['number']):03}" / "ledger.json"
    check(file_sha256(path) == c["ledger_sha256"], "個別台帳変更")
    (prior,) = load(path)
    check(
        prior["number"] == int(c["number"])
        and prior["slug"] == c["slug"]
        and prior["external"] == ext
        and prior["selection"]["winner"] == prior["export_winner"] == run,
        "選定・export・提出の対応",
    )
    prefix = f"competitions/{c['number']}-{c['slug']}/"
    selectors = {p: h for p, k, h in binding["selectors"] if k == "winner"}
    for key in ("selection.json", "outputs/exports/outputs/runs/final/selection.json"):
        check(
            selectors[key] == c["inputs"][prefix + key] == prior["hashes"][prefix + key], "選定参照"
        )
    if not reported:
        criteria: Doc = prior["alternative"]
        check(
            all(criteria.get(k) is True for k in ("unavailable", "isolated", "replayed")),
            "代替3条件",
        )
        proof.update(alternative=criteria)
    return proof


def remaining(b: Doc, issues: list[str]) -> Doc:
    files = b["file_gaps"]
    references = b["missing"] - files
    check(0 <= files <= b["missing"], "不足参照数")
    if files:
        issues.append("保存物の所在確認")
    if references or b["legacy"]:
        issues.append("旧形式入力参照の確認")
    unsupported = (
        b["checks"].get("rescore") == "UNVERIFIED" and f"{b['number']:03}-{b['slug']}" not in PINS
    )
    if unsupported:
        issues.append("共通検証形式の未対応")
    counts = Counter(x["status"] for x in b["scores"])
    total, matched = b["fold_runs"], b["matched"]
    check(
        matched == counts["match"]
        and matched + len(b["unconfirmed"]) == total
        and len(b["scores"]) + len(b["not_run"]) == total,
        "補助再採点の件数",
    )
    if b["exit"] not in (None, 0, "0") or counts["error"]:
        state = "処理異常"
    elif counts["review"] or counts["fail"]:
        state = "要調査"
    elif not b["supplement"]:
        state = "未実施"
    elif matched == total:
        state = "全件一致"
    elif matched:
        state = "部分一致"
    else:
        state = "未確認"
    return dict(
        unsupported=unsupported,
        file_gaps=files,
        missing=b["missing"],
        input_gaps=references,
        legacy=Counter(x["status"] for x in b["legacy"]),
        supplement=state,
        matched=matched,
        fold_runs=total,
        unconfirmed=b["unconfirmed"],
        not_run=b["not_run"],
        score_status=counts,
    )


def decide(b: Doc, c: Doc) -> Doc:
    check(
        (b["number"], b["slug"], b["historical"]) == (int(c["number"]), c["slug"], c["historical"]),
        "監査間の所属・歴史的判定",
    )
    checks: Doc = b["checks"]
    failures = sorted(k for k, v in checks.items() if v in ("FAIL", "ERROR"))
    gaps = [k for k in REQUIRED if checks.get(k) != "PASS"]
    evidence = c["verification"]
    proof = external(c)
    reported = c["route"] == "reported"
    issues: list[str] = []
    details = remaining(b, issues)
    if failures:
        issues.append("不整合を調査")
    if gaps and not issues:
        issues.append("検証範囲を確認")
    if c["late"] == "review":
        issues.append("ログ差異を確認")
    category = "reported" if reported else "no_official"
    if failures or c["late"] == "review":
        category = next((k for k in ("integrity", "export") if k in failures), "review")
    if evidence == "unverified":
        issues.append("提出と選定を照合" if reported else "外部評価条件を確認")
    else:
        if gaps or b["met"] is not True:
            category = "review"
            issues.append("水準差を調査")
        if not issues:
            category = evidence
            issues.append("公式証跡を審議" if reported else "代替条件を審議")
    return dict(
        number=c["number"],
        slug=b["slug"],
        historical=b["historical"],
        contract=b["contract"],
        route=c["route"],
        evidence=evidence,
        run=c["run"],
        level=c["level"],
        late=c["late"],
        checks=checks,
        proof=proof,
        **details,
        failures=failures,
        gaps=gaps,
        category=category,
        actions=issues,
        final_verdict=None,
    )


def build(base: list[Doc], external: list[Doc], scope: dict[int, tuple[str, str]]) -> list[Doc]:
    def keyed(rows: list[Doc]) -> dict[int, Doc]:
        result = {int(x["number"]): x for x in rows}
        check(len(result) == len(rows) and result.keys() == scope.keys(), "重複・過不足")
        return result

    b = keyed(base)
    c = keyed(external)
    rows: list[Doc] = []
    for n, (slug, status) in sorted(scope.items()):
        check(
            status and (slug, status) == (b[n]["slug"], b[n]["historical"]), "カタログ・進捗不一致"
        )
        rows.append(decide(b[n], c[n]))
    return rows


def main(identifier: str, destination: str):
    check(all(re.fullmatch(r"[a-zA-Z0-9_-]+", x) for x in (identifier, destination)), "ID")
    folder = Path("tmp") / ("phase3c-" + identifier)
    base = Path("tmp/phase3b-rv-final/index.json")
    check(file_sha256(base) == BASE, "3B 台帳変更")
    validate(folder)
    text = Path("PROGRESS.md").read_text("utf8")
    scope = {c.number: (c.slug, progress(c, text)[0]) for c in catalog(Path.cwd())}
    check(sorted(scope) == list(range(1, 101)), "対象範囲")
    rows = build(load(base), load(folder / "index.json"), scope)
    dest = Path("tmp") / ("phase3d-" + destination)
    dest.mkdir()
    lines = [
        "# Phase 3D.1 監査結果の突合と最終判定資料の作成",
        "",
        "[外部評価](audit-phase3c-inventory.md)と[再現性](audit-phase3b-inventory.md)の突合。最終判定は全件保留。未達欄には不整合の検査も含む。",
        "",
        "|番号|当時の状態|提出経路|共通再確認|不整合|共通水準未達|不足ファイル参照|旧入力不足 / 照合対象|補助一致 / 対象|確認事項|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"|{r['number']}|{r['historical']}|{r['route']}|{r['evidence']}|{', '.join(r['failures'])}|{', '.join(r['gaps'])}|{r['file_gaps']}|{r['input_gaps']} / {sum(r['legacy'].values())}|{r['supplement']} {r['matched']}/{r['fold_runs']}|{'、'.join(r['actions'])}|"
        )
    (dest / "review.md").write_text("\n".join(lines) + "\n", "utf8")
    (dest / "review.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), "utf8"
    )
    record = dict(
        phase3b=BASE,
        worker=file_sha256(Path(__file__).resolve().parents[2] / "src/kumite/audit/worker.py"),
        phase3c=identifier,
        manifest=file_sha256(folder / "complete.json"),
        code=file_sha256(Path(__file__)),
        outputs={p.name: file_sha256(p) for p in sorted(dest.iterdir())},
    )
    tmp = dest / "complete.partial"
    tmp.write_text(json.dumps(record, indent=2), "utf8")
    tmp.rename(dest / "complete.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
