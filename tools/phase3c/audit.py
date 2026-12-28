"""Phase 3C。既存の提出と選定の対応だけをオフラインで照合する。"""

import csv
import json
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from kumite.audit.cli import catalog, inspect
from kumite.audit.external import official_history, score
from kumite.audit.inventory import Audit, logs
from kumite.audit.selection import check_receipt
from kumite.catalog import Competition
from kumite.provenance import file_sha256
from kumite.quality_gates import load_gate_policy
from kumite.runs import RunStore

Doc = dict[str, Any]
SOURCE = Path(__file__).with_name("sources.csv")
LATE = {27, 28, 29, 32, 38, 39}
# ファイル、採点値の位置、対応させるログ ID の位置。配列は当時の提出を明示指定する。
POINTERS = {
    67: ("analysis-p8", "results.late_submission", "results.late_submission.export_id"),
    75: ("final-evaluation", "late", "recipe"),
    79: ("review-submission", "", "export_id"),
    83: ("outputs/external_evaluation", "E05-r2", ""),
    95: (
        "analysis/evidence_index_v1",
        "p7_final_export.kaggle_late",
        "p7_final_export.winner_run_id",
    ),
    13: ("submission-evidence", "kaggle", "cv_run_id"),
    18: ("submissions", "submissions.1", "submissions.1.run_id"),
    37: ("submission-evidence", "submissions.3", "submissions.3.trial"),
    47: ("submission-evidence", "submissions.2", "submissions.2.export_id"),
    48: ("submission-audit", "kaggle_submission", "run_id"),
    51: ("submission-evidence", "2", "2.run_id"),
    55: ("submission-audit-dropout", "", "export_id"),
    58: ("submission-evidence", "submissions.2", "submissions.2.run_id"),
    61: ("submissions", "final", "final.run_id"),
    63: ("official-final-v1", "submission", "export"),
    65: ("external_eval/export_e01_v1_late", "kaggle", "final_winner"),
    66: ("analysis/p7-submission-60473184", "", "run_id"),
    69: ("submission-audit", "", "export_id"),
    72: ("submission-evidence", "submissions.1", "submissions.1.run_id"),
    73: ("submission-evidence", "1", "1.run_id"),
    74: ("submission-evidence", "", "run_id"),
    84: ("submission-evidence", "final.scoring", "final.refit_run_id"),
    89: ("submission-evidence", "final", "final.cv_run"),
    90: ("submission-evidence", "final_capped", "final_capped.run_id"),
}


def require(condition: object, reason: str):
    if not condition:
        raise ValueError(reason)


def at(obj: Any, path: str) -> Any:
    for part in path.split(".") if path else ():
        obj = obj[int(part) if part.isdigit() else part]
    return obj


def read(p: Path) -> Any:
    return json.loads(p.read_bytes())


def cited(s: Doc, text: str):
    require(sha256(text.encode()).hexdigest() == s["document_sha256"], "資料変更")
    lines = text.splitlines()
    parts: list[str] = []
    for span in s["lines"].split(","):
        ids = list(map(int, span.split("-")))
        require(1 <= ids[0] <= ids[-1] <= len(lines), "行範囲")
        parts.extend(lines[ids[0] - 1 : ids[-1]])
    body = " ".join(parts)
    if s["route"] == "reported":
        require(score(s["private"]) is not None and s["run"], "最終値欠落")
        score(s["public"])
        for v, count in Counter([s[k] for k in ("public", "private", "ref") if s[k]]).items():
            if v == s["public"] == s["private"] and "Public と Private は同じ値" in body:
                count = 1
            require(
                len(re.findall(r"(?<!\d)" + re.escape(v) + r"(?!\d)", body)) >= count,
                "引用値不一致",
            )
    else:
        require(not any(s[k] for k in ("public", "private", "ref")), "公式値混入")


def relation(value: Any, s: Doc) -> str:
    v = score(value)
    if v is None:
        return "missing"
    if v == score(s["private"]):
        return "private"
    if v == score(s["public"]):
        return "public"
    if s["private"] and f"{v:.{len(s['private'].partition('.')[2])}f}" == s["private"]:
        return "rounded_private"
    return "review"


def receipt(row: Doc, s: Doc, run: str) -> Doc:
    require(run == s["run"], "提出run")
    status = row.get("status", row.get("submission_status"))
    require(
        status in (None, "COMPLETE", "SubmissionStatus.COMPLETE")
        and not row.get("error_description"),
        "採点状態",
    )
    ref = next(
        (row[k] for k in ("submission_id", "submission_ref", "submission", "ref") if k in row), None
    )
    if ref is not None:
        require(str(ref).isdecimal() and int(ref) > 0, "提出番号形式")
    require(not s["ref"] or str(ref) == s["ref"], "提出番号")
    values = row.get("scores", row)
    for k in ("public", "private"):
        found = [
            score(values[k + tail])
            for tail in ("", "_score", "_f1", "_mean_spearman", "_map25", "Score")
            if k + tail in values
        ]
        require(found == [score(s[k])] and found[0] is not None, "提出スコア")
    return dict(id=ref, status=status)


def late(c: Competition, d: Path, old: Doc, s: Doc, doc: Doc) -> Doc:
    require(doc["competition"] == c.slug, "提出所属")
    rows: list[Doc] = doc["submissions"]
    (r,) = [x for x in rows if x["phase"] == "P7"]
    src: Doc = r["source"] if c.number == 27 else {}
    name: str = src["export_id"] if src else r["export"]
    require(
        name == s["run"] == "F00"
        and r.get("role", "final") == "final"
        and r.get("purpose", "final") == "final",
        "P7 export",
    )
    out = receipt(r.get("kaggle", r), s, name)
    folder = d / "outputs/exports/outputs/runs" / name
    (exp,) = [x for x in old["exports"] if x["id"] == name]
    hashes = exp["artifacts"]
    proof = read(folder / "export_evidence.json")
    require(
        proof["record"]["run_id"] == name and proof["record"]["competition_id"] == s["number"],
        "export所属",
    )
    for file in ("submission.csv", "selection.json", "export_evidence.json"):
        h = file_sha256(folder / file)
        require(
            h == hashes[file] and (file == "export_evidence.json" or h == proof["artifacts"][file]),
            file,
        )
    require(
        hashes["submission.csv"] == r["file_sha256"]
        and (folder / "submission.csv").stat().st_size == r["file_bytes"],
        "提出CSV",
    )
    path = "outputs/selection-p6r2.json" if c.number == 27 else "outputs/selection-p6.json"
    winner = src.get("selection_winner", r.get("winner", r.get("run")))
    require(
        src.get("selection_receipt", r.get("selection_receipt", r.get("selection", path))) == path
        and file_sha256(d / path)
        == hashes["selection.json"]
        == src.get("selection_receipt_sha256", hashes["selection.json"]),
        "選定参照",
    )
    a = Audit(Path.cwd(), c, "integrity", "", "")
    policy = load_gate_policy(RunStore(d))
    a.result["contract"] = policy.version if policy else 0
    logs(a)
    sel = a.json(a.directory / path)
    require(winner == sel["winner"] and check_receipt(a, sel, "saved"), "保存スコア選定")
    history = c.number in (32, 38, 39)
    if history:
        p = d / "kaggle_submissions.json"
        require(doc["official"] == p.name and doc["official_sha256"] == file_sha256(p), "公式履歴")
        dummy = read(d / "p0_submission.json")
        require(dummy["competition"] == c.slug, "ダミー所属")
        official_history([dummy, *rows], read(p)["submissions"])
    return dict(
        **out, winner=winner, selection=path, csv_sha256=r["file_sha256"], saved_history=history
    )


def prior(c: Competition, s: Doc, d: Path) -> Doc:
    name = "phase3b-" + s["number"]
    folder = Path("tmp/audits") / name
    done = read(folder / "complete.json")
    for key in ("ledger.json", "execution.json"):
        require(file_sha256(folder / key) == done[key], "旧監査出力")
    require(done["ledger.json"] == s["ledger_sha256"], "台帳変更")
    e = read(folder / "execution.json")
    require(
        e["targets"] == [c.dir_name]
        and e["level"] == "analysis"
        and e["audit_id"] == name
        and e["commit"] == "05a28cb6988598dcc2c2a2e8cc17b329cd581a1a",
        "旧監査条件",
    )
    (old,) = read(folder / "ledger.json")
    require(old["number"] == c.number and old["slug"] == c.slug, "台帳所属")
    for path in (d / "experiments.jsonl", d / "outputs/exports/experiments.jsonl"):
        if path == d / "experiments.jsonl" or old["exports"]:
            require(file_sha256(path) == old["hashes"][path.as_posix()], "ログ変更")
    return old


ROUTES = {
    17: "runtime",
    43: "public_labels",
    76: "runtime",
    78: "cli_only",
    88: "approval_pending",
    91: "failed",
    100: "local_replay",
}


def verified(fresh: Doc, s: Doc) -> str:
    ext = fresh["external"]
    kind = ext["classification"]
    passed = {x["item"] for x in fresh["checks"] if x["status"] == "PASS"}
    require(
        {"selection", "seal", "analysis", "integrity", "external", "export", "rescore"} <= passed
        and fresh["selection"]["winner"] == s["run"]
        and ext["conditions"]["clean"] is True,
        "共通再検査未達",
    )
    if s["route"] == "local_replay":
        require(
            kind == "alternative_verified"
            and not ext["official"]
            and fresh["export_winner"] == s["run"],
            "代替条件",
        )
    else:
        require(kind == "final_official" and ext["official"] is True, "公式条件")
        (ev,) = [e for e in ext["events"] if e["role"] == "final"]
        require(
            ev["outcome"] == "scored"
            and all(ev[k] == score(s[k]) for k in ("public", "private"))
            and ev["run"] == s["run"],
            "最終採点",
        )
    return kind


BINDINGS = SOURCE.with_name("bindings.jsonl")


def check_table(text: str, s: Doc, b: Doc):
    header, line, label, columns = b["table"]

    def cells(i: int) -> list[str]:
        return [x.strip().strip("*") for x in text.splitlines()[i - 1].strip("|").split("|")]

    names = cells(header)
    values = cells(line)
    require(
        header < line
        and str(line) in s["lines"].split(",")
        and len(names) == len(values)
        and values[0] == label,
        "表の対象行",
    )
    for k in ("public", "private"):
        if s[k]:
            col = columns[k]
            require(
                k in col.lower()
                and "local" not in col.lower()
                and names.count(col) == 1
                and values[names.index(col)] == s[k],
                "公式列",
            )


def bind(s: Doc, b: Doc, d: Path, old: Doc, text: str):
    require((b["number"], b["run"]) == (s["number"], s["run"]), "対象run")
    if "table" in b:
        check_table(text, s, b)
    if b["role"] == "unbound":
        require(b["run"] == "-", "未対応")
        return
    cv = b["cv"]
    require(cv in {x["id"] for x in old["runs"]}, "CV所属")
    for path, key, h in b["selectors"]:
        require(file_sha256(d / path) == h and read(d / path)[key] == cv, "選定winner")
    if b["role"] == "export":
        (exp,) = [x for x in old["exports"] if x["id"] == s["run"]]
        path = d / "outputs/exports/outputs/runs" / s["run"] / "selection.json"
        require(
            file_sha256(path) == exp["artifacts"]["selection.json"] and read(path)["winner"] == cv,
            "export勝者",
        )
    elif b["role"] == "refit":
        (r,) = [
            x
            for x in map(json.loads, (d / "experiments.jsonl").read_bytes().splitlines())
            if x["run_id"] == s["run"]
        ]
        keys = ["source_run", "source_cv_run", "cv_run", "trial"]
        require(
            cv != s["run"]
            and (
                any(k.startswith(cv + "/") for k in r["inputs"])
                or any(r["params"].get(k) == cv for k in keys)
            ),
            "学習元",
        )
    else:
        require(b["role"] == "cv" and cv == s["run"], "CV run")


def failed_attempts(doc: Doc):
    expected = {
        58829037: (None, "P0 constant predictions"),
        58829515: (None, "P0 test IDs"),
        58829683: (None, "P0 all test CSVs"),
        58829856: ("E01", "E01 baseline"),
        58830351: ("E04", "E04 final"),
        58838775: ("E04", "E04 lexical IDs"),
    }
    rows: list[Doc] = doc["submissions"]
    require(
        doc["selection"]["run_id"] == "E04"
        and len(rows) == len(expected)
        and {r["submission_id"] for r in rows} == set(expected),
        "提出集合",
    )
    for row in rows:
        run, desc = expected[row["submission_id"]]
        require(
            row.get("run_id") == run
            and row["description"] == "Kumite 091 " + desc
            and row["status"] == "COMPLETE"
            and row["error_description"].strip()
            and all(row[k] is None for k in ("public_score", "private_score")),
            "提出役割・状態",
        )


def masks(p: Doc, csv_hash: str):
    digest = "c4c72c8b257552bf9a65dbf41827910596245e7d7257b777bd3309a7ec367e9d"
    (img,) = p["images"]
    require(
        p["all_exact_mask_equal"] is True
        and p["export_id"] == "F00"
        and p["submission_csv_sha256"] == csv_hash
        and img["id"] == 10078
        and img["exact_mask_equal"] is True
        and score(img["mask_dice"]) == 1
        and img["sub_fg_pixels"] == img["reloaded_fg_pixels"] == 1118
        and img["sub_mask_sha256"] == img["reloaded_mask_sha256"] == digest,
        "マスク個別一致",
    )


def audit(c: Competition, s: Doc, text: str, b: Doc) -> Doc:
    n = c.number
    d = Path("competitions") / c.dir_name
    require(
        s["number"] == f"{n:03}"
        and s["slug"] == c.slug
        and s["document"] in ("report.md", "README.md")
        and s["route"] == ROUTES.get(n, "reported"),
        "資料所属",
    )
    cited(s, (d / s["document"]).read_text("utf8"))
    old = prior(c, s, d)
    bind(s, b, d, old, (d / s["document"]).read_text("utf8"))
    out: Doc = dict(
        **s,
        binding=b,
        historical=old["historical_status"],
        prior=old["external"]["classification"],
        late="n/a",
        level="document",
        verification="unverified",
    )
    if s["run"] != "-":
        (run,) = [x for x in old["runs"] + old["exports"] if x["id"] == s["run"]]
        out["late"] = relation(run.get("late_score"), s) if s["route"] == "reported" else "n/a"
    if n in POINTERS or n in LATE:
        filename, location, identity = POINTERS.get(n, ("late_submissions", "", ""))
        path = d / (filename + ".json")
        require(file_sha256(path) == s["receipt_sha256"], "提出証跡変更")
        doc = read(path)
        if n in LATE:
            details = late(c, d, old, s, doc)
            out["level"] = "export_csv"
        else:
            row: Doc = at(doc, location)
            if n not in (51, 73):
                require(
                    doc.get("competition", c.slug) == c.slug
                    and doc.get("competition_id", s["number"]) in (s["number"], c.dir_name)
                    and row.get("competition", c.slug) == c.slug,
                    "所属不一致",
                )
            details = receipt(row, s, location if n == 83 else at(doc, identity))
            out["level"] = "receipt"
        out.update(receipt=details, path=path.as_posix(), sha256=file_sha256(path))
    if n in (18, 61, 100, 91):
        fresh = inspect(Path.cwd(), c, "integrity" if n == 91 else "analysis", text)
        ext = fresh["external"]
        out.update(external=ext, checks=fresh["checks"], inputs=fresh["hashes"])
        if n == 91:
            path = d / "submission-evidence.json"
            require(file_sha256(path) == s["receipt_sha256"], "提出証跡変更")
            failed_attempts(read(path))
            require(
                ext["classification"] == "failed"
                and ext["reported_winner"] == s["run"]
                and ext["events"]
                and all(e["outcome"] == "failed" for e in ext["events"]),
                "失敗履歴",
            )
        else:
            out["verification"] = verified(fresh, s)
            if n != 100:
                require(
                    out["receipt"]["id"]
                    == next(e["id"] for e in ext["events"] if e["role"] == "final"),
                    "提出ID",
                )
    if n == 88:
        require(
            read(d / "selection-final.json")["winner"] == s["run"]
            and out["prior"] == "approval_pending",
            "承認待ち",
        )
    if n == 78:
        folder = d / "outputs/exports/outputs/runs/F00"
        (exp,) = [x for x in old["exports"] if x["id"] == "F00"]
        for f in ("submission.csv", "holdout_evidence.json", "export_meta.json"):
            require(file_sha256(folder / f) == exp["artifacts"][f], "F00参照")
        require(
            file_sha256(d / "analysis_p7_v3.json") == b["analysis"]
            and read(folder / "export_meta.json")["winner_run_id"] == "P6C" == s["run"],
            "分析・export",
        )
        h = read(folder / "holdout_evidence.json")
        a = read(d / "analysis_p7_v3.json")["results"]
        parity = a["export_rle_mask_parity"]
        require(
            h["winner_run_id"] == s["run"]
            and h["holdout_mean_dice"] == a["run_summary"][s["run"]]["holdout_mean_dice"]
            and parity["export_id"] == "F00"
            and parity["all_exact_mask_equal"] is True
            and parity["images"],
            "局所照合",
        )
        masks(parity, exp["artifacts"]["submission.csv"])
        out.update(holdout=h, replay=parity)
    return out


def summarize(rows: list[Doc]) -> Doc:
    refs = [r.get("receipt", {}).get("id") or r["ref"] for r in rows]
    ids = [int(x) for x in refs if x]
    require(len(ids) == len(set(ids)), "提出ID重複")
    return dict(
        count=len(rows),
        identified=len(ids),
        **{
            k: dict(Counter(r[k] for r in rows))
            for k in ("historical", "route", "level", "verification", "late", "prior")
        },
    )


def table(rows: list[Doc]) -> str:
    result = [
        "# Phase 3C 外部評価一覧",
        "",
        "[水準の定義と制約](audit-phase3c.md)。空欄は未記録。run は照合対象の CV または export。",
        "",
        "|番号|根拠行|対象ID|役割|選定元CV|Public|Private|提出ID|経路|照合水準|late_score|共通再確認|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        path = f"../competitions/{r['number']}-{r['slug']}/{r['document']}#L{re.split('[-,]', r['lines'])[0]}"
        ref = r.get("receipt", {}).get("id") or r["ref"]
        result.append(
            f"|{r['number']}|[{r['lines']}]({path})|{r['run']}|{r['binding']['role']}|{r['binding']['cv']}|{r['public']}|{r['private']}|{ref}|{r['route']}|{r['level']}|{r['late']}|{r['verification']}|"
        )
    return "\n".join(result) + "\n"


def main(identifier: str):
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", identifier), "監査ID")
    dest = Path("tmp") / ("phase3c-" + identifier)
    dest.mkdir()
    with SOURCE.open(encoding="utf8") as f:
        sources = sorted(csv.DictReader(f), key=lambda r: r["number"])
    comps = sorted(catalog(Path.cwd()), key=lambda c: c.number)
    require([c.number for c in comps] == list(range(1, 101)), "カタログ")
    progress = Path("PROGRESS.md").read_text("utf8")
    rows: list[Doc] = []
    for c, s, b in zip(
        comps, sources, map(json.loads, BINDINGS.read_bytes().splitlines()), strict=True
    ):
        print(c.number, flush=True)
        rows.append(audit(c, s, progress, b))
    summary = summarize(rows)
    print(summary)
    (dest / "inventory.md").write_text(table(rows), "utf8")
    for name, obj in [("index", rows), ("summary", summary)]:
        (dest / (name + ".json")).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), "utf8"
        )
    inputs = {
        p.name: file_sha256(p)
        for p in [
            SOURCE,
            BINDINGS,
            Path(__file__),
            Path("PROGRESS.md"),
            Path("catalog/kaggle100_catalog.csv"),
        ]
    }
    complete = dict(
        at=datetime.now(UTC).isoformat(),
        inputs=inputs,
        outputs={p.name: file_sha256(p) for p in sorted(dest.iterdir())},
    )
    (dest / "complete.json").write_text(json.dumps(complete, indent=2), "utf8")


if __name__ == "__main__":
    main(sys.argv[1])
