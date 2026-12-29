"""Phase 5A.1 用の内部集計。リポジトリ直下で実行。"""

import argparse
import csv
import hashlib
import json
import math
import re
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

from kumite.audit.inventory import Audit
from kumite.audit.selection import saved_winner
from kumite.catalog import find_competition, load_catalog
from kumite.contracts import canonical_sha256
from kumite.experiments import ExperimentRecord, compare_runs, read_records
from tools.phase3c.audit import LATE, POINTERS

Row = dict[str, Any]
SAMPLE = (1, 18, 19, 61, 66, 88, 100)
CAT = Path("catalog/kaggle100_catalog.csv")
BASE = Path("docs/audit-verdict-inventory.md")
CLOSE = Path("docs/audit-phase4-closure.json")
SOURCE = Path("tools/phase3c/sources.csv")


def check(ok: object, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p: Path):
    return json.loads(p.read_bytes())


def table(p: Path):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(n: int, slug: str) -> str:
    return f"{n:03}-{slug}"


def records(path: Path) -> list[Row]:
    data = [json.loads(x) for x in path.read_bytes().splitlines()]
    check(len({r["run_id"] for r in data}) == len(data), "run重複")
    return data


def membership(cid: str, folder: str) -> str:
    num, slug = folder.split("-", 1)
    options = {num: "padded", str(int(num)): "number", slug: "slug", folder: "directory"}
    check(cid in options, "所属不一致")
    return options[cid]


def catalog(rows: list[dict[str, str]]) -> dict[int, str]:
    ids = [int(r["number"]) for r in rows]
    check(len(set(ids)) == len(rows) == len({r["slug"] for r in rows}), "旧枠または重複")
    check(set(ids) == set(range(1, 101)), "カタログ範囲")
    return {int(r["number"]): key(int(r["number"]), r["slug"]) for r in rows}


def ledgers(
    names: dict[int, str], rows: list[Row], lines: list[str]
) -> tuple[dict[int, Row], dict[int, str]]:
    entries = [x for x in lines if x.startswith("|[")]
    for numbers in ([r["number"] for r in rows], [x[2:5] for x in entries]):
        check(
            len(numbers) == len(set(numbers)) and set(numbers) == {f"{n:03}" for n in names},
            "台帳番号",
        )
    sources = {int(r["number"]): r for r in rows}
    audit = {int(x[2:5]): x for x in entries}
    for n, k in names.items():
        src = sources[n]
        doc = src["document"]
        line = re.split("[-,]", src["lines"])[0]
        check(
            key(n, src["slug"]) == k
            and doc in ("report.md", "README.md")
            and audit[n].split("|")[1] == f"[{n:03}](../competitions/{k}/{doc}#L{line})",
            "台帳原資料",
        )
    return sources, audit


def pinned(path: Path, expected: str) -> str:
    actual = digest(path)
    check(actual == expected, "原資料ハッシュ " + path.name)
    return actual


def receipt_files(names: dict[int, str], sources: dict[int, Row], local: bool) -> tuple[Row, Row]:
    verified: Row = {}
    checks: Row = {}
    for n, k in names.items():
        src = sources[n]
        folder = Path("competitions") / k
        path = folder / src["document"]
        verified[path.as_posix()] = pinned(path, src["document_sha256"])
        if n in POINTERS or n in LATE or n == 91 or src["receipt_sha256"]:
            name = (
                POINTERS[n][0]
                if n in POINTERS
                else "late_submissions"
                if n in LATE
                else "submission-evidence"
            )
            path = folder / (name + ".json")
            check(re.fullmatch("[a-f0-9]{64}", src["receipt_sha256"]), "提出記録ハッシュ欠落")
            expected = src["receipt_sha256"]
            actual = (
                None
                if name.startswith("outputs/") and (not local or not path.is_file())
                else digest(path)
            )
            state = "UNVERIFIED" if actual is None else "MATCH" if actual == expected else "FAIL"
            checks[path.as_posix()] = dict(status=state, expected=expected, actual=actual)
            check(n not in SAMPLE or state == "MATCH", "代表提出記録ハッシュ")
            if state == "MATCH":
                verified[path.as_posix()] = actual
    return verified, checks


def survey(names: dict[int, str], local: bool) -> Row:
    # 内容の統合はせず、現行枠での形式・件数のみ数える。
    overview: Row = {}
    forms: Counter[str] = Counter()
    schemas: Counter[str] = Counter()
    inputs: dict[str, str] = {}
    for k in names.values():
        p = Path("competitions") / k
        log = records(p / "experiments.jsonl")
        for r in log:
            forms[membership(r["competition_id"], k)] += 1
            schemas[",".join(sorted(r))] += 1
        gate = p / "quality-gates.toml"
        export = p / "outputs/exports/experiments.jsonl"
        files = sorted([*p.glob("*.json"), *(p / "analysis").glob("*.json")])
        for f in [
            *files,
            p / "experiments.jsonl",
            p / "report.md",
            gate,
            *([export] if local else []),
        ]:
            if f.is_file():
                inputs[f.as_posix()] = digest(f)
        types: Counter[str] = Counter()
        for f in files:
            j = read(f)
            if isinstance(j, dict):
                if {"winner", "scores", "plan"} <= j.keys():
                    types["selection"] += 1
                if {"input_runs", "results_sha256", "results"} <= j.keys():
                    types["analysis"] += 1
            if "submi" in f.name:
                types["submission_named"] += 1
        overview[k] = dict(
            gate=tomllib.loads(gate.read_text("utf8"))["version"] if gate.exists() else None,
            rows=len(log),
            fold_rows=sum(bool(r["fold_scores"]) for r in log),
            late_rows=sum(r.get("late_score") is not None for r in log),
            report=bool((p / "report.md").read_text("utf8").strip()),
            json_files=len(files),
            exports=len(records(export)) if local and export.is_file() else None,
            **types,
        )
    cards = sorted(Path("knowledge").glob("K[0-9][0-9][0-9]-*.md"))
    index = Path("knowledge/README.md").read_text("utf8")
    states: Counter[str] = Counter()
    for f in cards:
        m = re.search(r"^- 状態(?:[:：]|　)\s*(.+)$", f.read_text("utf8"), re.M)
        states[m[1].strip() if m else "形式外"] += 1
    check(len({f.name[:4] for f in cards}) == len(cards), "カード重複")
    for f in [*cards, Path("knowledge/README.md")]:
        inputs[f.as_posix()] = digest(f)
    return dict(
        sha256=inputs,
        formats=overview,
        ids=dict(forms),
        schemas=dict(schemas),
        cards=len(cards),
        missing_index=[p.name[:4] for p in cards if f"({p.name})" not in index],
        states=dict(states),
    )


def number(x: object) -> None:
    check(type(x) in (int, float) and math.isfinite(float(str(x))), "無効スコア")


def delta(a: Row, b: Row) -> Row:
    check(type(a["maximize"]) is bool and type(b["maximize"]) is bool, "指標方向")
    for field in ("competition", "metric", "maximize", "series", "target", "seed"):
        check(a[field] == b[field], f"比較条件 {field}")
    left, right = a["value"], b["value"]
    for value in (left, right):
        if value is not None:
            number(value)
    if left is None or right is None:
        return dict(outcome="未確認", reason="採点欠落")
    raw = right - left
    gain = raw if a["maximize"] else -raw
    return dict(
        raw=raw,
        gain=gain,
        relative=raw / left
        if left > 0 and a["metric"] in {"rmspe", "RMSLE", "total_moves", "LogLoss"}
        else None,
        outcome="改善" if gain > 0 else "悪化" if gain < 0 else "同値",
    )


def final_value(event: Row):
    if event["role"] != "final" or event["status"] not in ("COMPLETE", "DOCUMENT"):
        return None
    value = event["private"]
    if value is not None:
        number(value)
    return value


def scope(role: str, phase: str, design: str, review: bool, effect: Row, gaps: int) -> Row:
    numeric = "gain" in effect
    factor = (
        "diagnostic"
        if design in ("stopping", "refit") or role == "diagnostic"
        else "compound"
        if design in ("band-angle", "initial", "focal", "stack")
        else "invalid"
        if role == "invalid"
        else "single"
    )
    reasons: list[str] = []
    if not numeric:
        reasons.append("数値比較不可")
    if review:
        reasons.append("対応付け審議待ち")
    if gaps:
        reasons.append(f"保存物{gaps}参照不足")
    if factor != "single":
        reasons.append(
            {"diagnostic": "診断", "compound": "複合変更", "invalid": "無効経路"}[factor]
        )
    if role != "main" or phase != "selection":
        reasons.append(f"役割・時期 {role}/{phase}")
    return dict(
        numeric=numeric,
        mapping=dict(
            basis="文書からの対応案" if review else "構造化記録の対照",
            status="pending" if review else "linked",
        ),
        factor=factor,
        purposes=dict(
            descriptive_main=role == "main" and numeric and phase != "excluded",
            single_effect_candidate=not reasons,
            diagnostic=numeric and factor == "diagnostic",
            transfer_pair=numeric
            and role in ("external", "context")
            and design != "initial"
            and not review
            and not gaps,
        ),
        single_effect_exclusions=reasons,
    )


def coverage(n: int, comparisons: list[Row]) -> None:
    """反転・対照が欠けた場合は代表例を完成扱いしない。"""

    def select(design: str) -> list[Row]:
        return [r for r in comparisons if r["design"] == design]

    if n == 100:
        pairs = select("portfolio")
        check(
            {r["series"] for r in pairs} == {"development", "holdout"}
            and all("K110" in r["cards"] for r in pairs),
            "K110反例",
        )
    if n == 61:
        check(
            {(r["series"], r["seed"]) for r in select("band-angle")}
            == {("cv", 42), ("cv", 43), ("cv", 44), ("public", 42), ("private", 42)},
            "seed・外部欠落",
        )
    if n == 19:
        for name in ("stopping", "refit"):
            check({r["target"] for r in select(name)} == {"F0", "F1", "F2", "pooled"}, "窓欠落")
    for row in comparisons:
        check(
            row["purposes"]["descriptive_main"]
            == (row["role"] == "main" and row["numeric"] and row["phase"] != "excluded"),
            "診断混入",
        )


def counts(comparisons: list[Row]) -> Row:
    coverage(0, comparisons)
    # 同一の設計で seed や評価系列だけ違う観測を一つにまとめる。
    units = {
        (r["competition"], r["design"]) for r in comparisons if r["purposes"]["descriptive_main"]
    }
    return dict(
        designs=len(units), competitions=len({k for k, _ in units}), observations=len(comparisons)
    )


def stage(doc: Row, runs: dict[str, Row], context: Audit) -> Row:
    plan = doc["plan"]
    ids = plan["candidates"]
    scores = doc["scores"]
    check(len(set(ids)) == len(ids) and set(ids) == set(scores) == set(doc["evidence"]), "候補集合")
    for rid in ids:
        r = runs[rid]
        check(
            r["oof_score"] == scores[rid]
            and r["artifacts"]["cv_evidence.json"] == doc["evidence"][rid],
            "選定証跡",
        )
    winner = saved_winner(context, doc)
    check(doc["winner"] == winner, "勝者")
    return dict(
        candidates=ids,
        winner=winner,
        tolerance=plan["tolerance"],
        basis=plan.get("score_basis", "pooled"),
    )


def submission_id(ref: object) -> None:
    check(type(ref) is int and ref > 0, "構造化提出ID")


def official_match(row: Row, archive: list[Row]) -> None:
    ref = row.get("submission_ref")
    submission_id(ref)
    matches = [x for x in archive if x["ref"] == ref]
    check(len(matches) == 1, "保存公式ID")
    saved = matches[0]
    submission_id(saved["ref"])
    check(
        saved["description"] == row["description"]
        and saved["status"] == row["status"] == "COMPLETE",
        "保存公式役割・状態",
    )
    for side in ("public", "private"):
        value = row[side + "_score"]
        number(value)
        text = saved[side + "Score"]
        check(isinstance(text, str) and float(text) == value, "保存公式スコア")


def santa_error(row: Row) -> None:
    # P0 CSV由来の空文字と JSON null のみ欠測とする。
    check(
        row["status"] == "ERROR" and all(row[x] in ("", None) for x in ("public", "private")),
        "サンプルエラー",
    )


def adoption(doc: Row, first: ExperimentRecord, second: ExperimentRecord) -> Row:
    compare_runs(first, second)
    for label, r in (("p4", first), ("p6", second)):
        number(r.oof_score)
        check(
            r.run_id == doc[label + "_winner"]
            and not r.greater_is_better
            and r.metric == doc["metric"]
            and r.split_version == first.split_version
            and r.seed == first.seed,
            "段階比較条件",
        )
    threshold = 0.002
    gain = first.oof_score - second.oof_score
    adopted = "p6" if gain > threshold else "p4"
    check(
        doc["greater_is_better"] is False
        and doc["score_basis"] == "pooled"
        and doc["required_improvement"] == threshold,
        "段階閾値",
    )
    number(doc["observed_improvement"])
    check(
        gain == doc["observed_improvement"]
        and adopted == doc["adopted_stage"]
        and doc["final_winner"] == doc[adopted + "_winner"],
        "段階採用",
    )
    return dict(observed_improvement=gain, adopted_stage=adopted, verification="保存記録照合")


def prototype(n: int, k: str, source: Row, audit: str, closure: Row, local: bool) -> Row:
    p = Path("competitions") / k
    slug = k.split("-", 1)[1]
    used = {p / "experiments.jsonl", p / "report.md"}

    def get(path: str) -> Row:
        used.add(p / path)
        return read(p / path)

    rows = {r["run_id"]: r for r in records(p / "experiments.jsonl")}
    item = find_competition(load_catalog(CAT), n)
    context = Audit(
        Path(),
        item,
        "inventory",
        "",
        "",
        runs={r.run_id: r for r in read_records(p / "experiments.jsonl")},
    )
    check(
        source["slug"] == slug
        and source["document_sha256"] == digest(p / source["document"])
        and f"/{k}/" in audit,
        "原資料",
    )
    final = source["run"]
    check(final in rows, "最終run")
    selections: Row = {}
    manifest: Row = {}
    events: list[Row] = []
    exports: list[Row] = []
    doc: Row = {}
    result: Row = {}
    sel: Row = {}
    cards: dict[str, str] = {}
    evaluations: dict[str, Row] = {}
    comparisons: list[Row] = []
    attempts: dict[str, str] = {}
    gaps = sum(map(int, re.findall(r"保存物(\d+)参照", audit)))
    report = (p / "report.md").read_text("utf8")

    def event(
        role: str,
        status: str,
        ref: str | int | None,
        run: str | None,
        public: float | None,
        private: float | None,
        src: str,
    ) -> None:
        if status not in ("DOCUMENT", "approval_pending"):
            submission_id(ref)
        check(run is None or run in rows, "提出run")
        check(ref is None or all(x["ref"] != str(ref) for x in events), "提出ID")
        for z in (public, private):
            if z is not None:
                number(z)
        check(status in ("COMPLETE", "DOCUMENT") or public is private is None, "失敗と採点")
        events.append(
            dict(
                id=f"{k}/event/{ref or role}",
                role=role,
                status=status,
                ref=str(ref) if ref else None,
                run=run,
                public=public,
                private=private,
                source=src,
            )
        )

    def compare(
        design: str,
        base: str,
        cand: str,
        change: str,
        card_ids: list[str],
        *,
        series: str = "cv",
        target: str = "pooled",
        values: tuple[Any, ...] | None = None,
        role: str = "main",
        reason: str = "",
        other: str = "",
        phase: str = "selection",
        review: bool = False,
    ) -> None:
        a, b = rows[base], rows[cand]
        check(
            all(
                a[x] == b[x]
                for x in (
                    "metric",
                    "greater_is_better",
                    "data_hash",
                    "split_hash",
                    "split_version",
                    "seed",
                )
            ),
            "行・指標・seed",
        )
        for cid in card_ids:
            (path,) = Path("knowledge").glob(f"{cid}-*.md")
            used.add(path)
            cards[cid] = path.as_posix()
        refs: list[str] = []
        for rid, value in zip(
            (base, cand),
            values if values is not None else (a["oof_score"], b["oof_score"]),
            strict=True,
        ):
            eid = f"{k}/{rid}/{series}/{target}"
            obs = dict(
                competition=k,
                run=rid,
                series=series,
                target=target,
                seed=a["seed"],
                metric=a["metric"],
                maximize=a["greater_is_better"],
                value=value,
            )
            check(evaluations.setdefault(eid, obs) == obs, "観測値重複")
            refs.append(eid)
        effect = delta(*(evaluations[x] for x in refs))
        if role == "invalid":
            effect = dict(outcome="比較不能", reason=reason)
        comparisons.append(
            dict(
                id=f"{k}/{design}/{series}/{target}/{a['seed']}",
                competition=k,
                design=design,
                series=series,
                seed=a["seed"],
                target=target,
                baseline=refs[0],
                candidate=refs[1],
                change=change,
                other=other,
                role=role,
                phase=phase,
                reason=effect.pop("reason", reason),
                cards=card_ids,
                **scope(role, phase, design, review, effect, gaps),
                uncertainty="記述差。区間推定による同等性は未確認",
                **effect,
            )
        )

    if n in (18, 61, 88, 100):
        path = "selection-final.json" if n == 88 else "selection.json"
        sel = get(path)
        selections["final"] = stage(sel, rows, context)
        check(sel["winner"] == final, "最終選定")
        pre = get("selection-plan-final.json" if n == 88 else "selection-plan.json")
        check(all(pre[x] == v for x, v in sel["plan"].items()), "計画")
    if n in (18, 61, 100):
        doc = get("analysis-p7.json" if n == 100 else "analysis.json")
        result = doc["results"]
        check(
            doc["competition_id"] == slug and canonical_sha256(result) == doc["results_sha256"],
            "分析値",
        )
        for rid, files in doc["input_runs"].items():
            check(files == rows[rid]["artifacts"], "分析入力")
        check(set(selections["final"]["candidates"]) <= doc["input_runs"].keys(), "分析対象")
        manifest = dict(
            id=doc["analysis_id"],
            inputs=list(doc["input_runs"]),
            results_hash=doc["results_sha256"],
        )
    if n in (18, 61):
        check(
            rows["B00"]["oof_score"] == rows["E00"]["oof_score"]
            and rows["E00"]["split_hash"] == rows["B00"]["split_hash"],
            "提出用対照",
        )
        check(result["winner"] == final, "分析勝者")
        selections["baseline"] = stage(get("baseline.json"), rows, context)
        pinned(p / "submissions.json", source["receipt_sha256"])
        receipts = get("submissions.json")
        archive: list[Row] = read(p / "official.json") if n == 61 else []
        if n == 61:
            used.add(p / "official.json")
        else:
            check(receipts["competition"] == slug, "提出所属")
        dummy = get("p0-submission.json")
        event(
            "dummy",
            dummy["status"],
            dummy["submission"],
            None,
            dummy["public"],
            dummy["private"],
            "p0-submission.json",
        )
        pairs = (
            [(s["export"], s) for s in receipts["submissions"]]
            if n == 18
            else list(receipts.items())
        )
        check(sorted(role for role, _ in pairs) == ["baseline", "final"], "提出役割")
        for role, j in pairs:
            check(j["status"] == "COMPLETE", "提出状態")
            if n == 61:
                official_match(j, archive)
                check(
                    j["description"] == f"Kumite 061 {role} {j['run_id']} {j['file_sha256']}",
                    "提出説明",
                )
            else:
                number(j["public"])
                number(j["private"])
                check(j["kernel"].endswith("-" + role), "提出Notebook")
            rid = j["run_id"]
            check(
                rid == selections[role]["winner"]
                and j["selection_sha256"]
                == digest(p / ("selection.json" if role == "final" else "baseline.json")),
                "提出選定",
            )
            check(re.fullmatch("[0-9a-f]{64}", j["export_evidence_sha256"]), "export指紋")
            exports.append(
                dict(
                    id=role,
                    csv=j["local_csv_sha256"] if n == 18 else j["file_sha256"],
                    run=rid,
                    evidence=j["export_evidence_sha256"],
                    selection=j["selection_sha256"],
                )
            )
            event(
                role,
                j["status"],
                j["submission"] if n == 18 else j["submission_ref"],
                rid,
                j["public"] if n == 18 else j["public_score"],
                j["private"] if n == 18 else j["private_score"],
                "submissions.json",
            )
            check(events[-1]["private"] == rows[rid]["late_score"], "提出ログ")
        manifest["bootstrap"] = result["bootstrap_vs_best"]
        if n == 18:
            check(
                receipts["stage"] == 2
                and all(j["id_order_equal"] for j in receipts["submissions"]),
                "Stage 2",
            )
            manifest["stage"] = 2
            manifest["test_rows"] = receipts["rows"]
            compare("hash-width", "E00", "E02", "ハッシュ幅 2^16 → 2^20", ["K111"])
            compare("hash-sign", "E00", "E01", "符号付与", ["K111"])
        else:
            plan = get("diagnostic-plan.json")
            check(not plan["selection_eligible"], "診断の選定混入")
            for seed in [42, *plan["training_seeds"]]:
                suffix = "" if seed == 42 else f"-s{seed}"
                check(rows["E00" + suffix]["seed"] == seed, "seed")
                compare(
                    "band-angle",
                    "E00" + suffix,
                    "E03" + suffix,
                    "バンド差と角度",
                    ["K112"],
                    role="main" if seed == 42 else "sensitivity",
                    other="2要因。単独寄与は識別しない",
                    phase="selection" if seed == 42 else "excluded",
                )
            compare("band-only", "E00", "E01", "バンド差", ["K112"])
        for series in ("public", "private"):
            byrole = {x["role"]: x for x in events}
            compare(
                "hash-width" if n == 18 else "band-angle",
                "B00",
                final,
                "初回提出から選定モデル",
                ["K111" if n == 18 else "K112"],
                series=series,
                target="stage2" if n == 18 else "official",
                values=(byrole["baseline"][series], byrole["final"][series]),
                role="external",
                phase="after",
                other="B00 は E00 と同じ設定の提出用run",
            )
    elif n in (1, 19):
        event(
            "final",
            "DOCUMENT",
            None,
            final,
            float(source["public"]) if source["public"] else None,
            float(source["private"]),
            "report.md#L" + source["lines"],
        )
        if n == 1:
            check("E09・E10 は CV にリーク" in report, "旧経路")
            for old, new, method, cid in [
                ("E09", "E11", "knn", "K006"),
                ("E10", "E12", "stack", "K005"),
            ]:
                compare(
                    method + "-old",
                    old,
                    new,
                    "外側ごとに再作成",
                    ["K004", cid],
                    role="invalid",
                    phase="unknown",
                    reason="旧CVのラベル漏洩",
                    review=True,
                )
                compare(
                    method,
                    "E01",
                    new,
                    "nested " + method,
                    [cid, "K004"],
                    phase="unknown",
                    other="外側停止の制約。スタックはモデル構成も異なる",
                    review=True,
                )
        else:
            doc = get("audit-4e-r1.json")
            check(doc["complete"] and doc["reference"] == final and doc["attempt"] == "r1", "4E")
            diag = doc["runs"]
            check(
                [r["run_id"] for r in diag.values()] == closure["diagnostic"]["run_ids"], "診断ID"
            )
            for r in diag.values():
                name = r["run_id"]
                check(name not in rows, "旧ログへの混入")
                rows[name] = dict(
                    rows[final],
                    run_id=name,
                    fold_scores=r["fold_scores"],
                    oof_score=r["pooled"],
                    runtime_sec=r["seconds"],
                    late_score=None,
                )
                attempts[name] = doc["attempt"]
            a, b, c = [diag[x]["run_id"] for x in "ABC"]
            for j, w in enumerate(doc["windows"]):
                target = doc["trace_order"][j]
                for rid, label, change, field in [
                    (b, "stopping", "過去2窓で停止", "B_A"),
                    (c, "refit", "A由来の固定反復", "C_A"),
                ]:
                    values = tuple(
                        rows[x]["fold_scores"][j] if target != "pooled" else rows[x]["oof_score"]
                        for x in (a, rid)
                    )
                    compare(
                        label,
                        a,
                        rid,
                        change,
                        ["K113"],
                        target=target,
                        values=values,
                        role=("main" if j == 3 else "window") if rid == b else "diagnostic",
                        phase="after",
                        reason="外側ラベル摂動と精度差は別。選定外",
                    )
                    check(comparisons[-1]["raw"] == w[field]["delta"], "4E差")
            manifest = dict(
                fits=closure["diagnostic"]["fits"],
                series="perturbation",
                perturbation=[
                    dict(
                        target=w["start"],
                        A=[w["A_rounds"], w["A_shift_rounds"]],
                        max_abs=w["A_shift_max"],
                        B_invariant=w["B_invariant"],
                    )
                    for w in doc["windows"][:-1]
                ],
                limits=doc["limits"],
            )
    elif n == 66:
        j = get("analysis/p0-submission.json")
        event(
            "dummy",
            "COMPLETE",
            j["submission_ref"],
            None,
            **j["scores"],
            src="analysis/p0-submission.json",
        )
        check("60440990" in report and "Notebook Threw Exception" in report, "初回失敗")
        event("failed", "COMPLETE_NO_SCORE", 60440990, final, None, None, "report.md#L13-L15")
        pinned(p / "analysis/p7-submission-60473184.json", source["receipt_sha256"])
        j = get("analysis/p7-submission-60473184.json")
        check(j["competition"] == slug, "提出所属")
        check(
            j["pooled_oof"] == rows[final]["oof_score"]
            and j["checkpoint_audit_sha256"] == digest(p / "analysis" / j["checkpoint_audit"]),
            "チェックポイント記録",
        )
        used.add(p / "analysis" / j["checkpoint_audit"])
        event(
            "final",
            j["status"],
            j["submission_ref"],
            j["run_id"],
            **j["scores"],
            src="analysis/p7-submission-60473184.json",
        )
        exports.append(dict(id="notebook-v9", run=final, sha256=j["cell_source_sha256"]))
        selections["final"] = dict(
            winner=final,
            p4="E00",
            p6="E06",
            required_improvement=0.002,
            verification="UNVERIFIED",
            observed_improvement=None,
            adopted_stage=None,
            receipt=j["final_selection_sha256"],
        )
        if local and (p / "outputs/final_selection.json").is_file():
            receipt = get("outputs/final_selection.json")
            check(
                digest(p / "outputs/final_selection.json") == j["final_selection_sha256"],
                "段階選定",
            )
            for s in ("p4", "p6"):
                path = f"outputs/selection_{s}.json"
                check(digest(p / path) == receipt[s + "_receipt_sha256"], "段階証跡")
                sub = get(path)
                selections[s] = stage(sub, rows, context)
                check(
                    sub["scores"] == receipt[s + "_scores"]
                    and sub["plan"]["configuration"]["stage"] == s
                    and selections[s]["basis"] == "pooled"
                    and selections[s]["tolerance"] == 0.002,
                    "段階スコア",
                )
                check(
                    selections[s]["winner"] == receipt[s + "_winner"] == selections["final"][s],
                    "段階勝者",
                )
            check(receipt["final_winner"] == final, "最終採用")
            selections["final"].update(
                adoption(
                    receipt,
                    context.runs[selections["p4"]["winner"]],
                    context.runs[selections["p6"]["winner"]],
                )
            )
        compare(
            "class-weight",
            "E01",
            "E04",
            "重み付きから一様重み",
            ["K083"],
            phase="staged",
            review=True,
        )
        compare(
            "focal",
            "E00",
            "E06",
            "定数からfocal CNN",
            [],
            phase="staged",
            other="画像・モデル・損失が同時変更。事前固定に制約",
            role="bundle",
            review=True,
        )
    elif n == 88:
        used.add(Path("docs/audit-phase4-midpoint.md"))
        exports.append(dict(id="final-088", run=final, verified=False, reason="所在未確認"))
        check(
            "59271728" in Path("docs/audit-phase4-midpoint.md").read_text("utf8")
            and "0.50000" in report,
            "ダミー",
        )
        event("dummy", "COMPLETE", 59271728, None, 0.5, 0.5, "report.md#L7 + midpoint")
        event("pending", "approval_pending", None, final, None, None, "report.md#L52")
        compare(
            "pool",
            "E02-final",
            "E03-final",
            "録音単位の弱教師",
            [],
            reason="63参照不足。保存ログのみ",
            review=True,
        )
    elif n == 100:
        for s in get("p0-submissions.json")["submissions"]:
            santa_error(s)
            event("dummy", "ERROR", s["ref"], None, None, None, "p0-submissions.json")
        e = result["export"]
        h = e["holdout"]["all"]
        check(
            e["winner"] == final
            and result["portfolio"]["best_single"] == e["portfolio"]["best_single"] == "E04",
            "隔離",
        )
        exports.append(
            dict(id="replay", run=final, sha256=e["prediction_sha256"], route=source["route"])
        )
        check(h["n"] == 80 and result["development"]["E05"]["all"]["n"] == 318, "問題数")
        for base, design, first in [
            ("E04", "portfolio", h["moves"] + e["portfolio"]["gain"]),
            ("E00-r3", "initial", h["initial"]),
        ]:
            for series, values in [("development", None), ("holdout", (first, h["moves"]))]:
                compare(
                    design,
                    base,
                    final,
                    "問題別最短" if design == "portfolio" else "初期解からの全処理",
                    ["K110"] if design == "portfolio" else [],
                    series=series,
                    target="318" if values is None else str(h["n"]),
                    values=values,
                    role="main" if design == "portfolio" and not values else "context",
                    phase="after" if values else "selection",
                    other="複合処理" if design == "initial" else "",
                )
        check(
            -comparisons[0]["raw"] == result["portfolio"]["gain"]
            and "E06" not in sel["plan"]["candidates"],
            "選定外",
        )
        compare(
            "replay",
            "E00-r3",
            "E06",
            "wreath 追試",
            [],
            series="development",
            target="318",
            role="diagnostic",
            phase="excluded",
        )
    if n in (18, 61, 100):
        export_file = p / "outputs/exports/experiments.jsonl"
        for entry in exports:
            entry["log_link"] = "UNVERIFIED"
        if local and export_file.is_file():
            used.add(export_file)
            exported = {r["run_id"]: r["artifacts"] for r in records(export_file)}
            for entry in exports:
                role = entry["id"]
                files = exported["final" if n == 100 else role]
                if n == 100:
                    check(
                        all(files[f] == h for f, h in doc["external_outputs"].items()), "再生出力"
                    )
                    check(files["selection.json"] == digest(p / "selection.json"), "再生選定")
                else:
                    check(
                        files["export_evidence.json"] == entry["evidence"]
                        and files["selection.json"] == entry["selection"]
                        and files["submission.csv"] == entry["csv"],
                        "exportログ",
                    )
                entry["log_link"] = "MATCH"
    official = [e for e in events if final_value(e) is not None]
    if source["route"] == "reported":
        check(
            len(official) == 1
            and official[0]["run"] == final
            and official[0]["private"] == float(source["private"])
            and official[0]["public"] == (float(source["public"]) if source["public"] else None),
            "最終公式",
        )
    else:
        check(not official, "非公式")
    check(len({c["id"] for c in comparisons}) == len(comparisons), "比較重複")
    coverage(n, comparisons)
    gate = p / "quality-gates.toml"
    if gate.is_file():
        used.add(gate)
    if n == 88:
        (path,) = Path("knowledge").glob("K070-*.md")
        used.add(path)
        cards["K070"] = path.as_posix()
        manifest["context_card"] = "K070"
    for event_row in events:
        if event_row["ref"] and event_row["role"] == "final" and source["ref"]:
            check(event_row["ref"] == source["ref"], "提出ID")
    return dict(
        id=k,
        official_evidence="document" if n in (1, 19) else "receipt" if n in (18, 61, 66) else None,
        title=item.title,
        category=item.category,
        audit=dict(
            row=audit,
            verdict=audit.split("|")[3],
            level=audit.split("|")[4],
            limits=audit.split("|")[6],
            phase4_work=closure["work"].get(k, []),
            file_gaps=gaps,
        ),
        gate=tomllib.loads(gate.read_text("utf8"))["version"] if gate.exists() else None,
        final=final,
        route=source["route"],
        official_private=official[0]["private"] if official else None,
        runs={
            rid: dict(
                id=k + "/" + rid,
                selection_stages=[
                    label
                    for label, selection in selections.items()
                    if rid in selection.get("candidates", [])
                ],
                attempt=attempts.get(rid),
                source="audit-4e-r1.json" if rid in attempts else "experiments.jsonl",
                seed=r["seed"],
                split=r["split_version"],
                split_hash=r["split_hash"],
                folds=len(r["fold_scores"]),
                score=r["oof_score"],
                metric=r["metric"],
                seconds=r.get("runtime_sec"),
            )
            for rid, r in rows.items()
        },
        events=events,
        exports=exports,
        selection=selections,
        analysis=manifest,
        cards=cards,
        evaluations=evaluations,
        comparisons=comparisons,
        evidence={f.as_posix(): digest(f) for f in sorted(used)},
    )


def build(local: bool = True) -> Row:
    names = catalog(table(CAT))
    closure = read(CLOSE)
    check(
        not closure["verdict_changes"]
        and all(digest(Path(f)) == h for f, h in closure["sources"].items()),
        "終了記録",
    )
    sources, audit = ledgers(names, table(SOURCE), BASE.read_text("utf8").splitlines())
    verified, receipt_checks = receipt_files(names, sources, local)
    samples = [prototype(i, names[i], sources[i], audit[i], closure, local) for i in SAMPLE]
    survey_doc = survey(names, local)
    survey_doc["sha256"].update(verified)
    survey_doc["receipt_checks"] = receipt_checks
    check(
        sum(r["rows"] for r in survey_doc["formats"].values())
        == closure["after"]["legacy_log_rows"]
        and survey_doc["cards"] == closure["after"]["cards"],
        "終了集計",
    )
    return dict(
        include_local=local,
        schema="5A.1-r2",
        internal=True,
        baseline=closure["baseline_sha256"],
        inputs={
            f.as_posix(): digest(f)
            for f in [
                CAT,
                CLOSE,
                SOURCE,
                BASE,
                Path("tools/phase3c/audit.py"),
                Path("tools/phase5a/build.py"),
            ]
        },
        survey=survey_doc,
        examples=samples,
        counts=counts([r for s in samples for r in s["comparisons"]]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tracked-only", action="store_true")
    args = parser.parse_args()
    output = args.out
    doc = build(local=False) if args.tracked_only else build()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("survey", "examples"):
        (output / f"{name}.json").write_text(
            json.dumps(doc.pop(name), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
            newline="\n",
        )
    doc["outputs"] = {p.name: digest(p) for p in sorted(output.glob("*.json"))}
    (output / "complete.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
