"""Phase 3D.3。固定した暫定判定を監査時点の判断に変換する。"""

import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from kumite.audit.cli import catalog
from kumite.audit.external import score, verify_replay
from kumite.audit.inventory import Audit, logs
from kumite.provenance import file_sha256
from tools.phase3d2 import policy
from tools.phase3d2.policy import read, require

Doc = dict[str, Any]
SOURCE = Path("tmp/phase3d2-approved-rev2")
PIN = "3f9b6707f331b18082099c327009deac089a923c28e2b47a44fac462145332e2"
SANTA = Path("tmp/audits/phase3b-100/ledger.json")
SANTA_PIN = "73e5ac43a3b9f9b61d35625e10a06d2d195b7c986511b639bb15013416486cf1"
DONE = "完了"
OPEN = "実装・学習完了、外部評価未達"
OFFICIAL = "official_recorded"
APPROVED = "alternative_approved"
REVIEW = "historical_complete_pending_review"
PENDING = "external_pending"
LABELS = {OFFICIAL: "公式記録", APPROVED: "代替承認", REVIEW: "完了・再審議", PENDING: "外部未達"}
# 現時点の個別審議先。未登録の例外を自動的に完了扱いしない。
CASES = {
    "017": (
        "runtime",
        "配布 API 非互換と HTTP 400。隔離79,124人と104問の再生記載はあるが、保存物不足で選定からの隔離・再生を再照合できない。",
    ),
    "043": (
        "public_labels",
        "最終 Notebook 中止では公式不能を確定できない。公開ラベル閲覧と選定の前後関係、F00 の対応と再生証跡を確認する。",
    ),
    "076": (
        "runtime",
        "配布 API 非互換。動画0の隔離と3フレーム再生の記載はあるが、保存物不足で選定と再生 CSV の対応は未確認。",
    ),
    "078": (
        "cli_only",
        "隔離76枚とマスク一致記録は照合。直接提出400では Notebook 経路の不能を確定できず、選定隔離と再生の共通確認も未達。",
    ),
    "088": (
        "approval_pending",
        "外部登録の承認待ち。承認結果と実行権限を確認する。公開音源の反復は外部評価に含めない。",
    ),
    "091": (
        "failed",
        "6件の提出に形式エラー。見本との ID 順・列型・件数の差を再現できるまで原因は未確定。",
    ),
}


def unique(rows: list[Doc]):
    nums = [r["number"] for r in rows]
    require(len(nums) == len(set(nums)) == len({r["slug"] for r in rows}), "番号・slug 重複")


def validate(rows: list[Doc], scope: dict[str, tuple[str, str]]):
    unique(rows)
    require(
        set(scope) == {f"{i:03}" for i in range(1, 101)} == {r["number"] for r in rows},
        "100枠の過不足",
    )
    for r in rows:
        require(
            scope[r["number"]] == (r["slug"], r["historical"]) and r["final_verdict"] is None,
            "所属・履歴・判定済み",
        )


def manifest(folder: Path):
    marker = folder / "complete.json"
    require(file_sha256(marker) == PIN, "正式な暫定台帳ではない")
    files = read(marker)
    require(
        set(files) == {"provisional.json", "provisional.md"}
        and all(file_sha256(folder / name) == h for name, h in files.items()),
        "暫定出力の変更",
    )
    return files


def source() -> list[Doc]:
    manifest(SOURCE)
    doc = read(SOURCE / "provisional.json")
    expected = {
        p.as_posix(): file_sha256(p)
        for p in [*policy.PINS, Path("catalog/kaggle100_catalog.csv"), Path("PROGRESS.md")]
    }
    require(
        doc["stage"] == "3D.2"
        and doc["decision"] == "provisional"
        and doc["inputs"] == expected
        and doc["script"] == file_sha256(Path(policy.__file__)),
        "スクリプト・入力変更",
    )
    rows: list[Doc] = doc["rows"]
    text = Path("PROGRESS.md").read_text("utf8")
    validate(
        rows, {f"{c.number:03}": (c.slug, policy.progress(c, text)[0]) for c in catalog(Path.cwd())}
    )
    require(
        policy.collect() == rows and policy.metrics(rows) == doc["metrics"],
        "暫定判定の再集計不一致",
    )
    inputs = {r["number"]: r for r in read(policy.D)}
    for row in rows:
        prior = inputs[row["number"]]
        require(
            prior["input_gaps"] == prior["missing"] - row["C"]["file_gaps"] >= 0, "旧形式入力参照"
        )
        row["C"].update(input_gaps=prior["input_gaps"], legacy=prior["legacy"])
    return rows


def santa() -> Doc:
    require(file_sha256(SANTA) == SANTA_PIN, "#100 過去の台帳変更")
    (old,) = read(SANTA)
    (item,) = [x for x in catalog(Path.cwd()) if x.number == 100]
    require(item.slug == old["slug"] == "santa-2023" and old["number"] == 100, "#100 所属")
    hashes: Doc = old["hashes"]
    for name, h in hashes.items():
        require(file_sha256(Path(name)) == h, "#100 証跡変更 " + name)
    a = Audit(Path.cwd(), item, "integrity", OPEN, "")
    logs(a)
    logs(a, export=True)
    d = a.directory
    p0 = read(d / "p0-submissions.json")
    sample = d / "data/sample_submission.csv"
    attempts: list[Doc] = p0["submissions"]
    reason = old["v3"]["reason"]
    require(
        p0["competition"] == item.slug
        and old["v3"]["external"] == "unavailable"
        and old["v3"]["holdout"] is True
        and reason.strip()
        and len(attempts) == 2
        and {x["ref"] for x in attempts} == {58879679, 60529634}
        and all(
            str(x["ref"]) in reason
            and x["status"] == "ERROR"
            and x["error"].strip()
            and x["total_bytes"] == sample.stat().st_size
            and score(x["public"]) is None
            and score(x["private"]) is None
            for x in attempts
        ),
        "採点不能記録",
    )
    plan = read(d / "selection-plan.json")
    config = plan["configuration"]
    selected = read(d / "selection.json")
    copy = read(d / "outputs/exports/outputs/runs/final/selection.json")
    require(
        selected == copy
        and selected["plan"] == plan
        and selected["winner"] == old["selection"]["winner"] == old["export_winner"] == "E05",
        "選定・export 不一致",
    )
    require(
        config["selection_scope"] == "development"
        and config["export"]["first_holdout_evaluation"] is True
        and config["export"]["frozen_development_choice"] is True,
        "隔離の事前固定",
    )
    require(
        old["external"]["classification"] == "alternative_verified"
        and not old["external"]["official"]
        and old["external"]["conditions"]["clean"] is True
        and old["requested_met"] is True,
        "過去の確認水準",
    )
    a.result.update(selection=old["selection"], export_winner=old["export_winner"])
    verify_replay(a, config, p0)
    replay = a.result["replay"]
    dev = read(d / "audit.json")["development"]["all"]["n"]
    require(
        replay == old["replay"]
        and (dev, replay["holdout"]["n"], replay["full"]["n"]) == (318, 80, 398),
        "分離・再生",
    )
    return dict(
        number="100",
        slug=item.slug,
        winner=selected["winner"],
        export="final",
        reason=reason,
        attempts=attempts,
        sample_sha256=p0["local_csv_sha256"],
        alternative=old["alternative"],
        development=dev,
        plan_scope=config["selection_scope"],
        export_contract=config["export"],
        replay=replay,
        ledger=SANTA.as_posix(),
        ledger_sha256=SANTA_PIN,
        hashes=hashes,
        official_score=None,
        hidden_test_verified=False,
    )


def classify(row: Doc, proof: Doc) -> str:
    n = row["number"]
    a, b, c = row["A"], row["B"], row["C"]
    require(
        row["final_verdict"] is None
        and a["status"] == "PASS"
        and a["eligible_ids"]
        and c["steps"]["R0"] == "PASS",
        "実施・R0 前提違反",
    )
    require(b["level"] in ("document", "receipt", "export_csv"), "未知の証拠水準")
    route, kind = b["route"], b["verification"]
    public, private = score(b["public"]), score(b["private"])
    if route == "reported":
        require(
            n not in CASES
            and n != "100"
            and row["historical"] == DONE
            and b["group"] == "公式記載"
            and row["provisional"] == "公式記載候補"
            and kind in ("final_official", "unverified")
            and private is not None
            and b["run"]
            and b["source"]
            and b["lines"],
            "公式記録の矛盾",
        )
        if kind == "final_official":
            require(
                b["proof"]["selected"] == b["run"]
                and b["proof"]["private"] == private
                and b["proof"]["public"] == public
                and b["proof"]["submission_id"] == b["submission_id"]
                and c["steps"]["R3"] == "PASS",
                "共通公式確認",
            )
        return OFFICIAL
    require(public is None and private is None, "非公式にスコア混入")
    if route == "local_replay":
        require(
            n == proof["number"] == "100"
            and row["slug"] == proof["slug"] == "santa-2023"
            and row["historical"] == OPEN
            and not row["work"]
            and kind == "alternative_verified"
            and b["group"] == row["provisional"] == "代替承認候補"
            and not b["submission_id"],
            "代替承認対象外",
        )
        require(
            b["run"] == b["proof"]["selected"] == proof["winner"] == "E05"
            and c["highest"] == "R4"
            and all(c["steps"][k] == "PASS" for k in policy.LEVELS)
            and proof["alternative"] == b["proof"]["alternative"]
            and all(
                proof["alternative"].get(k) is True for k in ("unavailable", "isolated", "replayed")
            ),
            "代替承認条件",
        )
        return APPROVED
    require(
        n in CASES and route == CASES[n][0] and kind == "unverified" and not b["proof"],
        "未審議経路",
    )
    if route in ("failed", "approval_pending"):
        require(
            row["historical"] == OPEN and b["group"] == row["provisional"] == "未達", "外部未達"
        )
        return PENDING
    require(
        row["historical"] == DONE and b["group"] == "代替審議" and row["provisional"] == "追加審議",
        "歴史的完了の保護",
    )
    return REVIEW


def decide(row: Doc, proof: Doc) -> Doc:
    n = row["number"]
    verdict = classify(row, proof)
    b, c, d = row["B"], row["C"], row["D"]
    issues: list[str] = []
    if verdict == OFFICIAL:
        why = {
            "document": "原資料に最終 Private 記載",
            "receipt": "最終値と構造化記録を照合",
            "export_csv": "最終値と提出CSVを結合",
        }[b["level"]]
        if b["verification"] == "final_official":
            why += "、共通公式確認済み"
        else:
            issues.append("共通の公式確認は未達")
    elif verdict == APPROVED:
        why = "E05 の代替3条件を確認。公式・隠しテスト採点なし"
    else:
        why = "歴史的完了を維持" if verdict == REVIEW else "外部未達を維持"
        issues.append(CASES[n][1])
    if c["file_gaps"]:
        issues.append(f"保存物{c['file_gaps']}参照が不足")
    if c["input_gaps"]:
        labels = {"match": "一致", "crlf": "改行差", "review": "要調査", "unverified": "未確認"}
        details = "、".join(f"{labels[k]}{v}件" for k, v in c["legacy"].items())
        issues.append(
            f"旧形式入力{c['input_gaps']}参照を共通検査で解決できず（関連入力の補助照合は{details}）"
        )
    if c["steps"]["R1"] == "FAIL":
        issues.append(
            {
                "041": "旧形式の重み参照。外部リビジョン未確認",
                "084": "旧提出参照と選定文書のバイト差。提出記録の一致まで",
            }[n]
        )
    if c["steps"]["R3"] == "FAIL":
        issues.append("選定文書と export のハッシュ不一致。改行差の診断のみで結合は未確認")
    if d["detail"]:
        issues.append(d["detail"])
    if d["control"]:
        issues.append("主評価から除く対照 " + d["control"])
    refs = [
        f"competitions/{n}-{row['slug']}/{b['source']}#L{re.split('[-,]', b['lines'])[0]}",
        f"tmp/audits/phase3b-{n}/ledger.json",
        f"{SOURCE.as_posix()}/provisional.json#{n}",
    ]
    if d["line"]:
        refs.append(f"{d['source']}#L{d['line']}")
    if verdict == APPROVED:
        refs.append("santa.json")
    return dict(
        number=n,
        slug=row["slug"],
        historical_status=row["historical"],
        audit_verdict=verdict,
        proposed_progress_status=DONE if verdict == APPROVED else row["historical"],
        decision_reason=why,
        evidence_references=refs,
        remaining_issues=issues,
        axes={k: row[k] for k in "ABCD"},
        work=row["work"],
    )


def metrics(rows: list[Doc]) -> Doc:
    unique(rows)
    require(rows, "空の台帳")
    base = policy.metrics(
        [
            dict(
                r["axes"],
                historical=r["historical_status"],
                provisional=r["audit_verdict"],
                delta=r["proposed_progress_status"],
            )
            for r in rows
        ]
    )
    groups = {
        k: base[k]
        for k in (
            *policy.LEVELS,
            "連続到達",
            "関連選定の補助一致",
            "評価上の注記",
            "外側検証の独立性",
        )
    }
    counts: Counter[str] = Counter()
    for r in rows:
        official = r["audit_verdict"] == OFFICIAL
        approved = r["audit_verdict"] == APPROVED
        b = r["axes"]["B"]
        for label, flag in [
            ("実験実施", r["axes"]["A"]["status"] == "PASS"),
            ("歴史的完了", r["historical_status"] == DONE),
            ("進捗完了案", r["proposed_progress_status"] == DONE),
            ("最終公式スコア記録", official),
            ("構造化提出証跡照合", official and b["level"] in ("receipt", "export_csv")),
            ("提出CSV結合確認", official and b["level"] == "export_csv"),
            ("厳密な共通公式確認", official and b["verification"] == "final_official"),
            ("代替評価承認", approved),
            ("公式記載または承認済み代替", official or approved),
        ]:
            counts[label] += int(flag)
    return dict(
        input_gaps=sum(r["axes"]["C"]["input_gaps"] for r in rows),
        file_gaps=sum(r["axes"]["C"]["file_gaps"] for r in rows),
        denominator=len(rows),
        numerators=counts,
        verdicts=Counter(r["audit_verdict"] for r in rows),
        groups=groups,
    )


def proposal(rows: list[Doc], text: str) -> str:
    changed = [r["number"] for r in rows if r["historical_status"] != r["proposed_progress_status"]]
    require(changed == ["100"], "変更対象")
    old = Counter(r["historical_status"] for r in rows)
    new = Counter(r["proposed_progress_status"] for r in rows)
    after = text
    for status in (DONE, OPEN):
        pattern = f"| {status} | {old[status]} |"
        require(text.count(pattern) == 1, "進捗集計")
        after = after.replace(pattern, f"| {status} | {new[status]} |")
    (line,) = [s for s in text.splitlines() if s.startswith("| 100 | ")]
    require(f"| {OPEN} |" in line, "旧状態")
    after = after.replace(line, line.replace(f"| {OPEN} |", f"| {DONE} | 代替評価承認。"))
    after = after.replace(
        "#088・#091・#100 は最終外部評価未達",
        "#100 は代替評価を承認。#088・#091 は最終外部評価未達",
    )
    after = after.replace(
        f"現行基準で完了{old[DONE]}件", f"監査前の完了{old[DONE]}件、代替承認後の完了{new[DONE]}件"
    ).replace(
        "公式採点率と再現性監査済み率は Phase 3 で確定する。",
        "Phase 3 の内部集計と Phase 5 の公表値は区別する。",
    )
    return "".join(
        difflib.unified_diff(
            text.splitlines(True), after.splitlines(True), "a/PROGRESS.md", "b/PROGRESS.md"
        )
    )


def render(rows: list[Doc], summary: Doc) -> str:
    lines = [
        "# Phase 3D.3　監査時点の100件の判定",
        "",
        "内部レビュー用。[定義・判断記録](audit-verdict.md)と[改善範囲](audit-improvement-scope.md)を併読する。",
        "",
        "## 内部集計",
        "",
        "|指標|分子 / 分母|割合|",
        "|---|---:|---:|",
    ]
    total = summary["denominator"]
    for k, v in summary["numerators"].items():
        lines.append(f"|{k}|{v} / {total}|{100 * v / total:.1f}%|")
    lines.extend(["", f"判定内訳と個別検査の分母は各{total}件。", "", "|項目|件数|", "|---|---|"])
    for k, values in [
        ("判定", summary["verdicts"]),
        *((k, v["counts"]) for k, v in summary["groups"].items()),
    ]:
        lines.append(
            f"|{k}|"
            + "、".join(f"{LABELS.get(name, name)} {count}" for name, count in values.items())
            + "|"
        )
    lines.extend(
        [
            "",
            f"保存物不足は{summary['file_gaps']}参照。別集計の旧形式入力不足は{summary['input_gaps']}参照。補助照合は不足以外の関連入力を含み、R1 の判定には用いない。",
            "",
            "## 個別判断",
            "",
            "番号は原資料へのリンク。未達は実装・学習完了、外部評価未達。C は R0 からの連続到達。独立性の包括確認は全件未達。",
            "",
            "|番号|履歴→案|監査判定|C|根拠|残課題・主張の限界|",
            "|---|---|---|---|---|---|",
        ]
    )
    for r in rows:
        prior = "完了" if r["historical_status"] == DONE else "未達"
        next_state = "完了" if r["proposed_progress_status"] == DONE else "未達"
        lines.append(
            f"|[{r['number']}](../{r['evidence_references'][0]})|{prior}→{next_state}|{LABELS[r['audit_verdict']]}|{r['axes']['C']['highest']}|{r['decision_reason']}|{'。'.join(r['remaining_issues']) or '上記の共通制約のみ'}|"
        )
    return "\n".join(lines) + "\n"


def publish(identifier: str, rows: list[Doc], proof: Doc, patch: str):
    require(re.fullmatch("[a-zA-Z0-9_-]+", identifier), "監査ID")
    dest = Path("tmp") / ("phase3d3-" + identifier)
    dest.mkdir(parents=True)
    summary = metrics(rows)
    ledger = dict(
        phase="3D.3",
        internal=True,
        source=SOURCE.as_posix(),
        source_complete_sha256=PIN,
        metrics=summary,
        rows=rows,
    )
    for name, data in [("verdict", ledger), ("santa", proof)]:
        (dest / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), "utf8", newline="\n"
        )
    (dest / "verdict.md").write_text(render(rows, summary), "utf8", newline="\n")
    (dest / "progress-proposal.diff").write_text(patch, "utf8", newline="\n")
    result = dict(
        code=file_sha256(Path(__file__)),
        outputs={p.name: file_sha256(p) for p in sorted(dest.iterdir())},
    )
    tmp = dest / "complete.partial"
    tmp.write_text(json.dumps(result, indent=2), "utf8")
    tmp.rename(dest / "complete.json")


def main(identifier: str):
    rows = source()
    proof = santa()
    decided = [decide(r, proof) for r in rows]
    patch = proposal(decided, Path("PROGRESS.md").read_text("utf8"))
    publish(identifier, decided, proof, patch)


if __name__ == "__main__":
    main(sys.argv[1])
