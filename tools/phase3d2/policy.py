"""Phase 3D.2 判定案。既存台帳を読むだけで検査・学習・提出は起動しない。"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from kumite.audit.cli import catalog, progress
from kumite.audit.external import score
from kumite.provenance import file_sha256

Doc = dict[str, Any]
B = Path("tmp/phase3b-rv-final/index.json")
C = Path("tmp/phase3c-rev2/index.json")
D = Path("tmp/phase3d-d31-review/review.json")
PINS = {
    B: "7a83dbd5ec2d75697331c58072eb010d15d8202169443f277af6d77d4f0d4ae0",
    C: "2f1291292dee375113c73f9d0921668bec1996b24159123d3563180084bb537c",
    D: "464528b0ea0ddef32bcf22b23aeeb20da047d7655b6955de2659290fe6442314",
}
PASS = "PASS"
UNKNOWN = "UNVERIFIED"
LEVELS = ("R0", "R1", "R2", "R3", "R4")
EXTERNAL = {
    "reported": "公式記載",
    "runtime": "代替審議",
    "public_labels": "代替審議",
    "cli_only": "代替審議",
    "local_replay": "代替審議",
    "approval_pending": "未達",
    "failed": "未達",
}
# 個別資料を読んで特定した論点。行番号は report.md、対象は記載範囲に限る。
FLAGS = {
    1: ("外側利用", 49, "E09・E10 の漏洩経路と nested 再測定を区別。LightGBM は外側で停止。"),
    2: ("外側利用", 13, "検証 fold で停止。3 seed の比較でも停止依存は残る。"),
    3: ("選定制約", 43, "選定監査記録は採点後に作成。"),
    4: ("外側利用", 9, "検証で停止。顧客間依存や時点の制約も残る。"),
    12: ("選定制約", 63, "外部評価後に保存予測から選定記録を再作成。"),
    19: ("外側利用", 16, "3窓の検証で停止。全行再学習の提出とは手順が異なる。"),
    24: ("検査未完", 36, "予約時刻の摂動は原本不足。E05L は漏洩対照。"),
    28: ("選定制約", 47, "P02 は内側の停止指標も変更。損失単独の効果は未分離。"),
    45: ("選定制約", 64, "外部評価判明後の選定記録。"),
    54: ("選定制約", 25, "提出は E05、E05-r2 は再評価のみ。"),
    60: ("対照あり", 23, "運転手単位の主評価と画像ランダム分割の対照を分離。"),
    66: ("選定制約", 396, "P6 候補内容の差し替え等。段階選定の数値再現と事前固定を区別。"),
    70: ("選定制約", 49, "提出後の選定監査。重複グループ除外集計は事後診断。"),
    78: ("分割制約", 10, "ドナー代理群による分割。本人単位の独立性は未確認。"),
    92: ("検査未完", 0, "合成テストの差はラベル不変対照でも発生。原因は未確定。"),
    94: (
        "選定制約",
        31,
        "最終計画は E07 実行後。P3 後の Private 観測が P4 以降の方針に影響した可能性は未確認。",
    ),
    98: ("外側利用", 28, "既存10件で外側の停止・最良 epoch 選択。P6B の小差に注意。"),
}
CONTROLS = {
    19: "時間順に対するランダム分割",
    24: "E05L とランダム分割",
    60: "画像単位ランダム分割",
    98: "E02-rand",
}
BACKLOG = {"A": {78, 91, 88}, "B": {17, 43, 76}, "E": {1, 19}}


def require(ok: object, why: str):
    if not ok:
        raise ValueError(why)


def read(p: Path) -> Any:
    return json.loads(p.read_bytes())


def external(c: Doc, d: Doc) -> str:
    route = d["route"]
    kind = d["evidence"]
    require(route in EXTERNAL and c["route"] == route and c["verification"] == kind, "外部経路")
    private, public = score(c["private"]), score(c["public"])
    if route == "reported":
        require(
            kind in ("unverified", "final_official") and private is not None,
            "公式記載",
        )
        if kind == "final_official":
            require(
                d["proof"]["selected"] == c["run"]
                and d["proof"]["submission_id"] == c["receipt"]["id"]
                and d["proof"]["private"] == private
                and d["proof"]["public"] == public,
                "公式照合",
            )
    else:
        require(public is None and private is None, "非公式経路にスコア")
        if kind == "alternative_verified":
            proof = d["proof"]
            require(
                route == "local_replay"
                and proof["selected"] == c["run"]
                and all(
                    proof["alternative"].get(k) is True
                    for k in ("unavailable", "isolated", "replayed")
                ),
                "代替条件",
            )
            return "代替承認候補"
        require(kind == "unverified", "未知の確認水準")
    return EXTERNAL[route]


def combined(*values: str) -> str:
    for status in ("ERROR", "FAIL"):
        if status in values:
            return status
    return PASS if all(x == PASS for x in values) else UNKNOWN


def levels(r0: str, checks: Doc, checked: int, proof: bool) -> Doc:
    r1 = combined(checks["integrity"], PASS if checked > 0 else UNKNOWN)
    r2 = combined(checks["selection"], checks["rescore"])
    r3 = combined(
        checks["selection"], checks["export"], checks["external"], PASS if proof else UNKNOWN
    )
    states = dict(R0=r0, R1=r1, R2=r2, R3=r3, R4=combined(checks["analysis"]))
    highest = UNKNOWN
    for key in LEVELS:
        if states[key] != PASS:
            break
        highest = key
    return dict(steps=states, highest=highest)


def auxiliary(b: Doc, c: Doc) -> list[Doc]:
    # 最終構成に結び付く選定文書だけ。段階評価はその段階まで。
    binding = c["binding"]
    hashes = {h for _, _, h in binding["selectors"]}
    matched = {v["run"]: v["split"] for v in b["scores"] if v["status"] == "match"}
    out: list[Doc] = []
    for record in b["receipts"]:
        if record["status"] != "match" or record["recalculated"] != "match":
            continue
        winner = record["winner"]
        names = record["runs"]
        if (
            winner == binding["cv"]
            and winner in names
            and record["sha256"] in hashes
            and set(names) <= matched.keys()
        ):
            out.append(
                dict(
                    path=record["path"],
                    winner=winner,
                    sha256=record["sha256"],
                    splits=sorted({matched[name] for name in names}),
                )
            )
    return out


def evidence(n: int, b: Doc, c: Doc) -> tuple[str, str, list[str]]:
    p = Path(f"tmp/audits/phase3b-{n:03}/ledger.json")
    require(file_sha256(p) == c["ledger_sha256"], "個別台帳変更")
    (old,) = read(p)
    require(
        (old["number"], old["slug"], len(old["runs"])) == (n, c["slug"], b["runs"]), "個別台帳所属"
    )
    root = Path("competitions") / f"{n:03}-{c['slug']}"
    log, report = root / "experiments.jsonl", root / "report.md"

    def state(path: Path) -> str:
        if not path.is_file() or not path.read_bytes().strip():
            return UNKNOWN
        return PASS if file_sha256(path) == old["hashes"][path.as_posix()] else "FAIL"

    log_state = combined(state(log), b["checks"]["runs"])
    experiments = {
        r["id"]
        for r in old["runs"]
        if r["role"] not in ("dummy", "baseline_submission", "diagnostic")
        and not r["full_refit"]
        and type(r["score"]) in (int, float)
        and math.isfinite(r["score"])
    }
    eligible: list[str] = []
    if log_state == PASS:
        records: list[Doc] = list(map(json.loads, log.read_bytes().splitlines()))
        ids = {r["run_id"] for r in records}
        require(
            len(records) == len(ids) == len(old["runs"]) and ids == {r["id"] for r in old["runs"]},
            "run ID 不一致・重複",
        )
        folds = {r["run_id"] for r in records if r["fold_scores"]}
        require(len(folds) == b["fold_runs"], "fold 記録数")
        eligible = sorted(experiments & folds)
    return (
        combined(log_state, PASS if eligible else UNKNOWN),
        combined(state(report), log_state),
        eligible,
    )


def assess(b: Doc, c: Doc, d: Doc, a: str, r0: str, eligible: list[str] | None = None) -> Doc:
    n = b["number"]
    require(
        d["final_verdict"] is None
        and b["checks"] == d["checks"]
        and b["contract"] == d["contract"]
        and c["run"] == d["run"]
        and c["level"] == d["level"],
        "監査結果の混在",
    )
    route = external(c, d)
    repro = levels(r0, d["checks"], b["checked"], bool(d["proof"]))
    flag, line, detail = FLAGS.get(n, ("未確認", 0, ""))
    source = f"competitions/{c['number']}-{c['slug']}/report.md"
    if n == 92:
        source, line = "docs/audit-phase3b.md", 89
    work = [code for code, items in BACKLOG.items() if n in items]
    if d["file_gaps"]:
        work.append("C")
    if d["failures"]:
        work.append("D")
    proposed = {
        "公式記載": "公式記載候補",
        "代替承認候補": "代替承認候補",
        "代替審議": "追加審議",
        "未達": "未達",
    }[route]
    if a != PASS or r0 != PASS:
        proposed = "実施証跡保留"
    previous = d["historical"]
    delta = (
        ("維持候補" if proposed == "公式記載候補" else "完了再審議")
        if previous == "完了"
        else ("未達継続" if proposed == "未達" else "変更審議")
    )
    return dict(
        number=c["number"],
        slug=c["slug"],
        historical=previous,
        provisional=proposed,
        delta=delta,
        final_verdict=None,
        A=dict(status=a, eligible_ids=eligible or [], logs=b["runs"], contract=d["contract"]),
        B=dict(
            group=route,
            route=c["route"],
            level=d["level"],
            verification=d["evidence"],
            run=d["run"],
            public=score(c["public"]),
            private=score(c["private"]),
            submission_id=c.get("receipt", {}).get("id") or c.get("ref") or None,
            source=c["document"],
            lines=c["lines"],
            proof=d["proof"],
        ),
        C=dict(
            **repro,
            common=d["checks"],
            file_gaps=d["file_gaps"],
            supplement=d["supplement"],
            matched=d["matched"],
            fold_runs=d["fold_runs"],
            auxiliary_selection=auxiliary(b, c),
        ),
        D=dict(
            flag=flag,
            detail=detail,
            source=source if line else None,
            line=line or None,
            control=CONTROLS.get(n),
            independence="外側利用確認" if flag == "外側利用" else UNKNOWN,
        ),
        work=sorted(work),
    )


def collect() -> list[Doc]:
    for path, h in PINS.items():
        require(file_sha256(path) == h, "監査台帳変更")
    scope = catalog(Path.cwd())
    text = Path("PROGRESS.md").read_text("utf8")
    require(sorted(x.number for x in scope) == list(range(1, 101)), "カタログ")

    def keyed(p: Path) -> dict[int, Doc]:
        rows = read(p)
        index = {int(x["number"]): x for x in rows}
        require(len(rows) == len(index) == len(scope), "重複・欠落")
        return index

    bs, cs, ds = map(keyed, (B, C, D))
    out: list[Doc] = []
    for item in sorted(scope, key=lambda x: x.number):
        i = item.number
        b, c, d = bs[i], cs[i], ds[i]
        historical = progress(item, text)[0]
        require(
            historical
            and all(x["slug"] == item.slug and x["historical"] == historical for x in (b, c, d)),
            "所属・当時の判定",
        )
        out.append(assess(b, c, d, *evidence(i, b, c)))
    return out


def metrics(rows: list[Doc]) -> Doc:
    # 集計単位はコンペ。重なる指標は合算しない。
    size = len(rows)
    groups: Doc = {}

    def count(axis: str, values: list[str]):
        groups[axis] = dict(denominator=size, counts=dict(sorted(Counter(values).items())))

    count("実験実施", [r["A"]["status"] for r in rows])
    count("当時の契約", [str(r["A"]["contract"]) for r in rows])
    count("外部評価", [r["B"]["group"] for r in rows])
    count("共通確認", [r["B"]["verification"] for r in rows])
    count(
        "公式記載の照合",
        [r["B"]["level"] if r["B"]["group"] == "公式記載" else "公式記載なし" for r in rows],
    )
    for k in LEVELS:
        count(k, [r["C"]["steps"][k] for r in rows])
    count("連続到達", [r["C"]["highest"] for r in rows])
    count(
        "関連選定の補助一致", ["あり" if r["C"]["auxiliary_selection"] else "未確認" for r in rows]
    )
    count("評価上の注記", [r["D"]["flag"] for r in rows])
    count("外側検証の独立性", [r["D"]["independence"] for r in rows])
    count("歴史的判定と暫定案", [r["historical"] + " → " + r["provisional"] for r in rows])
    count("歴史的判定との差", [r["delta"] for r in rows])
    return groups


def render(rows: list[Doc], groups: Doc) -> str:
    lines = [
        "# Phase 3D.2　暫定判定一覧",
        "",
        "[判定基準](final-verdict-policy.md)・[改善候補](final-verdict-backlog.md)。内部審議用。歴史的な判定は保持し、最終判定は全件保留。",
        "",
        "## 指標別の内訳",
        "",
        "分母は各行の現行コンペ数。分子は区分ごとの件数。同じ案件が異なる軸に現れるため行間の合計は取らない。",
        "",
        "|指標|分母|分子|",
        "|---|---:|---|",
    ]
    for name, g in groups.items():
        values = "、".join(f"{k} {v}" for k, v in g["counts"].items())
        lines.append(f"|{name}|{g['denominator']}|{values}|")
    lines.extend(
        [
            "",
            "## コンペ別の根拠",
            "",
            "番号から評価資料へ移動できる。C の5文字は R0〜R4 の個別状態で、○ は PASS、× は FAIL、? は UNVERIFIED、! は ERROR。補助は最終構成に関係する選定文書の一致数。履歴の「未達」は実装・学習完了、外部評価未達。",
            "",
            "|番号・slug|履歴|暫定案|A|B 経路・証拠|C 到達・個別|補助|D 注記|改善|",
            "|---|---|---|---|---|---|---:|---|---|",
        ]
    )
    marks = {"PASS": "○", "FAIL": "×", "UNVERIFIED": "?", "ERROR": "!"}
    for r in rows:
        n = r["number"]
        a, b, c, d = (r[k] for k in "ABCD")
        ref = f"../competitions/{n}-{r['slug']}/{b['source']}#L{re.split('[-,]', b['lines'])[0]}"
        history = "完了" if r["historical"] == "完了" else "未達"
        status = "".join(marks[c["steps"][k]] for k in LEVELS)
        label = b["verification"] if b["verification"] != "unverified" else b["route"]
        detail = f"[{d['flag']}](../{d['source']}#L{d['line']})" if d["line"] else d["flag"]
        lines.append(
            f"|[{n} {r['slug']}]({ref})|{history}|{r['provisional']}|{a['status']}|{label} / {b['level']}|{c['highest']} {status}|{len(c['auxiliary_selection'])}|{detail}|{' '.join(r['work'])}|"
        )
    return "\n".join(lines) + "\n"


def main(identifier: str):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", identifier), "出力ID")
    dest = Path("tmp") / ("phase3d2-" + identifier)
    dest.mkdir(parents=True)
    rows = collect()
    groups = metrics(rows)
    (dest / "provisional.md").write_text(render(rows, groups), "utf8", newline="\n")
    payload = dict(
        stage="3D.2",
        decision="provisional",
        inputs={
            p.as_posix(): file_sha256(p)
            for p in [*PINS, Path("catalog/kaggle100_catalog.csv"), Path("PROGRESS.md")]
        },
        script=file_sha256(Path(__file__)),
        metrics=groups,
        rows=rows,
    )
    (dest / "provisional.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), "utf8", newline="\n"
    )
    hashes = {p.name: file_sha256(p) for p in sorted(dest.iterdir())}
    (dest / "complete.json").write_text(json.dumps(hashes, indent=2), "utf8")


if __name__ == "__main__":
    main(sys.argv[1])
