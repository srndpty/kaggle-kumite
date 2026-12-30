"""5A.3a 内部審議。固定した通常版からのみ生成する。"""

import argparse
import re
from collections import Counter
from pathlib import Path

from tools.phase5a.validation import Row, check, digest, dump, fingerprint, read, write_csv
from tools.phase5a3.citations import SPEC, editorial, notes, verify_rows

PLAN = Path("docs/phase5a-findings.md")
AUDIT = Path("docs/audit-verdict-inventory.md")
SOURCE_PIN = "5d746df7d75805ed8ec6119ae487819de5c876ceee60249f75b7b92294f632af"
MANIFEST = "0cb4663c5f34afb51b5c79b919938ddf28501e169594124a27f5e06e66c8672d"
SCOPE = (4, 7, 113, 77, 8, 9, 1, 12, 90, 97, 98, 63, 42, 57, 83, 73, 104, 112, 110)


def claims() -> Row:
    result: Row = {}
    for n, line in enumerate(PLAN.read_text("utf8").splitlines(), 1):
        if line.startswith("|F"):
            key, theme, k, level, claim, limit, action = line[1:-1].split("|")
            check(k not in result and key == f"F{len(result) + 1:02}", "主張重複・欠落")
            result[k] = dict(
                id=key,
                theme=int(theme),
                card=k,
                level=level,
                claim=claim,
                limit=limit,
                action=action,
                line=n,
            )
    check(
        list(result) == [f"K{i:03}" for i in SCOPE]
        and {x["theme"] for x in result.values()} == set(range(1, 9)),
        "審議範囲",
    )
    return result


def acceptance(rows: Row) -> Row:
    spec = verify_rows(rows)
    cases: Row = {
        key: rows[key.split("|", 1)[1]].get("raw") for key, (_, _, h) in spec.items() if h
    }
    deltas = rows["supplement/028-web-traffic-time-series-forecasting/P01--P02"]["fold_delta"]
    check([d > 0 for d in deltas] == [True, False, False, False, True], "起点反転")
    check(rows["100-santa-2023/replay/development/318/42"]["phase"] == "excluded", "E06選定外")
    audit = read(Path("competitions/019-rossmann-store-sales/audit-4e-r1.json"))
    windows = audit["windows"]
    check(audit["complete"] and len(windows) == 4 and windows[-1]["n"] == 101772, "4E")
    for target, w in zip(("F0", "F1", "F2", "pooled"), windows, strict=True):
        for design, key in (("stopping", "B_A"), ("refit", "C_A")):
            check(
                rows[f"019-rossmann-store-sales/{design}/cv/{target}/42"]["raw"] == w[key]["delta"],
                "窓対応",
            )
        check(
            w["C_A"]["pred_max"] == 0
            and w["path_match"]
            and (
                target == "pooled"
                or (
                    w["B_invariant"] is True
                    and w["A_rounds"] != w["A_shift_rounds"]
                    and w["A_shift_max"] > 0
                )
            ),
            "摂動",
        )
    cases["K113/windows"] = windows
    return cases


def scope(unit: Row, row: Row | None) -> tuple[str, str]:
    k, o = unit["card"], unit["owner"][:3]
    if unit["relation"] == "incomparable":
        return "除外", "設計上の対照のみ。" + unit["reason"]
    if k == "K008" and o == "019":
        return "診断", "暦打切りと補完をカード観測から参照。比較IDなし"
    if row is None and unit["status"] != "診断のみ":
        return "保留", unit["reason"] + "。個別比較の対応未確定"
    if (k, o) in {("K001", "060"), ("K083", "066"), ("K042", "080")} or (
        row and row["design"] in ("replay", "initial", "external-E04--P6B-r2")
    ):
        return "背景", "別機構・別対照。主張の独立した裏付けに算入しない"
    if row and (
        row["aggregation"] in ("fold", "window") or row["role"] in ("retry", "sensitivity")
    ):
        return "内訳", "同じ設計内のばらつき。独立件数から除外"
    if unit["relation"] == "unreviewed":
        return "記述限定", "数値と条件を参照。主張への支持は未審議"
    return "採用", unit["reason"]


def counts(v: Row, u: Row) -> Row:
    series = Counter(x["series"] for x in v["run_index"].values())
    check(series == {"legacy": 916, "phase4e": 3}, "系列")
    m = u["metrics"]
    sets = {k: set(x["members"]) for k, x in m.items()}
    check(
        sets["strict"] <= sets["receipt"] <= sets["private"]
        and sets["csv"] <= sets["receipt"]
        and sets["strict"].isdisjoint(sets["csv"]),
        "証拠包含",
    )
    check(
        sets["progress"] == sets["private"] | sets["alternative"] | sets["pending"]
        and len(sets["progress"])
        == sum(len(sets[k]) for k in ("private", "alternative", "pending")),
        "重複",
    )
    tests: Row = {}
    for line in AUDIT.read_text("utf8").splitlines():
        if re.match(r"^\|R[0-4]\|", line):
            tests[line[1:3]] = {
                s: int(n) for s, n in re.findall(r"(PASS|FAIL|UNVERIFIED) (\d+)", line)
            }
    check(len(tests) == 5 and all(sum(t.values()) == 100 for t in tests.values()), "個別検査")
    reached = Counter(x["reached"] for x in u["competitions"].values())
    return dict(
        metrics=m,
        individual=tests,
        continuous={k: reached[k] for k in tests},
        runs=series,
        designs=len({(x["owner"], x["design"]) for x in v["rows"].values()}),
        positions=len(v["rows"]),
        cards=len(v["cards"]),
        competitions=len(u["competitions"]),
    )


def build(v: Row, u: Row, idx: Row) -> Row:
    plans = claims()
    result: list[Row] = []
    rows: Row = {}
    inputs: Row = {}
    for k, plan in plans.items():
        card = v["cards"][k]
        source = Path(card["source"])
        check(digest(source) == card["sha256"], "カード指紋")
        plan.update(
            original=card["state"],
            owners=card["owners"],
            source=card["source"],
            sha256=card["sha256"],
            sections=card["sections"],
            evidence=card["evidence"],
            conditions=card["conditions"],
            limits=card["limits"],
            families=card["families"],
        )
        units = [x for x in v["coverage"] if x["card"] == k]
        check(
            {x["unit"] for x in units if x["unit"] in v["rows"]} == set(card["comparison_ids"])
            and {x["owner"] for x in units} == set(card["owners"]),
            "被覆欠落",
        )
        for unit in units:
            o, key = unit["owner"], unit["unit"]
            row = v["rows"].get(key)
            decision, reason = scope(unit, row)
            p = Path("competitions") / o / "report.md"
            inputs[p.as_posix()] = digest(p)
            result.append(
                dict(
                    **unit,
                    claim_id=plan["id"],
                    use=decision,
                    basis=reason,
                    report=p.as_posix(),
                    constraint=u["competitions"][o]["constraints"],
                )
            )
            if row:
                check(row["owner"] == o and k in row["review_cards"], "対応")
                rows[key] = row
    runs = {p: idx["Run"][p] for x in rows.values() for p in x["parents"]}
    # カード本文だけに現れる診断runも参照可能にする。比較には追加しない。
    for plan in plans.values():
        for item in plan["evidence"]:
            for key in item.get("parents", []):
                runs[key] = idx["Run"][key]
    for path in {x["source"] for x in runs.values()} | {
        str(PLAN),
        str(SPEC),
        "tools/phase5a3/citations.py",
        str(AUDIT),
        "competitions/019-rossmann-store-sales/audit-4e-r1.json",
        "docs/audit-phase4e-019-results.md",
        "docs/audit-verdict.md",
        "docs/phase5a-indicators.md",
    }:
        p = Path(path)
        inputs[p.as_posix()] = digest(p)
    check(
        len(result) == len({(x["card"], x["unit"]) for x in result}) == 160 and len(rows) == 144,
        "審議対象の重複・欠落",
    )
    check(
        len(v["edges"]) == len({(e["card"], e["comparison"]) for e in v["edges"]})
        and {(e["card"], e["comparison"]) for e in v["edges"] if e["card"] in plans}
        == {(e["card"], e["unit"]) for e in result if e["unit"] in rows},
        "関連差",
    )
    return dict(
        schema="internal-5a3a",
        base=MANIFEST,
        inputs=inputs,
        claims=plans,
        coverage=result,
        comparisons=rows,
        citations=editorial(rows, result, plans) + notes(plans),
        run_sources={k: x["source"] for k, x in runs.items()},
        counts=counts(v, u),
        candidates=v["decisions"],
        checks=acceptance(rows),
        uses=Counter(x["use"] for x in result),
        outside_reason="指定テーマと受け入れ例のカード範囲外。支持・反証の集計に用いない",
        outside=[x for x in v["edges"] if x["card"] not in plans],
    )


def generate(base: Path, out: Path) -> None:
    manifest = base / "complete.json"
    check(digest(manifest) == MANIFEST, "5A.2c 通常版指紋")
    for name, h in read(manifest).items():
        check(digest(base / name) == h, "入力差 " + name)
    v, u, i = [read(base / (s + ".json")) for s in ("report", "validation", "index")]
    data = build(v, u, i)
    check(fingerprint(data["inputs"]) == SOURCE_PIN, "調査原資料の差")
    data["generator"] = digest(Path(__file__))
    out.mkdir()
    dump(out / "findings.json", data)
    write_csv(out / "citations.csv", data["citations"])
    write_csv(out / "scope.csv", data["coverage"])
    write_csv(out / "claims.csv", list(data["claims"].values()))
    dump(out / "complete.json", {p.name: digest(p) for p in sorted(out.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate(args.base, args.out)
