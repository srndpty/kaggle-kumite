"""比較に使う原表の構造と選定根拠。"""

import re
import tomllib
from pathlib import Path
from statistics import fmean

from tools.phase5a.build import Row, check, digest, read


def cite(
    path: str, kind: str, *lines: int, pointer: str | None = None, end: int | None = None
) -> Row:
    return dict(path=path, kind=kind, lines=list(lines), end=end, pointer=pointer)


def cells(lines: list[str], n: int) -> list[str]:
    line = lines[n - 1]
    check(line.startswith("|") and line.endswith("|"), "表の範囲")
    return [v.strip() for v in line[1:-1].split("|")]


def table(lines: list[str], header: int, names: str, keys: dict[int, str]) -> list[list[str]]:
    columns = names.split("|")
    check(cells(lines, header) == columns, "列構成")
    sep = cells(lines, header + 1)
    check(len(sep) == len(columns) and all(re.fullmatch(":?-+:?", v) for v in sep), "区切り")
    result: list[list[str]] = []
    for n, key in keys.items():
        row = cells(lines, n)
        check(len(row) == len(columns) and row[0] == key, "行ID")
        result.append(row)
    return result


def hierarchy(lines: list[str], owner: str, metric: str, pair: list[str], n: int) -> list[float]:
    signature = {
        12: ("021", "WRMSSE", ["E00", "E01-r2"], "季節ナイーブから全系列共通 LightGBM"),
        14: ("022", "WSPL", ["E01", "E02"], "系列別の較正から階層内の残差共有"),
    }
    num, m, ids, change = signature[n]
    line = lines[n - 1]
    check(
        (owner[:3], metric, pair) == (num, m, ids)
        and line.startswith("#" + num + " ")
        and change in line
        and "・".join(ids) in lines[33 + n // 2 - 6],
        "階層の比較方向",
    )
    (found,) = re.findall("商品×店舗の " + metric + r" が (\d+\.\d{5}) から (\d+\.\d{5})", line)
    check(float(found[0]) > float(found[1]) and "下がった" in line, "階層の方向")
    return list(map(float, found))


def supplement(
    lines: list[str], tag: str, ids: list[str], metric: str, positions: list[int]
) -> list[float]:
    if tag == "old_labels":
        check(
            ids == ["E00", "E03"]
            and metric == "reader-linkage-proxy-v2"
            and positions == [64, 67]
            and any(metric in line for line in lines[:61]),
            "旧正解",
        )
        rows = table(
            lines,
            62,
            "Run|変更|Pooled|Fold 0|Fold 1|Fold 2|旧正解での感度分析",
            {64: "E00", 67: "E03"},
        )
        return [float(x[-1]) for x in rows]
    check(
        ids == ["E02", "E04"]
        and metric == "macro_average_precision"
        and positions == [14, 16]
        and "3クラス平均 AP" in lines[6],
        "AP",
    )
    rows = table(
        lines,
        10,
        "run|全体|StartHesitation|Turn|Walking|tDCS FOG 平均|DeFOG 平均",
        {14: "E02 過去1秒", 16: "E04 過去3秒"},
    )
    return [float(x[2]) for x in rows]


def dropout(
    idx: Row, owner: str, lines: list[str], ids: list[str], metric: str
) -> tuple[list[list[float]], list[str]]:
    check(ids == ["E03-r2-pkg", "E03-dropout"] and metric == "character micro-F1", "提出方向")
    rows = table(
        lines,
        55,
        "Kaggle Late Submission|修正前 F01|修正後 F02|差",
        {57: "Public micro-F1", 58: "Private micro-F1"},
    )
    values = [list(map(float, row[1:3])) for row in rows]
    reasons: list[str] = []
    for j, file in enumerate(("submission-audit.json", "submission-audit-dropout.json")):
        p = f"competitions/{owner}/{file}"
        data = read(Path(p))
        eid = f"F0{j + 1}"
        check(
            data["export_id"] == eid
            and data["cv_run_id"] == ids[j]
            and data["competition_id"] == owner[:3]
            and data["status"] == "COMPLETE",
            "提出対応",
        )
        for axis, side in enumerate(("public", "private")):
            check(
                values[axis][j] == data[side + "_score"]
                and abs(values[axis][1] - values[axis][0] - float(rows[axis][3])) < 1e-9,
                "提出表の差",
            )
        ev = idx["Evidence"][p]
        exp = idx["Export"].get(owner + "/export/" + eid, {})
        if (
            ev["status"] not in ("OBSERVED", "MATCH")
            or digest(Path(p)) != ev["actual"]
            or exp.get("cv") != ids[j]
            or exp.get("bundle") != "MATCH"
            or exp.get("selection_bytes", {}).get("status") == "FAIL"
        ):
            reasons.append(eid + "提出・export未確認")
    return values, reasons


def diagnostic(lines: list[str], spec: Row) -> list[list[float]]:
    check(
        spec["runs"] == ["E00-d1", "E02-r3"]
        and spec["exports"] == ["F02", "F01"]
        and spec["cv"] == ["E00-r3", "E02-r3"],
        "診断方向",
    )
    rows = table(
        lines,
        30,
        "提出|OOF AUC|Public AUC|Private AUC|OOF − Private",
        {33: "F02 = E00-d1（文字 n-gram）", 32: "F01 = E02-r3（NLL）"},
    )
    check("選定外の診断" in lines[27] and "学習し直し" in lines[27], "診断時期")
    return [[float(r[j]) for r in rows] for j in (1, 2, 3)]


def rule(idx: Row, owner: str, s: Row, rows: list[Row]) -> Row:
    root = Path("competitions") / owner
    metric = s["metric"]
    basis = s["selection"]
    unknown = dict(
        status="UNVERIFIED",
        reason="採用規則の独立照合なし。集約は原報告に基づく対応案",
        source=cite((root / "report.md").as_posix(), "report", int(s["lines"].split("-")[0])),
    )
    if metric == "pearson" and (root / "selection-p6.toml").exists():
        pair = s["pairs"][0]
        suffix = "-p6r2" if pair["baseline"][0].endswith("-p6r2") else ""
        p = root / ("selection-p6.toml" if suffix else "selection.toml")
        doc = tomllib.loads(p.read_text("utf8"))
        check(
            s.get("rule") == "ordered_tolerance"
            and doc["score_basis"] == basis == "mean_fold"
            and doc["metric"] == metric
            and doc["higher_is_better"] is s["maximize"]
            and doc["tolerance"] == 0.002
            and s.get("also_pooled"),
            "選定条件",
        )
        scores: dict[str, float] = {}
        for rid in doc["candidates"]:
            name = rid + suffix
            (parent,) = [
                k for k, v in idx["Run"].items() if v["owner"] == owner and v["run"] == name
            ]
            scores[name] = fmean(
                e["value"]
                for e in idx["Evaluation"].values()
                if e["parent"] == parent
                and e["point"] == "recorded"
                and e["target"].startswith("fold-")
            )
        winner = next(k for k, x in scores.items() if max(scores.values()) - x <= doc["tolerance"])
        check(
            winner == "E01" + suffix
            and all(pair[t][0] in scores for t in ("baseline", "candidate"))
            and "fold 平均 Pearson" in (root / "report.md").read_text("utf8").splitlines()[6],
            "選定勝者",
        )
        for rec in idx["Selection"].values():
            if rec["owner"] == owner and rec.get("winner") in scores:
                check(rec["winner"] == winner and rec["basis"] == basis, "保存選定")
        return dict(
            status="DOCUMENT",
            rule=s["rule"],
            winner=winner,
            tolerance=doc["tolerance"],
            scores=scores,
            source=cite(p.as_posix(), "toml", pointer="score_basis"),
            sha256=digest(p),
        )
    if metric not in ("normalized_gini", "macro_auc") or owner[:3] not in ("002", "041"):
        return unknown
    three = metric == "normalized_gini"
    seeds = [42, 43, 44] if three else [42, 43]
    expected = "majority_positive_mean" if three else "both_positive"
    p = root / "README.md"
    text = p.read_text("utf8").splitlines()
    n = 36 if three else 43
    check(
        s.get("rule") == expected
        and basis == "mean_fold"
        and ("fold平均Gini" if three else "fold平均macro AUC") in text[n - 1]
        and ("3 seedの平均差が正かつ2 seed以上で改善" if three else "seed42・43の両方で改善")
        in text[n + 1],
        "選定条件",
    )
    values = [v for v in rows if v["aggregation"] == basis]
    check([v["seed"] for v in values] == seeds, "選定seed")
    gains = [v["gain"] for v in values]
    if not three and s["pairs"][0]["candidate"][0] == "E03":
        return dict(
            status="DOCUMENT",
            rule="P4確認・最終採否には不使用",
            source=cite(p.as_posix(), "README", 45, 101, 141),
        )
    accepted = sum(x > 0 for x in gains) >= 2 and fmean(gains) > 0
    check(accepted and idx["AuditVerdict"][owner]["external"]["cv"] == "E06", "採用記録")
    return dict(
        status="DOCUMENT",
        rule=expected,
        seeds=seeds,
        gains=gains,
        accepted=accepted,
        source=cite(p.as_posix(), "README", n, n + 2),
        sha256=digest(p),
    )
