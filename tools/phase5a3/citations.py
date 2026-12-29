"""分析上の審議と原稿への引用は別々に記録する。"""

import json
from pathlib import Path

from tools.phase5a.validation import Row, check, fingerprint, read

SPEC = Path("tools/phase5a3/citations.json")
PIN = "d32c4e3b4b0e055f0e886f28262075ee01d7760db4a08e64141d4b85596fcc01"


def binding(x: Row) -> Row:
    return {
        k: x.get(k)
        for k in (
            "id",
            "parents",
            "series",
            "seed",
            "target",
            "aggregation",
            "metric",
            "maximize",
            "values",
            "raw",
            "fold_delta",
            "runs",
        )
    }


def verify_rows(rows: Row) -> Row:
    expected = read(SPEC)
    check(fingerprint(expected) == PIN, "掲載対応表")
    for pair, (_, _, h) in expected.items():
        if h:
            k = pair.split("|", 1)[1]
            check(k in rows and fingerprint(binding(rows[k])) == h, "掲載観測差 " + pair)
    return expected


def editorial(rows: Row, units: list[Row], plans: Row) -> list[Row]:
    specs = verify_rows(rows)
    entries: list[Row] = []
    for u in units:
        f, k = u["claim_id"], u["unit"]
        role, p, _ = specs.pop(f + "|" + k, ("掲載対象外", None, None))
        x = rows.get(k, {})
        card = plans[u["card"]]
        entries.append(
            dict(
                claim=f,
                id=f + "|" + k,
                owner=u["owner"],
                role=role,
                use=u["use"],
                relation=u["relation"],
                unit=k,
                source=u["sources"],
                lines=card["sections"]["観測"]["items"],
                comparison=x.get("id"),
                runs=x.get("parents", []),
                series=x.get("series", "note"),
                position=x.get("target") or x.get("aggregation"),
                seed=x.get("seed") if not x.get("runs") else x["runs"][0]["seed"],
                metric=x.get("metric"),
                maximize=x.get("maximize"),
                values=x.get("values"),
                delta=x.get("raw"),
                precision=p,
                display=None if p is None or x.get("raw") is None else format(x["raw"], f".{p}f"),
            )
        )
    check(not specs, "掲載参照欠落")
    for f, n, b, c, p, role in [
        ("F01", 1, "E13", "E11", 4, "制約"),
        ("F02", 19, "E02", "E04", 6, "主要根拠"),
        ("F02", 19, "E02R", "E04R", 6, "反例"),
        ("F02", 24, "E02", "E04", 6, "条件"),
        ("F02", 24, "E02R", "E04R", 6, "条件"),
        ("F05", 19, "E03", "E06", 4, "背景"),
        ("F05", 19, "E06", "E07", 4, "主要根拠"),
        ("F05", 19, "E07", "E08", 4, "主要根拠"),
        ("F06", 19, "E09", "E11-r2", 4, "制約"),
        ("F11", 28, "E00", "E03", 3, "制約"),
    ]:
        owner = next(u["owner"] for u in units if u["owner"].startswith(f"{n:03}-"))
        path = Path("competitions") / owner / "experiments.jsonl"
        log = {
            row["run_id"]: (line, row)
            for line, row in enumerate(map(json.loads, path.read_text("utf8").splitlines()), 1)
        }
        runs = [b, c]
        left, right = [log[j][1] for j in runs]
        check(
            all(left[t] == right[t] for t in ("metric", "seed", "split_hash", "data_hash")),
            "分割内比較",
        )
        values = [left["oof_score"], right["oof_score"]]
        change = values[1] - values[0]
        key = f"{f}|{owner}/{b}--{c}"
        entries.append(
            dict(
                id=key,
                unit=key,
                claim=f,
                owner=owner,
                role=role,
                use="追加照合",
                relation="diagnostic",
                source=[dict(path=path.as_posix(), line=log[j][0]) for j in runs],
                comparison=None,
                runs=[owner + "/legacy/None/" + j for j in runs],
                series="cv",
                position=left["split_version"],
                seed=left["seed"],
                metric=left["metric"],
                maximize=left["greater_is_better"],
                values=values,
                delta=change,
                precision=p,
                display=format(change, f".{p}f"),
            )
        )
    return entries


def notes(plans: Row) -> list[Row]:
    """原資料の表示値だけが根拠の診断。表示値から未丸め差を推定しない。"""
    result: list[Row] = []
    for card, n, line, position, metric, runs, values, precision, role in [
        ("K007", 19, 12, "時系列・ランダム共通", "行数", "E02 E02R", [101772], 0, "条件"),
        ("K007", 24, 20, "時系列・ランダム共通", "行数", "E02 E02R", [80283], 0, "条件"),
        ("K008", 19, 12, "テスト", "次の祝日不明率%", "E03", [93.4], 1, "条件"),
        ("K001", 1, 13, "入れ子検証", "logloss", "", [0.49015, 0.46931], 5, "主要根拠"),
        ("K001", 19, 23, "疑似テスト", "RMSPE", "E09", [0.1128, 0.1088], 4, "反例"),
        ("K001", 27, 30, "Public", "Pearson", "E01-p6 F00", [0.07353, 0.07710], 5, "条件"),
        ("K001", 27, 30, "Private", "Pearson", "E01-p6 F00", [0.07016, 0.06538], 5, "反例"),
        (
            "K063",
            71,
            12,
            "境界5画素",
            "誤分類率%",
            "E00-final E02-final",
            [18.17, 15.45],
            2,
            "条件",
        ),
        ("K063", 78, 18, "脾臓", "Dice差", "E00 E01", [-0.0571], 4, "制約"),
        ("K063", 78, 18, "学習条件", "batch size", "E00 E01", [8, 4], 0, "制約"),
        ("K063", 80, 16, "撮像日・臓器", "HD", "E00 E03", [0.86223, 0.85348], 5, "反例"),
        ("K042", 72, 14, "空マスク", "誤検出率%", "E04", [0.64], 2, "主要根拠"),
        ("K042", 72, 14, "小欠陥", "全見逃し率%", "E04", [36.92], 2, "制約"),
        ("K104", 39, 17, "頻度変更", "MAP@3差", "P04", [-0.04544], 5, "制約"),
    ]:
        plan = plans[card]
        path = plan["source"]
        text = (
            Path(path).read_text("utf8").splitlines()[line - 1].replace("−", "-").replace(",", "")
        )
        check(all(format(v, f".{precision}f") in text for v in values), f"記載値 {card} {line}")
        key = f"{plan['id']}|{n:03}/{card}/{line}/{position}/{metric}"
        result.append(
            dict(
                id=key,
                unit=key,
                claim=plan["id"],
                owner=next(o for o in plan["owners"] if o.startswith(f"{n:03}-")),
                role=role,
                use="表示値",
                relation="diagnostic",
                source=[dict(path=path, line=line)],
                comparison=None,
                runs=runs.split(),
                series="note",
                position=position,
                metric=metric,
                seed=None,
                values=values,
                delta=None,
                precision=precision,
            )
        )
    return result
