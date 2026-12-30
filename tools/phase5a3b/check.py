"""標準ライブラリだけで候補版全体を検査。"""

import argparse
import hashlib
import html
import json
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote

Row = dict[str, Any]
FILE = "snapshot.json"
TEXT_PIN = "e6c5fcd258ba9e73691b2373b143ec16ff36ffa700c86701605d2e64a61a51c8"
PIN = "a3cb1376151cd0646db16e655a17a76c65acde8c8e5bac68991015d3f38e216a"
SCHEMA = {
    "competitions": "id title detail status reason? private:n? source",
    "knowledge_cards": "id title detail claim? source",
    "findings": "id card topic statement limit action level featured:b source",
    "observations": "id claim competition source role series position metric direction precision:i seed:i? baseline? candidate? left:n? right:n? delta:n? effect evaluation form zero",
    "indicators": "id label numerator:i denominator:i? source",
    "sources": "id label",
    "taxonomy": "id theme task method caution",
}


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean(s: str) -> None:
    need(0 < len(s) <= 360, "文字長")
    for _ in range(5):
        t = unicodedata.normalize("NFKC", html.unescape(unquote(s)))
        if t == s:
            break
        s = t
    else:
        raise ValueError("多重符号化")
    need(not any(unicodedata.category(c).startswith("C") for c in s), "制御文字")
    need(
        not re.search(
            r"(?i)(?:\\|//|(?:^|[\s:(])/(?:[\w.-]+)|[a-z]:/|[a-z][\w+.-]*:(?! )|(?:\.\./|~/)|[<>\[\]\x60{}]|!\(|\*\*|__|(?:^|\s)#{1,6}\s|(?:cookie|authorization|bearer|token|secret|password|api[_-]?key|x-amz-|javascript|data:)|[a-z0-9._%+-]+@[\w.-]+\.[a-z]+|[a-z0-9_-]{40,}|(?:^|\s)[\w-]+\.(?:com|org|net|io)\b)",
            s,
        ),
        "禁止文字列",
    )


def pairs(items: list[tuple[str, Any]]) -> Row:
    obj = dict(items)
    need(len(obj) == len(items), "重複キー")
    return obj


def valid(t: str, v: Any) -> bool:
    if v is None:
        return t.endswith("?")
    if type(v) is str:
        clean(v)
    return {
        "s": type(v) is str,
        "n": type(v) is int or (type(v) is float and math.isfinite(v)),
        "i": type(v) is int,
        "b": type(v) is bool,
    }[t[0]]


def schema(data: Row) -> Row:
    need(set(data) == set(SCHEMA) | {"snapshot", "schema_version", "stage"}, "ルート")
    need(
        (data["snapshot"], data["schema_version"], data["stage"])
        == ("review-02", "1.1", "review_only"),
        "版",
    )
    tables: dict[str, Row] = {}
    for name, fields in SCHEMA.items():
        spec = {
            k.split(":")[0].rstrip("?"): k.split(":")[1]
            if ":" in k
            else "s?"
            if k.endswith("?")
            else "s"
            for k in fields.split()
        }
        seq: list[Row] = data[name]
        need(type(seq) is list and 0 < len(seq) <= 300, "表の長さ")
        tab: Row = {}
        for row in seq:
            need(type(row) is dict and row.keys() == spec.keys(), name + " 項目")
            for k, t in spec.items():
                need(valid(t, row[k]), name + " " + k)
            need(row["id"] not in tab, "重複ID")
            if name == "observations":
                need(
                    row["series"]
                    in {
                        "cv",
                        "development",
                        "holdout",
                        "origin",
                        "subgroup",
                        "public",
                        "private",
                        "note",
                    },
                    "形式:系列",
                )
                need(
                    row["role"] in {"主要根拠", "反例", "条件", "制約", "背景"}
                    and row["direction"] in {"min", "max", "none"}
                    and row["effect"] in {"記載のみ", "改善", "悪化", "同値"},
                    "形式:列挙",
                )
            tab[row["id"]] = row
        tables[name] = tab
    return tables


OFFICIAL = {
    "O0d7c132a5529": "private",
    "O112728596b01": "public",
    "O13804cb928fc": "private",
    "O21c77da1ddd4": "private",
    "O287a4baa0469": "private",
    "O2fd257165a14": "public",
    "O4d1ec2a96c76": "public",
    "O58c4df3d5f05": "private",
    "O6781cf6b07d3": "private",
    "O6caa21e488bc": "private",
    "O6cdb0a7b471c": "Private",
    "O89665ea1de62": "Public",
    "Oec3c63b99559": "private",
}
INVALID = {
    "O0a92db5b30fb",
    "O0ac4500a4f06",
    "O3f11e5233865",
    "O6ffc9ee8307a",
    "O9714a8be1768",
    "Oa38efe485cf4",
}
CARDS = (4, 7, 113, 77, 8, 9, 1, 12, 90, 97, 98, 63, 42, 57, 83, 73, 104, 112, 110)
OWNERS = (
    (1,),
    (19, 24),
    (19,),
    (96,),
    (19,),
    (19, 24),
    (1, 19, 24, 27, 60),
    (60,),
    (29,),
    (28,),
    (28,),
    (71, 78, 79, 80),
    (72,),
    (77,),
    (65, 66, 67),
    (56,),
    (39,),
    (61,),
    (100,),
)
TEXT_FIELDS = {
    "competitions": "title detail reason",
    "knowledge_cards": "title detail",
    "findings": "statement limit action level",
    "indicators": "label",
    "sources": "label",
    "taxonomy": "theme task method caution",
    "observations": "metric baseline candidate position",
}


def text_key(tables: Row) -> str:
    # 原稿・表題・ラベルだけをIDごとに固定。表順、数値、配布版のバイトとは独立。
    return sha(
        encode(
            {
                name: {k: [r[field] for field in fields.split()] for k, r in tables[name].items()}
                for name, fields in TEXT_FIELDS.items()
            }
        )
    )


def references(tables: Row) -> None:
    for tab in tables.values():
        for x in tab.values():
            for field, target in [
                ("source", "sources"),
                ("claim", "findings"),
                ("topic", "taxonomy"),
                ("card", "knowledge_cards"),
                ("competition", "competitions"),
            ]:
                if x.get(field) is not None:
                    need(x[field] in tables[target], "参照:欠落")
    cards = tables["knowledge_cards"]
    claims = tables["findings"]
    need(
        set(tables["competitions"]) == {f"C{i:03}" for i in range(1, 101)}
        and set(cards) == {f"K{i:03}" for i in range(1, 114)}
        and set(claims) == {f"F{i:02}" for i in range(1, 20)},
        "参照:番号",
    )
    for i, num in enumerate(CARDS, 1):
        f, k = f"F{i:02}", f"K{num:03}"
        need(
            claims[f]["card"] == k and cards[k]["claim"] == f and claims[f]["topic"] == "T" + f[1:],
            "参照:カード",
        )
        need(claims[f]["source"] == "S" + k, "参照:出典")
    for k, x in cards.items():
        need(x["claim"] is None or claims[x["claim"]]["card"] == k, "参照:逆引き")
    for name in ("competitions", "knowledge_cards", "indicators", "observations"):
        for x in tables[name].values():
            target = "A" if name == "indicators" else x.get("competition", x["id"])
            need(x["source"] == "S" + target, "参照:出典")
    for x in tables["observations"].values():
        need(int(x["competition"][1:]) in OWNERS[int(x["claim"][1:]) - 1], "参照:主張と対象")


def policy(tables: Row) -> None:
    for k, c in tables["competitions"].items():
        need(
            (c["private"] == 0 and c["status"] == "公式記録")
            if k == "C099"
            else c["private"] is None,
            "掲載:公式値",
        )
    obs = tables["observations"]
    for k, x in obs.items():
        level = OFFICIAL.get(k)
        note = x["series"] == "note" and x["position"] in ("Public", "Private")
        if level or note or x["series"] in ("public", "private") or x["evaluation"] == "official":
            need(x["left"] is None and x["right"] is None, "掲載:公式両端")
            need(
                level == (x["position"] if note else x["series"])
                and x["evaluation"] == "official"
                and x["form"] == "difference",
                "掲載:公式区分",
            )
        else:
            expected = {
                "development": "development",
                "holdout": "alternative",
                "cv": "cv",
                "origin": "cv",
                "note": "diagnostic",
                "subgroup": "diagnostic",
            }
            need(x["evaluation"] == expected.get(x["series"]), "掲載:区分")
    for k, x in obs.items():
        runs = [v for v in (x["baseline"], x["candidate"]) if v]
        binding = dict(
            claim=x["claim"],
            competition=x["competition"],
            runs=runs,
            series=x["series"],
            position=x["position"],
            metric=x["metric"],
            seed=x["seed"],
        )
        need(k == "O" + sha(encode(binding))[:12], "掲載:観測対応")
    need(OFFICIAL.keys() <= obs.keys() and obs.keys() >= INVALID and len(obs) == 84, "掲載:被覆")
    need(
        Counter(x["form"] for x in obs.values())
        == {"pair": 48, "difference": 18, "reported": 12, "incomparable": 6},
        "掲載:内訳",
    )
    need(text_key(tables) == TEXT_PIN, "掲載:未承認文字列")


def semantics(o: Row) -> None:
    d, p = o["delta"], o["precision"]
    need(0 <= p <= 8, "数値:精度")
    left, right = o["left"], o["right"]
    expected = (
        "incomparable"
        if o["id"] in INVALID
        else "difference"
        if o["evaluation"] == "official" or o["series"] == "origin"
        else "reported"
        if o["series"] == "note"
        else "pair"
    )
    need(o["form"] == expected, "数値:比較種別")
    if expected in ("incomparable", "reported"):
        need(d is None and o["effect"] == "記載のみ" and o["zero"] == "na", "数値:比較不可")
        return
    need(
        o["direction"] in ("min", "max") and o["baseline"] != o["candidate"] and d is not None,
        "数値:対照",
    )
    if d is None:
        raise ValueError("数値:対照")
    need(round(d, p) == d, "数値:丸め")
    if expected == "pair":
        need(
            left is not None and right is not None and abs(right - left - d) <= 1.51 * 10 ** (-p),
            "数値:差",
        )
    else:
        need(left is None and right is None, "数値:差のみ")
    if d == 0:
        need(
            (o["zero"] == "exact" and o["effect"] == "同値" and left == right)
            or (o["zero"] == "rounded" and o["effect"] in ("改善", "悪化")),
            "数値:ゼロ",
        )
    else:
        need(
            o["zero"] == "nonzero"
            and o["effect"] == ("改善" if (d > 0) == (o["direction"] == "max") else "悪化"),
            "数値:方向",
        )


def numbers(tables: Row) -> None:
    comps = tables["competitions"]
    need(
        Counter(c["status"] for c in comps.values())
        == {"公式記録": 93, "完了・再審議": 4, "代替承認": 1, "外部未達": 2},
        "数値:集団",
    )
    goals = {
        "experiments": len(comps),
        "progress": sum(c["status"] != "外部未達" for c in comps.values()),
        "private": sum(c["status"] == "公式記録" for c in comps.values()),
        "cards": len(tables["knowledge_cards"]),
    }
    need(goals.keys() == tables["indicators"].keys(), "数値:指標")
    for k, num in goals.items():
        item = tables["indicators"][k]
        need(
            item["numerator"] == num and item["denominator"] == (None if k == "cards" else 100),
            "数値:分母分子",
        )
    for o in tables["observations"].values():
        semantics(o)
        if o["id"] in {
            "O3231cb84183c",
            "O3839c15fb5e8",
            "O5fd29f5d61c5",
            "O61e7d6d83cdf",
            "O61eae525050f",
            "O71dc5a3448e1",
        }:
            need(o["zero"] == "exact", "数値:完全同値")


def validate(data: Row) -> None:
    tables = schema(data)
    references(tables)
    policy(tables)
    numbers(tables)
    need(sha(encode(data)) == PIN, "固定版:指紋")


def encode(obj: Row) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def regular(p: Path) -> bool:
    return not (p.is_symlink() or (os.name == "nt" and p.is_junction()))


def inspect(root: Path) -> Row:
    p = root / FILE
    need(regular(root) and root.is_dir() and list(root.iterdir()) == [p], "ディレクトリ")
    need(
        regular(p) and p.is_file() and p.stat().st_nlink == 1 and p.stat().st_size < 500000,
        "ファイル",
    )
    raw = p.read_bytes()
    obj = json.loads(raw.decode(), object_pairs_hook=pairs)
    need(type(obj) is dict, "形式")
    validate(obj)
    need(raw == encode(obj), "バイト差")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(inspect(parser.parse_args().folder)["snapshot"])
