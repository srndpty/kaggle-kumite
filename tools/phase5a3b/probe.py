"""候補版に対する原稿と参照の受け入れ試験。内部台帳は不要。"""

import argparse
from copy import deepcopy
from pathlib import Path

from tools.phase5a3b.check import Row, inspect, need, validate


def routes(data: Row) -> None:
    cards = {x["id"]: x for x in data["knowledge_cards"]}
    comps = {x["id"]: x for x in data["competitions"]}
    claims = {x["id"]: x for x in data["findings"]}
    themes = {x["id"]: x["theme"] for x in data["taxonomy"]}

    def examples(c: str, k: str, f: str) -> list[Row]:
        need(
            cards[k]["claim"] == f and claims[f]["card"] == k and comps[c]["detail"] == "事例あり",
            "経路",
        )
        return [x for x in data["observations"] if x["competition"] == c and x["claim"] == f]

    moves = examples("C100", "K110", "F19")
    need(themes[claims["F19"]["topic"]] == "候補の相補性", "分類")
    need(
        {(x["baseline"], x["candidate"], x["series"]): x["delta"] for x in moves}
        == {
            ("E04", "E05", "development"): -278,
            ("E04", "E05", "holdout"): 0,
            ("E00-r3", "E05", "development"): -17935,
            ("E00-r3", "E05", "holdout"): -3504,
            ("E00-r3", "E06", "development"): -27026,
        }
        and "E06 は選定外" in claims["F19"]["limit"],
        "手数",
    )
    stop = examples("C019", "K113", "F03")
    need(
        len(stop) == 8
        and all(x["baseline"] == "P4E-A-r1" for x in stop)
        and sum(x["candidate"] == "P4E-C-r1" and x["delta"] == 0 for x in stop) == 4
        and {x["position"]: x["effect"] for x in stop if x["candidate"] == "P4E-B-r1"}
        == {"F0": "悪化", "F1": "悪化", "F2": "改善", "全体": "悪化"},
        "停止",
    )
    need(
        {x["baseline"]: x["effect"] for x in examples("C029", "K090", "F09")}
        == {"E00": "改善", "E03": "悪化"},
        "損失",
    )
    need(
        {
            x["metric"]: x["effect"]
            for n in ["071", "078", "079", "080"]
            for x in examples("C" + n, "K063", "F12")
            if x["series"] == "cv"
        }
        == {
            "Dice": "悪化",
            "mean_dice": "改善",
            "Open Images AP@0.60": "改善",
            "dice-hd3d-local-v1": "悪化",
        },
        "画素",
    )
    need(
        {x["series"]: (x["baseline"], x["effect"]) for x in examples("C056", "K073", "F16")}
        == {"cv": ("E00-r3", "改善"), "private": ("E00-d1", "悪化"), "public": ("E00-d1", "悪化")},
        "外部",
    )
    web = examples("C028", "K097", "F10")
    need(
        len(web) == 6
        and {x["position"] for x in web if x["effect"] == "悪化"} == {"起点1", "起点5"}
        and "早期停止" in claims["F10"]["statement"]
        and any(x["delta"] == -0.178 for x in web),
        "起点",
    )
    need(
        comps["C099"]["private"] == 0
        and all(
            comps[c]["private"] is None
            and comps[c]["status"] == "外部未達"
            and reason in comps[c]["reason"]
            for c, reason in [("C088", "承認待ち"), ("C091", "形式エラー")]
        ),
        "欠測",
    )


def probe(folder: Path) -> list[Row]:
    data = inspect(folder)
    routes(data)
    results: list[Row] = []

    def reject(bad: Row, label: str, expected: str) -> None:
        try:
            validate(bad)
        except ValueError as e:
            need(str(e) == expected, f"{label} 期待 {expected} 実際 {e}")
            results.append(dict(case=label, reason=expected))
            return
        raise ValueError(f"異常対照を通過 {label}")

    for tab, key, value, expected in [
        ("knowledge_cards", "id", "K999", "参照:欠落"),
        ("findings", "statement", "審議していない文", "掲載:未承認文字列"),
        ("findings", "card", "K002", "参照:カード"),
        ("findings", "source", "SK002", "参照:出典"),
        ("findings", "limit", "変更", "掲載:未承認文字列"),
        ("observations", "seed", False, "observations seed"),
        ("observations", "delta", float("nan"), "observations delta"),
        ("observations", "baseline", "E99", "掲載:観測対応"),
        ("observations", "claim", "F99", "参照:欠落"),
        ("observations", "claim", "F01", "参照:主張と対象"),
        ("observations", "competition", "C001", "参照:出典"),
        ("observations", "series", "fake", "形式:系列"),
        ("observations", "direction", "none", "数値:対照"),
        ("indicators", "denominator", 101, "数値:分母分子"),
        ("indicators", "numerator", 0, "数値:分母分子"),
        ("taxonomy", "extra", {"a": [["file:///tmp/private"]]}, "taxonomy 項目"),
        ("sources", "label", "https://example.invalid/?key=demo", "禁止文字列"),
        ("competitions", "title", "<script>", "禁止文字列"),
        ("competitions", "detail", "C:/Users/example", "禁止文字列"),
        ("competitions", "title", "Bearer fake", "禁止文字列"),
        ("observations", "metric", "../data", "禁止文字列"),
        ("observations", "right", float("inf"), "observations right"),
        ("observations", "effect", "同値", "数値:方向"),
        ("observations", "precision", 12, "数値:精度"),
        ("competitions", "private", 0, "掲載:公式値"),
        ("observations", "remove", None, "掲載:被覆"),
        ("sources", "duplicate", None, "重複ID"),
        ("sources", "long", None, "表の長さ"),
    ]:
        bad = deepcopy(data)
        if key == "remove":
            bad[tab].pop()
        elif key == "duplicate":
            bad[tab].append(bad[tab][0])
        elif key == "long":
            bad[tab] *= 10
        else:
            bad[tab][0][key] = value
        reject(bad, f"{tab}/{key}/{len(results) + 1}", expected)
    for idx, x in enumerate(data["observations"]):
        if x["evaluation"] == "official":
            for field in ("left", "right"):
                bad = deepcopy(data)
                bad["observations"][idx][field] = 0.12345
                reject(bad, x["id"] + "/" + field, "掲載:公式両端")
    bad = deepcopy(data)
    bad["observations"].reverse()
    reject(bad, "正しい構造で順序変更", "固定版:指紋")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(probe(parser.parse_args().folder))
    print("参照経路・異常対照を確認")
