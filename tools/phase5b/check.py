"""review-02 の文書と公開用スナップショットを読み取り専用で照合する。"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "public-data/review-02/snapshot.json"
Row = dict[str, Any]
RAW = SOURCE.read_bytes()
if (
    hashlib.sha256(RAW).hexdigest()
    != "a3cb1376151cd0646db16e655a17a76c65acde8c8e5bac68991015d3f38e216a"
):
    raise ValueError("承認版 review-02 の指紋不一致")
DATA: dict[str, Any] = json.loads(RAW)
CLAIMS: dict[str, Row] = {f["id"]: f for f in DATA["findings"]}
SOURCES: dict[str, str] = {s["id"]: s["label"] for s in DATA["sources"]}
TOPICS: dict[str, Row] = {t["id"]: t for t in DATA["taxonomy"]}
OBS: list[Row] = DATA["observations"]


def require(condition: bool, context: str) -> None:
    if not condition:
        raise ValueError(context)


def observation(o: Row) -> str:
    def number(field: str) -> str:
        value = o[field]
        if value is None:
            return "—"
        sign = "+" if field == "delta" and value > 0 else ""
        return f"{sign}{value:.{o['precision']}f}".replace("-", "−")

    delta = o["delta"]
    direction = o["direction"]
    if delta is None:
        require(direction == "none" or o["form"] == "incomparable", o["id"])
        effect = "記載のみ"
    elif delta == 0:
        effect = "同値"
    else:
        require(direction in ("min", "max"), o["id"])
        effect = "改善" if (delta > 0) == (direction == "max") else "悪化"
    require(effect == o["effect"], o["id"])
    if o["form"] == "pair":
        require(abs(o["right"] - o["left"] - delta) <= 1.51 * 10 ** -o["precision"], o["id"])
    arrow = {"none": "", "min": " ↓", "max": " ↑"}[direction]
    source = o["source"]
    require(SOURCES[source] == f"{o['competition']} 評価記録", source)
    place = {
        "development": "開発",
        "alternative": "代替",
        "diagnostic": "診断",
        "official": "公式",
        "cv": "CV",
    }[o["evaluation"]]
    series = {"private": "Private", "public": "Public", "holdout": "隔離"}.get(o["series"], "")
    if o["form"] == "incomparable":
        effect = "比較不能"
    return " | ".join(
        [
            "",
            f"`{o['id']}` {o['role']}",
            f"{o['competition']} ({source})",
            f"{place}{series}・{o['position']}",
            str(o["seed"] if o["seed"] is not None else "—"),
            f"{o['baseline'] or '—'} → {o['candidate'] or '—'}",
            f"{o['metric']}{arrow}",
            f"{number('left')} → {number('right')}",
            f"{number('delta')} {effect}",
            "",
        ]
    ).strip()


def evidence(f: Row) -> str:
    def cite(s: str) -> str:
        return re.sub(r"#(\d{3})", r"`#\1`", s)

    rows = sorted(
        (o for o in OBS if o["claim"] == f["id"]),
        key=lambda o: (
            "主要根拠 条件 反例 制約 背景".index(o["role"]),
            o["competition"],
            o["position"],
            o["id"],
        ),
    )
    table = "\n".join(map(observation, rows))
    return f"""**観測（{f["level"]}）**　{cite(f["statement"])}

**限界**　{cite(f["limit"])}

**次の対照**　{f["action"]}

<details>
<summary>観測IDと比較条件を開く · {SOURCES[f["source"]]}（{f["source"]}）</summary>

| 観測・役割 | コンペ（出典） | 評価・対象 | seed | 基準 → 候補 | 指標 | 値 | 差・判定 |
|---|---|---|---|---|---|---|---|
{table}

</details>"""


def check_counts(readme: str, summary: str) -> None:
    competitions: dict[str, Row] = {r["id"]: r for r in DATA["competitions"]}
    counts = Counter(str(c["status"]) for c in competitions.values())
    labels = {
        "experiments": "実験実施",
        "progress": "進捗上の完了",
        "private": "最終公式Privateの保存記録",
        "cards": "知見カード",
    }
    numbers = {r["id"]: r["numerator"] for r in DATA["indicators"]}
    require(
        numbers
        == {
            "experiments": len(competitions),
            "cards": len(DATA["knowledge_cards"]),
            "private": counts["公式記録"],
            "progress": len(competitions) - counts["外部未達"],
        },
        "指標の内訳",
    )
    for r in DATA["indicators"]:
        unit = f"/{r['denominator']}" if r["denominator"] else "枚"
        expected = f"{r['numerator']}{unit}"
        label = labels[r["id"]]
        require(
            f"{label} **{expected}**" in readme and f"| {label} | {expected} |" in summary, label
        )
    groups = {
        status: "・".join(k for k, v in competitions.items() if v["status"] == status)
        for status in counts
    }
    for phrase in (
        f"公式記録{counts['公式記録']}件、代替承認{counts['代替承認']}件（{groups['代替承認']}）",
        f"再審議{counts['完了・再審議']}件（{groups['完了・再審議']}）、外部未達{counts['外部未達']}件",
        f"C099 の Private は {competitions['C099']['private']}",
        *(f"{c['id']} は{c['reason']}" for c in competitions.values() if c["reason"]),
    ):
        require(phrase in summary, phrase)
    for phrase in (
        f"代替承認{counts['代替承認']}件",
        f"再審議する{counts['完了・再審議']}件",
        f"外部未達は{counts['外部未達']}件",
    ):
        require(phrase in readme, phrase)


def check_examples(summary: str) -> None:
    obs = {o["id"]: o for o in OBS}

    def change(key: str) -> str:
        o = obs[key]
        return f"{o['delta']:+.{o['precision']}f} {o['effect']}".replace("-", "−")

    def moves(key: str) -> str:
        return f"{-int(obs[key]['delta']):,}手減"

    boundary = obs["Oef8564cd1f21"]
    average = obs["Oa87547d7d75a"]
    retrain = obs["O1fa321cd7cac"]
    checks = {
        "F09": f"LightGBM で {change('Od18e80a52b1b')}、BiLSTM で {change('O625113cde562')}",
        "F04": f"旧方式で {change('Oa2fbdde26d05')}、内側で統計と基底を再推定すると {change('Oc796d78bb7d5')}",
        "F12": f"{boundary['left']}→{boundary['right']}% に低下したが、領域の重なりを測る Dice は {change('O1b6c110cc3c8')}",
        "F07": f"{average['left']}→{average['right']} に改善。C019 の疑似テストは平均の RMSPE {retrain['left']} より再学習の {retrain['right']} が低い",
        "F19": f"開発318問で{moves('O62e045acb98f')}、隔離80問で{moves('O3839c15fb5e8')}だった。一方、初期解から E05 までなら開発で{moves('O6ea3ef34331b')}、隔離で{moves('O4cb3a8bfe619')}",
        "F03": "B−A は全体で相対 +0.0346% の悪化",
    }
    require(set(checks) == {k for k, f in CLAIMS.items() if f["featured"]}, "代表事例")
    for key, phrase in checks.items():
        require(phrase in summary and f"[{key} · {CLAIMS[key]['card']}]" in summary, key)
    for phrase in ("2倍", "1180→218", "+0.0346%"):
        require(phrase in summary and phrase in CLAIMS["F03"]["statement"], phrase)


def check() -> None:
    require(DATA["stage"] == "review_only" and DATA["snapshot"] == "review-02", "対象版")
    files = [
        ROOT / p
        for p in ("README.md", "docs/summary.md", "docs/cross-analysis.md", "docs/playbook.md")
    ]
    readme, summary, analysis, guide = pages = [p.read_text(encoding="utf8") for p in files]
    check_counts(readme, summary)
    check_examples(summary)
    require(len(CLAIMS) == 19 and len({t["theme"] for t in TOPICS.values()}) == 8, "テーマと文案")
    cards = {c["id"]: c for c in DATA["knowledge_cards"]}
    comps = {c["id"] for c in DATA["competitions"]}
    for key, f in CLAIMS.items():
        card = cards[f["card"]]
        require(card["claim"] == key and card["source"] == f["source"], key)
        theme = TOPICS[f["topic"]]["theme"]
        anchor = f'<a id="{key.lower()}"></a>\n\n### {key}　'
        before, sep, after = analysis.partition(anchor)
        require(bool(sep) and before.rsplit("\n## ", 1)[-1].splitlines()[0] == theme, key)
        section = after.partition("<a id=")[0]
        require(evidence(f) in section and "**仮説**" in section and "**判断**" in section, key)
    require(
        Counter(re.findall(r"`(O[0-9a-f]+)`", analysis)) == Counter(o["id"] for o in OBS), "観測ID"
    )
    for path, page in zip(files, pages, strict=True):
        require("review-02](" in page and "public-data/review-02/snapshot.json)" in page, path.name)
        # 観測表には run 名 F00 もあるため、上の全文照合に任せる。
        prose = re.sub(r"<details>.*?</details>", "", page, flags=re.S)
        for ref in re.findall(r"(?<![a-zA-Z])(?:F\d{2}|[CK]\d{3}|S[CK]\d{3})(?!\d)", prose):
            require(ref in CLAIMS or ref in cards or ref in comps or ref in SOURCES, ref)
        for label, link in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", page):
            target, _, anchor = link.partition("#")
            if path == files[0] and link == "https://docs.astral.sh/uv/":
                continue
            dest = (path.parent / target).resolve()
            require(dest.is_relative_to(ROOT) and dest.is_file(), link)
            allowed = [*files, SOURCE]
            if path == files[0]:
                allowed.extend(
                    ROOT / name
                    for name in (
                        "PROGRESS.md",
                        "AGENTS.md",
                        "catalog/kaggle100_catalog.md",
                        "tools/phase5c/README.md",
                    )
                )
            require(dest in allowed, link)
            if anchor or label.startswith("F"):
                require(
                    dest == files[2]
                    and anchor.upper() in CLAIMS
                    and anchor == anchor.lower()
                    and label.split()[0] == anchor.upper(),
                    link,
                )
    require("F10" in guide and "F16" in guide and "F18" in guide, "実践ガイド")
    print(f"OK review-02 / {len(files)}文書 / {len(CLAIMS)}文案 / {len(OBS)}観測")


if __name__ == "__main__":
    check()
