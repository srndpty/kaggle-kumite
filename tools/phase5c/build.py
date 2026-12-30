"""承認版からローカル閲覧用の代表画面を生成する。"""

import argparse
import shutil
from collections import Counter
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

from tools.phase5a3b.check import inspect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Row = dict[str, Any]
TITLES = {
    "F03": "早期停止は評価ラベルに依存するか",
    "F19": "最短解を選び直すと何手減るか",
    "F09": "吸気だけに損失を絞るとどうなるか",
    "F12": "高解像度で境界も全体も改善するか",
    "F04": "内側で特徴を作り直すと何が変わるか",
    "F07": "fold 平均と全量再学習をどう選ぶか",
}
PAGES = {"F03": "019.html", "F19": "100.html"}


def h(s: object) -> str:
    return escape(str(s))


def search(q: str) -> str:
    return "search.html?q=" + quote(q, safe="")


def page(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self'; script-src 'self'; base-uri 'none'; form-action 'self'">
<title>{h(title)} ｜ Kaggle Kumite</title><link rel="stylesheet" href="style.css">
<script defer src="search.js"></script></head><body>
<a class="skip" href="#content">本文へ</a>
<header><nav><a class="brand" href="index.html"><i aria-hidden="true"></i>Kaggle Kumite</a>
<a href="index.html#cases">代表事例</a><a href="index.html#themes">テーマ</a>
<a href="search.html" class="lookup">検索</a></nav></header>
<main id="content">{body}</main>
<footer><a href="index.html">Kaggle Kumite</a><a href="index.html#limits">評価と掲載範囲</a><small>review-02</small></footer>
</body></html>"""


FORM = """<form role="search" action="search.html">
<input type="search" name="q" maxlength="100" aria-label="問題設定・手法・知見" placeholder="問題設定・手法・知見を検索">
<button>検索</button></form>"""


def home(d: Row, tags: dict[str, Row], findings: dict[str, Row]) -> str:
    counts = Counter(x["status"] for x in d["competitions"])
    legend = marks = ""
    for i, k in enumerate(["公式記録", "代替承認", "完了・再審議", "外部未達"]):
        icon = f'<b class="m{i}"></b>'
        marks += icon * counts[k]
        legend += f"<li>{icon}{k}<strong>{counts[k]}</strong></li>"
    stats = {x["id"]: x for x in d["indicators"]}
    metrics = ""
    for k, name in zip(
        ["experiments", "progress", "private", "cards"],
        ["実験実施", "進捗上の完了", "最終公式 Private 保存記録", "知見カード"],
        strict=True,
    ):
        x = stats[k]
        unit = f"/ {x['denominator']}" if x["denominator"] else "枚"
        metrics += f"<div>{name}<strong>{x['numerator']} <small>{unit}</small></strong></div>"
    cases = ""
    for k, title in TITLES.items():
        f = findings[k]
        t = tags[f["topic"]]
        link = PAGES.get(k, search(k))
        cases += f"""<a class="case" href="{link}"><small>{k}　/　{h(t["task"])}</small>
        <h3>{title}</h3><p>{h(f["statement"])}</p><span>{h(f["level"])}　↗</span></a>"""
    themes = "".join(
        f'<a href="{search(t)}"><small>{i:02}</small>{h(t)} <span>→</span></a>'
        for i, t in enumerate(dict.fromkeys(x["theme"] for x in tags.values()), 1)
    )

    score = next(x["private"] for x in d["competitions"] if x["id"] == "C099")
    missing = "、".join(
        "#" + x["id"][1:] + " は" + h(x["reason"])
        for x in d["competitions"]
        if x["status"] == "外部未達"
    )

    def pending(key: str) -> int:
        return sum(x["detail"] == "詳細未審議" for x in d[key])

    return page(
        "機械学習の実験記録",
        f"""
<section class="hero"><div><small>FIELD NOTES　 /　機械学習の実験記録</small>
<h1>Kaggle 100本ノック<span>.</span></h1>
<p>100の課題で、何を変えると結果が変わったか。<br>仮説を裏切った例から、次の実験の組み方を探る。</p>
{FORM}<div class="quick">例　<a href="{search("候補の相補性")}">候補の相補性</a>　<a href="{search("早期停止")}">早期停止</a></div></div>
<figure><figcaption>外部評価の内訳 <small>1マス ＝ 1件</small></figcaption>
<div class="matrix" aria-hidden="true">{marks}</div><ul>{legend}</ul></figure></section>
<div class="stats">{metrics}</div>
<section id="cases"><small>01　/　CASES</small><h2>代表事例</h2><div class="cases">{cases}</div></section>
<section id="themes"><small>02　/　TOPICS</small><h2>テーマから探す</h2><div class="themes">{themes}</div></section>
<section id="limits"><small>03　/　SCOPE</small><h2>評価と掲載範囲</h2>
<p>進捗上の完了には公式記録のほか、承認済み代替評価と、従来の完了を維持した再審議分を含みます。Private は保存記録で、公式への再照会は行っていません。代替評価で隠しテストの成績は分かりません。</p>
<p>{missing}です。#099 の公式 {number(score, 0)} 点は有効な記録です。それ以外の公式絶対値は非掲載です。</p>
<p>検索対象は19文案です。コンペ{pending("competitions")}件とカード{pending("knowledge_cards")}枚は詳細未審議で、索引のみのため試作の検索対象外です。表題には未検証の仮説も含みます。</p>
<p>差は候補から対照を引いた値です。数値の改善と仮説の支持を区別し、同じ課題の複数の窓や乱数を独立の追試として数えません。</p></section>""",
    )


def number(x: float | None, p: int) -> str:
    return "欠測" if x is None else f"{x:,.{p}f}"


def reading(o: Row) -> str:
    p = o["precision"]
    left, right, delta = (number(o[k], p) for k in ("left", "right", "delta"))
    form = o["form"]
    if form == "reported":
        return f"記載値のみ　{' / '.join(v for v in [left, right] if v != '欠測') or '欠測'}"
    if form == "incomparable":
        return f"比較不能　{left} / {right}"
    prefix = f"{left} → {right}" if form == "pair" else "差分のみ（両端非掲載）"
    if o["zero"] == "exact":
        result = "0（完全同値）"
    elif o["delta"] == 0:
        result = f"表示精度未満の{o['effect']}"
    else:
        result = f"{'+' if o['delta'] > 0 else ''}{delta}（{o['effect']}）"
    return prefix + "　差 " + result


def records(rows: list[Row]) -> str:
    out = ""
    for o in rows:
        label = f"#{o['competition'][1:]} · {o['evaluation']} / {o['series']} · {o['position']} · {o['metric']}"
        if o["seed"] is not None:
            label += f" · seed {o['seed']}"
        out += f"""<li><small>{h(label)}</small><br>{h(o["baseline"] or "対照記載なし")} → {h(o["candidate"] or "候補記載なし")}
        <strong>{h(reading(o))}</strong><small>{h(o["role"])}　{h(o["id"])}　{h(o["source"])}</small></li>"""
    return f"<details><summary>観測値と出典ID（{len(rows)}件）</summary><ul>{out}</ul></details>"


def results(f: Row) -> str:
    return f"""<p>{h(f["statement"])}</p><p><b>制約</b>　{h(f["limit"])}</p>
    <p><b>次に試すこと</b>　{h(f["action"])}</p>"""


def detail(f: Row, c: Row, card: Row, rows: list[Row], knowledge: bool = False) -> str:
    santa = c["id"] == "C100"
    title = card["title"] if knowledge else c["title"]
    kind = "知見カード　K110" if knowledge else f"コンペ　#{c['id'][1:]}　/　{c['status']}"
    intro = (
        f'<a href="{search("候補の相補性")}">候補の相補性</a>' if santa else "検証設計と評価ラベル"
    )
    lead = (
        "候補が選ばれた回数だけで、その候補にしかできない短縮があったと言えるか。"
        if knowledge
        else TITLES[f["id"]] + "？"
    )
    note = (
        "同じ総手数になる別解があれば、採用されても独自の短縮はゼロになり得ます。"
        if knowledge
        else ""
    )
    if santa:
        label = "E04 → E05　総手数の変化"
        cells = ""
        for k, name in [("development", "開発"), ("holdout", "隔離")]:
            o = next(x for x in rows if x["series"] == k and x["baseline"] == "E04")
            cells += f"""<div>{name}{o["position"]}問<strong>{-int(o["delta"])}手減</strong>
            {o["left"]:,.0f} → {o["right"]:,.0f} 手<br>{h(o["effect"])} · {h(o["role"])}</div>"""
        panel = f'<div class="cells">{cells}</div>'
        note += " 開発での追加短縮は、選定から切り離した80問では観測されませんでした。"
        target, text = (
            ("100.html", "#100　実験の詳細へ")
            if knowledge
            else ("K110.html", "K110　候補の相補性を読む")
        )
    else:
        label = "B − A　RMSPE の差（小さい方が良い）"
        panel = ""
        for pos in ("F0", "F1", "F2", "全体"):
            o = next(x for x in rows if x["position"] == pos and x["candidate"] == "P4E-B-r1")
            panel += f'<div class="window"><b>{pos}</b><strong>{o["delta"]:+.6f}</strong>{o["effect"]}</div>'
        note = "A は外側検証の正解で早期停止。B は過去2窓の停止回数から反復数を固定。C は A の停止回数を使って再学習した診断対照です。下表は RMSPE の差分、本文の % は相対差です。"
        target, text = search("K113"), "K113　検証方法を探す"
    return page(
        title,
        f"""<article><a href="index.html#cases">← 代表事例</a>　/　{intro}
    <small>{h(kind)}</small><h1>{h(title)}</h1><h2>{lead}</h2><p>{h(note)}</p>
    <div class="panel"><b>{label}</b>{panel}</div>
    <small>{f["id"]}　/　{f["card"]}　/　{f["level"]}</small>
    {results(f)}{records(rows)}<a class="next" href="{target}">{text} →</a></article>""",
    )


def render(d: Row) -> dict[str, str]:
    tags, findings, cards, comps = (
        {x["id"]: x for x in d[k]}
        for k in ("taxonomy", "findings", "knowledge_cards", "competitions")
    )
    out = {"index.html": home(d, tags, findings)}
    items = ""
    for fid, f in findings.items():
        rows = [x for x in d["observations"] if x["claim"] == fid]
        card = cards[f["card"]]
        tag = tags[f["topic"]]
        ids = sorted({x["competition"] for x in rows})
        keys = " ".join([fid, card["id"], *ids])
        names = " ".join(
            [
                *(comps[k]["title"] for k in ids),
                card["title"],
                tag["theme"],
                tag["task"],
                tag["method"],
                f["statement"],
                f["limit"],
            ]
        )
        link = ""
        if fid in PAGES:
            c = comps[ids[0]]
            out[PAGES[fid]] = detail(f, c, card, rows)
            link = f'<a class="next" href="{PAGES[fid]}">#{c["id"][1:]}　コンペ詳細 →</a>'
            if fid == "F19":
                out["K110.html"] = detail(f, c, card, rows, True)
                link = '<a class="next" href="K110.html">K110　知見詳細 →</a>' + link
        items += f"""<section class="item" data-ids="{keys}" data-key="{h(names)}">
        <small>{fid}　/　{card["id"]}　/　{h(tag["theme"])}</small>
        <h2>{h(card["title"])}</h2>{link}
        <p>{h(tag["task"])}　·　{h(tag["method"])}　·　{h(f["level"])}</p>
        {results(f)}{records(rows)}</section>"""
    out["search.html"] = page(
        "知見検索",
        f"""<article><small>KNOWLEDGE　/　掲載候補19件</small>
    <h1>知見を探す</h1>{FORM}<p id="count" role="status"></p>
    <a href="search.html">すべて表示</a>　<a href="{search("候補の相補性")}">候補の相補性</a>
    {items}</article>""",
    )
    return out


def build(dest: Path) -> None:
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    pages = render(inspect(ROOT / "public-data/review-02"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "site"
        folder.mkdir()
        for name, html in pages.items():
            (folder / name).write_text(html, "utf8", newline="\n")
        for asset in ("style.css", "search.js"):
            shutil.copyfile(HERE / asset, folder / asset)
        folder.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    build(parser.parse_args().dest)
