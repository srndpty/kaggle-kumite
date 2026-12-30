"""承認版からローカル閲覧用の代表画面を生成する。"""

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlencode

from tools.phase5a3b.check import inspect
from tools.phase5c.scope import METRICS, scope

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
TITLES.update(
    {
        "F01": "正解が後段の学習へ戻るのはどこか",
        "F02": "分割を変えると特徴の採否も変わるか",
        "F05": "暦をどこまで見通せるか",
        "F06": "目的変数の対数変換はいつ効くか",
        "F08": "似た画像を平均する効果をどう測るか",
        "F10": "損失の頭打ちは全期間で効くか",
        "F11": "予測を整数に丸めるとどうなるか",
        "F13": "空マスクの誤検出をどう測るか",
        "F14": "重複除去後の候補を残すか",
        "F15": "クラス重みを出力に反映するか",
        "F16": "課題別検証での優位は外部でも残るか",
        "F17": "件数の均等化は外部でどう働くか",
        "F18": "バンド差と角度の併用は安定するか",
    }
)
FEATURED = {
    "F03": (
        "RMSPE の全体相対差は +0.0346%",
        "過去の窓で停止回数を決めると、RMSPE は2窓で悪化し1窓で改善。全体差の小ささから停止判断の独立性は分からない。",
    ),
    "F19": (
        "開発 278手減　隔離 0手減",
        "E04 から E05 への追加短縮は隔離側で消えた。初期解からの短縮とは分けて測る。",
    ),
    "F09": (
        "吸気だけに限定すると反転",
        "masked MAE は LightGBM で改善、BiLSTM で悪化。学習対象をモデル別に確かめる。",
    ),
    "F12": (
        "境界で改善、全体で悪化",
        "#071 では境界の誤分類率が下がっても Dice は低下。対象別の検査を残す。",
    ),
    "F04": (
        "内側で再推定すると悪化",
        "旧経路の改善は厳密な内側 OOF で反転。統計量と SVD 基底の寄与は未分離。",
    ),
    "F07": (
        "平均が常に優位とは限らない",
        "#024 では全量再学習で改善。学習量と直近のデータを使える範囲にも注意する。",
    ),
}


def h(s: object) -> str:
    return escape(str(s))


def search(q: str) -> str:
    return "search.html?" + urlencode({"q": q})


def page(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self'; script-src 'self'; base-uri 'none'; form-action 'self'">
<title>{h(title)} ｜ Kaggle Kumite</title><link rel="stylesheet" href="style.css">
<script defer src="search.js"></script></head><body>
<a class="skip" href="#content">本文へ</a>
<header><nav aria-label="主要メニュー"><a class="brand" href="index.html"><i aria-hidden="true"></i>Kaggle Kumite</a>
<a href="competitions.html">コンペ</a><a href="cards.html">知見</a><a href="themes.html">テーマ</a><a href="compare.html">比較</a><a href="guide.html">実践ガイド</a>
<a href="search.html" class="lookup">検索</a></nav></header>
<main id="content" tabindex="-1">{body}</main>
<footer><a href="#content">本文の先頭へ</a><a href="index.html">Kaggle Kumite</a><a href="about.html">評価と掲載範囲</a><a href="guide.html">実践ガイド</a><small>review-02</small></footer>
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
    for k, (headline, description) in FEATURED.items():
        f = findings[k]
        t = tags[f["topic"]]
        link = f"{f['card']}.html"
        cases += f"""<a class="case" href="{link}"><small>{k}　/　{h(t["task"])}</small>
        <h3>{TITLES[k]}</h3><b>{headline}</b><p>{description}</p><span>{h(f["level"])}　↗</span></a>"""
    themes = "".join(
        f'<a href="themes.html#topic{i}"><small>{i:02}</small>{h(t)} <span aria-hidden="true">→</span></a>'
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
<p>コンペと知見の全索引、19文案を検索できます。コンペ{pending("competitions")}件とカード{pending("knowledge_cards")}枚は詳細未審議で、表題から結論を推定できません。<a href="about.html">指標の定義を見る →</a></p>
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


def records(rows: list[Row], expanded: bool = False) -> str:
    out = ""
    for o in sorted(
        rows, key=lambda x: (x["series"], x["baseline"] or "", x["candidate"] or "", x["position"])
    ):
        label = f"#{o['competition'][1:]} · {o['evaluation']} / {o['series']} · {o['position']} · {o['metric']}"
        if o["seed"] is not None:
            label += f" · seed {o['seed']}"
        sense = {"min": "小さい方が良い", "max": "大きい方が良い", "none": "記述"}[o["direction"]]
        out += f"""<li data-observation="{o["id"]}" data-form="{o["form"]}"><small>{h(label)} · {sense}</small><br>{h(o["baseline"] or "対照記載なし")} → {h(o["candidate"] or "候補記載なし")}
        <strong>{h(reading(o))}</strong><small>{h(o["role"])}　{h(o["id"])}　{h(o["source"])}</small></li>"""
    opened = " open" if expanded else ""
    return f"<details{opened}><summary>観測値と出典ID（{len(rows)}件）</summary><ul>{out}</ul></details>"


def results(f: Row) -> str:
    return f"""<p>{h(f["statement"])}</p><p><b>制約</b>　{h(f["limit"])}</p>
    <p><b>次に試すこと</b>　{h(f["action"])}</p>"""


def group_id(o: Row) -> str:
    return f"{o['claim']}-{o['competition']}"


def by_id(rows: list[Row]) -> dict[str, Row]:
    return {r["id"]: r for r in rows}


def link(target: str, title: str, cls: str = "") -> str:
    return f'<a class="{cls}" href="{h(target)}">{h(title)}</a>'


def chart(fid: str, rows: list[Row]) -> str:
    if fid == "F19":
        cells = ""
        for series, name in (("development", "開発"), ("holdout", "隔離")):
            r = next(x for x in rows if x["baseline"] == "E04" and x["series"] == series)
            cells += f"""<div>{name}{r["position"]}問<strong>{-int(r["delta"])}手減</strong>
            {r["left"]:,.0f} → {r["right"]:,.0f} 手<br>{r["effect"]} · {r["role"]}</div>"""
        return f'<div class="panel"><b>E04 → E05　総手数の変化</b><div class="cells">{cells}</div></div>'
    series = {"F03": "cv", "F09": "cv", "F10": "origin", "F18": "cv"}.get(fid)
    if not series:
        return ""
    points: list[tuple[str, Row]] = []
    for o in rows:
        if o["series"] != series:
            continue
        label = o["position"]
        if fid == "F03" and o["candidate"] != "P4E-B-r1":
            continue
        if fid == "F09":
            label = {"E00": "LightGBM", "E03": "BiLSTM"}[o["baseline"]]
        if fid == "F18":
            label = f"seed {o['seed']}"
        points.append((label, o))
    bound = max(abs(o["delta"]) for _, o in points)
    bars = ""
    for label, o in sorted(
        points, key=lambda x: (x[0] == "全体", x[1]["seed"], x[1]["baseline"], x[0])
    ):
        delta = o["delta"]
        side = "minus" if delta < 0 else "plus"
        bars += f"""<div class="bar"><div>{h(label)}<small>{h(o["baseline"])} → {h(o["candidate"])}</small></div>
        <div aria-hidden="true" class="axis {side}"><meter max="{bound}" value="{abs(delta)}"></meter></div>
        <div><b>{delta:+.{o["precision"]}f}</b> {o["effect"]}</div></div>"""
    return f"""<div class="panel"><b>{h(points[0][1]["metric"])}　/　CV</b>
    <p>候補 − 対照。中央が 0、左が改善、右が悪化。</p>{bars}</div>"""


INTRO = {
    "F03": "A は外側の正解で早期停止。B は過去2窓から反復数を固定。C は A の停止回数で再学習した診断対照です。観測欄は RMSPE の差（候補 − 対照）、本文の % は相対差です。",
    "F19": "同点で選ばれた回数と、その候補だけが短縮できた手数を分けて考えます。開発中に選んだ方法を別の問題で確かめます。",
    "F16": "文字モデルの CV は E00-r3、外部評価は選定後に提出した別 run の E00-d1 です。",
    "F10": "全体の改善に対して起点1と5で悪化。学習損失と早期停止指標の変更を分離できません。",
}


def guide(findings: dict[str, Row]) -> str:
    # 承認した実践ガイドだけを読み、固定の見出し・段落・表として組み直す。
    text = (ROOT / "docs/playbook.md").read_text("utf8")
    if (
        sha256(text.encode()).hexdigest()
        != "3b991cc803eb0d41b0437fd9e02730dcb8861f7c930692391f37b0c1bd029851"
    ):
        raise ValueError("実践ガイドの変更は再審議が必要")

    def inline(value: str) -> str:
        safe = (
            h(value)
            .replace("**", "")
            .replace("[review-02](../public-data/review-02/snapshot.json)", "review-02")
        )
        return re.sub(
            r"\[(F\d\d)\]\(cross-analysis.md#f\d\d\)",
            lambda m: link(findings[m[1]]["card"] + ".html", m[1]),
            safe,
        )

    body = ""
    for block in text.strip().split("\n\n"):
        if block.startswith("[成果と限界]"):
            continue
        if block.startswith("#"):
            level = 2 if block.startswith("##") else 1
            body += f"<h{level}>{h(block.lstrip('# '))}</h{level}>"
        elif block.startswith("|"):
            head, _, *lines = block.splitlines()
            labels = head.strip("|").split("|")
            for line in lines:
                cells = line.strip("|").split("|")
                body += (
                    "<dl>"
                    + "".join(
                        f"<dt>{h(k.strip())}</dt><dd>{inline(v.strip())}</dd>"
                        for k, v in zip(labels, cells, strict=True)
                    )
                    + "</dl>"
                )
        elif block.startswith("- "):
            body += "".join(
                f'<label class="check"><input type="checkbox">{inline(v.removeprefix("- [ ] "))}</label>'
                for v in block.splitlines()
            )
        else:
            body += f"<p>{inline(block)}</p>"
    return page(
        "実践ガイド",
        f'<article class="guide"><small>PLAYBOOK　/　5B 実践ガイド</small>{body}</article>',
    )


PRESETS = {
    "解像度と評価対象": "F12-C071 F12-C078 F12-C079 F12-C080",
    "目的変数の対数変換": "F06-C019 F06-C024",
    "平均と再学習": "F07-C001 F07-C019 F07-C024 F07-C027",
    "CV と外部評価": "F17-C039 F16-C056 F18-C061",
    "評価設計": "F01-C001 F03-C019 F04-C096",
}


def compare_url(keys: str) -> str:
    return "compare.html?" + urlencode({"pick": keys.split()}, doseq=True)


def compare(
    groups: dict[str, list[Row]],
    findings: dict[str, Row],
    comps: dict[str, Row],
    tags: dict[str, Row],
) -> str:
    presets = "".join(link(compare_url(keys), title) for title, keys in PRESETS.items())
    choices = panels = ""
    for key, rows in sorted(groups.items()):
        fid, cid = key.split("-")
        f = findings[fid]
        tag = tags[f["topic"]]
        operation = scope(key, tag, rows)["label"]
        choices += f'<label><input name="pick" type="checkbox" value="{key}"> {fid} · #{cid[1:]}　{h(operation)}</label>'
        panels += f"""<section class="comparison" data-group="{key}">
        <small>{fid} · #{cid[1:]}　/　{h(tag["task"])}</small>
        <h2>{h(operation)}</h2>{link(cid[1:] + ".html", comps[cid]["title"])}
        <p>{h(INTRO.get(fid, ""))}</p>{records(rows, True)}
        <details><summary>文案全体の観測（他課題を含む）</summary><p>{h(f["statement"])}</p></details>
        <p><b>文案全体の制約</b>　{h(f["limit"])}</p>{link(f["card"] + ".html", f["card"] + " の条件と反例 →")}</section>"""
    return page(
        "条件別比較",
        f"""<div class="catalog"><small>COMPARE　/　評価条件を読み比べる</small>
    <h1>事例を比較する</h1>
    <p>差は各課題内の候補 − 対照。指標が同じでも、母集団・系列・集約・分割の一致は保証されません。数値の順位付けには使えません。</p>
    <div class="presets">{presets}</div>
    <noscript>選択比較には JavaScript が必要です。各組の記録を順に掲載します。</noscript><details id="choose" hidden><summary>文案とコンペを選ぶ</summary><form class="options" action="compare.html">
    {choices}<button>選択を反映</button><button type="button" id="empty">選択をクリア</button><span role="status" id="draft"></span></form></details>
    <p role="status" id="selection"></p><div class="columns">{panels}</div></div>""",
    )


def index_page(
    kind: str,
    comps: dict[str, Row],
    cards: dict[str, Row],
    findings: dict[str, Row],
    groups: dict[str, list[Row]],
    tags: dict[str, Row],
) -> str:
    title = {"search": "横断検索", "competitions": "コンペ一覧", "cards": "知見カード一覧"}[kind]
    facets = {
        "task": "問題設定",
        "method": "手法",
        "theme": "テーマ",
        "metric": "指標",
        "status": "評価状況",
        "detail": "詳細",
    }
    values: dict[str, set[str]] = defaultdict(set)
    items = ""
    for r in [*comps.values(), *cards.values()]:
        rid = r["id"]
        comp = rid.startswith("C")
        if (kind == "cards" and comp) or (kind == "competitions" and not comp):
            continue
        fid = r.get("claim")
        keys = [key for key in groups if key.split("-")[1] == rid or key.split("-")[0] == fid]
        label = "#" + rid[1:] if comp else rid
        if fid:
            label += " · " + fid
        state = "掲載あり" if keys else "詳細未審議"
        attrs: list[Row] = []
        picks = ""
        methods: list[str] = []
        for key in sorted(keys):
            claim, cid = key.split("-")
            f = findings[claim]
            t = tags[f["topic"]]
            op = scope(key, t, groups[key])
            methods.append(claim + " · #" + cid[1:] + " " + op["label"])
            metrics = sorted({METRICS.get(o["metric"], str(o["metric"])) for o in groups[key]})
            attrs.append(
                dict(
                    task=t["task"],
                    method=op["method"],
                    theme=t["theme"],
                    metric=metrics,
                    status=comps[cid]["status"],
                    detail=state,
                    text=" ".join(
                        [
                            comps[cid]["title"],
                            *sorted({o["series"] for o in groups[key]}),
                            *sorted({str(o["position"]) for o in groups[key]}),
                        ]
                    ),
                )
            )
            picks += f'<label><input type="checkbox" value="{key}" data-pick> {claim} · #{cid[1:]} {h(op["label"])} を比較</label>'
        if fid:
            # 本文検索はカード内に限定し、個別課題の属性条件と併用しない。
            finding = findings[fid]
            for passage in (finding["statement"], finding["limit"]):
                for sentence in passage.split("。"):
                    if sentence:
                        attrs.append(dict(text=sentence, detail=state, prose=True))
        if not attrs:
            attrs.append(dict(status=r.get("status", ""), detail=state, text=""))
        for fields in attrs:
            for k in facets:
                v = fields.get(k)
                if v:
                    values[k].update([v] if isinstance(v, str) else v)
        info = "　".join(
            filter(
                None,
                [
                    r.get("status"),
                    r.get("reason"),
                    "Private " + number(r["private"], 0) if r.get("private") is not None else "",
                    *dict.fromkeys(methods),
                ],
            )
        )
        heading = (
            link((rid[1:] if comp else rid) + ".html", r["title"] + " →") if keys else h(r["title"])
        )
        items += f"""<section class="item" id="{rid}" data-name="{h(r["title"])}" data-ids="{rid} {fid or ""}" data-fields="{h(json.dumps(attrs, ensure_ascii=False))}">
        <small>{label}　/　{state}</small><h2>{heading}</h2><p>{h(info)}</p>
        {f'<div class="picks" hidden>{picks}</div>' if picks else ""}</section>"""
    filters = ""
    for k, label in facets.items():
        options = "".join(f"<option>{h(v)}</option>" for v in sorted(values[k]))
        filters += f'<label>{label}<select name="{k}"><option value="">すべて</option>{options}</select></label>'
    if kind == "search":
        filters += '<label>種類<select name="kind"><option value="">すべて</option><option value="C">コンペ</option><option value="K">カード</option></select></label>'
    return page(
        title,
        f"""<div class="catalog"><small>INDEX　/　100 コンペ · 113 カード · 19 文案</small>
    <h1>{title}</h1><details><summary>検索範囲と未審議の表題について</summary><p>複数語は空白で区切ります。詳細未審議は索引のみで、表題には仮説も含みます。表題はカード共通です。手法・指標・評価状況は同じ課題の組で照合します。本文・制約はカード内の一文で検索し、課題別の属性とは組み合わせません。</p></details><noscript>検索・比較の選択には JavaScript が必要です。一覧から詳細を閲覧できます。</noscript>
    <form hidden class="filters" action="{kind}.html"><label class="query">キーワード<input name="q" type="search" placeholder="例　K110、#019、画像分類" maxlength="120"></label>
    <details class="facets" open><summary>絞り込み<span id="active"></span></summary><div>{filters}</div></details>
    <button>検索する</button><a href="{kind}.html">条件を解除</a></form>
    <details id="tray" hidden><summary>選択中の組を確認・解除</summary><ul></ul>
    <button type="button">すべて解除</button></details>
    <div id="notice" role="status"></div>
    <div class="toolbar" hidden><button type="button" id="up">条件へ ↑</button><b role="status" id="count"></b><a id="compare" href="compare.html">比較する</a></div>
    <div id="list">{items}</div></div>""",
    )


def render(d: Row) -> dict[str, str]:
    tags, findings, cards, comps = (
        by_id(d[k]) for k in ("taxonomy", "findings", "knowledge_cards", "competitions")
    )
    groups: dict[str, list[Row]] = defaultdict(list)
    for o in d["observations"]:
        groups[group_id(o)].append(o)
    if {k for k, v in findings.items() if v["featured"]} != set(FEATURED):
        raise ValueError("代表事例")
    out = {
        "index.html": home(d, tags, findings),
        "guide.html": guide(findings),
        "compare.html": compare(groups, findings, comps, tags),
    }
    for kind in ("search", "competitions", "cards"):
        out[kind + ".html"] = index_page(kind, comps, cards, findings, groups, tags)
    topics: dict[str, list[Row]] = defaultdict(list)
    for fid, f in findings.items():
        card = f["card"]
        tag = tags[f["topic"]]
        topics[tag["theme"]].append(f)
        keys = sorted(k for k in groups if k.startswith(fid + "-"))
        sections = ""
        for key in keys:
            cid = key.split("-")[1]
            operation = scope(key, tag, groups[key])["label"]
            sections += f"""<div class="block"><h3>{link(cid[1:] + ".html", "#" + cid[1:] + "　" + comps[cid]["title"] + " →")}</h3>
            <p>{h(operation)}</p>{chart(fid, groups[key])}{records(groups[key], True)}</div>"""
        out[card + ".html"] = page(
            cards[card]["title"],
            f"""<article>
        {link("cards.html#" + card, "← 知見カード")}　/　{link(search(tag["theme"]), tag["theme"])}
        <small>{card}　/　{fid}　/　{h(f["level"])}　/　{f["source"]}</small>
        <h1>{TITLES[fid]}？</h1><p>{h(cards[card]["title"])}（カード表題）</p>
        <b>文案テーマ　{h(tag["theme"])}　·　{h(tag["task"])}</b>
        <p>{h(INTRO.get(fid, ""))}</p>{results(f)}
        {link(compare_url(" ".join(keys)), "比較画面で開く →", "next")}
        <h2>根拠と条件別の違い</h2><p>差は候補 − 対照。数値の改善と、仮説を支持するかどうかは別に読みます。</p>{sections}</article>""",
        )
    for cid, c in comps.items():
        keys = sorted(k for k in groups if k.endswith("-" + cid))
        if not keys:
            continue
        blocks = ""
        contents = ""
        for key in keys:
            fid = key.split("-")[0]
            f = findings[fid]
            tag = tags[f["topic"]]
            if len(keys) > 1:
                contents += f"<li>{link('#' + fid, fid + '　' + TITLES[fid] + '？')}{link(f['card'] + '.html', f['card'] + ' ↗')}</li>"
            operation = scope(key, tag, groups[key])["label"]
            blocks += f"""<div class="block" id="{fid}"><small>{fid}　/　{h(tag["task"])}　/　{h(operation)}</small>
            <h2>{TITLES[fid]}？</h2><p>{h(INTRO.get(fid, ""))}</p>
            {chart(fid, groups[key])}{records(groups[key], True)}
            <details open><summary>関連文案の観測と制約（他課題を含む）</summary>{results(f)}</details>
            {link(f["card"] + ".html", f["card"] + "　知見と次の対照 →", "next")}</div>"""
        out[cid[1:] + ".html"] = page(
            c["title"],
            f"""<article>
        {link("competitions.html#" + cid, "← コンペ一覧")}<small>#{cid[1:]}　/　{c["status"]}　/　{c["source"]}</small>
        <h1>{h(c["title"])}</h1><ul class="toc">{contents}</ul>{link(compare_url(" ".join(keys)), "この課題を比較画面で開く →")}{blocks}</article>""",
        )
    themes = ""
    for i, (theme, items) in enumerate(topics.items(), 1):
        themes += f'<section id="topic{i}"><small>TOPIC {i:02}</small><h2>{h(theme)}</h2>'
        for f in items:
            themes += f"""<h3>{link(f["card"] + ".html", f["id"] + "　" + TITLES[f["id"]] + "？")}</h3>{results(f)}"""
        themes += "</section>"
    out["themes.html"] = page(
        "テーマ別の横断分析", "<article><h1>8つのテーマから読む</h1>" + themes + "</article>"
    )
    defs = "".join(
        f"<dt>{x['numerator']}{'/100' if x['denominator'] else '枚'}</dt><dd>{h(x['label'])}</dd>"
        for x in d["indicators"]
    )
    out["about.html"] = page(
        "集計定義",
        f"""<article><small>ABOUT　/　review-02</small><h1>何を数えたか</h1>
    <p>Kaggle の課題で仮説を立て、同じ問いでも条件によって結果が変わる場面を記録しました。出典は「実施状況と監査記録」（SA）と各ページの出典IDです。</p>
    <dl>{defs}</dl>
    <p>公式記録93件と代替承認1件に、従来の完了を維持した再審議4件を加えて進捗完了98件。外部未達2件を含む全100件を分母にしています。公式保存記録は再現や再採点を保証しません。</p>
    <h2>観測を読む</h2><p>差は元精度での候補 − 対照。両端の丸めにより見た目とずれる場合があります。記載値のみ・比較不能には改善方向を補いません。役割は文案に対する位置付けで、数値の良し悪しとは別です。</p>
    <p>同じ課題の窓・seed・再試行や共有データを独立した追試として数えません。表題や単一の観測から一般的な成功率は求められません。</p>
    {link("guide.html", "実践ガイドへ →", "next")}</article>""",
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
        from tools.phase5c.verify import verify

        verify(folder, pages)
        folder.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    build(parser.parse_args().dest)
