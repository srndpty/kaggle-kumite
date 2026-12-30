"""配信用ディレクトリと表示上の区別を検査する。"""

import json
import re
import subprocess
from collections import Counter
from html import unescape
from pathlib import Path
from typing import Any

import pytest

from tools.phase5a3b.check import inspect
from tools.phase5c.build import build, h, number, reading, render
from tools.phase5c.verify import verify


def test_bundle(tmp_path: Path) -> None:
    dest = tmp_path / "subpath"
    build(dest)
    assert len(list(dest.glob("*.html"))) == 48
    assert {x.name for x in dest.iterdir() if x.suffix != ".html"} == {"style.css", "search.js"}
    for path in dest.iterdir():
        assert not path.is_symlink()
        doc = path.read_text("utf8")
        for forbidden in [
            "https:",
            "http:",
            "file:",
            "/mnt/",
            "outputs/",
            "experiments.jsonl",
            "innerHTML",
            "None",
            "C:\\",
        ]:
            assert forbidden not in doc
        # JS の属性セレクタは配信ページのリンクではない。
        if path.suffix != ".html":
            continue
        for url in re.findall(r'(?:href|src|action)="([^"]+)"', doc):
            name, _, fragment = url.partition("#")
            target = dest / name.split("?")[0] if name else path
            assert target.is_file() and target.parent == dest
            if fragment:
                assert f'id="{fragment}"' in target.read_text("utf8")
    home = (dest / "index.html").read_text("utf8")
    assert "#099 の公式 0 点" in home and "79件" in home and "94枚" in home
    search = (dest / "compare.html").read_text("utf8")
    assert "図は" not in search and "観測欄は RMSPE の差" in search
    assert search.count('class="comparison"') == 30
    assert search.count("比較不能　") == 6 and search.count("記載値のみ　") == 12
    assert search.count("差分のみ（両端非掲載）") == 18
    for word in ["開発318問", "隔離80問", "278手減", "0手減", "17,935", "3,504", "E06 は選定外"]:
        assert word in (dest / "100.html").read_text("utf8")
    ros = (dest / "019.html").read_text("utf8")
    # 詳細ページには F05 の E03→E06 も併記する。F03 の4件は独立に検査。
    assert ros.count("完全同値") == 5 and "E03 → E06" in ros
    early = (dest / "K113.html").read_text("utf8")
    assert early.count("完全同値") == early.count("P4E-A-r1 → P4E-C-r1") == 4
    assert "+0.0346%" in ros and "−3.06%" in ros
    with pytest.raises(FileExistsError):
        build(dest)


def test_display() -> None:
    assert number(None, 0) == "欠測"
    assert number(0, 0) == "0"
    assert h("<script>") == "&lt;script&gt;"
    for effect in ("改善", "悪化"):
        assert "表示精度未満の" + effect in reading(
            dict(precision=2, left=1, right=1, delta=0, form="pair", zero="rounded", effect=effect)
        )


def test_routes(tmp_path: Path) -> None:
    data = inspect(Path(__file__).resolve().parents[2] / "public-data/review-02")
    pages = render(data)
    dest = tmp_path / "view"
    build(dest)
    verify(dest, pages)
    search = pages["search.html"]
    home = pages["index.html"]
    items = [
        dict(ids=ids, name=unescape(title), fields=json.loads(unescape(fields)))
        for title, ids, fields in re.findall(
            'data-name="([^"]+)" data-ids="([^"]+)" data-fields="([^"]+)"', search
        )
    ]
    assert len(items) == 213
    for key, operation in {
        "F07-C060": "近傍処理（背景）",
        "F07-C001": "単一モデルと4平均",
        "F15-C066": "学習重み変更（制約）",
        "F12-C080": "操作保留",
    }.items():
        fid, cid = key.split("-")
        card = next(f["card"] for f in data["findings"] if f["id"] == fid)
        for path in [
            cid[1:] + ".html",
            card + ".html",
            "compare.html",
            "competitions.html",
            "cards.html",
            "search.html",
        ]:
            assert operation in pages[path]
        assert (
            operation
            in pages["compare.html"].split(f'data-group="{key}"')[1].split("</section>")[0]
        )
    expected: dict[str, list[str]] = {}
    for f in data["findings"]:
        fid = f["id"]
        expected[fid] = [f["card"]]
        page = pages[f["card"] + ".html"]
        for key in ("statement", "limit", "action"):
            assert h(f[key]) in page
        for x in data["observations"]:
            if x["claim"] != fid:
                continue
            cid = x["competition"][1:]
            assert f'href="{cid}.html"' in page
            assert f'href="{f["card"]}.html"' in pages[cid + ".html"]
            for path in (cid + ".html", f["card"] + ".html", "compare.html"):
                assert f'data-observation="{x["id"]}"' in pages[path]
                assert h(reading(x)) in pages[path]
    for table, index, n in (
        ("competitions", "competitions.html", 100),
        ("knowledge_cards", "cards.html", 113),
    ):
        assert pages[index].count('class="item"') == n
        for r in data[table]:
            key = r["id"]
            expected[key] = [key]
            if key.startswith("C"):
                expected["#" + key[1:]] = [key]
            assert f'id="{key}"' in pages[index]
            path = (key[1:] if key.startswith("C") else key) + ".html"
            assert (path in pages) == (r["detail"] != "詳細未審議")
    expected.update(
        {
            "Ｆ０７": ["K001"],
            "＃１００": ["C100"],
            "019": ["C019"],
            "k110": ["K110"],
            "候補の相補性": ["C100", "K110"],
            "観測値と出典ID": [],
            "O0935488e9948": [],
            "f00": [],
            "ｒＯＳＳＭＡＮＮ 早期停止": ["C019", "K113"],
        }
    )
    js = """const {rank}=require("./search.js");
    const [items,expected]=JSON.parse(require("fs").readFileSync(0,"utf8"));
    function ids(q,filters={}){return items.filter(x=>Number.isFinite(rank(x,q,filters))).map(x=>x.ids.split(" ")[0]).sort()}
    const assert=require("assert");
    for(const [q,want] of Object.entries(expected))assert.deepStrictEqual(ids(q),want,q);
    assert.deepStrictEqual(ids("",{theme:"検証と外部評価",kind:"K"}),["K073","K104","K112"]);
    assert.deepStrictEqual(ids("",{method:"解像度",kind:"C"}),["C071","C078","C079"]);
    assert.deepStrictEqual(ids("",{theme:"解像度と評価対象",kind:"C"}),["C071","C078","C079","C080"]);
    assert.deepStrictEqual(ids("",{status:"外部未達"}),["C088","C091"]);
    assert.deepStrictEqual(ids("",{metric:"LogLoss（レーダー分類）",task:"レーダー分類",kind:"K"}),["K112"]);
    assert.deepStrictEqual(ids("",{metric:"RMSPE",method:"早期停止"}),["C019","K113"]);
    assert.deepStrictEqual(ids("独自貢献",{status:"代替承認"}),["K110"]);
    assert.deepStrictEqual(ids("スコアへの影響",{metric:"RMSPE"}),["K113"]);
    assert.deepStrictEqual(ids("スコアへの影響 早期停止"),["K113"]);
    assert.deepStrictEqual(ids("セグメンテーション",{metric:"Dice"}),["K063"]);
    const cards = items.filter(x=>/^K[0-9]+ F/.test(x.ids));
    assert.strictEqual(cards.length,19);
    for (const card of cards){
      const statuses=new Set(card.fields.map(f=>f.status).filter(Boolean));
      assert(statuses.size);
      for (const status of statuses) assert(ids(card.name,{status}).includes(card.ids.split(" ")[0]),card.name);
    }
    for (const q of ["Rossmann RMSLE","Rossmann Private"]) assert.deepStrictEqual(ids(q),[]);
    assert.deepStrictEqual(ids("AP@0.60",{status:"完了・再審議"}),[]);
    assert.deepStrictEqual(ids("AP@0.60",{status:"公式記録"}),["C079","K063"]);
    assert.deepStrictEqual(ids("Rossmann",{metric:"RMSPE"}),["C019","K001","K007","K008","K009","K113"]);
    assert.deepStrictEqual(ids("",{method:"全量再学習",kind:"C"}),["C019","C024","C027"]);
    assert.deepStrictEqual(ids("",{method:"学習重み変更",kind:"C"}),["C066"]);
    assert.deepStrictEqual(ids("",{method:"重み補正",kind:"C"}),["C065","C067"]);
    assert.deepStrictEqual(ids("",{metric:"Dice",kind:"C"}),["C071"]);
    assert.deepStrictEqual(ids("",{metric:"Dice差",kind:"C"}),["C078"]);
    assert.deepStrictEqual(ids("",{metric:"mean_dice",kind:"C"}),["C072","C078"]);
    assert.strictEqual(ids("",{detail:"詳細未審議"}).length,173);
    """
    subprocess.run(
        ["node", "-e", js], input=json.dumps([items, expected]).encode(), cwd=dest, check=True
    )
    links = re.findall('<a class="case" href="([^"]+)"><small>(F..)', home)
    assert len(links) == 6 and dict(links) == {
        "K113.html": "F03",
        "K110.html": "F19",
        "K090.html": "F09",
        "K063.html": "F12",
        "K077.html": "F04",
        "K001.html": "F07",
    }
    assert "K113" in pages["019.html"]
    assert 'href="100.html"' in pages["K110.html"]
    assert pages["themes.html"].count('<section id="topic') == 8
    assert pages["index.html"].count('<b class="m0">') == 94  # 93 マスと凡例
    assert pages["about.html"].count("<dt>") == 4
    assert ".md" not in pages["guide.html"]
    for k, n in (("K113", 4), ("K090", 2), ("K097", 5), ("K112", 3)):
        assert pages[k + ".html"].count('class="bar"') == n
    for term in ("E00-d1", "E00-r3", "0.05074", "-0.14327"):
        assert term in pages["K073.html"]
    for term in ("#071", "#078", "#079", "#080", "batch size"):
        assert term in pages["K063.html"]


def test_leaks_and_coverage(tmp_path: Path) -> None:
    pages = render(inspect(Path(__file__).resolve().parents[2] / "public-data/review-02"))
    dest = tmp_path / "site"
    build(dest)
    for file, old, new, reason in [
        ("compare.html", "差分のみ（両端非掲載）", "0.123 → 0.456", "公式表示"),
        ("019.html", "data-observation=", "other=", "観測の所属"),
        ("K113.html", "</body>", "%2Fhome%2Fexample</body>", "禁止情報"),
        ("K110.html", "</body>", "https://private.invalid</body>", "禁止情報"),
        ("index.html", "guide.html", "bad.html", "参照切れ"),
        ("search.js", "use strict", "changed", "静的資産"),
    ]:
        path = dest / file
        orig = path.read_bytes()
        assert old in orig.decode()
        path.write_bytes(orig.replace(old.encode(), new.encode(), 1))
        with pytest.raises(ValueError, match=reason):
            verify(dest, pages)
        path.write_bytes(orig)
    (dest / "internal.log").touch()
    with pytest.raises(ValueError, match="余分"):
        verify(dest, pages)


def test_asset_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from tools.phase5c.verify import ASSETS, check_asset

    check_asset(r"// 検索語の正規化" + "\n" + r"const id=/^F\d{2}$/;")
    dest = tmp_path / "site"
    build(dest)
    pages = render(inspect(Path(__file__).resolve().parents[2] / "public-data/review-02"))
    for name, fragment in [
        ("search.js", 'fetch("https://example.invalid")'),
        ("search.js", r"// C:\Users\example\sample"),
        ("search.js", r'const a="https\u003a//example.invalid"'),
        ("search.js", "// Authorization: Bearer fake"),
        ("style.css", '@import "theme.css";'),
        ("style.css", "a{background:url(//example.invalid/a)}"),
        ("style.css", "/* %2Fhome%2Fexample%2F */"),
        ("style.css", "/* api_key=test */"),
    ]:
        path = dest / name
        orig = path.read_bytes()
        changed = orig + fragment.encode()
        with monkeypatch.context() as m:
            path.write_bytes(changed)
            m.setitem(ASSETS, name, hashlib.sha256(changed).hexdigest())
            with pytest.raises(ValueError, match="静的資産の禁止情報"):
                verify(dest, pages)
            path.write_bytes(orig)


def test_accessible_catalog_and_restore(tmp_path: Path) -> None:
    dest = tmp_path / "static"
    build(dest)
    for path in dest.glob("*.html"):
        doc = path.read_text("utf8")
        assert '<main id="content" tabindex="-1">' in doc and 'href="#content"' in doc
        assert doc.count("<h1") == 1
        ids = re.findall(r' id="([^"]+)"', doc)
        assert len(set(ids)) == len(ids)
    for name in ("search", "cards", "competitions", "compare"):
        doc = (dest / f"{name}.html").read_text("utf8")
        assert "<noscript>" in doc
        assert doc.count('role="status"') >= 2
        assert "<summary>" in doc
    script = """
    const {selection} = require("./search.js");
    const assert = require("assert").deepStrictEqual;
    const p = new URLSearchParams("pick=F03-C019&pick=F03-C019&pick=F99-C000");
    const allowed = new Set(["F03-C019","F19-C100"]);
    const test = hash => [...selection(p, hash, allowed)];
    assert(test(""),["F03-C019"]);
    assert(test("#pick="),[]);
    assert(test("#pick=F19-C100,F19-C100,F09-C000"),["F19-C100"]);
    assert(test("#pick=%xx"),["F03-C019"]);
    """
    subprocess.run(["node", "-e", script], cwd=dest, check=True)


def test_failed_bundle_never_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.phase5c import verify as checks

    dest = tmp_path / "preview"
    monkeypatch.setitem(checks.ASSETS, "style.css", "0" * 64)
    with pytest.raises(ValueError, match="静的資産の指紋"):
        build(dest)
    assert not dest.exists() and not list(tmp_path.iterdir())


# 5C.2 の30組の審議表。操作名はスナップショットだけからは決まらない。
REVIEWED_OPERATIONS = {
    "F01-C001": "内側OOF（直接比較）",
    "F02-C019": "分割別の店舗統計追加（直接比較）",
    "F02-C024": "分割別の特徴比較（条件）",
    "F03-C019": "早期停止（直接比較）",
    "F04-C096": "低ランク統計（直接比較）",
    "F05-C019": "暦の打ち切り（直接比較）",
    "F06-C019": "対数変換（直接比較）",
    "F06-C024": "対数変換（直接比較）",
    "F07-C001": "単一モデルと4平均（記載・診断）",
    "F07-C019": "全量再学習（記載・診断）",
    "F07-C024": "全量再学習（直接比較）",
    "F07-C027": "全量再学習（直接比較）",
    "F07-C060": "近傍処理（背景）",
    "F08-C060": "近傍平均（直接比較）",
    "F09-C029": "採点区間（直接比較）",
    "F10-C028": "損失の頭打ちと停止指標変更（直接比較）",
    "F11-C028": "整数丸め（直接比較）",
    "F12-C071": "解像度（直接比較）",
    "F12-C078": "解像度（直接比較・バッチサイズ変更を伴う）",
    "F12-C079": "解像度（直接比較）",
    "F12-C080": "操作保留（反例・操作の特定不可）",
    "F13-C072": "空マスク判定（直接比較）",
    "F14-C077": "重複棄却（直接比較）",
    "F15-C065": "重み補正（直接比較）",
    "F15-C066": "学習重み変更（制約）",
    "F15-C067": "重み補正（直接比較）",
    "F16-C056": "平均負対数尤度（CV直接比較・外部は別run診断）",
    "F17-C039": "件数調整（直接比較）",
    "F18-C061": "バンド差と角度（直接比較）",
    "F19-C100": "問題別選択（直接比較）",
}


def check_groups(page: str, data: dict[str, Any]) -> None:
    cards = {f["id"]: f["card"] for f in data["findings"]}
    groups: dict[str, set[str]] = {}
    for row in data["observations"]:
        key = row["claim"] + "-" + row["competition"]
        groups.setdefault(key, set()).add(row["id"])
    assert len(groups) == 30 and groups.keys() == REVIEWED_OPERATIONS.keys()
    ids = [o["id"] for o in data["observations"]]
    assert len(ids) == len(set(ids)) == 84
    sections = re.findall(
        r'<section class="comparison" data-group="([^"]+)">(.*?)</section>', page, re.S
    )
    assert Counter(key for key, _ in sections) == Counter(groups.keys()), "比較グループ"
    assert Counter(re.findall(r'data-observation="([^"]+)"', page)) == Counter(ids), "観測の一意性"
    choices = re.findall(
        r'<label><input name="pick" type="checkbox" value="([^"]+)"> (.*?)</label>', page
    )
    assert Counter(key for key, _ in choices) == Counter(groups.keys()), "選択肢集合"
    assert page.count('name="pick"') == len(groups)
    for key, section in sections:
        fid, cid = key.split("-")
        title = f"{fid} · #{cid[1:]}"
        operation = REVIEWED_OPERATIONS[key]
        assert Counter(re.findall(r'data-observation="([^"]+)"', section)) == Counter(
            groups[key]
        ), f"所属 {key}"
        assert unescape(dict(choices)[key]) == title + "　" + operation, f"選択肢 {key}"
        assert f"<small>{title}　/" in section and f"<h2>{operation}</h2>" in section, f"操作 {key}"
        assert re.findall(r'href="([^"]+)"', section) == [
            cid[1:] + ".html",
            cards[fid] + ".html",
        ], f"リンク {key}"


def test_observation_identity_and_display() -> None:
    """表示用の関数とは独立に、同じ行の数値・系列・両端・出典を突合する。"""
    from tools.phase5b.check import observation

    data = inspect(Path(__file__).resolve().parents[2] / "public-data/review-02")
    pages = render(data)
    check_groups(pages["compare.html"], data)
    cards = {f["id"]: f["card"] for f in data["findings"]}
    for o in data["observations"]:
        observation(o)  # 文書側の差分・改善方向・出典検査
        location = f"#{o['competition'][1:]} · {o['evaluation']} / {o['series']} · {o['position']} · {o['metric']}"
        if o["seed"] is not None:
            location += f" · seed {o['seed']}"
        ends = f"{o['baseline'] or '対照記載なし'} → {o['candidate'] or '候補記載なし'}"
        source = f"{o['role']}　{o['id']}　{o['source']}"
        precision = o["precision"]
        values = [
            f"{o[k]:,.{precision}f}" if o[k] is not None else "欠測" for k in ("left", "right")
        ]
        if o["form"] == "reported":
            expected = "記載値のみ　" + (" / ".join(x for x in values if x != "欠測") or "欠測")
        elif o["form"] == "incomparable":
            expected = "比較不能　" + " / ".join(values)
        else:
            base = " → ".join(values) if o["form"] == "pair" else "差分のみ（両端非掲載）"
            change = f"{o['delta']:+,.{precision}f}（{o['effect']}）"
            if o["delta"] == 0:
                change = "0（完全同値）" if o["zero"] == "exact" else "表示精度未満の" + o["effect"]
            expected = base + "　差 " + change
        for stem in ("compare", cards[o["claim"]], o["competition"][1:]):
            row = (
                pages[stem + ".html"]
                .split(f'data-observation="{o["id"]}"', 1)[1]
                .split("</li>", 1)[0]
            )
            sense = {"min": "小さい方が良い", "max": "大きい方が良い", "none": "記述"}[
                o["direction"]
            ]
            assert (
                unescape(row.split("<small>", 1)[1].split("</small>", 1)[0])
                == location + " · " + sense
            ), f"方向 {stem} {o['id']}"
            for token in (
                ends,
                source,
                f"<strong>{expected}</strong>",
                f'data-form="{o["form"]}"',
            ):
                assert token in unescape(row), (stem, o["id"], token)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("小さい方が良い", "大きい方が良い"),
        ("大きい方が良い", "小さい方が良い"),
        (" · 記述</small>", " · 記述 · 大きい方が良い</small>"),
        (" · 小さい方が良い</small>", "</small>"),
    ],
)
def test_wrong_direction(monkeypatch: pytest.MonkeyPatch, old: str, new: str) -> None:
    def changed(data: dict[str, Any]) -> dict[str, str]:
        pages = render_original(data)
        assert old in pages["compare.html"]
        pages["compare.html"] = pages["compare.html"].replace(old, new, 1)
        return pages

    render_original = render
    monkeypatch.setitem(globals(), "render", changed)
    with pytest.raises(AssertionError, match="方向"):
        test_observation_identity_and_display()


def test_misplaced_group() -> None:
    data = inspect(Path(__file__).resolve().parents[2] / "public-data/review-02")
    page = render(data)["compare.html"]
    rows = re.findall(r"<li data-observation=.*?</li>", page, re.S)
    for left, right, reason in [
        ('data-group="F03-C019"', 'data-group="F19-C100"', "所属"),
        ('value="F03-C019"', 'value="F19-C100"', "選択肢"),
        (rows[0], rows[-1], "所属"),
    ]:
        changed = page.replace(left, "__swap__").replace(right, left).replace("__swap__", right)
        with pytest.raises(AssertionError, match=reason):
            check_groups(changed, data)
    with pytest.raises(AssertionError, match="比較グループ"):
        check_groups(page.replace('data-group="F03-C019"', 'data-group="F19-C100"'), data)
