"""配信用ディレクトリと表示上の区別を検査する。"""

import re
from pathlib import Path

import pytest

from tools.phase5c.build import build, h, number, reading


def test_bundle(tmp_path: Path) -> None:
    dest = tmp_path / "subpath"
    build(dest)
    assert {x.name for x in dest.iterdir()} == {
        "index.html",
        "search.html",
        "019.html",
        "100.html",
        "K110.html",
        "style.css",
        "search.js",
    }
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
        for url in re.findall(r'(?:href|src|action)="([^"]+)"', doc):
            name, _, fragment = url.partition("#")
            target = dest / name.split("?")[0] if name else path
            assert target.is_file() and target.parent == dest
            if fragment:
                assert f'id="{fragment}"' in target.read_text("utf8")
    home = (dest / "index.html").read_text("utf8")
    assert "#099 の公式 0 点" in home and "79件" in home and "94枚" in home
    search = (dest / "search.html").read_text("utf8")
    assert search.count('class="item"') == 19
    assert search.count("比較不能　") == 6 and search.count("記載値のみ　") == 12
    assert search.count("差分のみ（両端非掲載）") == 18
    for word in ["開発318問", "隔離80問", "278手減", "0手減", "17,935", "3,504", "E06 は選定外"]:
        assert word in (dest / "100.html").read_text("utf8")
    ros = (dest / "019.html").read_text("utf8")
    assert ros.count("完全同値") == 4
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
    import json
    import subprocess
    from html import unescape

    from tools.phase5a3b.check import inspect

    data = inspect(Path(__file__).resolve().parents[2] / "public-data/review-02")
    dest = tmp_path / "view"
    build(dest)
    search = (dest / "search.html").read_text("utf8")
    home = (dest / "index.html").read_text("utf8")
    items = [
        dict(ids=ids, key=unescape(key))
        for ids, key in re.findall('data-ids="([^"]+)" data-key="([^"]+)"', search)
    ]
    assert len(items) == 19
    expected: dict[str, list[str]] = {}
    for f in data["findings"]:
        fid = f["id"]
        expected[fid] = expected[f["card"]] = [fid]
    for x in data["observations"]:
        comp = x["competition"]
        expected[comp] = sorted(
            {o["claim"] for o in data["observations"] if o["competition"] == comp}
        )
    expected.update(
        {
            "Ｆ０７": ["F07"],
            "＃１００": ["F19"],
            "019": expected["C019"],
            "k110": ["F19"],
            "候補の相補性": ["F19"],
            "観測値と出典ID": [],
            "O0935488e9948": [],
            "f00": [],
        }
    )
    js = """const {matches}=require("./search.js");
    const [items,expected]=JSON.parse(require("fs").readFileSync(0,"utf8"));
    for(const [q,ids] of Object.entries(expected)){
      require("assert").deepStrictEqual(items.filter(x=>matches(x,q)).map(x=>x.ids.split(" ")[0]).sort(), ids,q);
    }"""
    subprocess.run(
        ["node", "-e", js], input=json.dumps([items, expected]).encode(), cwd=dest, check=True
    )
    links = re.findall('<a class="case" href="([^"]+)"><small>(F..)', home)
    assert len(links) == 6 and {k for _, k in links} == {"F03", "F19", "F09", "F12", "F04", "F07"}
    for link, key in links:
        assert link == {"F03": "019.html", "F19": "100.html"}.get(key, "search.html?q=" + key)
    assert 'href="K110.html"' in search and 'href="100.html"' in (dest / "K110.html").read_text(
        "utf8"
    )
    assert "K113" in (dest / "019.html").read_text("utf8")
