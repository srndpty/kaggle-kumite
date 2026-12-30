"""配信物の全ファイルを検査。内部の非掲載値や実験ファイルにはアクセスしない。"""

import hashlib
import html
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

from tools.phase5a3b.check import inspect, need, regular

HERE = Path(__file__).resolve().parent
ASSETS = {
    "search.js": "34eb336d7e88f0a9c40c01e797a5311b638d395476f388a96c384e7ce2245443",
    "style.css": "e11b1b1cfa497296cb8b8bb46afd0f6cdb4891aaa85d986e5af89a742a4fcf03",
}
STATIC = {"index", "competitions", "cards", "themes", "search", "about", "guide", "compare"}
FORBIDDEN = re.compile(
    r"(?i)(?:\\|(?:https?|file|javascript|data):|//|/mnt/|/home/|/users/|[a-z]:/|\.\./|\.jsonl|\.ipynb|\.env\b|outputs/|api[_-]?key|bearer\s|password=|secret=|cookie=|token=|x-amz-|onerror=|onclick=|<iframe|<object|<embed)"
)


# コメントも検査する。JS の // や正規表現の \d だけでは拒否しない。
ASSET_RISK = re.compile(
    r"""(?ix)(?: (?:https?|wss?|ftp|file|data|javascript)\s*:
    | ["'\x60(=]\s*//[^\s/] | //[\w.-]+\.[a-z]{2,}\b
    | [a-z]:[\\/] | \\\\[\w.-]+[\\/] | /(?:home|mnt|users|var|tmp|etc|root|opt)/
    | \.\.[\\/] | (?:authorization|bearer|password|secret|cookie|token|api[_-]?key|x-amz-)\b
    | @import\b | \b(?:url|fetch|sendBeacon|WebSocket|EventSource|XMLHttpRequest)\s*\(
    | \b(?:ghp_|github_pat_|sk-)[a-z0-9_-]{10,} )"""
)


def check_asset(text: str) -> None:
    for _ in range(5):
        text = unicodedata.normalize("NFKC", html.unescape(unquote(text))).replace(r"\/", "/")
        text = re.sub(
            r"\\(?:u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2}))", lambda m: chr(int(m[1] or m[2], 16)), text
        )
        need(not ASSET_RISK.search(text), "静的資産の禁止情報")


def verify(folder: Path, pages: dict[str, str]) -> None:
    data = inspect(HERE.parents[1] / "public-data/review-02")
    obs = data["observations"]
    comps = {o["competition"][1:] for o in obs}
    cards = {f["card"]: f["id"] for f in data["findings"]}
    need((len(comps), len(cards), len(obs)) == (21, 19, 84), "観測被覆")
    expected = {k + ".html" for k in STATIC | comps | cards.keys()}
    need(pages.keys() == expected, "画面構成")
    need(not folder.is_symlink() and not folder.is_junction(), "出力先")
    need({p.name for p in folder.iterdir()} == expected | ASSETS.keys(), "余分なファイル・欠落")
    for name in sorted(expected | ASSETS.keys()):
        p = folder / name
        need(regular(p) and p.is_file() and p.stat().st_nlink == 1, "通常ファイル以外")
        raw = p.read_bytes()
        text = raw.decode("utf8")
        if name in ASSETS:
            check_asset(text)
            need(hashlib.sha256(raw).hexdigest() == ASSETS[name], "静的資産の指紋")
            continue
        decoded = text
        for _ in range(5):
            decoded = unicodedata.normalize("NFKC", html.unescape(unquote(decoded)))
        need(not FORBIDDEN.search(decoded), f"禁止情報 {name}")
        need(
            text.count("<script") == text.count('<script defer src="search.js"></script>') == 1,
            "スクリプト",
        )
        for url in re.findall(r'(?:href|src|action)="([^"]+)"', text):
            path, _, frag = html.unescape(url).partition("#")
            target = path.partition("?")[0] or name
            need(target in expected or target in ASSETS, "外部・参照切れ")
            if frag:
                need(f'id="{frag}"' in pages[target], "アンカー")
        ids = re.findall(r' id="([^"]+)"', text)
        need(len(ids) == len(set(ids)), "画面内ID重複")
        stem = p.stem
        observations = Counter(re.findall(r'data-observation="([^"]+)"', text))
        relevant = [
            o
            for o in obs
            if stem == "compare" or o["claim"] == cards.get(stem) or o["competition"] == "C" + stem
        ]
        need(observations == Counter(o["id"] for o in relevant), "観測の所属")
        for o in relevant:
            if o["evaluation"] == "official":
                need(
                    o["form"] == "difference" and o["left"] is None and o["right"] is None,
                    "公式絶対値",
                )
                item = text.split(f'data-observation="{o["id"]}"', 1)[1].split("</li>", 1)[0]
                need("<strong>差分のみ（両端非掲載）" in item, "公式表示")
        need(raw == pages[name].encode(), "ビルド結果の差")
