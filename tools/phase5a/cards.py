"""知見カードの索引。証跡の参照先と記述の解釈を分ける。"""

import re
from collections.abc import Iterable
from pathlib import Path

from tools.phase5a.build import Row, check

LINK = re.compile(r"\]\(([^)]+)\)")
OWNER = re.compile(r"competitions/(\d{3}-[\w-]+)(?:/|$)")
TOKEN = re.compile(
    r"(?<![\w-])(?:P4E-[ABC]-r\d+|[A-Z]\d{1,3}[A-Z]?(?:-[a-zA-Z0-9_-]+)*)(?![a-zA-Z0-9_-])"
)


def status(line: str, index: str) -> Row:
    raw = re.sub(r"^- 状態(?:[:：　]|は)\s*", "", line).strip()
    candidate = next((x for x in ("仮説", "再現", "条件付き") if raw.startswith(x)), None)
    if raw.startswith("確認済み（1 コンペ"):
        candidate = "仮説"
    return dict(
        original=line,
        index=index,
        candidate=candidate,
        variant=not re.fullmatch(r"- 状態[:：　]\s*(仮説|再現|条件付き)", line),
        review="要審議" if candidate != index else "原文対応",
        mismatch=candidate != index,
    )


def card_files(files: Iterable[Path], listing: str, count: int) -> dict[str, tuple[Path, str]]:
    refs = re.findall(r"^\|\s*\[(K\d{3})\]\(([^)]+)\)\s*\|\s*([^|]+)\|", listing, re.M)
    found: dict[str, Path] = {}
    for p in files:
        cid = p.name[:4]
        check(re.fullmatch(r"K\d{3}-.+\.md", p.name) and cid not in found, "カード番号・重複")
        found[cid] = p
    check(
        len(refs) == len({x[0] for x in refs}) == count
        and set(found) == {f"K{i:03}" for i in range(1, count + 1)},
        "一覧の欠落・重複",
    )
    out: dict[str, tuple[Path, str]] = {}
    for cid, name, label in refs:
        check(cid in found and found[cid].name == name, "カード未登録・ファイル名")
        out[cid] = (found[cid], label.strip())
    return out


def reference(text: str, names: dict[int, str], runs: dict[str, set[str]]) -> Row:
    owners = set(OWNER.findall(text))
    ids = {int(x) for x in re.findall(r"#(\d{3})(?!\d)", text)}
    ids.update(int(x[:3]) for x in owners)
    # 表なら結果欄に現れる指標や型番をrunと誤認しない。
    cells = text.split("|")
    segment = cells[2] if len(cells) >= 5 else text
    tokens = sorted(
        {
            x
            for x in TOKEN.findall(LINK.sub("]", segment))
            if not x.startswith("K") and x not in {"L1", "L2", "F2"}
        }
    )
    location = None
    if any(i not in names for i in ids):
        state = "unknown_competition"
    elif owners and any(names[int(x[:3])] != x for x in owners):
        state = (
            "historical"
            if all((Path("competitions") / x).is_dir() for x in owners)
            else "unknown_slug"
        )
    elif len(ids) != 1:
        state = "ambiguous" if ids else "unparsed"
    else:
        location = names[next(iter(ids))]
        state = (
            "unparsed"
            if not tokens
            else "unresolved_run"
            if set(tokens) - runs[location]
            else "multiple"
            if len(tokens) > 1
            else "located"
        )
    return dict(
        owner=location,
        explicit=sorted(owners),
        numbers=sorted(ids),
        tokens=tokens,
        status=state,
        unresolved=sorted(set(tokens) - runs[location]) if location else [],
    )


def index_cards(names: dict[int, str], runs: dict[str, set[str]], count: int) -> dict[str, Row]:
    folder = Path("knowledge")
    catalog = card_files(
        sorted(folder.glob("K*.md")), (folder / "README.md").read_text("utf8"), count
    )
    cards: dict[str, Row] = {}
    for cid, (file, label) in catalog.items():
        lines = file.read_text("utf8").splitlines()
        title = re.fullmatch(r"# " + cid + r"[:：\s]+(.+)", lines[0])
        if title is None:
            raise ValueError(f"タイトル {cid}")
        (line,) = [s for s in lines if s.startswith("- 状態")]
        refs: list[Row] = []
        links: list[Row] = []
        for num, s in enumerate(lines, 1):
            for url in LINK.findall(s):
                dest = url.split("#")[0]
                if not dest or "://" in dest:
                    continue
                path = file.parent / dest
                if (
                    "/outputs/" in dest
                    or "/data/" in dest
                    or not path.resolve().is_relative_to(Path.cwd())
                ):
                    result = "not_checked"
                else:
                    result = "exists" if path.exists() else "broken"
                links.append(dict(line=num, status=result))
            if (
                num <= lines.index("## 証跡") + 1
                or not s.strip()
                or s.startswith(("|---", "| コンペ", "##"))
            ):
                continue
            ref = reference(s, names, runs)
            refs.append(dict(line=num, **ref))
        cards[cid] = dict(
            title=title[1],
            source=file.as_posix(),
            state=status(line, label),
            references=refs,
            links=links,
            comparisons=[],
        )
    return cards
