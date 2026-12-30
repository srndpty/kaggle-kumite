"""合成入力だけで候補データの境界を検査する。"""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def m() -> ModuleType:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "path", [str(Path(__file__).parents[1]), *sys.path])
        return import_module("tools.phase5a3b.check")


@pytest.mark.parametrize(
    "value",
    [
        r"C:\Users\Example\local",
        r"\\host\share",
        "/mnt/c/Users/demo",
        "/home/example/data",
        "file:///fake",
        "%252Fhome%252Fdemo",
        "Ｃ：＼個人",
        "%3Cscript%3E",
        "&#x3C;iframe&gt;",
        "https://example.invalid",
        "https://guest:fake@example.invalid",
        "https://example.invalid?q=1",
        "[例](host)",
        "**強調**",
        "<b>",
        "javascript:alert(0)",
        "data:image/png;base64,AAAA",
        "Cookie: fake=none",
        "Bearer fake",
        "a" * 500,
        "user@example.invalid",
        "x\u200by",
        r"\u002fhome",
        "TOKEN=fake",
    ],
)
def test_leak(m: ModuleType, value: str) -> None:
    with pytest.raises(ValueError):
        m.clean(value)


@pytest.mark.parametrize(
    "value",
    ["比較 E03→E04", "分母 98/100", "対照 A/B/C", "差 −0.03 ± 0.01", "損失 ≤ 1", "Statoil/C-CORE"],
)
def test_text(m: ModuleType, value: str) -> None:
    m.clean(value)


@pytest.mark.parametrize("name", [".log", "snapshot.json.bak", "other.json", ".DS_Store"])
def test_extra(m: ModuleType, tmp_path: Path, name: str) -> None:
    (tmp_path / m.FILE).write_text("{}", "utf8")
    (tmp_path / name).touch()
    with pytest.raises(ValueError, match="ディレクトリ"):
        m.inspect(tmp_path)


def test_link(m: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / m.FILE
    p.write_text("{}", "utf8")

    def link(self: Path) -> bool:
        return self == p

    monkeypatch.setattr(Path, "is_symlink", link)
    with pytest.raises(ValueError, match="ファイル"):
        m.inspect(tmp_path)


def test_invalid(m: ModuleType, tmp_path: Path) -> None:
    p = tmp_path / m.FILE
    for content in [b"{", b"\xff", b'{"x":1,"x":2}', b'{"snapshot":"x"}', b"[]"]:
        p.write_bytes(content)
        with pytest.raises(ValueError):
            m.inspect(tmp_path)


def test_types(m: ModuleType) -> None:
    assert m.valid("n", 0) and m.valid("n?", None)
    for x in (None, True, float("nan"), float("inf"), "0", [[0]]):
        assert not m.valid("n", x)
    with pytest.raises(ValueError):
        json.loads('{"id":0,"id":1}', object_pairs_hook=m.pairs)


def test_pair(m: ModuleType) -> None:
    g = import_module("tools.phase5a3b.generate")
    x = dict(
        precision=2,
        metric="rmspe",
        series="cv",
        claim="F02",
        runs=["a", "b"],
        position="pooled",
        role="条件",
        values=[1.004, 1.006],
        delta=0.002,
        maximize=False,
        owner="019-x",
        seed=42,
    )
    y = g.observation(x)
    assert y["delta"] == 0 and y["right"] - y["left"] > 0 and y["effect"] == "悪化"
    m.semantics(y)
    assert y["zero"] == "rounded"
    for d, label, state in [(-0.002, "改善", "rounded"), (0, "同値", "exact")]:
        example = g.observation(dict(x, values=[1, 1 + d], delta=d))
        m.semantics(example)
        assert (example["delta"], example["effect"], example["zero"]) == (0, label, state)
    with pytest.raises(ValueError, match="数値:ゼロ"):
        m.semantics(dict(y, zero="exact"))
    for z in (dict(maximize=True), dict(delta=0.01), dict(runs=["a", "a"])):
        with pytest.raises(ValueError):
            g.observation({**x, **z})


def test_dictionary(m: ModuleType) -> None:
    g = import_module("tools.phase5a3b.generate")
    text = g.BOOK.read_text("utf8")
    assert g.sha(text.encode()) == g.COPY
    book = json.loads(text)
    assert [len(book[k]) for k in ("competitions", "cards", "claims")] == [100, 113, 19]
    for name in ("competitions", "cards"):
        for title in book[name].values():
            m.clean(title)
    for item in book["claims"].values():
        for value in item.values():
            m.clean(value)


@pytest.mark.parametrize(
    "series,position",
    [("private", "全体"), ("public", "全体"), ("note", "Public"), ("note", "Private")],
)
def test_no_absolute(m: ModuleType, series: str, position: str) -> None:
    row = dict(series=series, position=position, evaluation="diagnostic", left=0, right=None)
    with pytest.raises(ValueError, match="掲載:公式両端"):
        m.policy(dict(competitions={}, observations=dict(example=row)))


def test_manuscript(m: ModuleType) -> None:
    g = import_module("tools.phase5a3b.generate")
    f = import_module("tools.phase5a3.findings")
    for plan in f.claims().values():
        path = next(Path("knowledge").glob(plan["card"] + "-*.md"))
        plan.update(source=path.as_posix(), sha256=m.sha(path.read_bytes()))
        a = dict(inputs={f.PLAN.as_posix(): m.sha(f.PLAN.read_bytes())})
        refs = [dict(claim=plan["id"], id="example")]
        trace = g.claim_trace(a, plan, refs)
        assert trace["manuscript"]["path"] != trace["knowledge_card"]["path"]
        with pytest.raises(ValueError, match="原稿行"):
            g.claim_trace(a, dict(plan, line=plan["line"] - 1), refs)
