"""進捗表はカタログの現行100枠と、各行から再集計した件数に一致する。"""

import re
from collections import Counter
from pathlib import Path

from kumite.catalog import load_catalog

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTED_STATUSES = {
    "完了",
    "実装・学習完了、品質ゲート保留",
    "実装・学習完了、外部評価未達",
}
VALID_STATUSES = EXPERIMENTED_STATUSES | {"P0 で中断", "差し替え", "未着手", "P2 レビュー待ち"}


def test_progress_matches_catalog_and_totals() -> None:
    catalog = load_catalog(ROOT / "catalog/kaggle100_catalog.csv")
    expected = {f"{item.number:03d}": item for item in catalog}
    sections: dict[str, int] = {}
    summary: dict[str, int] = {}
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    category = ""
    for line in (ROOT / "PROGRESS.md").read_text(encoding="utf-8").splitlines():
        if heading := re.fullmatch(r"## ([A-Z])\. .+（(\d+)）", line):
            category = heading[1]
            assert category not in sections
            sections[category] = int(heading[2])
        elif total := re.fullmatch(r"\| ([^|]+) \| (\d+|\*\*\d+\*\*) \|", line):
            assert total[1] not in summary
            summary[total[1]] = int(total[2].strip("*"))
        elif re.match(r"\| \d+ \|", line):
            number, title, status, _ = line[2:-2].split(" | ", 3)
            assert status in VALID_STATUSES, (number, status)
            assert number not in seen
            seen.add(number)
            item = expected[number]
            assert category == item.category, number
            path = ROOT / "competitions" / item.dir_name
            readme = path / "README.md"
            if status == "未着手":
                assert title == item.title and not readme.exists(), number
            else:
                assert title == f"[{item.title}](competitions/{item.dir_name}/README.md)"
                assert readme.is_file(), number
            if status in EXPERIMENTED_STATUSES:
                for filename in ("experiments.jsonl", "report.md"):
                    artifact = path / filename
                    assert artifact.is_file() and artifact.stat().st_size > 0, (number, filename)
            if status == "完了":
                assert not re.search(r"^- \[ \] ", readme.read_text(encoding="utf-8"), re.M), number
            elif status == "P2 レビュー待ち":
                text = readme.read_text(encoding="utf-8")
                for phase in range(3):
                    assert f"- [x] P{phase}." in text, number
                assert "- [ ] P3." in text, number
            counts[status] += 1

    assert seen == set(expected)
    assert sections == dict(Counter(item.category for item in catalog))
    assert summary.pop("**合計**") == len(catalog) == 100
    assert summary == dict(counts)
