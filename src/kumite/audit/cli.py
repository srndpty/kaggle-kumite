"""機械可読台帳と日本語の例外一覧を新規の監査 ID にのみ出力する。"""

import argparse
import json
import re
import subprocess
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from kumite.catalog import Competition, load_catalog
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256

from .external import external
from .inventory import ERROR, FAIL, LEVELS, UNKNOWN, Audit, Doc, InvalidEvidence, inventory
from .selection import export_link, selection
from .worker import verify


def catalog(root: Path) -> list[Competition]:
    rows = load_catalog(root / "catalog/kaggle100_catalog.csv")
    if (
        not rows
        or len({c.number for c in rows}) != len(rows)
        or len({c.slug for c in rows}) != len(rows)
        or any(c.number <= 0 or not re.fullmatch(r"[\w-]+", c.slug) for c in rows)
    ):
        raise ValueError("カタログの識別子不正")
    return rows


def progress(c: Competition, text: str) -> tuple[str, str]:
    rows = [
        line[2:-2].split(" | ", 3)
        for line in text.splitlines()
        if line.startswith(f"| {c.number:03} | ")
    ]
    if (
        len(rows) != 1
        or len(rows[0]) != 4
        or f"(competitions/{c.dir_name}/README.md)" not in rows[0][1]
    ):
        return "", ""
    return rows[0][2], rows[0][3]


def attempt(a: Audit, key: str, fn: Callable[[Audit], None]) -> None:
    try:
        fn(a)
    except FileNotFoundError:
        a.mark(key, UNKNOWN, "参照先なし。ストレージと証跡を確認")
    except (InvalidEvidence, json.JSONDecodeError, UnicodeDecodeError) as exc:
        a.mark(key, FAIL, f"記録の形式・参照不一致（{type(exc).__name__}）。原記録を照合")
    except Exception as exc:
        a.mark(key, ERROR, f"検査処理の異常（{type(exc).__name__}）。実行環境を確認")


def inspect(root: Path, c: Competition, level: str, text: str) -> Doc:
    a = Audit(root, c, level, *progress(c, text))
    attempt(a, "inventory", inventory)
    if a.runs:
        attempt(a, "selection", selection)
        attempt(a, "export", export_link)
        attempt(a, "rescore", verify)
        attempt(a, "external", external)
    return a.finish()


def summary(records: list[Doc]) -> Doc:
    entries = [entry for row in records for entry in row.get("runs", [])]
    checks = [c for row in records for c in row["checks"]]
    roles = Counter(e["role"] for e in entries)
    return dict(
        targets=len(records),
        experimented=sum(bool(r.get("runs")) for r in records),
        log_lines=sum(r.get("runs_lines", 0) for r in records),
        unique_runs=len(entries),
        known_export_refits=sum(
            e["full_refit"] is True for r in records for e in r.get("exports", [])
        ),
        missing_files=sum(len(r.get("missing", [])) for r in records),
        export_runs=sum(len(r.get("exports", [])) for r in records),
        roles={
            k: roles[k]
            for k in sorted(
                set(roles)
                | {
                    "comparison",
                    "rerun",
                    "diagnostic",
                    "additional_seed",
                    "unknown",
                    "final_fit",
                    "baseline",
                }
            )
        },
        eligibility=Counter(
            {True: "included", False: "excluded", None: "unknown"}[e["eligible"]] for e in entries
        ),
        historical=Counter(r["historical_status"] for r in records),
        contracts=Counter(str(r.get("contract", "unknown")) for r in records),
        external=Counter(r.get("external", {}).get("classification", "unknown") for r in records),
        official_rate=None,
        confirmed_official=sum(r.get("external", {}).get("official", False) for r in records),
        statuses=Counter(c["status"] for c in checks),
        met=sum(r["requested_met"] for r in records),
        requested_met=all(r["requested_met"] for r in records),
        errors=sum(c["status"] == ERROR for c in checks),
    )


def save(path: Path, value: object) -> None:
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def check_scope(rows: list[Competition], text: str, expected: range) -> None:
    numbers = [c.number for c in rows]
    listed = re.findall(r"^\| (\d+) \|", text, re.M)
    if sorted(numbers) != list(expected) or sorted(listed) != sorted(f"{n:03}" for n in expected):
        raise ValueError("全件範囲と進捗表の番号が不一致")
    states = Counter[str]()
    for c in rows:
        state, _ = progress(c, text)
        title = f"| {c.number:03} | [{c.title}](competitions/{c.dir_name}/README.md) | "
        if not state or not any(line.startswith(title) for line in text.splitlines()):
            raise ValueError("進捗表と現行枠が不一致")
        states[state] += 1
    totals = re.findall(r"^\| ([^|]+) \| (\d+|\*\*\d+\*\*) \|$", text, re.M)
    counts = {k: int(v.strip("*")) for k, v in totals}
    if len(totals) != len(counts) or counts.pop("**合計**", None) != len(rows) or counts != states:
        raise ValueError("進捗表の集計不一致")


def run(
    root: Path, number: int | None, level: str, identifier: str, *, expected: range = range(1, 101)
) -> int:
    if (
        not re.fullmatch("[a-zA-Z0-9_-]{1,80}", identifier)
        or level not in LEVELS
        or (number is None and level != "inventory")
    ):
        raise ValueError("監査範囲")
    dest = root / "tmp/audits" / identifier
    if dest.parent.resolve() != root.resolve() / "tmp/audits":
        raise ValueError("出力先リンク")
    dest.mkdir(parents=True, exist_ok=False)
    start = datetime.now(UTC).isoformat()
    rows = catalog(root)
    targets = [c for c in rows if number is None or c.number == number]
    if not targets:
        raise ValueError("対象なし")
    progress_file = root / "PROGRESS.md"
    text = progress_file.read_text("utf8")
    if number is None:
        check_scope(rows, text, expected)
    records = [inspect(root, c, level, text) for c in targets]
    totals = summary(records)
    totals["catalog"] = len(rows)
    files = [
        root / "catalog/kaggle100_catalog.csv",
        progress_file,
        *sorted((root / "src/kumite").rglob("*.py")),
        root / "uv.lock",
        root / "dev.ps1",
        root / "pyproject.toml",
    ]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    meta = dict(
        schema=1,
        audit_id=identifier,
        level=level,
        targets=[c.dir_name for c in targets],
        started=start,
        finished=datetime.now(UTC).isoformat(),
        commit=head.stdout.strip() if not head.returncode else None,
        inputs={p.relative_to(root).as_posix(): file_sha256(p) for p in files if p.is_file()},
    )
    save(dest / "ledger.json", records)
    save(dest / "summary.json", totals)
    save(dest / "execution.json", meta)
    notes = [
        "# 監査の例外・未確認事項",
        "",
        "今回の範囲外の検査も台帳では UNVERIFIED としている。",
        "",
        "## 不一致・処理異常",
        "",
    ]
    pending: list[str] = ["", "## 証跡不足・個別確認", ""]
    for r in records:
        for c in r["checks"]:
            if c["status"] in (FAIL, ERROR, UNKNOWN):
                if c["reason"] == "未実施":
                    continue
                target = pending if c["status"] == UNKNOWN else notes
                target.append(f"- #{r['number']:03} {c['item']} {c['status']}　{c['reason']}")
    notes.extend(pending)
    (dest / "exceptions.md").write_text("\n".join(notes) + "\n", "utf8", newline="\n")
    save(dest / "complete.json", {p.name: file_sha256(p) for p in sorted(dest.iterdir())})
    print(identifier, json.dumps(totals, ensure_ascii=False))
    return 2 if totals["errors"] else 0 if totals["requested_met"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description="読み取り専用のコンペ監査")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--competition", type=int)
    g.add_argument("--all", action="store_true")
    p.add_argument("--level", choices=LEVELS, default="inventory")
    p.add_argument("--audit-id", default=uuid.uuid4().hex)
    args = p.parse_args()
    try:
        return run(REPO_ROOT, args.competition, args.level, args.audit_id)
    except Exception as exc:
        print(f"監査未完了（{type(exc).__name__}）。監査ID、範囲、入力と出力先を確認してください")
        return 2
