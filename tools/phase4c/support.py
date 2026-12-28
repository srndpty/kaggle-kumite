"""Windows で Phase 4C の依存・保管目録と全件の対照群を別 ID に記録。"""

import csv
import json
import os
import re
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from tools.phase4c.locate import Doc, check, read, sha, validate, write

EXPORTS = [
    (
        17,
        "F00",
        "model.txt initial.npz questions.npz fit-ids.npy columns.json holdout.json holdout.npy example_submission.csv",
    ),
    (43, "F00", "model.joblib submission.csv jigsaw043-package.json"),
    (
        76,
        "final",
        "sample_submission.csv predictions.json holdout_evidence.json selection.json export_evidence.json reef.pt replay.ipynb",
    ),
    (
        88,
        "final-088",
        "birdclef088-weights.pt loss.json exposure.json submit.ipynb kernel-metadata.json",
    ),
]


def utc_birth(p: Path, link: bool = False) -> str:
    return datetime.fromtimestamp((p.lstat() if link else p.stat()).st_birthtime, UTC).isoformat()


def date_jst(text: str) -> str | None:
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone(timezone(timedelta(hours=9))).date().isoformat() if dt.tzinfo else None


def fail(error: OSError) -> None:
    raise error


def inventory(d: Path, rows: list[Doc]) -> Doc:
    link = d / "outputs"
    dr = link.resolve(strict=True).parent
    check(dr.name == d.name and link.samefile(dr / "outputs"), "対象外ディレクトリ")
    keys = {(r["run_id"], r["name"]) for r in rows}
    hits: list[str] = []
    archives: list[Doc] = []
    for root in [dr, d]:
        for parent, folders, files in os.walk(root, onerror=fail, followlinks=False):
            here = Path(parent)
            if here == d:
                folders[:] = [x for x in folders if x not in ("data", "outputs")]
            for name in sorted(files):
                p = here / name
                if (here.name, name) in keys:
                    hits.append(p.relative_to(root).as_posix())
                if p.suffix.lower() == ".zip":
                    with zipfile.ZipFile(p) as z:
                        archives.append(
                            dict(name=name, entries=len(z.filelist), bytes=p.stat().st_size)
                        )
                        for info in z.filelist:
                            parts = info.filename.rsplit("/", 2)
                            if len(parts) > 1 and tuple(parts[-2:]) in keys:
                                hits.append(name + "!" + info.filename)
    return dict(
        **timing(rows),
        extra_candidates=sorted(hits),
        archives=sorted(archives, key=lambda a: a["name"]),
        storage_created_utc=utc_birth(dr / "outputs"),
        data_empty=not any((dr / "data").iterdir()),
    )


def timing(rows: list[Doc]) -> Doc:
    cost = {r["run_id"]: r["runtime_sec"] for r in rows}
    selected = {r["run_id"] for r in rows if r["impact"] == "最終選定元"}
    return dict(
        unmeasured=sorted(k for k, v in cost.items() if v is None),
        source_runtime=sum(v for v in cost.values() if v is not None),
        selected_runtime=sum(v for k, v in cost.items() if k in selected and v is not None),
    )


def main(source: str, identifier: str):
    check(all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [source, identifier]), "ID")
    out = Path("tmp") / ("phase4c-" + identifier)
    out.mkdir()
    base = Path("tmp") / ("phase4c-" + source)
    marker = base / "complete.json"
    ledger = base / "ledger.json"
    manifest = read(marker)
    check(manifest["id"] == source and sha(ledger) == manifest["outputs"]["ledger.json"], "元台帳")
    rows: list[Doc] = read(ledger)
    validate(rows)
    cat = Path("catalog/kaggle100_catalog.csv")
    pins = {
        p.as_posix(): sha(p)
        for p in (cat, marker, ledger, Path(__file__), Path(__file__).with_name("locate.py"))
    }
    with cat.open(encoding="utf-8-sig") as f:
        catalog = list(csv.DictReader(f))
    check(
        sorted(int(c["number"]) for c in catalog) == list(range(1, 101))
        and len({c["slug"] for c in catalog}) == 100,
        "カタログ",
    )
    inventory_by_id: dict[int, Doc] = {}
    controls: list[Doc] = []
    edges: list[Doc] = []
    days: Counter[str] = Counter()
    for c in sorted(catalog, key=lambda r: int(r["number"])):
        i = int(c["number"])
        d = Path("competitions") / f"{i:03}-{c['slug']}"
        link = d / "outputs"
        log = d / "experiments.jsonl"
        pins[log.as_posix()] = sha(log)
        entries = [json.loads(line) for line in log.read_bytes().splitlines()]
        dates = {e["run_id"]: date_jst(e["created_at"]) for e in entries}
        check(len(entries) == len(dates), "run重複")
        days.update(day or "unparsed" for day in dates.values())
        controls.append(
            dict(
                number=i,
                slug=c["slug"],
                linked=link.is_junction() or link.is_symlink(),
                junction_utc=utc_birth(link, True),
                empty=not any(link.iterdir()),
                run_dates_jst=dates,
            )
        )
        subset = [r for r in rows if r["number"] == i]
        if not subset:
            continue
        check(
            all(r["slug"] == c["slug"] for r in subset)
            and pins[log.as_posix()] == manifest["inputs"][log.as_posix()],
            "元ログ",
        )
        for p in (d / "src").glob("*.py"):
            pins[p.as_posix()] = sha(p)
        artifacts = {r["run_id"] + "/" + r["name"]: r for r in subset}
        for entry in entries:
            for name, h in entry["inputs"].items():
                if name not in artifacts:
                    continue
                r = artifacts[name]
                check(h == r["expected_sha256"], "依存の不一致")
                edges.append(
                    dict(
                        competition=i,
                        path=r["path"],
                        sha256=h,
                        consumer=entry["run_id"],
                        input=name,
                    )
                )
        inventory_by_id[i] = inventory(d, subset)
        for n, rid, names in EXPORTS:
            if n == i:
                paths = [link / "exports/outputs/runs" / rid / name for name in names.split()]
                inventory_by_id[i]["export_context"] = {p.as_posix(): p.is_file() for p in paths}
    groups = Counter(r["junction_utc"][:19] for r in controls if r["linked"])
    for name, value in [
        ("dependencies", edges),
        ("inventory", inventory_by_id),
        ("controls", dict(rows=controls, dates_jst=days, link_seconds_utc=groups)),
    ]:
        write(out / (name + ".json"), value)
    write(
        out / "complete.json",
        dict(inputs=pins, outputs={p.name: sha(p) for p in sorted(out.glob("*.json"))}),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
