"""Phase 4C 専用。履歴と保存物は読み取り専用。WSL の照合後に Windows で集約。"""

import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

Doc = dict[str, Any]
B = Path("tmp/phase3b-rv-final/index.json")
C = Path("tmp/phase3c-rev2/index.json")
D = Path("tmp/phase3d3-approved1")
PINS = {
    B: "7a83dbd5ec2d75697331c58072eb010d15d8202169443f277af6d77d4f0d4ae0",
    C: "2f1291292dee375113c73f9d0921668bec1996b24159123d3563180084bb537c",
    D / "complete.json": "b2dbfe8a072de0c31f5d70ae437d7087a0e7e7aeabc3560103448076ee6ec5db",
}
EXPECTED = {
    6: 18,
    8: 54,
    9: 18,
    13: 40,
    17: 18,
    43: 42,
    56: 15,
    57: 110,
    62: 26,
    68: 43,
    75: 42,
    76: 14,
    86: 54,
    88: 63,
    99: 18,
}
STATES = ("match", "candidate", "mismatch", "unknown", "blocked", "not_checked")
FOLLOW = {88: "4A", 17: "4B", 43: "4B", 76: "4B"}


def check(ok: object, why: str):
    if not ok:
        raise ValueError(why)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(p: Path, data: Any):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def role(name: str) -> str:
    if name.startswith("oof"):
        return "OOF"
    if name == "cv_evidence.json":
        return "CV証跡"
    if name.endswith((".model", ".pt", ".pth")):
        return "重み"
    if name in (
        "fold_info.json",
        "folds.npy",
        "split.npy",
        "inner_splits.npy",
        "row_ids.json",
        "row_ids.npy",
        "ids.npy",
    ):
        return "分割・行対応"
    return "分析・補助"


def records(inputs: dict[str, str]) -> list[Doc]:
    def pin(p: Path, h: str):
        check(sha(p) == h, p.as_posix())
        inputs[p.as_posix()] = h

    for p, h in PINS.items():
        pin(p, h)
    for k, h in read(D / "complete.json")["outputs"].items():
        pin(D / k, h)
    base = read(D / "verdict.json")
    prior = {int(r["number"]): r for r in base["rows"]}
    bindings = {int(r["number"]): r for r in read(C)}
    rows: list[Doc] = []
    legacy = 0
    for b in read(B):
        i = b["number"]
        item = prior[i]
        axis = item["axes"]
        legacy += b["missing"] - b["file_gaps"]
        check(
            b["file_gaps"] == axis["C"]["file_gaps"] and b["slug"] == item["slug"], "Phase 3 突合"
        )
        if not b["file_gaps"]:
            continue
        ledger = Path(f"tmp/audits/phase3b-{i:03}/ledger.json")
        pin(ledger, bindings[i]["ledger_sha256"])
        (old,) = read(ledger)
        root = Path("competitions") / f"{i:03}-{b['slug']}"
        check(old["slug"] == b["slug"] and old["number"] == i, "所属")
        files = [p for p in old["missing"] if p.startswith("competitions/")]
        check(len(files) == len(set(files)) == b["file_gaps"], "不足参照の重複・欠落")
        mapping: dict[str, Doc] = {}
        for section, folder in [("runs", root), ("exports", root / "outputs/exports")]:
            if not old[section]:
                continue
            log = folder / "experiments.jsonl"
            pin(log, old["hashes"][log.as_posix()])
            entries = [json.loads(line) for line in log.read_bytes().splitlines()]
            runs = {r["run_id"]: r for r in entries}
            check(len(entries) == len(runs) == len(old[section]), "run 重複・欠落")
            for run in old[section]:
                rid = run["id"]
                rec = runs[rid]
                location = folder / "outputs/runs" / rid
                check(
                    run["location"] == location.as_posix() and rec["artifacts"] == run["artifacts"],
                    "run 参照",
                )
                for name, h in run["artifacts"].items():
                    path = (location / name).as_posix()
                    if path not in files:
                        continue
                    check(
                        path not in mapping
                        and Path(name).name == name
                        and re.fullmatch("[a-f0-9]{64}", h),
                        "記録形式",
                    )
                    selected = "S00" if i == 43 else axis["B"]["run"]
                    impact = (
                        "初期試行"
                        if i == 56
                        else "最終選定元"
                        if rid == selected
                        else "過去試行"
                        if i == 57 and not rid.endswith("-r5")
                        else "診断"
                        if i == 43 and rid.startswith("D")
                        else "比較・分析"
                    )
                    attempt = re.search(r"-(r\d+)$", rid)
                    mapping[path] = dict(
                        number=i,
                        slug=b["slug"],
                        run_id=rid,
                        attempt=attempt[1] if attempt else "初期" if i == 56 else None,
                        section=section,
                        role=role(name),
                        name=name,
                        path=path,
                        expected_sha256=h,
                        expected_size=None,
                        source=log.as_posix(),
                        ledger=ledger.as_posix(),
                        created_at=rec["created_at"],
                        runtime_sec=rec["runtime_sec"],
                        contract=b["contract"],
                        selected_run=selected,
                        impact=impact,
                        follow=FOLLOW.get(i),
                        audit_verdict=item["audit_verdict"],
                        R1=axis["C"]["steps"]["R1"],
                    )
        check(set(mapping) == set(files), "未対応の参照")
        rows.extend(mapping[k] for k in sorted(mapping))
    check(legacy == base["metrics"]["input_gaps"] == 17, "旧形式入力")
    validate(rows)
    return rows


def validate(rows: list[Doc]):
    check(Counter(r["number"] for r in rows) == EXPECTED, "対象数")
    check(
        len({(r["number"], r["section"], r["run_id"], r["name"]) for r in rows}) == len(rows),
        "参照重複",
    )
    check(
        {r["run_id"] for r in rows if r["number"] == 56} == {"E00", "E01", "E02", "E03", "S00"},
        "初期試行",
    )


def probe(root: Path, relative: Path) -> Doc:
    # root 自体が利用不能な場合と、接続済みルート以下の不在を区別する。
    try:
        if not root.stat().st_mode or not root.is_dir():
            return dict(state="unavailable")
        p = root / relative
        try:
            st = p.stat()
        except FileNotFoundError:
            return dict(
                state="broken_link"
                if any(
                    os.path.lexists(q) and not q.exists()
                    for q in [p, *p.parents]
                    if q.is_relative_to(root)
                )
                else "absent"
            )
        if not p.is_file():
            return dict(state="not_file")
        return dict(state="found", size=st.st_size, sha256=sha(p))
    except PermissionError:
        return dict(state="denied")
    except FileNotFoundError:
        return dict(state="broken_link" if os.path.lexists(root) else "unavailable")
    except OSError as exc:
        return dict(state="io_error", errno=exc.errno)


def status(h: str | None, checks: dict[str, Doc]) -> str:
    if not checks or any(x["state"] == "not_checked" for x in checks.values()):
        return "not_checked"
    if any(x["state"] not in ("found", "absent") for x in checks.values()):
        return "blocked"
    hits = [x for x in checks.values() if x["state"] == "found"]
    if not hits:
        return "unknown"
    if not h:
        return "candidate"
    return "match" if any(x["sha256"] == h for x in hits) else "mismatch"


def scan(rows: list[Doc], storage: Path, others: list[Path], prefix: str) -> Doc:
    result: Doc = {}
    for r in rows:
        path = Path(r["path"])
        root = path.parents[2]
        check(root.name == "outputs" and path.parent.name == r["run_id"], "元パス")
        dest = storage / root.parent.name / "outputs"
        # 作業コピーに outputs がないこと自体は、コピーの親が読めれば不在。
        found = {
            prefix + "-link": probe(root, path.relative_to(root)),
            prefix + "-storage": probe(dest, path.relative_to(root)),
        }
        for j, copy in enumerate(others):
            found[f"{prefix}-copy-{j}"] = probe(copy, path)
        result[r["path"]] = found
    return result


def checked_routes(
    rows: list[Doc], prefix: str, copies: int, results: dict[str, dict[str, Doc]]
) -> None:
    check(type(copies) is int and copies >= 0, "コピー数")
    check(type(results) is dict and set(results) == {r["path"] for r in rows}, "対象パス")
    fixed = {prefix + "-link", prefix + "-storage"}
    for routes in results.values():
        check(type(routes) is dict and len(routes) == copies + 2, "経路数")
        check(set(routes) == fixed | {f"{prefix}-copy-{i}" for i in range(copies)}, "経路名")
        for rec in routes.values():
            check(type(rec) is dict, "結果形式")
            state = rec.get("state")
            if state == "found":
                check(
                    set(rec) == {"state", "size", "sha256"}
                    and type(rec["size"]) is int
                    and rec["size"] >= 0
                    and isinstance(rec["sha256"], str)
                    and re.fullmatch("[a-f0-9]{64}", rec["sha256"]),
                    "候補のサイズ・指紋",
                )
            elif state == "io_error":
                check(
                    set(rec) == {"state", "errno"}
                    and (rec["errno"] is None or type(rec["errno"]) is int),
                    "I/O エラー",
                )
            else:
                check(
                    set(rec) == {"state"}
                    and state
                    in (
                        "absent",
                        "broken_link",
                        "unavailable",
                        "denied",
                        "not_file",
                        "not_checked",
                    ),
                    "未知の結果",
                )


def unique_object(pairs: list[tuple[str, Any]]) -> Doc:
    obj = dict(pairs)
    check(len(obj) == len(pairs), "WSL キー重複")
    return obj


def summary(rows: list[Doc]) -> Doc:
    unique: dict[str, str] = {}
    for r in rows:
        s = r["status"]
        check(s in STATES and unique.setdefault(r["path"], s) == s, "状態不整合")

    def counts(values: list[str]) -> Doc:
        c = Counter(values)
        return {k: c[k] for k in STATES}

    return dict(
        references=len(rows),
        unique_paths=len(unique),
        distinct_hashes=len({r["expected_sha256"] for r in rows if r["expected_sha256"]}),
        status=counts([r["status"] for r in rows]),
        path_status=counts(list(unique.values())),
        runs=len({(r["number"], r["section"], r["run_id"]) for r in rows}),
        **{k: Counter(str(r[k]) for r in rows) for k in ["role", "impact", "reason", "contract"]},
    )


def main(identifier: str):
    check(re.fullmatch("[A-Za-z0-9_-]+", identifier), "ID")
    out = Path("tmp") / ("phase4c-" + identifier)
    inputs: dict[str, str] = {}
    rows = records(inputs)
    if sys.platform == "linux":
        out.mkdir()
        check(all(Path(p).is_mount() for p in ("/mnt/c", "/mnt/d")), "WSL マウント")
        copies = sorted(
            p for p in (Path.home() / ".cache").glob("*kumite*") if (p / "competitions").is_dir()
        )
        storage = Path("/mnt/d/KaggleKumiteStorage")
        write(
            out / "wsl.json",
            dict(
                inputs=inputs,
                script=sha(Path(__file__)),
                copies=len(copies),
                checks=scan(rows, storage, copies, "wsl"),
            ),
        )
        return
    from kumite.storage import storage_root

    storage = storage_root()
    check(not (out / "complete.json").exists(), "ID使用済み")
    wsl = json.loads((out / "wsl.json").read_bytes(), object_pairs_hook=unique_object)
    checked_routes(rows, "wsl", wsl["copies"], wsl["checks"])
    check(wsl["inputs"] == inputs and wsl["script"] == sha(Path(__file__)), "WSL入力")
    copies = sorted(p.parent for p in Path("tmp").glob("*/competitions") if p.is_dir())
    current = scan(rows, storage, copies, "win")
    checked_routes(rows, "win", len(copies), current)
    details: Doc = {}
    for i in EXPECTED:
        subset = [r for r in rows if r["number"] == i]
        root = Path(subset[0]["path"]).parents[3]
        target = storage / root.name
        link = root / "outputs"
        extra: Doc = {}
        for p in [
            *root.glob("*.md"),
            *root.glob("*.json"),
            *root.glob("*.toml"),
            *root.glob("notebooks/*.py"),
            target / "experiments.jsonl",
        ]:
            if p.is_file():
                key = (
                    ("storage/" + root.name + "/" + p.name) if p.parent == target else p.as_posix()
                )
                inputs[key] = sha(p)
                extra[key] = p.stat().st_size
        try:
            same = link.samefile(target / "outputs")
            listing = sorted(p.name for p in link.iterdir())
            stamp = datetime.fromtimestamp(link.lstat().st_birthtime, UTC).isoformat()
            siblings = sorted(p.name for p in target.iterdir())
            exports = sorted(p.name for p in (link / "exports").glob("*"))
        except OSError:
            same = listing = stamp = siblings = exports = None
        details[str(i)] = dict(
            same_target=same,
            junction_utc=stamp,
            output_entries=listing,
            storage_entries=siblings,
            export_entries=exports,
            records=extra,
        )
        for r in subset:
            k = r["path"]
            check(current[k].keys().isdisjoint(wsl["checks"][k]), "経路重複")
            checks = current[k] | wsl["checks"][k]
            result = status(r["expected_sha256"], checks)
            reason = (
                (
                    "cloud_initial"
                    if i == 56
                    else "empty_outputs"
                    if listing == []
                    else "missing_run_path"
                )
                if result == "unknown"
                else result
            )
            r.update(checks=checks, status=result, reason=reason)
        details[str(i)].update(summary(subset))
    outputs = {
        "ledger": rows,
        "competitions": details,
        "summary": summary(rows),
        "unconfirmed": [r["path"] for r in rows if r["status"] != "match"],
    }
    for name, data in outputs.items():
        write(out / (name + ".json"), data)
    write(
        out / "complete.json",
        dict(
            id=identifier,
            when=datetime.now(UTC).isoformat(),
            inputs=inputs,
            script=sha(Path(__file__)),
            windows_copies=len(copies),
            outputs={p.name: sha(p) for p in sorted(out.glob("*.json"))},
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
