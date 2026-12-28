"""Phase 3B 実測値だけを集約する。各出力先は一度だけ使用する。"""

import csv
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

Doc = dict[str, Any]
tmp = Path("tmp")


def read(p: Path) -> Any:
    return json.loads(p.read_bytes())


def lines(p: Path) -> list[Doc]:
    return list(map(json.loads, p.read_bytes().splitlines()))


def require(ok: object, msg: object):
    if not ok:
        raise ValueError(msg)


def digest(p: Path):
    return sha256(p.read_bytes()).hexdigest()


def tests(i: int) -> Doc:
    path = tmp / "phase3b-tests"
    files: list[Path] = sorted(path.glob(f"{i:03}*.xml"))
    if not files:
        result = (tmp / f"phase3b-{i:03}-leak.log").read_text("utf8")
        recipes = re.findall(r"^(E\d+): .*不変", result, re.M)
        require(recipes == {1: ["E11", "E12"], 19: ["E04", "E05"]}[i], i)
        return dict(features=recipes, passed=0, skipped=0)
    tree = ET.parse(files[0])
    require(not tree.findall(".//failure") and not tree.findall(".//error"), i)
    cases = tree.findall(".//testcase")
    names = [x.attrib["name"].split("[")[0] for x in cases if x.find("skipped") is None]
    require(names, i)
    hints = sorted(
        {
            x
            for x in names
            if re.search(
                "leak|perturb|independen|label|disjoint|overlap|split|fold|holdout|isolation",
                x,
                re.I,
            )
        }
    )
    return dict(
        passed=len(names),
        skipped=len(cases) - len(names),
        retry="retry" in files[0].name,
        test_names=hints,
    )


def winner(row: Doc, runs: dict[str, Doc], scores: dict[str, float]):
    if row["status"] != "match":
        return "unverified"
    path = Path(row["path"])
    require(digest(path) == row["sha256"], path)
    plan = read(path)["plan"]
    names = plan["candidates"]
    if plan.get("score_basis", "pooled") != "pooled" or not set(names) <= scores.keys():
        return "unverified"
    sign = 1 if runs[names[0]]["greater_is_better"] else -1
    best = max(sign * scores[k] for k in names)
    candidate = next(k for k in names if best - sign * scores[k] <= plan["tolerance"])
    return "match" if candidate == row["winner"] else "review"


BASE = "05a28cb6988598dcc2c2a2e8cc17b329cd581a1a"


def execution(doc: Doc, i: int, slug: str, inputs: dict[str, str]):
    require(
        doc["audit_id"] == f"phase3b-{i:03}"
        and doc["level"] == "analysis"
        and doc["targets"] == [f"{i:03}-{slug}"]
        and doc["commit"] == BASE
        and doc["inputs"] == inputs,
        f"実行条件不一致 {i}",
    )


def batch_results(folder: Path):
    codes: dict[int, str] = {}
    for line in folder.with_suffix(".log").read_text("utf8").splitlines():
        name, code = line.split()
        n = int(name)
        require(
            str(n) == name
            and 1 <= n <= 100
            and n not in codes
            and re.fullmatch(r"timeout|-?\d+", code),
            line,
        )
        codes[n] = code
    require(
        codes and all(p.stem in {str(k) for k in codes} for p in folder.glob("*.jsonl")), folder
    )
    targets = folder / "targets.txt"
    if targets.exists():
        require(sorted(map(int, targets.read_text().split())) == sorted(codes), targets)
    for n, code in codes.items():
        p = folder / f"{n}.jsonl"
        if code == "0":
            require(p.is_file() and p.stat().st_size, p)
        rows: list[Doc] = []
        if p.exists():
            raw = p.read_bytes().splitlines()
            for j, line in enumerate(raw):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    if code == "0" or j != len(raw) - 1:
                        raise
        yield n, code, rows


def history(root: Path, keys: Iterable[str]):
    """旧形式は履歴のみ。今回の試行は終了記録順に採用し、限定経路だけを区別する。"""
    attempts: dict[int, list[Doc]] = {}
    latest: dict[int, tuple[str, str, list[Doc]]] = {}
    for key in keys:
        folder = root / f"phase3b-{key}"
        for n, rc, data in batch_results(folder):
            attempts.setdefault(n, []).append(
                dict(batch=key, exit=rc, results=Counter(x["status"] for x in data))
            )
            if not key.startswith("rv"):
                continue
            if key == "rvg":
                require(n in (39, 63, 95), n)
                if (
                    n in latest
                    and latest[n][1] == "0"
                    and any(x["status"] == "match" for x in latest[n][2])
                ):
                    continue
            latest[n] = (key, rc, data)
    return attempts, latest


def finite(x: object):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def reconcile(n: int, key: str, rc: str, rows: list[Doc], log: Path):
    original = digest(log)
    records = [r for r in lines(log) if r["fold_scores"]]
    ids = [r["run_id"] for r in records]
    require(len(ids) == len(set(ids)) and [x["run"] for x in rows] == ids[: len(rows)], n)
    require(rc != "0" or len(rows) == len(ids), n)
    good: dict[str, float] = {}
    for x, r in zip(rows, records, strict=False):
        require(
            type(x["number"]) is int
            and x["number"] == n
            and x["batch"] == f"phase3b-{key}"
            and x["log_sha256"] == original,
            n,
        )
        if "reason" in x:
            require(
                x["status"] in ("review", "error", "unverified")
                and x["reason"]
                and not {"score", "fold_scores", "fold_error", "error"} & x.keys(),
                n,
            )
            require(rc != "0" or x["status"] != "error", n)
            continue
        require(
            all(finite(v) for v in [x["score"], r["oof_score"], x["error"], *r["fold_scores"]]), n
        )
        error = abs(x["score"] - r["oof_score"])
        f = x["fold_scores"]
        ferr = None
        if f is not None:
            require(
                type(f) is list
                and len(f) == len(r["fold_scores"])
                and all(map(finite, f))
                and finite(x["fold_error"]),
                n,
            )
            ferr = max(abs(a - b) for a, b in zip(f, r["fold_scores"], strict=True))
        else:
            require(x["split"] in ("unknown", "assessor"), n)
        matched = max(error, ferr or 0) <= 1e-12
        require(
            x["error"] == error
            and x["fold_error"] == ferr
            and x["status"] == ("match" if matched else "review"),
            n,
        )
        if matched and rc == "0":
            good[r["run_id"]] = x["score"]
    return good, ids[len(rows) :]


def collect():
    inputs = {
        p.as_posix(): digest(p)
        for p in [
            Path("PROGRESS.md"),
            Path("catalog/kaggle100_catalog.csv"),
            Path("dev.ps1"),
            Path("pyproject.toml"),
            Path("uv.lock"),
            *Path("src/kumite").rglob("*.py"),
        ]
    }

    with Path("catalog/kaggle100_catalog.csv").open(encoding="utf-8-sig") as stream:
        catalog = list(csv.DictReader(stream))
    require(sorted(int(c["number"]) for c in catalog) == list(range(1, 101)), "カタログ")
    split_rows = lines(tmp / "phase3b-splits.jsonl")
    attempts, scores = history(tmp, [*"abcdefg", "rva", "rvg", "rvb", "rvtypes"])
    require(set(scores) == set(attempts), "再検査漏れ")
    analysis = {
        int(n): rc
        for n, rc in (
            line.split() for line in (tmp / "phase3b-analysis.log").read_text().splitlines()
        )
    }
    receipts = lines(tmp / "phase3b-receipts.jsonl")
    manifests = {
        x["path"]: x
        for key in ["manifests", "checkpoints"]
        for x in lines(tmp / f"phase3b-{key}.jsonl")
    }
    changes = lines(tmp / "phase3b-history.jsonl")
    require({x["path"] for x in changes} == set(manifests), "分析対象の漏れ")
    for x in changes:
        m = manifests[x["path"]]
        require(digest(Path(x["path"])) == m["sha256"], x["path"])
        m["history"] = x["changed"]
    rows: list[Doc] = []
    files: list[Path] = []
    for c in catalog:
        i = int(c["number"])
        folder = tmp / f"audits/phase3b-{i:03}"
        done = folder / "complete.json"
        hashes = read(done)
        require(
            set(hashes) == {"summary.json", "ledger.json", "execution.json", "exceptions.md"}, i
        )
        for name, h in hashes.items():
            require(digest(folder / name) == h, name)
        files.extend([done, *(folder / k for k in hashes)])
        execution(read(folder / "execution.json"), i, c["slug"], inputs)
        (r,) = read(folder / "ledger.json")
        require((r["number"], r["slug"]) == (i, c["slug"]), i)
        d = Path("competitions") / f"{i:03}-{c['slug']}"
        log = d / "experiments.jsonl"
        require(r["hashes"][log.as_posix()] == digest(log), i)
        runs = {x["id"]: x for x in r["runs"]}
        eligible = [x["run_id"] for x in lines(log) if x["fold_scores"]]
        checks = {x["item"]: x["status"] for x in r["checks"]}
        key, code, data = scores.get(i, (None, None, list[Doc]()))
        good, not_run = reconcile(i, key, code, data, log) if key and code else ({}, eligible)
        require(set(good) <= set(eligible) and len({x["run"] for x in data}) == len(data), i)
        rs = [x for x in receipts if x["number"] == i]
        for x in rs:
            x["recalculated"] = winner(x, runs, good)
        a = checks.get("analysis", "UNVERIFIED")
        if i in analysis:
            logtext = (tmp / f"phase3b-analysis/{i}.log").read_text("utf8", errors="replace")
            if analysis[i] == "0" and logtext.strip().endswith(f"ANALYSIS_OK {i}"):
                a = "individual"
            elif analysis[i] == "timeout":
                a = "timeout"
            elif "FileNotFoundError:" in logtext:
                a = "unverified"
            elif "ValueError:" in logtext:
                a = "review"
            else:
                a = "error"
        splits = [x for x in split_rows if x["number"] == i]
        require(all(x["run"] in runs for x in splits), i)
        rows.append(
            dict(
                not_run=not_run,
                attempts=attempts.get(i, []),
                saved_splits=splits,
                legacy=legacy(d, i),
                file_gaps=sum(k.startswith("competitions/") for k in r["missing"]),
                number=i,
                slug=c["slug"],
                historical=r["historical_status"],
                contract=r["contract"],
                runs=len(runs),
                exports=len(r["exports"]),
                checked=r["checked_files"],
                missing=len(r["missing"]),
                checks=checks,
                met=r["requested_met"],
                tests=tests(i),
                supplement=key,
                exit=code,
                fold_runs=len(eligible),
                scores=data,
                matched=len(good),
                unconfirmed=sorted(set(eligible) - good.keys()),
                receipts=rs,
                manifests=[x for x in manifests.values() if x["number"] == i],
                analysis=a,
            )
        )
    return rows, files


def legacy(d: Path, i: int):
    out = d / "outputs"
    result: list[Doc] = []
    for row in lines(d / "experiments.jsonl"):
        for k, h in row.get("inputs", {}).items():
            if i == 84 and k.endswith("/public_submission.csv"):
                part = {"E01": "baseline", "final-E05": "final"}[k.split("/")[0]]
                p = out / f"{part}-scored/submission.csv"
            elif "/" in k:
                continue
            elif k == "cv_oof":
                p = out / "runs" / row["params"]["source_cv_run"] / "oof.npy"
            elif k in ("selection", "selection.json"):
                p = d / "selection.json"
            elif i == 37:
                p = {
                    "weights_sha256": out / "resnet18-f37072fd.pth",
                    "csv_sha256": d / "data/train.csv",
                    "embeddings_sha256": out / "train-embeddings.npz",
                }[k]
            else:
                result.append(dict(run=row["run_id"], key=k, status="unverified"))
                continue
            status = "unverified"
            if p.is_file():
                status = "match" if digest(p) == h else "review"
                if (
                    status == "review"
                    and p.suffix == ".json"
                    and sha256(
                        p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                    ).hexdigest()
                    == h
                ):
                    status = "crlf"
            item: Doc = dict(run=row["run_id"], key=k, status=status, path=p.as_posix())
            if i == 84 and k == "selection.json":
                copy = out / "runs" / row["run_id"] / k
                item.update(
                    copy_match=copy.exists() and digest(copy) == h,
                    contents_equal=copy.exists() and p.exists() and read(copy) == read(p),
                )
            result.append(item)
    return result


def stats(rows: list[Doc]) -> Doc:
    matches = [x for r in rows if r["exit"] == "0" for x in r["scores"] if x["status"] == "match"]
    return dict(
        totals={
            k: sum(r[k] for r in rows)
            for k in [
                "runs",
                "exports",
                "checked",
                "missing",
                "file_gaps",
                "met",
                "matched",
                "fold_runs",
            ]
        },
        checks={
            k: Counter(r["checks"].get(k, "未記載") for r in rows)
            for k in ("integrity", "selection", "export", "rescore", "analysis", "external")
        },
        history=Counter(r["historical"] for r in rows),
        contracts=Counter(r["contract"] for r in rows),
        tests={k: sum(r["tests"][k] for r in rows) for k in ["passed", "skipped"]},
        legacy=Counter(x["status"] for r in rows for x in r["legacy"]),
        saved_splits=Counter(
            "match" if x["match"] else "review" for r in rows for x in r["saved_splits"]
        ),
        supplemental_errors=sum(r["exit"] not in (None, "0", "timeout") for r in rows),
        supplemental_status=Counter(x["status"] for r in rows for x in r["scores"]),
        scored_competitions=sum(bool(r["matched"]) for r in rows),
        split=Counter(x["split"] for x in matches),
        max_error=max(x["error"] for x in matches),
        folds=sum(x["fold_error"] is not None for x in matches),
        max_fold_error=max(x["fold_error"] or 0 for x in matches),
        receipts=Counter(x["status"] for r in rows for x in r["receipts"]),
        winners=Counter(x["recalculated"] for r in rows for x in r["receipts"]),
        manifests=Counter(x["status"] for r in rows for x in r["manifests"]),
        analysis=Counter(r["analysis"] for r in rows),
        failed=[r["number"] for r in rows if "FAIL" in r["checks"].values()],
        errors=[r["number"] for r in rows if "ERROR" in r["checks"].values()],
    )


def table(rows: list[Doc]):
    yield "# Phase 3B 全件明細"
    yield ""
    yield "対象は現行カタログ。記号 ○ は PASS、× は FAIL、? は UNVERIFIED、! は ERROR。個別は追加した分析の指定部分のみ一致。詳細は監査報告を参照。"
    yield ""
    yield "保存物は SHA-256 検査数、欠は参照できないファイル数。選定・出力は共通経路。補助再採点は一致数 / fold_scores のある行数で、共通経路の3件は別枠。分析同一性は一致文書数 / 対象文書数。試験は通過数で、特徴は入力摂動のみ。"
    yield ""
    yield "|番号|slug|run|保存物|欠|整合|選定|出力|共通再採点|補助再採点|分析同一性|分析再計算|試験|"
    yield "|---|---|---:|---:|---:|---|---|---|---|---|---|---|---:|"
    marks = {
        "PASS": "○",
        "FAIL": "×",
        "UNVERIFIED": "?",
        "ERROR": "!",
        "individual": "個別",
        "review": "要確認",
        "unverified": "?",
    }
    for r in rows:
        m = r["manifests"]
        scores = "—" if not r["supplement"] else f"{r['matched']}/{r['fold_runs']}"
        checks = [
            marks.get(r["checks"].get(k), "?")
            for k in ("integrity", "selection", "export", "rescore")
        ]
        tests = r["tests"]
        values = [
            f"{r['number']:03}",
            r["slug"],
            r["runs"],
            r["checked"],
            r["file_gaps"],
            *checks,
            scores,
            f"{sum(x['status'] == 'match' for x in m)}/{len(m)}" if m else "—",
            marks.get(r["analysis"], r["analysis"]),
            tests["passed"] or "特徴",
        ]
        yield "|" + "|".join(map(str, values)) + "|"


def main():
    rows, files = collect()
    totals = stats(rows)
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    dest = tmp / sys.argv[1]
    require(dest.resolve().parent == tmp.resolve(), "出力先")
    dest.mkdir()
    for name, value in [("summary", totals), ("index", rows)]:
        (dest / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    (dest / "inventory.md").write_text("\n".join(table(rows)) + "\n", encoding="utf8")
    with zipfile.ZipFile(dest / "phase3b.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(tmp))
        for p in sorted(dest.iterdir()):
            if p.suffix in (".json", ".md"):
                z.write(p, p.name)
        for p in sorted(Path("tools/phase3b").iterdir()):
            if p.suffix in (".py", ".md"):
                z.write(p, p.as_posix())


if __name__ == "__main__":
    main()
