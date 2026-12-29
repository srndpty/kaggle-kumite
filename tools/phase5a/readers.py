"""5A.2a の読み取り専用索引。記録の存在、参照、実体の照合を区別する。"""

import argparse
import hashlib
import json
import re
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

from kumite.contracts import canonical_sha256
from tools.phase5a.build import (
    BASE,
    CAT,
    CLOSE,
    SOURCE,
    Row,
    build,
    catalog,
    check,
    digest,
    ledgers,
    membership,
    number,
    read,
    records,
    table,
)
from tools.phase5a.cards import index_cards

HISTORY = Path("docs/audit-phase3b-inventory.md")
EXTERNAL = Path("docs/audit-phase3c-inventory.md")
GAPS = Path("docs/audit-phase4c.md")
MID = Path("docs/audit-phase4-midpoint.md")
MAP = Path("tools/phase5a/mapping.json")


def uid(*parts: object) -> str:
    return "/".join(quote(str(p), safe="") for p in parts)


def add(index: Row, key: str, **value: Any) -> None:
    check(key not in index, "重複ID " + key)
    index[key] = value


def score(x: Any) -> float | None:
    if x in (None, ""):
        return None
    if isinstance(x, str):
        x = float(x)
    number(x)
    return x


def evaluation(
    index: Row,
    parent: str,
    metric: str,
    series: str,
    target: str,
    point: str,
    value: Any,
    maximize: bool | None,
) -> str:
    key = uid(parent, metric, series, target, point)
    add(
        index,
        key,
        parent=parent,
        metric=metric,
        series=series,
        target=target,
        point=point,
        value=score(value),
        maximize=maximize,
    )
    return key


def dependencies(runs: dict[str, Row], exported: dict[str, Row]) -> list[Row]:
    graph: dict[str, set[str]] = {x: set() for x in runs}
    refs: list[Row] = []
    for series, group in (("legacy", runs), ("export", exported)):
        for rid, r in group.items():
            for key, expected in r["inputs"].items():
                parent, _, artifact = key.removeprefix("cv:").partition("/")
                if parent == "pretrained":
                    kind = "external_model"
                    state = "UNVERIFIED"
                elif parent in runs:
                    if series == "legacy":
                        graph[rid].add(parent)
                    actual = runs[parent]["artifacts"].get(artifact)
                    kind = "parent"
                    state = (
                        "UNREGISTERED" if not actual else "MATCH" if actual == expected else "FAIL"
                    )
                else:
                    kind = "other"
                    state = "DANGLING" if key.startswith("cv:") or artifact else "UNSUPPORTED"
                refs.append(
                    dict(
                        series=series,
                        child=rid,
                        reference=key,
                        kind=kind,
                        status=state,
                        parent=parent if kind == "parent" else None,
                    )
                )
    list(TopologicalSorter(graph).static_order())
    return refs


def external_rows(names: dict[int, str], sources: dict[int, Row]) -> dict[int, Row]:
    out: dict[int, Row] = {}
    for line in EXTERNAL.read_text("utf8").splitlines():
        if not re.match(r"^\|\d{3}\|", line):
            continue
        num, loc, target, kind, cv, pub, priv, ref, route, level, late, verification = line.strip(
            "|"
        ).split("|")
        n = int(num)
        check(n in names and n not in out, "3C番号")
        src = sources[n]
        check(
            f"../competitions/{names[n]}/{src['document']}#" in loc
            and (target, route, score(pub), score(priv))
            == (src["run"], src["route"], score(src["public"]), score(src["private"]))
            and (not src["ref"] or ref == src["ref"]),
            "3C出典",
        )
        out[n] = dict(
            target=target,
            kind=kind,
            cv=None if cv == "-" else cv,
            public=score(pub),
            private=score(priv),
            ref=ref or None,
            route=route,
            level=level,
            late=late,
            verification=verification,
        )
    check(out.keys() == names.keys(), "3C欠落")
    return out


def observation(row: Row, side: str) -> float | None:
    data = row.get("scores", row)
    if not isinstance(data, dict):
        return None
    fields = [
        score(data[side + k])
        for k in ("", "_score", "Score", "_f1", "_map25", "_mean_spearman")
        if side + k in data
    ]
    check(len(fields) <= 1, "複数の同名スコア")
    return fields[0] if fields else None


def normalized_status(value: str | None) -> str | None:
    return value.removeprefix("SubmissionStatus.") if value else value


def observations(obj: Any, path: str = "", *, consumed: bool = False) -> list[Row]:
    """提出履歴の各観測を返す。別ファイルに同じIDがある場合は後で突合。"""
    found: list[Row] = []
    if isinstance(obj, dict):
        obj = cast(Row, obj)
        ref = next(
            (
                obj[k]
                for k in ("submission_id", "submission_ref", "ref", "submission")
                if k in obj and str(obj[k]).isdecimal()
            ),
            None,
        )
        if (
            not consumed
            and ref is None
            and any(
                key.startswith(("public", "private"))
                and re.fullmatch(r"(public|private)(_score|Score|_f1|_map25|_mean_spearman)?", key)
                for key in obj
            )
        ) or (
            ref is not None
            and (
                "status" in obj
                or "submission_status" in obj
                or "scores" in obj
                or "public" in obj
                or "public_score" in obj
            )
        ):
            status = normalized_status(obj.get("status", obj.get("submission_status")))
            found.append(
                dict(
                    ref=str(ref) if ref is not None else None,
                    status=status,
                    public=observation(obj, "public"),
                    private=observation(obj, "private"),
                    error=bool(
                        status == "ERROR"
                        or obj.get("error_description")
                        or obj.get("errorDescription")
                        or obj.get("error")
                    ),
                    run=obj.get("run_id", obj.get("cv_run_id")),
                    path=path,
                )
            )
        for k, v in obj.items():
            if isinstance(v, (list, dict)):
                found.extend(
                    observations(
                        v,
                        f"{path}/{k}",
                        consumed=k == "scores" and bool(found) and found[0]["path"] == path,
                    )
                )
    elif isinstance(obj, list):
        for i, v in enumerate(cast(list[Any], obj)):
            found.extend(observations(v, f"{path}/{i}"))
    return found


def join_event(events: Row, owner: str, row: Row, file: str) -> None:
    key = uid(owner, "submission", row["ref"] or row["role"])
    saved = events.setdefault(
        key, dict(owner=owner, ref=row["ref"], sources=[], issues=[], role="unknown")
    )
    row = dict(row, status=normalized_status(row.get("status")))
    saved["sources"].append(dict(file=file, **row))
    for name in ("status", "public", "private", "run", "role"):
        val = row.get(name)
        if val is None:
            continue
        if saved.get(name) not in (None, "unknown", val):
            saved["issues"].append("conflict:" + name)
            if name == "status" and val == "ERROR":
                saved[name] = val
        else:
            saved[name] = val
    for side in ("public", "private"):
        saved.setdefault(side, None)
    if row.get("error") or row.get("status") == "ERROR":
        saved["error"] = True
    if saved.get("error") and (saved["public"] is not None or saved["private"] is not None):
        saved["issues"].append("error_with_score")
    saved["issues"] = sorted(set(saved["issues"]))


def available(p: Path, local: bool) -> str:
    if not local:
        return "UNVERIFIED"
    try:
        p.stat()
    except FileNotFoundError:
        return "NOT_LOCATED"
    except OSError:
        return "INACCESSIBLE"
    return "PRESENT"


def extra_documents(root: Path, local: bool) -> list[Path]:
    selected = [*root.glob("*.json"), *(root / "analysis").glob("*.json")]
    if local:
        selected.extend(
            p
            for p in (root / "outputs").glob("*.json")
            if re.search("select|analysis|submission|external_evaluation", p.stem)
        )
    return sorted(selected)


def analysis_status(
    doc: Row,
    owner: str,
    runs: dict[str, Row],
    exported: dict[str, Row],
    reasons: list[str] | None = None,
) -> str:
    membership(doc["competition_id"], owner)
    errors: list[str] = []
    missing: list[str] = []
    if canonical_sha256(doc["results"]) != doc["results_sha256"]:
        errors.append("RESULT_HASH")
    if not doc["input_runs"]:
        missing.append("NO_INPUT_RUNS")
    for name, files in doc["input_runs"].items():
        if not files:
            missing.append("NO_ARTIFACTS:" + name)
        is_export = name.startswith("export:")
        rid = name.split(":", 1)[1] if name.startswith(("cv:", "export:")) else name
        group = exported if is_export else runs
        if is_export and not exported:
            missing.append("EXPORT_NOT_READ:" + name)
        elif rid not in group:
            errors.append("MISSING_RUN:" + name)
        elif files:
            for p, h in files.items():
                if p not in group[rid]["artifacts"]:
                    errors.append("MISSING_ARTIFACT:" + name + "/" + p)
                elif not h or group[rid]["artifacts"][p] != h:
                    errors.append("INPUT_HASH:" + name + "/" + p)
    if reasons is not None:
        reasons.extend(sorted(errors + missing))
    return "FAIL" if errors else "UNVERIFIED" if missing else "LINKED"


def diagnosis(path: Path, expected: str) -> str | None:
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return (
        "CRLF/LF"
        if any(hashlib.sha256(b).hexdigest() == expected for b in (lf, lf.replace(b"\n", b"\r\n")))
        else None
    )


def documents(
    index: Row,
    owner: str,
    runs: dict[str, Row],
    exported: dict[str, Row],
    local: bool,
    issues: list[Row],
) -> None:
    root = Path("competitions") / owner
    evidence = index["Evidence"]
    paths = set(extra_documents(root, local))
    paths.update(
        Path(f)
        for f in evidence
        if f.startswith(root.as_posix() + "/")
        and f.endswith(".json")
        and evidence[f]["status"] == "MATCH"
    )
    for path in sorted(paths):
        f = path.as_posix()
        if f in evidence and evidence[f]["status"] in ("FAIL", "UNVERIFIED"):
            continue
        try:
            original = read(path)
            doc: Row = cast(Row, original) if isinstance(original, dict) else {}
            evidence.setdefault(f, dict(actual=digest(path), status="OBSERVED"))
        except (OSError, json.JSONDecodeError) as err:
            issues.append(
                dict(
                    owner=owner,
                    file=f,
                    reason="INACCESSIBLE" if isinstance(err, OSError) else "INVALID_JSON",
                )
            )
            continue
        key = uid(owner, path.relative_to(root).as_posix())
        recognized = False
        if "competition_id" in doc and isinstance(doc["competition_id"], str):
            membership(doc["competition_id"], owner)
        if {"plan", "scores", "winner", "evidence"} <= doc.keys():
            plan = doc["plan"]
            candidates = plan["candidates"]
            status = "LINKED"
            if not (
                len(set(candidates)) == len(candidates)
                and set(candidates) == doc["scores"].keys() == doc["evidence"].keys()
                and doc["winner"] in candidates
                and set(candidates) <= runs.keys()
            ) or any(
                runs[r]["artifacts"].get("cv_evidence.json") != doc["evidence"][r]
                or not doc["evidence"][r]
                for r in candidates
            ):
                status = "FAIL"
            add(
                index["Selection"],
                key,
                owner=owner,
                source=f,
                winner=doc["winner"],
                candidates=candidates,
                scores=doc["scores"],
                basis=plan.get("score_basis", "pooled"),
                tolerance=plan["tolerance"],
                status=status,
            )
            recognized = True
        if not recognized and "select" in path.stem and "plan" not in path.stem:
            winner = next(
                (
                    doc[field]
                    for field in (
                        "choice",
                        "final_run",
                        "selected_run_id",
                        "selected_run",
                        "selected",
                        "winner",
                        "final_winner",
                        "run_id",
                    )
                    if isinstance(doc.get(field), str)
                ),
                None,
            )
            if winner:
                ids: Any = doc.get("candidates", doc.get("run_ids", doc.get("runs")))
                candidates = list(ids) if ids and all(isinstance(x, str) for x in ids) else None
                status = (
                    "LEGACY"
                    if winner in runs and (not candidates or set(candidates) <= runs.keys())
                    else "UNRESOLVED"
                )
                add(
                    index["Selection"],
                    key,
                    owner=owner,
                    source=f,
                    winner=winner,
                    candidates=candidates,
                    status=status,
                )
                recognized = True
        if not recognized and "select" in path.stem and "candidates" in doc:
            add(
                index["Selection"],
                key,
                owner=owner,
                source=f,
                candidates=doc["candidates"],
                tolerance=doc.get("tolerance"),
                winner=None,
                status="PLAN",
            )
            recognized = True
        if {"input_runs", "analysis_id", "results_sha256", "results"} <= doc.keys():
            reasons: list[str] = []
            add(
                index["Analysis"],
                key,
                owner=owner,
                name=doc["analysis_id"],
                source=f,
                runs=list(doc["input_runs"]),
                status=analysis_status(doc, owner, runs, exported, reasons),
                reasons=reasons,
            )
            recognized = True
        if (
            re.search("submi|official|external_evaluation", path.name)
            or evidence[f]["status"] == "MATCH"
        ):
            for row in observations(original):
                if row["run"] is not None and row["run"] not in runs:
                    row["unresolved_id"] = row.pop("run")
                if row["ref"] is None:
                    add(
                        index["UnboundReceipt"],
                        uid(owner, f, row["path"]),
                        owner=owner,
                        file=f,
                        **row,
                    )
                    issues.append(
                        dict(owner=owner, file=f, path=row["path"], reason="NO_SUBMISSION_ID")
                    )
                else:
                    join_event(index["SubmissionEvent"], owner, row, f)
                recognized = True
        if (
            not recognized
            and re.search("select|analysis|submi|official", path.name)
            and not path.name.startswith("selection-plan")
        ):
            issues.append(dict(owner=owner, file=f, reason="UNSUPPORTED"))


def attempt(n: int, rid: str) -> str | None:
    # #056 report.md と4Cの初期試行一覧に限定。他案件の末尾を推測で分類しない。
    if n == 56:
        if rid in {"E00", "E01", "E02", "E03", "S00"}:
            return "initial"
        if re.fullmatch("E0[012]-r[23]", rid):
            return rid[-2:]
    return None


def add_run(
    index: Row, k: str, rid: str, r: Row, series: str, trial: str | None, source: str
) -> str:
    key = uid(k, series, trial, rid)
    folds = r["fold_scores"]
    add(
        index["Run"],
        key,
        owner=k,
        run=rid,
        series=series,
        attempt=trial,
        source=source,
        original=r["competition_id"],
        form=membership(r["competition_id"], k),
        split=r["split_version"],
        split_hash=r["split_hash"],
        data_hash=r["data_hash"],
        seed=r["seed"],
        folds=len(folds),
        time=r["created_at"],
        artifacts=len(r["artifacts"]),
        late_score=score(r.get("late_score")),
        status="fold_recorded" if folds else "no_folds",
        phase4_missing=len(r["artifacts"]) if trial == "initial" else None,
    )
    for label, val in [
        ("pooled" if folds else "logged", r["oof_score"]),
        *((f"fold-{j}", v) for j, v in enumerate(folds)),
    ]:
        evaluation(
            index["Evaluation"],
            key,
            r["metric"],
            "cv" if folds else "log",
            label,
            "recorded",
            val,
            r["greater_is_better"],
        )
    return key


def history(names: dict[int, str]) -> dict[str, Row]:
    result: Row = {}
    for line in HISTORY.read_text("utf8").splitlines():
        if not re.match(r"^\|\d{3}\|", line):
            continue
        fields = line.strip("|").split("|")
        folder = names[int(fields[0])]
        check(folder == fields[0] + "-" + fields[1], "3B所属")
        add(
            result,
            folder,
            rows=int(fields[2]),
            missing=int(fields[4]),
            integrity=fields[5],
            selection=fields[6],
            export=fields[7],
        )
    check(result.keys() == set(names.values()), "3B欠落")
    return result


def audit_row(k: str, verdict: str, work: list[str], ext: Row, legacy: int, prior: Row) -> Row:
    _, _, progress, decision, level, basis, limits, _ = verdict.split("|")
    before, after = progress.split("→")
    gap = sum(map(int, re.findall(r"保存物(\d+)参照", limits)))
    check(gap == prior["missing"], "不足の対応")
    r1 = prior["integrity"] == "×"
    r3 = prior["export"] == "×"
    return dict(
        owner=k,
        historical=before,
        phase3b=prior,
        progress=after,
        verdict=decision,
        reached=level,
        basis=basis,
        constraints=limits,
        work=work,
        missing=gap,
        legacy=legacy,
        external=ext,
        retained_failures=(["R1"] if r1 else []) + (["R3"] if r3 else []),
        diagnosis="改行差の診断のみ" if r3 and "改行差" in limits else None,
    )


def integrate(local: bool) -> Row:
    pilot = build(local)
    names = catalog(table(CAT))
    sources, audit = ledgers(names, table(SOURCE), BASE.read_text("utf8").splitlines())
    prior = history(names)
    external = external_rows(names, sources)
    closure = read(CLOSE)
    examples = {a["id"]: a for a in pilot["examples"]}
    check(read(MAP).keys() == examples.keys(), "対応表の親")
    check(closure["work"].keys() <= set(names.values()), "改善対象")
    index: Row = {
        name: {}
        for name in (
            "Competition",
            "Run",
            "Selection",
            "Export",
            "SubmissionEvent",
            "UnboundReceipt",
            "Evaluation",
            "Comparison",
            "Principle",
            "KnowledgeCard",
            "Evidence",
            "AuditVerdict",
            "Analysis",
        )
    }
    problems: list[Row] = []
    docs = pilot["survey"]
    evidence = index["Evidence"]
    for f, h in {**pilot["inputs"], **docs["sha256"], **closure["sources"]}.items():
        evidence[f] = dict(status="OBSERVED", actual=h)
    for f in (
        HISTORY,
        EXTERNAL,
        GAPS,
        MID,
        Path("tools/phase5a/cards.py"),
        Path("tools/phase5a/readers.py"),
    ):
        evidence[f.as_posix()] = dict(status="OBSERVED", actual=digest(f))
    for item in examples.values():
        for f, h in item["evidence"].items():
            evidence[f] = dict(status="OBSERVED", actual=h)
    for f, record in docs["receipt_checks"].items():
        evidence[f] = dict(
            record,
            diagnosis=diagnosis(Path(f), record["expected"])
            if record["status"] == "FAIL"
            else None,
        )
        if record["status"] != "MATCH":
            problems.append(dict(file=f, owner=Path(f).parts[1], reason=record["status"]))
    by_owner: dict[str, set[str]] = {}
    meta = {int(x["number"]): x for x in table(CAT)}
    links: dict[str, str] = {}
    for n, k in names.items():
        root = Path("competitions") / k
        source = root / "experiments.jsonl"
        runs = {r["run_id"]: r for r in records(source)}
        ext = external[n]
        check(ext["cv"] is None or ext["cv"] in runs, "選定元所属")
        sample = examples.get(k)
        check(prior[k]["rows"] == len(runs), "3B run件数")
        item = audit_row(
            k,
            audit[n],
            closure["work"].get(k, []),
            ext,
            closure["input_gaps"].get(k[:3], 0),
            prior[k],
        )
        add(index["AuditVerdict"], k, **item)
        export = root / "outputs/exports/experiments.jsonl"
        access = available(export, local)
        exported: dict[str, Row] = {}
        if access == "PRESENT":
            try:
                exported = {r["run_id"]: r for r in records(export)}
            except OSError:
                access = "INACCESSIBLE"
        if access == "INACCESSIBLE":
            problems.append(dict(owner=k, reason=access, file=export.as_posix()))
        info = docs["formats"][k]
        add(
            index["Competition"],
            k,
            number=n,
            slug=meta[n]["slug"],
            title=meta[n]["title"],
            category=meta[n]["category"],
            gate=info["gate"],
            contract="legacy" if info["gate"] is None else "declared",
            receipt=next(
                (
                    rec["status"]
                    for f, rec in docs["receipt_checks"].items()
                    if Path(f).parts[1] == k
                ),
                None,
            ),
            log_rows=len(runs),
            exports=access,
            dependencies=dependencies(runs, exported),
            mapping="pilot" if sample else "pending_5A.2b",
            document=sources[n]["document"],
        )
        for rid, r in runs.items():
            links[k + "/" + rid] = add_run(
                index, k, rid, r, "legacy", attempt(n, rid), source.as_posix()
            )
        by_owner[k] = set(runs)
        extra: dict[str, Row] = {}
        if sample:
            for rid, diag in sample["runs"].items():
                if diag["attempt"] is None:
                    continue
                doc = root / diag["source"]
                data = read(doc)
                (row,) = [x for x in data["runs"].values() if x["run_id"] == rid]
                check(rid not in runs, "診断重複")
                by_owner[k].add(rid)
                extra[rid] = row
                ref = runs[data["reference"]]
                links[k + "/" + rid] = add_run(
                    index,
                    k,
                    rid,
                    dict(
                        ref,
                        late_score=None,
                        created_at=None,
                        artifacts=row["artifacts"],
                        fold_scores=row["fold_scores"],
                        oof_score=row["pooled"],
                    ),
                    "phase4e",
                    diag["attempt"],
                    doc.as_posix(),
                )
        if extra:
            index["Competition"][k]["dependencies"].extend(
                dict(dep, series="phase4e") for dep in dependencies(extra, {})
            )
        for rid, r in exported.items():
            membership(r["competition_id"], k)
            add(
                index["Export"],
                uid(k, "export", rid),
                owner=k,
                export=rid,
                source=export.as_posix(),
                status="LOG",
                artifacts=list(r["artifacts"]),
                cv=ext["cv"] if ext["kind"] == "export" and rid == ext["target"] else None,
            )
        if ext["kind"] == "export" and ext["target"] not in exported:
            add(
                index["Export"],
                uid(k, "export", ext["target"]),
                owner=k,
                export=ext["target"],
                cv=ext["cv"],
                source=EXTERNAL.as_posix(),
                status=access if not exported else "UNRESOLVED",
            )
        documents(index, k, runs, exported, local, problems)
        for role, export_record in exported.items():
            expected = export_record["artifacts"].get("selection.json")
            if not expected:
                continue
            check(re.fullmatch(r"[\w-]+", role), "export ID")
            entry = index["Export"][uid(k, "export", role)]
            bundled = root / "outputs/exports/outputs/runs" / role / "selection.json"
            entry["bundle"] = available(bundled, local)
            if entry["bundle"] == "PRESENT":
                actual = digest(bundled)
                entry["bundle"] = "MATCH" if actual == expected else "FAIL"
                evidence[bundled.as_posix()] = dict(
                    expected=expected, actual=actual, status=entry["bundle"]
                )
                if actual == expected:
                    winner = read(bundled).get("winner")
                    if winner in runs and entry["cv"] in (None, winner):
                        entry["cv"] = winner
                    else:
                        problems.append(dict(owner=k, reason="export_winner", export=role))
            if entry["bundle"] != "MATCH":
                problems.append(dict(owner=k, reason="bundle_" + entry["bundle"], export=role))
            path = root / f"selection-{role}.json"
            if not path.is_file():
                path = root / f"selection-{role.lower()}.json"
            if path.is_file():
                path = next(
                    x for x in root.glob("*.json") if x.name.casefold() == path.name.casefold()
                )
            if path.is_file():
                actual = digest(path)
                index["Export"][uid(k, "export", role)]["selection_bytes"] = dict(
                    file=path.as_posix(),
                    expected=expected,
                    actual=actual,
                    status="MATCH" if actual == expected else "FAIL",
                    diagnosis=None if actual == expected else diagnosis(path, expected),
                )
                if actual != expected:
                    for selection in index["Selection"].values():
                        if selection["source"] == path.as_posix():
                            selection["export_link"] = "FAIL"
                    problems.append(
                        dict(owner=k, file=path.as_posix(), reason="selection_bytes_FAIL")
                    )
        if sample:
            for event in sample["events"]:
                join_event(
                    index["SubmissionEvent"],
                    k,
                    dict(event, status=event["status"] if event["status"] != "DOCUMENT" else None),
                    event["source"],
                )
            for label, s in sample["selection"].items():
                if "observed_improvement" in s:
                    add(
                        index["Selection"],
                        uid(k, "adoption", label),
                        owner=k,
                        source="report.md",
                        status=s["verification"],
                        **s,
                    )
            for entry in sample["exports"]:
                key = uid(k, "export", "final" if entry["id"] == "replay" else entry["id"])
                record = index["Export"].setdefault(
                    key, dict(owner=k, export=entry["id"], status="UNVERIFIED")
                )
                record.update(pilot=entry, cv=entry["run"])
        elif ext["route"] == "reported":
            join_event(
                index["SubmissionEvent"],
                k,
                dict(
                    ref=ext["ref"],
                    role="final",
                    run=ext["target"] if ext["kind"] == "refit" else ext["cv"],
                    selection_cv=ext["cv"],
                    public=ext["public"],
                    private=ext["private"],
                ),
                EXTERNAL.as_posix(),
            )
        for role in ("Selection", "Analysis"):
            index["Competition"][k][role] = sum(v["owner"] == k for v in index[role].values())
        for ref in index["Competition"][k]["dependencies"]:
            if ref["status"] != "MATCH":
                problems.append(
                    dict(
                        owner=k,
                        reason="dependency:" + ref["status"],
                        child=ref["child"],
                        ref=ref["reference"],
                    )
                )
    for k, comp in index["Competition"].items():
        comp["storage_issues"] = [
            p["reason"]
            for p in problems
            if p.get("owner") == k
            and p["reason"] in ("FAIL", "selection_bytes_FAIL", "bundle_FAIL", "INACCESSIBLE")
        ]
    for event_id, event in index["SubmissionEvent"].items():
        owner = event["owner"]
        event["receipt_check"] = (
            index["Competition"][owner]["receipt"] if event["role"] == "final" else None
        )
        event["requires_review"] = bool(
            index["Competition"][owner]["storage_issues"]
            or event.get("error")
            or event["issues"]
            or event["receipt_check"] in ("FAIL", "UNVERIFIED")
        )
        if event["issues"]:
            problems.append(dict(owner=owner, reason="event_conflict", event=event_id))
        if event.get("run") is not None:
            check(owner + "/" + event["run"] in links, "イベントrun")
            event["run_key"] = links[owner + "/" + event["run"]]
        for side in ("public", "private"):
            evaluation(
                index["Evaluation"],
                event_id,
                "official",
                side,
                "leaderboard",
                "submission",
                event[side],
                None,
            )
    index["KnowledgeCard"] = index_cards(names, by_owner, closure["after"]["cards"])
    for k, sample in examples.items():
        for x in sample["comparisons"]:
            refs: Row = {}
            for side in ("baseline", "candidate"):
                v = sample["evaluations"][x[side]]
                parent = links[k + "/" + v["run"]]
                refs[side] = evaluation(
                    index["Evaluation"],
                    parent,
                    v["metric"],
                    v["series"],
                    v["target"],
                    x["id"] + "/" + side,
                    v["value"],
                    v["maximize"],
                )
            add(index["Comparison"], x["id"], **{**x, **refs})
            for cid in x["cards"]:
                index["KnowledgeCard"][cid]["comparisons"].append(x["id"])
            index["Principle"].setdefault(x["principle"], []).append(x["id"])
    for kind in ("Selection", "Analysis"):
        for obj in index[kind].values():
            if obj["status"] in ("FAIL", "UNRESOLVED", "UNVERIFIED"):
                problems.append(
                    dict(owner=obj["owner"], file=obj["source"], reason=kind + "_" + obj["status"])
                )
    exports = {(x["owner"], x["export"]): x for x in index["Export"].values()}
    for cid, card in index["KnowledgeCard"].items():
        for ref in card["references"]:
            resolved = [rid for rid in ref["unresolved"] if (ref["owner"], rid) in exports]
            if resolved:
                ref["export_refs"] = resolved
                checks: Row = {}
                for rid in resolved:
                    entry = exports[ref["owner"], rid]
                    checks[rid] = dict(
                        log=entry["status"],
                        selection_bundle=entry.get("bundle", "UNVERIFIED"),
                        artifacts="UNVERIFIED",
                    )
                ref["export_checks"] = checks
                ref["unresolved"] = sorted(set(ref["unresolved"]) - set(resolved))
                if not ref["unresolved"]:
                    ref["status"] = "multiple" if len(ref["tokens"]) > 1 else "located"
                if any(
                    v["log"] != "LOG" or v["selection_bundle"] != "MATCH" for v in checks.values()
                ):
                    ref["status"] = "export_unverified"
            if ref["status"] != "located":
                problems.append(dict(card=cid, line=ref["line"], reason=ref["status"]))
        for link in card["links"]:
            if link["status"] != "exists":
                problems.append(dict(card=cid, line=link["line"], reason=link["status"]))
        if card["state"]["mismatch"]:
            problems.append(dict(card=cid, reason="state_mismatch"))
    check(
        len(index["Run"])
        == closure["after"]["legacy_log_rows"] + len(closure["diagnostic"]["run_ids"]),
        "run件数",
    )
    check(
        sum(x["missing"] for x in index["AuditVerdict"].values())
        == closure["storage"]["references"],
        "不足参照",
    )
    return dict(
        index=index,
        issues=problems,
        summary=dict(
            schema="5A.2a",
            internal=True,
            local=local,
            counts={k: len(v) for k, v in index.items()},
            pilot=pilot["counts"],
            series=dict(Counter(r["series"] for r in index["Run"].values())),
            exceptions=dict(Counter(r["reason"] for r in problems)),
            work=len(closure["work"]),
            baseline=closure["baseline_sha256"],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--tracked-only", action="store_true")
    args = parser.parse_args()
    result = integrate(not args.tracked_only)
    args.out.mkdir(parents=True, exist_ok=False)
    outputs: dict[str, str] = {}
    for k, obj in result.items():
        p = args.out / (k + ".json")
        p.write_text(
            json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
            newline="\n",
        )
        outputs[p.name] = digest(p)
    (args.out / "complete.json").write_text(
        json.dumps(outputs, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
