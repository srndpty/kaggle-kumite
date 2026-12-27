"""P8 追加監査。封印済み P7 のコードと成果物を変更せず E04 の探索記録を検査する。"""

import argparse
import json
from pathlib import Path
from typing import Any

from audit import ROOT, Problems, coverage, inputs, split
from finalize import EXPORT, EXPORTS
from metrics import budget as published_budget
from run import CSV, DETAIL, STORE, Solution
from santa import read_submission

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256


def check_search(stat: dict[str, Any], names: list[str]) -> None:
    """先に成功した窓は次の深さに進まず、失敗した窓はその深さの予算を全消費する。"""
    invalid = ValueError("探索診断の不一致")
    branches = len(names)
    windows = stat.get("windows")
    exhausted = stat.get("exhausted")
    tested = stat.get("tested")
    matches = stat.get("matches")
    first = stat.get("first")
    if (
        branches < 1
        or not isinstance(tested, list)
        or len(tested) != 4
        or not isinstance(matches, list)
        or len(matches) != 4
        or not isinstance(first, dict)
        or any(
            type(x) is not int or x < 0
            for x in (windows, exhausted, *tested, *matches, *first.values())
        )
    ):
        raise invalid
    limits: dict[str, Any] = coverage(branches)
    remaining = windows
    lower = [0] * branches
    upper = [0] * branches
    for depth, (trials, hits, limit) in enumerate(
        zip(tested, matches, limits["reachable"], strict=True)
    ):
        if (
            hits > remaining
            or hits > trials
            or not (remaining - hits) * limit + hits <= trials <= remaining * limit
        ):
            raise invalid
        if depth:
            # 同じ先頭操作を持つ候補は辞書順で連続する。
            block = branches ** (depth - 1)
            for i in range(branches):
                count = min(block, max(0, limit - i * block))
                lower[i] += (remaining - hits) * count
                upper[i] += remaining * count
        remaining -= hits
    if any(not lower[i] <= first.get(name, 0) <= upper[i] for i, name in enumerate(names)):
        raise invalid
    if exhausted != (remaining if sum(limits["theory"]) > 1000 else 0):
        raise invalid


def budget(p: Problems, parent: Solution, out: Solution, detail: dict[str, Any]) -> dict[str, Any]:
    search = detail.get("search")
    if not isinstance(search, dict) or set(search) != set(p.legal):
        raise ValueError("探索対象の過不足")
    for kind, stat in search.items():
        if not isinstance(stat, dict):
            raise ValueError("探索診断の不一致")
        check_search(stat, sorted(p.legal[kind]))
    return published_budget(p, parent, out, detail)


def calculate(full: Problems, prior: dict[str, Any]) -> dict[str, Any]:
    results = prior["results"]
    base = results["parent"]
    dev, held = split(full)
    summary = {}
    for scope, ids, expected in [
        ("development", dev, results["budget"]),
        ("holdout", held, results["export"]["budget"]),
    ]:
        if scope == "development":
            detail = json.loads(STORE.artifact_path("E04", DETAIL).read_text())
            parent = STORE.artifact_path(base, CSV)
            answer = STORE.artifact_path("E04", CSV)
        else:
            detail = json.loads(EXPORTS.artifact_path(EXPORT, DETAIL).read_text())["E04"]
            parent = EXPORTS.artifact_path(EXPORT, base + ".csv")
            answer = EXPORTS.artifact_path(EXPORT, "E04.csv")
        actual = budget(full.subset(ids), read_submission(parent), read_submission(answer), detail)
        if actual != expected or detail["parent"] != base:
            raise ValueError("P7 の探索集計と不一致")
        summary[scope] = {
            "types": len(actual),
            **{
                key: sum(row[key] for row in actual.values())
                for key in ("windows", "exhausted", "trials", "saved")
            },
        }
    return summary


def audit_budget(write: bool) -> None:
    previous = ROOT / "analysis-p7.json"
    prior = json.loads(previous.read_text())
    full, _ = inputs()
    files = [previous, ROOT / "boundaries.json", Path(__file__)]
    repo = ROOT.parents[1]
    expected = AnalysisInputContract(
        analysis_id="santa-p8-budget",
        competition_id=ROOT.name[4:],
        input_runs=prior["input_runs"],
        external_outputs=prior["external_outputs"],
        parameters=prior["parameters"],
        code_files={
            **prior["code_files"],
            **{p.relative_to(repo).as_posix(): file_sha256(p) for p in files},
        },
    )
    path = ROOT / "analysis-p8-budget.json"
    if write:
        write_analysis_bundle(path, AnalysisManifest(**expected, results=calculate(full, prior)))
    report = audit_analysis_bundle(
        path,
        cv_store=STORE,
        repo_root=repo,
        external_root=EXPORTS.artifact_path(EXPORT, CSV).parent,
        expected_inputs=expected,
        recompute=lambda _: calculate(full, prior),
        require_level="analysis_reproduced",
    )
    print(report.level, report.manifest.results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["write", "verify"])
    audit_budget(parser.parse_args().action == "write")
