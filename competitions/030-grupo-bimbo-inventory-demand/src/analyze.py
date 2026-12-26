"""保存済み OOF を再採点し、取引履歴から独立に作った区分で集計する。"""

import argparse
import json
from typing import Any

import numpy as np
import polars as pl
from design import ORIGINS, ROOT, SEGMENTS, TARGET, WEEK, segments, split_hash
from experiment import DATA, SLUG, STORE, cv_contract, load
from finalize import RECEIPT
from protocol import PLAN, assess_oof

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_cv_run, verify_selection


def groups(rows: pl.DataFrame) -> np.ndarray:
    weeks = rows[WEEK].to_numpy()
    group = np.full(len(rows), -1, dtype=np.int8)
    for origin in ORIGINS:
        idx = (weeks > origin) & (weeks <= origin + 2)
        group[idx] = segments(rows, origin)
    for item in json.loads((ROOT / "weekly-audit.json").read_text(encoding="utf-8"))["weeks"]:
        w = item["week"]
        if 6 <= w <= 9:
            expect = [
                item["rows"] - item["new_pair"],
                item["new_pair"] - item["new_product"],
                item["new_product"],
            ]
            if np.bincount(group[weeks == w], minlength=3).tolist() != expect:
                raise ValueError(f"第{w}週の区分が全量監査と不一致")
    return group


def summarize(
    y: np.ndarray, pred: np.ndarray, weeks: np.ndarray, group: np.ndarray
) -> dict[str, dict[str, float]]:
    loss = np.square(np.log1p(y.astype(np.float64)) - np.log1p(pred))
    result: dict[str, dict[str, float]] = {}

    def add(name: str, mask: np.ndarray) -> None:
        n = int(mask.sum())
        if n:
            result[name] = {"n": n, "rmsle": float(np.sqrt(loss[mask].mean()))}

    add("all", group >= 0)
    for i, label in enumerate(SEGMENTS):
        add(label, group == i)
        for week in range(6, 10):
            add(f"w{week}_{label}", (weeks == week) & (group == i))
    add("new_pair", group > 0)
    add("h1", weeks % 2 == 0)
    add("h2", weeks % 2 == 1)
    add("zero", y == 0)
    add("1-9", (y > 0) & (y < 10))
    add("10-99", (y >= 10) & (y < 100))
    add("100+", y >= 100)
    for idx, origin in enumerate(ORIGINS):
        add(f"fold{idx}", (weeks > origin) & (weeks <= origin + 2))
    for week in range(6, 10):
        add(f"w{week}", weeks == week)
    return result


def calculate(rows: pl.DataFrame, runs: tuple[str, ...], winner: str | None) -> dict[str, Any]:
    weeks = rows[WEEK].to_numpy()
    valid = weeks >= 6
    y = rows[TARGET].to_numpy()[valid]
    g = groups(rows)[valid]
    metrics = {}
    for run in runs:
        oof = STORE.load_array(run, "oof.npy")
        scores = summarize(y, oof[valid], weeks[valid], g)
        if not np.isclose(scores["all"]["rmsle"], STORE.record(run).oof_score, atol=1e-12, rtol=0):
            raise ValueError("集計と再採点が不一致")
        metrics[run] = scores
    for run in runs:
        for name, point in metrics[run].items():
            point["delta_E00"] = point["rmsle"] - metrics["E00"][name]["rmsle"]
    comparisons = {}
    cfg: dict[str, Any] = dict(PLAN.configuration or {})
    for h, (a, b, key) in cfg["diagnostics"].items():
        left = metrics[a][key]
        right = metrics[b][key]
        comparisons[h] = {
            "run": a,
            "reference": b,
            "group": key,
            "n": left["n"],
            "rmsle": left["rmsle"],
            "delta": left["rmsle"] - right["rmsle"],
        }
    return {"metrics": metrics, "hypotheses": comparisons, "winner": winner}


def analyze(stage: str, action: str) -> None:
    path = ROOT / f"analysis-{stage}.json"
    if action == "write" and path.exists():
        raise FileExistsError(path)
    if action == "verify" and not path.is_file():
        raise FileNotFoundError(path)
    rows, _ = load()
    weeks = rows[WEEK].to_numpy()
    digest = split_hash(weeks)
    assess = assess_oof(rows[TARGET].to_numpy(), weeks, DATA)
    runs = PLAN.candidates + (("E04",) if stage == "p7" else ())
    winner = None
    if stage == "p7":
        winner = verify_selection(STORE, PLAN, RECEIPT, assess).winner
    inputs = {}
    for run in runs:
        record = verify_cv_run(
            STORE,
            run,
            assess,
            artifact_contract=cv_contract(len(rows)),
            require_level="semantic_reverified",
        )
        if record.data_hash != DATA or record.split_hash != digest:
            raise ValueError("原本または分割が変化")
        inputs[run] = {
            key.split("/", 1)[1]: value
            for key, value in STORE.input_hashes(run, "oof.npy", "cv_evidence.json").items()
        }
    files = [
        ROOT / "src" / f"{name}.py"
        for name in ("analyze", "design", "experiment", "features", "protocol", "finalize")
    ]
    files.extend([ROOT / "weekly-audit.json", ROOT / "selection-plan.json"])
    if stage == "p7":
        files.extend([RECEIPT, ROOT / "src/reproduce.py"])
    repo = ROOT.parents[1]
    expected = AnalysisInputContract(
        analysis_id=f"weekly-{stage}",
        competition_id=SLUG,
        input_runs=inputs,
        parameters={
            "data_hash": DATA,
            "split_hash": digest,
            "segments": list(SEGMENTS),
            "stage": stage,
        },
        code_files={p.relative_to(repo).as_posix(): file_sha256(p) for p in files},
        external_outputs={},
    )
    if action == "write":
        results = calculate(rows, runs, winner)
        print(results["hypotheses"], flush=True)
        write_analysis_bundle(path, AnalysisManifest(**expected, results=results))
    else:
        report = audit_analysis_bundle(
            path,
            cv_store=STORE,
            repo_root=repo,
            expected_inputs=expected,
            recompute=lambda _: calculate(rows, runs, winner),
            require_level="analysis_reproduced",
        )
        print(report.level, report.unverified_aspects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["p4", "p7"])
    parser.add_argument("action", choices=["write", "verify"])
    args = parser.parse_args()
    analyze(args.stage, args.action)
