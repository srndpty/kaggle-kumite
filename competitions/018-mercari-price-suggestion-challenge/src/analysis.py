"""OOF・診断の再集計。選定に使うのは主計画の pooled RMSLE のみ。"""

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from design import AUDIT, PLAN, ROOT, assess_oof, rmsle, split_hash, title_groups
from experiment import DATA_HASH, PARAM, STORE, contract, load
from finalize import RECEIPT

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_cv_run, verify_selection


def bootstrap(group: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[float]:
    cfg = PARAM["sensitivity"]
    rng = np.random.default_rng(cfg["seed"])
    count = np.bincount(group)
    left = np.bincount(group, weights=a)
    right = np.bincount(group, weights=b)
    deltas = []
    for _ in range(cfg["replicates"]):
        i = rng.integers(len(count), size=len(count))
        n = count[i].sum()
        deltas.append(np.sqrt(left[i].sum() / n) - np.sqrt(right[i].sum() / n))
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def calculate(
    rows: pd.DataFrame, folds: np.ndarray, runs: tuple[str, ...], winner: str
) -> dict[str, Any]:
    y = rows.price.to_numpy(dtype=float)
    masks = {
        "brand_missing": rows.brand_name.eq("").to_numpy(),
        "brand_known": rows.brand_name.ne("").to_numpy(),
        "zero": y == 0,
        "low": (y > 0) & (y < 10),
        "middle": (y >= 10) & (y < 30),
        "high": (y >= 30) & (y < 170),
        "tail": y >= 170,
    }
    metrics: dict[str, Any] = {}
    scores: dict[str, float] = {}
    losses = {}
    for run in runs:
        pred = STORE.load_array(run, "oof.npy")
        diag = json.loads(STORE.artifact_path(run, "diagnostics.json").read_text(encoding="utf-8"))
        scores[run] = rmsle(y, pred)
        diff = np.log1p(pred) - np.log1p(y)
        losses[run] = diff**2
        metrics[run] = {
            "pooled": scores[run],
            "folds": [rmsle(y[folds == k], pred[folds == k]) for k in range(5)],
            "segments": {
                key: {
                    "n": int(m.sum()),
                    "rmsle": rmsle(y[m], pred[m]),
                    "log_bias": float(diff[m].mean()),
                }
                for key, m in masks.items()
            },
            "vocabulary_collision": [1 - b / a for a, b in diag["vocabulary"]],
            "row_collision": diag["collision_rows"] / diag["rows"],
            "row_cancel": diag["cancelled_rows"] / diag["rows"],
            "token_cancel": diag["cancelled_tokens"] / diag["tokens"],
            "diagnostics": diag,
        }
    a, b, c, d = (scores[k] for k in PLAN.candidates)
    effects = {
        "sign_small": b - a,
        "sign_large": d - c,
        "dimension_unsigned": c - a,
        "dimension_signed": d - b,
        "sign_mean": ((b - a) + (d - c)) / 2,
        "dimension_mean": ((c - a) + (d - b)) / 2,
        "interaction": (b - a) - (d - c),
    }
    best = min(PLAN.candidates, key=lambda k: scores[k])
    close = {
        k: bootstrap(title_groups(rows), losses[k], losses[best])
        for k in PLAN.candidates
        if k != best and scores[k] - scores[best] <= PARAM["sensitivity"]["gap"]
    }
    return {"metrics": metrics, "effects": effects, "winner": winner, "bootstrap_vs_best": close}


def analyze(action: str) -> None:
    path = ROOT / "analysis.json"
    rows, folds = load()
    assess = assess_oof(rows, folds)
    selected = verify_selection(STORE, PLAN, RECEIPT, assess)
    digest = split_hash(title_groups(rows), folds)
    runs = (*PLAN.candidates, "B00", "P60")
    inputs = {}
    for run in runs:
        record = verify_cv_run(
            STORE,
            run,
            assess,
            artifact_contract=contract(len(rows)),
            require_level="semantic_reverified",
        )
        if record.data_hash != DATA_HASH or record.split_hash != digest:
            raise ValueError("原本または分割が不一致")
        inputs[run] = {
            k.split("/", 1)[1]: v
            for k, v in STORE.input_hashes(
                run, "oof.npy", "diagnostics.json", "cv_evidence.json"
            ).items()
        }
    repo = ROOT.parents[1]
    files = [AUDIT, RECEIPT, ROOT / "selection-plan.json", *(ROOT / "src").glob("*.py")]
    expected = AnalysisInputContract(
        analysis_id="mercari-p7",
        competition_id=ROOT.name[4:],
        input_runs=inputs,
        parameters={"data_hash": DATA_HASH, "split_hash": digest, "runs": list(runs)},
        code_files={
            p.relative_to(repo).as_posix(): file_sha256(p)
            for p in files
            if not p.name.startswith("test_")
        },
        external_outputs={},
    )
    if action == "write":
        if path.exists():
            raise FileExistsError(path)
        result = calculate(rows, folds, runs, selected.winner)
        print(result["effects"], result["bootstrap_vs_best"])
        write_analysis_bundle(path, AnalysisManifest(**expected, results=result))
    else:
        print(
            audit_analysis_bundle(
                path,
                cv_store=STORE,
                repo_root=repo,
                expected_inputs=expected,
                recompute=lambda _: calculate(rows, folds, runs, selected.winner),
                require_level="analysis_reproduced",
            ).level
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["write", "verify"])
    analyze(parser.parse_args().action)
