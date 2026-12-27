"""保存済み OOF の再採点、対照比較と再現可能な分析。"""

import argparse
import json
from typing import Any

import numpy as np
from design import AUDIT, CFG, PLAN, assess_oof, log_loss
from experiment import CONTRACT, DIAG, HASH, META, STORE, config, load
from finalize import RECEIPTS
from groups import components, pairs
from inputs import ROOT, Images

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import array_sha256, file_sha256
from kumite.quality_gates import verify_cv_run, verify_selection

SEEDS = [42, *DIAG["training_seeds"]]
RUNS = (
    *PLAN.candidates,
    "B00",
    "E04",
    *(f"{k}-s{s}" for s in SEEDS[1:] for k in PLAN.candidates),
    "P60",
)


def effects(scores: list[float]) -> dict[str, float]:
    a, b, c, d = scores
    return dict(
        diff=b - a,
        angle=c - a,
        angle_given_diff=d - b,
        diff_given_angle=d - c,
        mean_diff=((b - a) + (d - c)) / 2,
        mean_angle=((c - a) + (d - b)) / 2,
        interaction=(d - b) - (c - a),
    )


def diagnostics(train: Images, folds: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    y = train.labels
    assert y is not None
    angles = train.angles
    observed = np.isfinite(angles)
    prior = np.full(len(y), np.nan)
    outside = np.zeros(len(y), bool)
    for k in np.unique(folds):
        valid = folds == k
        known = angles[~valid & observed]
        prior[valid] = y[~valid].mean()
        outside[valid] = (angles[valid] < known.min()) | (angles[valid] > known.max())
    low = train.bands[:, 0].mean((1, 2)) < train.bands[:, 1].mean((1, 2))
    return prior, dict(
        all=np.ones(len(y), bool),
        observed=observed,
        missing=~observed,
        observed_0=observed & (y == 0),
        observed_1=observed & (y == 1),
        low=low,
        other=~low,
        outside=outside,
        **{f"fold{k}": folds == k for k in np.unique(folds)},
    )


def paired(y: np.ndarray, p: np.ndarray, q: np.ndarray, group: np.ndarray) -> list[float]:
    def losses(x: np.ndarray) -> np.ndarray:
        eps = CFG["epsilon"]
        x = np.clip(x, eps, 1 - eps)
        return -np.where(y == 1, np.log(x), np.log1p(-x))

    counts = np.bincount(group)
    delta = np.bincount(group, weights=losses(p) - losses(q))
    plan = CFG["sensitivity"]
    rng = np.random.default_rng(plan["seed"])
    samples = rng.integers(len(counts), size=(plan["paired_group_bootstrap"], len(counts)))
    return np.quantile(delta[samples].sum(1) / counts[samples].sum(1), [0.025, 0.975]).tolist()


def calculate(train: Images, folds: np.ndarray, winner: str) -> dict[str, Any]:
    y = train.labels
    assert y is not None
    prior, masks = diagnostics(train, folds)
    preds = {"D00": prior}
    matched = {}
    performance = {}
    for name in RUNS:
        preds[name] = np.load(STORE.artifact_path(name, "oof.npy"), allow_pickle=False)
        checks = json.loads(STORE.artifact_path(name, "checks.json").read_text("utf8"))
        seed = str(STORE.record(name).seed)
        signatures = []
        for k, f in enumerate(checks["folds"]):
            if f["train"] != array_sha256(np.flatnonzero(folds != k)):
                raise ValueError("学習位置と fold が不一致")
            if f["logits"] != f["perturbed"] or f["width"] != [3, 1] or f["parameters"] != 25841:
                raise ValueError("学習条件不一致")
            signatures.append(
                {k: f[k] for k in ("order", "train", "scaling", "initial", "width", "parameters")}
            )
        if len(signatures) != 5 or signatures != matched.setdefault(seed, signatures):
            raise ValueError("初期化・学習行・標準化・順序不一致")
        performance[name] = {"gpu_mb": checks["gpu_mb"], "seconds": STORE.record(name).runtime_sec}
    np.testing.assert_array_equal(preds["B00"], preds["E00"])
    metrics = {
        k: {label: log_loss(y[mask], p[mask]) for label, mask in masks.items()}
        for k, p in preds.items()
    }
    scores = {k: metrics[k]["all"] for k in PLAN.candidates}
    best = min(scores, key=lambda k: scores[k])
    group = components(len(y), set.union(*pairs(train.bands)))
    ci = {
        k: paired(y, preds[k], preds[best], group)
        for k in scores
        if k != best and scores[k] - scores[best] <= PLAN.tolerance
    }
    per_seed = {}
    for s in SEEDS:
        names = [k if s == 42 else f"{k}-s{s}" for k in PLAN.candidates]
        per_seed[str(s)] = effects([metrics[k]["all"] for k in names])
    return dict(
        winner=winner,
        counts={k: int(v.sum()) for k, v in masks.items()},
        metrics=metrics,
        effects=per_seed,
        bootstrap_vs_best=ci,
        performance=performance,
        matching_seeds=sorted(matched),
        parameters=25841,
    )


def analyze(action: str) -> None:
    train, test, folds = load()
    assess = assess_oof(train, test, folds)
    chosen = verify_selection(STORE, PLAN, RECEIPTS["final"], assess)
    inputs = {}
    for run in RUNS:
        record = verify_cv_run(
            STORE, run, assess, artifact_contract=CONTRACT, require_level="semantic_reverified"
        )
        if record.data_hash != HASH or record.split_hash != META["split_sha256"]:
            raise ValueError("原本・分割の不一致")
        if run == "P60":
            if record.seed != 42 or record.params != {
                **config("E00"),
                "augmentation": "horizontal_flip",
            }:
                raise ValueError("追試契約の不一致")
        else:
            key, _, seed = run.partition("-s")
            if record.params != config(key, int(seed or 42)) or record.seed != int(seed or 42):
                raise ValueError("診断契約の不一致")
        inputs[run] = {
            k.split("/", 1)[1]: v
            for k, v in STORE.input_hashes(
                run, "oof.npy", "checks.json", "cv_evidence.json"
            ).items()
        }
    repo = ROOT.parents[1]
    path = ROOT / "analysis.json"
    files = [
        AUDIT,
        *RECEIPTS.values(),
        ROOT / "selection-plan.json",
        ROOT / "diagnostic-plan.json",
        *(
            ROOT / "src" / name
            for name in (
                "analysis.py",
                "design.py",
                "inputs.py",
                "groups.py",
                "features.py",
                "experiment.py",
                "network.py",
                "replicate.py",
                "finalize.py",
            )
        ),
        *(
            repo / "src/kumite" / name
            for name in (
                "contracts.py",
                "quality_gates.py",
                "runs.py",
                "provenance.py",
                "group_folds.py",
                "crossfit.py",
            )
        ),
    ]
    expected = AnalysisInputContract(
        analysis_id="statoil-p7",
        competition_id=ROOT.name[4:],
        input_runs=inputs,
        parameters={"data_hash": HASH, "split_hash": META["split_sha256"], "runs": list(RUNS)},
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
        result = calculate(train, folds, chosen.winner)
        write_analysis_bundle(path, AnalysisManifest(**expected, results=result))
        print(result["effects"])
    print(
        audit_analysis_bundle(
            path,
            cv_store=STORE,
            repo_root=repo,
            expected_inputs=expected,
            recompute=lambda _: calculate(train, folds, chosen.winner),
            require_level="analysis_reproduced",
        ).level
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["write", "verify"])
    analyze(parser.parse_args().action)
