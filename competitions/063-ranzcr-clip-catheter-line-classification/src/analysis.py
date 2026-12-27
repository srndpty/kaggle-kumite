"""同一 fold 内外の AUC と、保存予測の標本構成に関する診断。"""

import argparse
import json
from typing import Any

import numpy as np
import torch
from design import LABELS, ROOT, label_auc, macro_auc
from experiment import DATA, META, PLAN, STORE, assess, contract, data

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_cv_run, verify_selection
from kumite.ranking import auc_pair_counts


def pairs(y: np.ndarray, p: np.ndarray, f: np.ndarray) -> dict[str, Any]:
    results = []
    for truth, score in zip(y.T, p.T, strict=True):
        a = np.zeros((2, 2))
        for k in range(3):
            pos = score[(truth == 1) & (f == k)]
            for i, mask in enumerate([f == k, f != k]):
                a[i] += auc_pair_counts(pos, score[(truth == 0) & mask])
        results.append(a)
    m = np.array(results)
    return {
        name: {
            "pairs": m[:, i, 1].astype(int).tolist(),
            "auc": (m[:, i, 0] / m[:, i, 1]).tolist(),
            "macro": float((m[:, i, 0] / m[:, i, 1]).mean()),
        }
        for i, name in enumerate(["within", "between"])
    }


def bootstrap(
    y: np.ndarray, p: np.ndarray, q: np.ndarray, g: np.ndarray, n: int = 1000
) -> dict[str, Any]:
    _, idx = np.unique(g, return_inverse=True)
    blocks = np.split(np.argsort(idx, kind="stable"), np.cumsum(np.bincount(idx))[:-1])
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(n):
        rows = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
        if np.all(np.ptp(y[rows], axis=0) > 0):
            deltas.append(macro_auc(y[rows], p[rows]) - macro_auc(y[rows], q[rows]))
    return {
        "valid": len(deltas),
        "invalid": n - len(deltas),
        "interval": np.percentile(deltas, [2.5, 97.5]).tolist() if deltas else None,
    }


def calculate(y: np.ndarray, f: np.ndarray, g: np.ndarray, runs: tuple[str, ...]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    preds = {}
    for r in runs:
        p = STORE.load_array(r, "oof.npy")
        z = STORE.load_array(r, "logits.npy")
        np.testing.assert_allclose(torch.from_numpy(z.copy()).sigmoid().numpy(), p, atol=1e-7)
        preds[r] = p
        a = label_auc(y, p)
        per = []
        for k in range(3):
            ix = f == k
            logits = z[ix].astype(float)
            per.append(
                dict(
                    macro=macro_auc(y[ix], p[ix]),
                    auc=label_auc(y[ix], p[ix]).tolist(),
                    logit_mean=logits.mean(0).tolist(),
                    logit_std=logits.std(0).tolist(),
                )
            )
        metrics[r] = dict(
            macro=float(a.mean()),
            auc=a.tolist(),
            folds=per,
            **pairs(y, p, f),
            steps=json.loads(STORE.artifact_path(r, "steps.json").read_text())["folds"],
            rare=float(a[[LABELS.index(label) for label in META["rare"]]].mean()),
            abnormal=float(a[[0, 3, 7]].mean()),
        )

    def diff(r: str, s: str, key: str) -> float:
        return metrics[r][key] - metrics[s][key]

    contrasts = {
        r + "-" + s: {key: diff(r, s, key) for key in ("macro", "abnormal", "rare")}
        for r, s in [("E01", "E00"), ("E03", "E02"), ("E02", "E00"), ("E03", "E01"), ("E03", "E00")]
    }
    best = max(PLAN.candidates, key=lambda name: metrics[name]["macro"])
    return dict(
        labels=list(LABELS),
        metrics=metrics,
        contrasts=contrasts,
        interaction=diff("E03", "E01", "rare") - diff("E02", "E00", "rare"),
        best=best,
        bootstrap={
            r: bootstrap(y, preds[r], preds[best], g)
            for r in PLAN.candidates
            if r != best and diff(best, r, "macro") <= PLAN.tolerance
        },
    )


def analyze(stage: str, action: str) -> None:
    torch.set_num_threads(4)
    _, y, f, g = data()
    score = assess(y, f)
    runs = PLAN.candidates + (("E04",) if stage == "p7" else ())
    inputs = {}
    files = [
        ROOT / "src" / (name + ".py")
        for name in ("analysis", "design", "experiment", "core", "protocol", "audit")
    ] + [ROOT / "selection-plan.json", ROOT / "audit-r2.json"]
    if stage == "p7":
        receipt = ROOT / "selection.json"
        print(verify_selection(STORE, PLAN, receipt, score).winner)
        files.extend([receipt, ROOT / "src/reproduce.py"])
    for r in runs:
        record = verify_cv_run(
            STORE,
            r,
            score,
            artifact_contract=contract(len(y), r, 384 if r in ("E00", "E02", "E04") else 640),
            require_level="semantic_reverified",
        )
        if record.data_hash != DATA or record.split_hash != META["split_sha256"]:
            raise ValueError(r)
        inputs[r] = dict(record.artifacts)
    repo = ROOT.parents[1]
    expected = AnalysisInputContract(
        analysis_id="ranzcr-" + stage,
        competition_id=ROOT.name[4:],
        input_runs=inputs,
        parameters={"data": DATA, "stage": stage},
        code_files={p.relative_to(repo).as_posix(): file_sha256(p) for p in files},
        external_outputs={},
    )
    path = ROOT / f"analysis-{stage}.json"
    if action == "write":
        results = calculate(y, f, g, runs)
        print(results["contrasts"], results["interaction"], results["bootstrap"])
        write_analysis_bundle(path, AnalysisManifest(**expected, results=results))
    else:
        report = audit_analysis_bundle(
            path,
            cv_store=STORE,
            repo_root=repo,
            expected_inputs=expected,
            recompute=lambda _: calculate(y, f, g, runs),
            require_level="analysis_reproduced",
        )
        print(report.level, report.unverified_aspects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["p4", "p7"])
    parser.add_argument("action", choices=["write", "verify"])
    args = parser.parse_args()
    analyze(args.stage, args.action)
