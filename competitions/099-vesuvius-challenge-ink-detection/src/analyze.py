"""保存 OOF と監査済み export からレポートの定量結果を再構築する。"""

import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np
from experiment import COMP, DATA, IDS, REPO, STORE, CVData, counts, load_plan, metrics, oof_name
from finalize import EVIDENCE, EXPORT_STORE, PRED, PROFILE, execute, holdout_fragment
from fragments import cv_sources

from kumite.contracts import AnalysisManifest, verify_analysis_bundle, write_analysis_bundle
from kumite.provenance import file_sha256


def recompute(data: CVData, run_ids: tuple[str, ...], final: Path) -> dict[str, object]:
    cv = {}
    for run_id in run_ids:
        record = STORE.record(run_id)
        folds = {}
        vectors = []
        for key in IDS:
            artifact = STORE.artifact_path(run_id, oof_name(key))
            values = counts(np.load(artifact, mmap_mode="r", allow_pickle=False), data.truth[key])
            vectors.append(values)
            scores = metrics(values)
            observed = record.params["folds"][key]
            if any(observed[name] != value for name, value in scores.items()):
                raise ValueError(f"{run_id}/{key}: 保存指標が再計算値と一致しません")
            folds[key] = {**observed, **scores}
        cv[run_id] = {
            "folds": folds,
            "mean_fold": fsum(fold["f05"] for fold in folds.values()) / len(folds),
            "pooled": metrics(np.sum(vectors, axis=0)),
            "runtime_sec": record.runtime_sec,
        }

    external = json.loads((final / EVIDENCE).read_bytes())
    fragment = holdout_fragment(external["labels_sha256"])
    valid = fragment.read_valid()
    truth = fragment.read_labels(valid.shape)[valid]
    probability = np.load(final / PRED, mmap_mode="r", allow_pickle=False)
    recomputed = metrics(counts(probability, truth))
    if any(external[key] != value for key, value in recomputed.items()):
        raise ValueError("隔離指標が保存予測からの再計算値と一致しません")
    split_row = valid.shape[0] // 2
    samples = int(valid[:split_row].sum())
    bands = {
        label: metrics(counts(probability[part], truth[part]))
        for label, part in (("top", slice(None, samples)), ("bottom", slice(samples, None)))
    }
    return {
        "cv": cv,
        "holdout": external,
        "bands": bands,
        "final_training": json.loads((final / PROFILE).read_bytes()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    final = execute(args.plan, args.receipt, verify_only=True)
    data = CVData(cv_sources(DATA, 0))
    ids = (*load_plan(COMP / "p4-plan.json").candidates, *load_plan(args.plan).candidates)
    output = COMP / "analysis-manifest.json"

    def compute(_: AnalysisManifest) -> dict[str, object]:
        return recompute(data, ids, final)

    if not args.verify:
        sources = (
            Path(__file__),
            Path(__file__).with_name("experiment.py"),
            Path(__file__).with_name("finalize.py"),
        )
        export = EXPORT_STORE.record(final.name)
        manifest = AnalysisManifest(
            "vesuvius-099-final",
            "099",
            {
                **{f"cv:{key}": STORE.record(key).artifacts for key in ids},
                f"export:{final.name}": export.artifacts,
            },
            {path.relative_to(REPO).as_posix(): file_sha256(path) for path in sources},
            {
                "run_ids": list(ids),
                "receipt_sha256": file_sha256(args.receipt),
                "split": "fragment-v1",
            },
            recompute(data, ids, final),
        )
        write_analysis_bundle(output, manifest)
    verify_analysis_bundle(
        output,
        cv_store=STORE,
        export_store=EXPORT_STORE,
        repo_root=REPO,
        recompute=compute,
        require_level="analysis_reproduced",
    )
    print(output)


if __name__ == "__main__":
    main()
