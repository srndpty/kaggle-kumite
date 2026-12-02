"""P4 の成果物を再認証し、地点補正を単独で比較して最終提出を作る。"""

import argparse
import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from analyze import compare
from evaluation import assess_sites
from export import export_selection, export_source_files
from geography import PRIOR_STRENGTH, RADIUS_KM, apply_prior, location_weights
from train import COMP, DATA, Dataset, load_plan, source

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import checked_bytes, code_version, file_sha256
from kumite.quality_gates import (
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

PLAN_PATH = COMP / "selection-plan-final.json"
P4_RECEIPT = COMP / "selection-p4.json"
RECEIPT = COMP / "selection-final.json"


def final_source(record: ExperimentRecord) -> SourceSpec:
    base = source(record.run_id, str(record.params["device"]))
    checked_bytes(P4_RECEIPT, str(record.params["p4_receipt_sha256"]))
    local = (Path(__file__), Path(__file__).with_name("analyze.py"), PLAN_PATH, P4_RECEIPT)
    files = tuple(path.resolve().relative_to(REPO_ROOT).as_posix() for path in local)
    return replace(
        base, files=(*base.files, *files, *export_source_files()), settings=record.params
    )


def certify(
    store: RunStore,
    data: Dataset,
    plan: SelectionPlan,
    run_id: str,
    weights: dict[str, list[float]],
    p4_digest: str,
    location_digests: dict[str, str],
) -> Path:
    geographic = run_id == "E04-final"
    parent_id = "E00" if geographic else run_id.removesuffix("-final")
    parent = verify_cv_run(store, parent_id, data.assess)
    inputs = {f"{parent_id}/{name}": digest for name, digest in parent.artifacts.items()}
    params = {
        **parent.params,
        "p4_receipt_sha256": p4_digest,
        "parent_run": parent_id,
        "parent_settings": parent.params,
    }
    if geographic:
        params.update(
            site_weights=weights,
            radius_km=RADIUS_KM,
            prior_strength=PRIOR_STRENGTH,
            location_sha256=location_digests,
        )
    record = replace(
        parent,
        run_id=run_id,
        params=params,
        inputs=inputs,
        artifacts={},
        code_version=code_version(REPO_ROOT),
    )
    spec = final_source(record)
    with reserve_cv(store, run_id, spec, inputs, plan) as (reservation, start):
        probabilities = np.load(
            BytesIO(
                checked_bytes(
                    store.artifact_path(parent_id, "oof.npy"), parent.artifacts["oof.npy"]
                )
            ),
            allow_pickle=False,
        )
        if geographic:
            probabilities = apply_prior(probabilities, data.sites, weights)
            record = replace(
                record,
                hypothesis="短い録音の位置情報で地域に合う鳥種の検出を増やす",
                changed_one_thing="公開地点に基づく種別オッズ補正",
                runtime_sec=None,
            )
        fold, overall, thresholds = assess_sites(
            probabilities, data.species, data.truth, data.sites
        )
        record = replace(record, fold_scores=list(fold), oof_score=overall)

        def write(path: Path) -> None:
            np.save(path / "oof.npy", probabilities)
            (path / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")
            for name in ("row_ids.npy", "sites.npy", "weights.pt"):
                (path / name).write_bytes(
                    checked_bytes(store.artifact_path(parent_id, name), parent.artifacts[name])
                )

        return publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=spec,
            before_training=start,
            assess=data.assess,
        )


def require_p4_winner(winner: str) -> None:
    if winner != "E00":
        raise ValueError("P6 requires the P4 receipt selecting E00")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    args = parser.parse_args()
    raw = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    plan = SelectionPlan(tuple(raw["candidates"]), raw["tolerance"])
    store = RunStore(COMP)
    data = Dataset()
    p4_digest = file_sha256(P4_RECEIPT)
    p4 = verify_selection(store, load_plan(), P4_RECEIPT, data.assess)
    require_p4_winner(p4.winner)
    checked_bytes(P4_RECEIPT, p4_digest)
    weights, location_digests = location_weights(
        DATA / "test_soundscapes", data.training, data.species
    )
    existing = {record.run_id for record in store.records()}
    for run_id in plan.candidates:
        if args.action == "cv" and run_id not in existing:
            print(
                certify(store, data, plan, run_id, weights, p4_digest, location_digests), flush=True
            )
        else:
            params = store.record(run_id).params
            expected_parent = p4.winner if run_id == "E04-final" else run_id.removesuffix("-final")
            if (
                params.get("p4_receipt_sha256") != p4_digest
                or params.get("parent_run") != expected_parent
                or params.get("parent_settings") != store.record(expected_parent).params
            ):
                raise ValueError("P4 receipt or parent differs from the P6 contract")
            if run_id == "E04-final" and (
                params.get("location_sha256") != location_digests
                or params.get("site_weights") != weights
            ):
                raise ValueError("Coordinates differ from the P6 contract")
    if args.action == "select":
        selection = select_runs(store, plan, data.assess)
        write_selection(RECEIPT, selection)
        output = COMP / "outputs" / "analysis-E04-final.json"
        analysis = compare(store, data, "E00-final", "E04-final")
        output.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
        print(selection)
    elif args.action == "export":
        print(
            export_selection("final-086", RECEIPT, data=data, plan=plan, final_source=final_source)
        )


if __name__ == "__main__":
    main()
