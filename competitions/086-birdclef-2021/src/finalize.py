"""P4 の成果物を再認証し、地点補正を単独で比較して最終提出を作る。"""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from analyze import compare
from evaluation import assess_sites
from export import export_selection, export_source_files
from geography import PRIOR_STRENGTH, RADIUS_KM, apply_prior, location_weights
from train import COMP, DATA, Dataset, load_plan, source

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import code_version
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
RECEIPT = COMP / "selection-final.json"


def final_source(record: ExperimentRecord) -> SourceSpec:
    base = source(record.run_id, str(record.params["device"]))
    local = (Path(__file__), Path(__file__).with_name("analyze.py"), PLAN_PATH)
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
) -> Path:
    geographic = run_id == "E04-final"
    parent_id = "E00" if geographic else run_id.removesuffix("-final")
    parent = verify_cv_run(store, parent_id, data.assess)
    inputs = {f"{parent_id}/{name}": digest for name, digest in parent.artifacts.items()}
    params = dict(parent.params)
    if geographic:
        params.update(site_weights=weights, radius_km=RADIUS_KM, prior_strength=PRIOR_STRENGTH)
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
        probabilities = np.load(store.artifact_path(parent_id, "oof.npy"), allow_pickle=False)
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
                shutil.copyfile(store.artifact_path(parent_id, name), path / name)

        return publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=spec,
            before_training=start,
            assess=data.assess,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "export"))
    args = parser.parse_args()
    raw = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    plan = SelectionPlan(tuple(raw["candidates"]), raw["tolerance"])
    store = RunStore(COMP)
    data = Dataset()
    if args.action == "cv":
        verify_selection(store, load_plan(), COMP / "selection-p4.json", data.assess)
        weights = location_weights(DATA / "test_soundscapes", data.training, data.species)
        existing = {record.run_id for record in store.records()}
        for run_id in plan.candidates:
            if run_id not in existing:
                print(certify(store, data, plan, run_id, weights), flush=True)
    elif args.action == "select":
        selection = select_runs(store, plan, data.assess)
        write_selection(RECEIPT, selection)
        output = COMP / "outputs" / "analysis-E04-final.json"
        analysis = compare(store, data, "E00-final", "E04-final")
        output.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
        print(selection)
    else:
        print(
            export_selection("final-086", RECEIPT, data=data, plan=plan, final_source=final_source)
        )


if __name__ == "__main__":
    main()
