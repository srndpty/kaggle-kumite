"""Train/register one #075 recipe and publish CV through Quality Gate v3."""

import argparse
import io
import json
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
import torch
from assets import ROOT, annotation_asset, load_active, partition_ids, registration
from detector import WEIGHT, capture_roi_before_nms, model_at, require_finite
from inference import candidate_batch
from metric import CLASSES, annotation_truth
from plan import P4, P6, stage_plan
from postprocess import postprocess
from prepare import SOURCE, verify
from runtime import (
    EXECUTION_FILES,
    METRIC,
    Data,
    Prediction,
    oof_scores,
    read_predictions,
    software,
)
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN
from training_data import Radiographs, collate

from kumite.checks import check_label_independence
from kumite.contracts import (
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    ValidatorContract,
    canonical_json,
)
from kumite.experiments import ExperimentRecord
from kumite.provenance import checked_bytes, code_version, file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

CHECKPOINTS = tuple(f"fold-{fold}.pt" for fold in range(3))
JSON_FILES = ("raw.json", "oof.json", "budget.json")
DEVICE = torch.device("cuda")


def assess_for(
    data: Data,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if (
            record.data_hash != data.data_hash
            or record.split_hash != registration()["split_sha256"]
            or record.metric != METRIC
            or record.params.get("evaluation_population") != data.population
        ):
            raise ValueError("CV record differs from active evaluation population")
        return oof_scores(data, read_predictions(artifact("oof.json")))

    return assess


def saved_checkpoint(path: Path) -> dict[str, str]:
    raw = path.read_bytes()
    state = cast(
        dict[str, Tensor], torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    )
    if not state or state["roi_heads.box_predictor.cls_score.weight"].shape[0] != 15:
        raise ValueError("checkpoint has unexpected detection head")
    require_finite("saved checkpoint", list(state.values()))
    from hashlib import sha256

    return {path.name: sha256(raw).hexdigest()}


def artifact_contract(source: SourceSpec) -> ArtifactContract:
    checker = ValidatorContract("detector_checkpoint", source, saved_checkpoint)
    return ArtifactContract(
        rules={
            **{name: JsonSchema(min_items=1) for name in JSON_FILES},
            **dict.fromkeys(CHECKPOINTS, checker),
        },
        roles=dict.fromkeys(CHECKPOINTS, "model"),
    )


def learning_targets(data: Data, fold: str, rows: list[dict[str, str]], *, merge: bool):
    fit, _ = partition_ids(data.active, fold)
    return fit, annotation_truth([row for row in rows if row["image_id"] in fit], exact=not merge)


def independence(data: Data, merge: bool) -> dict[str, object]:
    labels = np.array([int(row["class_id"]) for row in data.rows])
    for fold in range(3):
        _, assessment = partition_ids(data.active, str(fold))
        modified = labels.copy()
        for i, row in enumerate(data.rows):
            if row["image_id"] in assessment and labels[i] != 14:
                modified[i] = 14

        def build(values: np.ndarray, current: int = fold) -> tuple[np.ndarray]:
            changed = [
                dict(row, class_id=str(label)) for row, label in zip(data.rows, values, strict=True)
            ]
            _, truth = learning_targets(data, str(current), changed, merge=merge)
            return (np.frombuffer(canonical_json(truth).encode(), dtype=np.uint8),)

        check_label_independence(build, labels, modified, atol=0)
    return {"outer_folds": 3}


def train_model(
    model: FasterRCNN, data: Data, fold: str, settings: Mapping[str, object], workers: int
) -> dict[str, object]:
    merge = settings["training_truth"] != "exact coordinate union"
    ids, targets = learning_targets(data, fold, data.rows, merge=merge)
    dataset = Radiographs(
        data.archive,
        data.active["images"],
        sorted(ids),
        targets,
        cast(int, settings["resolution"]),
        percentile=settings["normalize"] != "linear representable DICOM range",
        training=True,
    )
    batch_size = cast(int, settings["batch"])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=True,
    )
    limit = cast(int, settings["steps"])
    rate = cast(float, settings["learning_rate"])
    optimizer = torch.optim.SGD(
        [value for value in model.parameters() if value.requires_grad],
        lr=rate,
        momentum=cast(float, settings["momentum"]),
        weight_decay=cast(float, settings["weight_decay"]),
    )
    import math

    model.train()
    step = 0
    start = mark = time.perf_counter()
    first_loss = last_loss = 0.0
    while step < limit:
        for batch in loader:
            ramp = (
                0.001 + 0.999 * (step + 1) / 500
                if step < 500
                else (0.5 * (1 + math.cos(math.pi * (step - 500) / (limit - 500))))
            )
            for group in optimizer.param_groups:
                group["lr"] = rate * ramp
            images = [item[1].to(DEVICE, non_blocking=True) for item in batch]
            labels = [
                {key: val.to(DEVICE, non_blocking=True) for key, val in item[2].items()}
                for item in batch
            ]
            optimizer.zero_grad(set_to_none=True)
            terms = model(images, labels)
            require_finite("training loss", list(terms.values()))
            objective = sum(terms.values(), torch.zeros((), device=DEVICE))
            objective.backward()
            optimizer.step()
            last_loss = float(objective.detach())
            if step == 0:
                first_loss = last_loss
            step += 1
            if step == 1 or step % 500 == 0:
                now = time.perf_counter()
                print(
                    f"fold={fold} step={step}/{limit} loss={last_loss:.4f} interval_s={now - mark:.1f}",
                    flush=True,
                )
                mark = now
            if step == limit:
                break
    return {
        "steps": step,
        "training_images": len(ids),
        "presentations": step * batch_size,
        "batch": batch_size,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "seconds": time.perf_counter() - start,
    }


def predict_fold(
    model: FasterRCNN, data: Data, ids: set[str], settings: Mapping[str, object], workers: int
) -> dict[str, Prediction]:
    dataset = Radiographs(
        data.archive,
        data.active["images"],
        sorted(ids),
        {label: {} for label in CLASSES},
        cast(int, settings["resolution"]),
        percentile=settings["normalize"] != "linear representable DICOM range",
    )
    loader = DataLoader(
        dataset, batch_size=4, collate_fn=collate, num_workers=workers, pin_memory=True
    )
    model.eval()
    capture_roi_before_nms(model)
    result: dict[str, Prediction] = {}
    for batch in loader:
        geometry = [item[3] for item in batch]
        candidates = candidate_batch(
            model,
            [item[1].to(DEVICE, non_blocking=True) for item in batch],
            geometry,
            tta=settings["tta"] != "off",
        )
        for item, layout, findings in zip(batch, geometry, candidates, strict=True):
            key = item[0]
            if (layout.width, layout.height) != data.dimensions[key]:
                raise ValueError("DICOM dimensions differ from the registered audit")
            result[key] = {"width": layout.width, "height": layout.height, "candidates": findings}
    return result


def filtered(raw: dict[str, Prediction], threshold: float) -> dict[str, Prediction]:
    return {
        key: {
            "width": row["width"],
            "height": row["height"],
            "candidates": postprocess(
                row["candidates"], width=row["width"], height=row["height"], nms=threshold
            ),
        }
        for key, row in raw.items()
    }


def load_checkpoint(model: FasterRCNN, path: Path, digest: str) -> None:
    state = cast(
        dict[str, Tensor],
        torch.load(io.BytesIO(checked_bytes(path, digest)), map_location="cpu", weights_only=True),
    )
    require_finite("dependency state", list(state.values()))
    model.load_state_dict(state, strict=True)


def dump(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"), sort_keys=True)
        stream.write("\n")


def get_dependency(store: RunStore, run_id: str) -> ExecutionContract:
    evidence = store.artifact_path(run_id, CV_EVIDENCE)
    document = json.loads(checked_bytes(evidence, store.record(run_id).artifacts[CV_EVIDENCE]))
    source = document["source"]
    if isinstance(source, str):
        source = json.loads(source)
    execution = source["execution"]
    return ExecutionContract(execution["data_hash"], execution["training"])


def register_assets(recorder: CheckRecorder, data: Data) -> None:
    def check() -> dict[str, object]:
        expected = registration()
        verified, rows = load_active(data.annotations, data.split, expected)
        if data.active != verified or data.rows != rows:
            raise ValueError("consumed data differs from verified asset")
        return {"asset": annotation_asset(expected).snapshot(), "images": len(verified["images"])}

    recorder.run(
        "external_assets",
        kind="asset",
        boundary="prepare",
        check=check,
        subject_paths={"annotations": data.annotations, "active_split": data.split},
    )


def run_cv(
    data: Data,
    run_id: str,
    recipe: str,
    plan: SelectionPlan,
    workers: int,
    *,
    p4_run: str | None = None,
) -> None:
    store = RunStore(ROOT)
    plans = plan.configuration
    if plans is None:
        raise ValueError("registered plan configuration required")
    settings = cast(dict[str, Mapping[str, object]], plans["recipes"])[recipe]
    parent = plan.candidates[0] if recipe == "E03" else p4_run
    if (recipe in P6 or recipe == "E03") and parent is None:
        raise ValueError("candidate requires its registered reference")
    inputs: dict[str, str] = {}
    dependencies = {}
    if parent is not None:
        record = store.record(parent)
        names = (
            (*CHECKPOINTS, "raw.json")
            if recipe == "E03"
            else ((*CHECKPOINTS, CV_EVIDENCE) if recipe == "E05" else (CV_EVIDENCE,))
        )
        inputs = {f"{parent}/{name}": record.artifacts[name] for name in names}
        dependencies[parent] = get_dependency(store, parent)
    execution = ExecutionContract(
        data.data_hash,
        {
            "recipe": recipe,
            "settings": settings,
            "runtime": software(),
            "loader_workers": workers,
            "weights": WEIGHT.snapshot(),
            "split": registration()["split_sha256"],
            "inputs": inputs,
        },
    )
    source = replace(SOURCE, files=EXECUTION_FILES, settings=settings, execution=execution)
    base_dir = ROOT / "outputs" / "scratch"
    base_dir.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()
    torch.manual_seed(75)
    torch.cuda.reset_peak_memory_stats()
    with (
        reserve_cv(store, run_id, source, inputs, plan, dependency_contracts=dependencies) as (
            reservation,
            start,
        ),
        TemporaryDirectory(dir=base_dir, prefix=run_id + "-") as temp,
    ):
        recorder = start.recorder
        assert recorder is not None
        scratch = Path(temp)
        register_assets(recorder, data)

        def split_check() -> dict[str, object]:
            verify(data.active["images"], {row["image_id"] for row in data.rows})
            return {"split": registration()["split_sha256"]}

        recorder.run(
            "grouped_split",
            kind="invariant",
            boundary="prepare",
            check=split_check,
            subject_hashes={"data_hash": data.data_hash},
        )
        recorder.run(
            "label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": data.data_hash},
            check=lambda: independence(
                data, settings["training_truth"] != "exact coordinate union"
            ),
        )
        raw: dict[str, Prediction] = {}
        budget: dict[str, object] = {}
        if recipe == "E03":
            assert parent is not None
            parent_path = store.artifact_path(parent, CHECKPOINTS[0])
            recorder.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                check=lambda: {"checkpoint": saved_checkpoint(parent_path)},
                subject_paths={"parent": parent_path},
            )
            raw_path = store.artifact_path(parent, "raw.json")
            raw = cast(
                dict[str, Prediction],
                json.loads(checked_bytes(raw_path, inputs[f"{parent}/raw.json"])),
            )
            for name in CHECKPOINTS:
                path = store.artifact_path(parent, name)
                if file_sha256(path) != inputs[f"{parent}/{name}"]:
                    raise ValueError("copied checkpoint differs")
                shutil.copyfile(path, scratch / name)
            budget["training_steps"] = 0
        else:
            for fold, name in enumerate(CHECKPOINTS):
                torch.manual_seed(75 + fold)
                torch.cuda.manual_seed_all(75 + fold)
                refs: list[FasterRCNN] = []

                def build(
                    current: int = fold, filename: str = name, loaded: list[FasterRCNN] = refs
                ) -> dict[str, object]:
                    net = model_at(cast(int, settings["resolution"]), data.weights, DEVICE)
                    if recipe == "E05":
                        assert parent is not None
                        load_checkpoint(
                            net,
                            store.artifact_path(parent, filename),
                            inputs[f"{parent}/{filename}"],
                        )
                    loaded.append(net)
                    return {"classes": 15, "fold": current, "strict_checkpoint": recipe == "E05"}

                if fold == 0:
                    recorder.run(
                        "model_load",
                        kind="invariant",
                        boundary="model_load",
                        check=build,
                        subject_paths={"weights": data.weights},
                    )
                else:
                    build()
                model = refs.pop()
                if recipe == "E05":
                    assert parent is not None
                    shutil.copyfile(store.artifact_path(parent, name), scratch / name)
                    budget[str(fold)] = {"steps": 0}
                else:
                    budget[str(fold)] = train_model(model, data, str(fold), settings, workers)
                    torch.save(model.state_dict(), scratch / name)
                _, ids = partition_ids(data.active, str(fold))
                start_predict = time.perf_counter()
                raw.update(predict_fold(model, data, ids, settings, workers))
                cast(dict[str, object], budget[str(fold)])["inference_seconds"] = (
                    time.perf_counter() - start_predict
                )
                del model
        pred: dict[str, Prediction] = {}

        def filter_all() -> dict[str, object]:
            pred.update(filtered(raw, cast(float, settings["nms"])))
            return {
                "images": len(pred),
                "upstream_raw_guard": "RPN and ROI",
                "fixed_parent": parent,
            }

        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            check=filter_all,
            subject_hashes={"data_hash": data.data_hash},
        )
        recorder.run(
            "raw_detection_values",
            subject_hashes={"data_hash": data.data_hash},
            kind="invariant",
            boundary="pre_postprocess",
            check=lambda: {
                "valid_candidates": sum(len(value["candidates"]) for value in raw.values())
            },
        )
        dump(scratch / "raw.json", raw)
        dump(scratch / "oof.json", pred)
        dump(scratch / "budget.json", budget)
        folds, pooled = oof_scores(data, pred)
        record = ExperimentRecord(
            competition_id="075",
            run_id=run_id,
            metric=METRIC,
            greater_is_better=True,
            data_version="official",
            data_hash=data.data_hash,
            split_version="v1",
            split_hash=registration()["split_sha256"],
            seed=75,
            hypothesis=recipe,
            changed_one_thing=recipe,
            model=str(settings["model"]),
            params={
                "evaluation_population": data.population,
                "recipe": recipe,
                "effective": dict(settings),
            },
            fold_scores=folds,
            oof_score=pooled,
            runtime_sec=time.perf_counter() - clock,
            peak_memory_mb=torch.cuda.max_memory_allocated() / 2**20,
            code_version=code_version(ROOT.parents[1]),
            inputs=inputs,
        )

        def write(path: Path) -> None:
            for name in (*CHECKPOINTS, *JSON_FILES):
                shutil.copyfile(scratch / name, path / name)

        publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=source,
            before_training=start,
            assess=assess_for(data),
            artifact_contract=artifact_contract(source),
        )
        print(json.dumps({"run": run_id, "pooled": pooled, "folds": folds}), flush=True)


def run_map(stage: str, suffix: str) -> dict[str, str]:
    return {key: key + suffix for key in (P4 if stage == "P4" else P6)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "select"))
    for name in ("annotations", "split", "archive", "weights"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--stage", choices=("P4", "P6"), default="P4")
    parser.add_argument("--recipe")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    data = Data.read(args.annotations, args.split, args.archive, args.weights)
    store = RunStore(ROOT)
    suffix = "-" + args.attempt if args.attempt else ""
    p4_winner = recipe4 = None
    output = ROOT / "outputs" / "selection"
    output.mkdir(exist_ok=True, parents=True)
    if args.stage == "P6":
        p4 = stage_plan("P4", run_map("P4", suffix))
        p4_receipt = output / f"p4{suffix}.json"
        winner = verify_selection(store, p4, p4_receipt, assess_for(data))
        p4_winner = winner.winner
        recipe4 = str(store.record(p4_winner).params["recipe"])
    ids = run_map(args.stage, suffix)
    plan = stage_plan(args.stage, ids, p4_recipe=recipe4)
    if args.action == "select":
        receipt = output / f"{args.stage.lower()}{suffix}.json"
        selected = select_runs(store, plan, assess_for(data))
        write_selection(receipt, selected)
        print(verify_selection(store, plan, receipt, assess_for(data)))
    else:
        if args.recipe not in ids:
            parser.error("choose a recipe from the registered stage")
        run_cv(data, ids[args.recipe], args.recipe, plan, args.workers, p4_run=p4_winner)


if __name__ == "__main__":
    main()
