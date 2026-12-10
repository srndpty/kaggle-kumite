"""Quality Gate v3 を通す CV とモデル選定。"""

import argparse
import json
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from audit import COMP, Annotation, read_annotations
from evaluation import Detection, PreviousFrame, detection_counts, f2_score
from reef_model import (
    RECIPES,
    SEED,
    STEPS,
    WEIGHT_NAME,
    WEIGHT_SHA,
    Recipe,
    fit,
    predict,
    read_image,
)
from torchvision.models.detection import FasterRCNN

from kumite.contracts import ArtifactContract, Boundary, JsonSchema
from kumite.experiments import ExperimentRecord
from kumite.provenance import code_version, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    verify_cv_run,
    write_selection,
)
from kumite.runs import RunStore

REPO = COMP.parents[1]
DATA = COMP / "data"
OUT = COMP / "outputs"
ARCHIVE = DATA / "tensorflow-great-barrier-reef.zip"
ANNOTATIONS = DATA / "train.csv"
SPLITS = OUT / "splits.json"
OOF = "oof.json"
METRIC = "great_barrier_reef_f2"
SIZE = (1280, 720)


def load_design() -> tuple[list[Annotation], int, list[tuple[list[str], list[str]]]]:
    annotations = read_annotations(ANNOTATIONS)
    by_id = {row.image_id: row for row in annotations}
    raw = json.loads(SPLITS.read_text(encoding="utf-8"))
    holdout = raw["holdout_video"]
    counts: dict[int, int] = {}
    for row in annotations:
        counts[row.frame.video] = counts.get(row.frame.video, 0) + 1
    expected = min(
        {row.frame.video for row in annotations if row.boxes},
        key=lambda video: (counts[video], video),
    )
    if holdout != expected or raw["version"] != "video-v1":
        raise ValueError("Unexpected holdout or split version")
    development = set(counts) - {holdout}
    if [fold["validation_video"] for fold in raw["folds"]] != sorted(development):
        raise ValueError("Each development video must be validated exactly once")
    folds = []
    for fold in raw["folds"]:
        training, validation = fold["train"], fold["validation"]
        for ids, expected_videos in (
            (training, development - {fold["validation_video"]}),
            (validation, {fold["validation_video"]}),
        ):
            if (
                not ids
                or len(ids) != len(set(ids))
                or {by_id[image_id].frame.video for image_id in ids} != expected_videos
            ):
                raise ValueError("Invalid video-level split")
        if set(training) & set(validation):
            raise ValueError("Training and validation intersect")
        folds.append((training, validation))
    return annotations, holdout, folds


def load_plan(phase: str) -> SelectionPlan:
    raw = tomllib.loads((COMP / f"selection-{phase}.toml").read_text(encoding="utf-8"))
    return SelectionPlan(
        tuple(raw["candidates"]),
        float(raw["tolerance"]),
        configuration={"metric": METRIC, "seed": SEED, "steps": STEPS, **raw},
    )


def recipe_for(name: str) -> Recipe:
    if name == "E04":
        return Recipe(flip=True)
    return RECIPES[name]


def source_spec(recipe: Recipe, phase: str, data_hash: str, split_hash: str) -> SourceSpec:
    relative = COMP.relative_to(REPO).as_posix()
    files = [
        "uv.lock",
        f"{relative}/quality-gates.toml",
        f"{relative}/selection-{phase}.toml",
        *(
            f"{relative}/src/{name}.py"
            for name in ("audit", "evaluation", "experiment", "reef_model")
        ),
        *(file.relative_to(REPO).as_posix() for file in (REPO / "src/kumite").rglob("*.py")),
    ]
    settings = {
        "recipe": asdict(recipe),
        "seed": SEED,
        "steps": STEPS,
        "split_sha256": split_hash,
        "weights_sha256": WEIGHT_SHA,
    }
    return SourceSpec(
        REPO,
        tuple(sorted(files)),
        settings,
        import_roots=("src", f"{relative}/src"),
        execution=ExecutionContract(data_hash, settings),
    )


def read_predictions(path: Path) -> list[tuple[str, list[Detection]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        (image_id, [Detection((x, y, w, h), confidence) for x, y, w, h, confidence in boxes])
        for image_id, boxes in raw
    ]


def save_predictions(path: Path, predictions: Sequence[tuple[str, Sequence[Detection]]]) -> None:
    raw = [
        (image_id, [[*item.box, item.confidence] for item in items])
        for image_id, items in predictions
    ]
    path.write_text(json.dumps(raw, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def infer(
    model: FasterRCNN,
    archive: ZipFile,
    rows: Sequence[Annotation],
    recipe: Recipe,
) -> list[tuple[str, tuple[Detection, ...]]]:
    carry = PreviousFrame()
    result = []
    for row in sorted(rows, key=lambda item: item.frame):
        image = read_image(archive, row)
        if tuple(reversed(image.shape[-2:])) != SIZE:
            raise ValueError(f"Unexpected image dimensions for {row.image_id}")
        observed = predict(model, image, recipe.threshold)
        detections = carry.update(row.frame, observed) if recipe.carries else observed
        result.append((row.image_id, detections))
    return result


def score(
    annotations: Sequence[Annotation],
    predictions: Sequence[tuple[str, Sequence[Detection]]],
) -> float:
    truth = {row.image_id: row.boxes for row in annotations}
    return f2_score(detection_counts(truth, predictions, dict.fromkeys(truth, SIZE)))


def make_assessor(
    by_id: dict[str, Annotation],
    validations: Sequence[list[str]],
    data_hash: str,
    split_hash: str,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    expected = [image_id for group in validations for image_id in group]

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash) != (data_hash, split_hash):
            raise ValueError("Data or split hash differs from the CV contract")
        predictions = read_predictions(artifact(OOF))
        if [image_id for image_id, _ in predictions] != expected:
            raise ValueError("OOF IDs or order differ from the fixed split")
        by_prediction = dict(predictions)
        scores = [
            score([by_id[key] for key in group], [(key, by_prediction[key]) for key in group])
            for group in validations
        ]
        return scores, score([by_id[key] for key in expected], predictions)

    return assess


def run_cv(phase: str, recipe_name: str, attempt: str) -> Path:
    began = perf_counter()
    recipe = recipe_for(recipe_name)
    run_id = f"{recipe_name}-{attempt}" if attempt else recipe_name
    plan = load_plan(phase)
    if run_id not in plan.candidates:
        raise ValueError(f"Run {run_id} is not in the predeclared selection plan")
    annotations, holdout, folds = load_design()
    by_id = {row.image_id: row for row in annotations}
    validations = [validation for _, validation in folds]
    split_hash = file_sha256(SPLITS)
    archive_hash = file_sha256(ARCHIVE)
    annotation_hash = file_sha256(ANNOTATIONS)

    data_hash = sha256(f"{archive_hash}:{annotation_hash}".encode("ascii")).hexdigest()
    assess = make_assessor(by_id, validations, data_hash, split_hash)
    contract = oof_contract(validations)
    source = source_spec(recipe, phase, data_hash, split_hash)
    store = RunStore(COMP)
    with reserve_cv(store, run_id, source, {}, plan) as (reservation, start):
        recorder = start.recorder
        assert recorder is not None
        recorder.run(
            "video_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"split_sha256": split_hash, "data_hash": data_hash},
            check=lambda: {"holdout": holdout, "folds": [len(group) for group in validations]},
        )
        recorder.register_asset_hashes(
            {"torchvision_coco": WEIGHT_SHA, "official_archive": archive_hash}
        )
        recorder.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"official_archive": archive_hash, "annotation_csv": annotation_hash},
            check=lambda: {
                "official_archive": "local_observed",
                "torchvision_coco": "upstream_pinned",
            },
        )
        predictions: list[tuple[str, tuple[Detection, ...]]] = []
        fold_scores = []
        with ZipFile(ARCHIVE) as archive:
            for train_ids, valid_ids in folds:
                print(
                    f"{run_id}: training {len(train_ids)}, validating {len(valid_ids)}", flush=True
                )
                model = fit(archive, [by_id[key] for key in train_ids], recipe, DATA / WEIGHT_NAME)
                validation = [by_id[key] for key in valid_ids]
                group = infer(model, archive, validation, recipe)
                predictions.extend(group)
                fold_scores.append(score(validation, group))
                del model
        checks: tuple[tuple[str, Boundary, dict[str, int]], ...] = (
            ("model_load", "model_load", {"strict_loads": len(folds)}),
            ("pre_postprocess", "pre_postprocess", {"frames": len(predictions)}),
        )
        for name, boundary, details in checks:
            recorder.run(
                name,
                kind="invariant",
                boundary=boundary,
                subject_hashes={"data_hash": data_hash, "torchvision_coco": WEIGHT_SHA},
                check=lambda details=details: details,
            )
        if file_sha256(ARCHIVE) != archive_hash or file_sha256(ANNOTATIONS) != annotation_hash:
            raise ValueError("Source data changed during training")
        overall = score([by_id[key] for group in validations for key in group], predictions)
        record = ExperimentRecord(
            competition_id="076",
            run_id=run_id,
            metric=METRIC,
            greater_is_better=True,
            data_version="official-v1",
            data_hash=data_hash,
            split_version="video-v1",
            split_hash=split_hash,
            seed=SEED,
            hypothesis=recipe_name,
            changed_one_thing=recipe_name,
            model="Faster R-CNN ResNet-50 FPN",
            params=dict(source.settings),
            inputs={},
            fold_scores=fold_scores,
            oof_score=overall,
            runtime_sec=perf_counter() - began,
            code_version=code_version(REPO),
        )
        return publish_gated_cv(
            store,
            reservation,
            record,
            lambda path: save_predictions(path / OOF, predictions),
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=contract,
        )


def oof_contract(validations: Sequence[list[str]]) -> ArtifactContract:
    expected = sum(map(len, validations))
    return ArtifactContract(
        rules={OOF: JsonSchema(root_type="array", min_items=expected, max_items=expected)},
        roles={OOF: "oof"},
    )


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select", "verify"))
    parser.add_argument("--phase", choices=("p4", "p6"), default="p4")
    parser.add_argument("--recipe", default="E00")
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    if args.action == "cv":
        print(run_cv(args.phase, args.recipe, args.attempt))
        return
    annotations, _, folds = load_design()
    plan = load_plan(args.phase)
    validations = [ids for _, ids in folds]
    data_hash = sha256(
        f"{file_sha256(ARCHIVE)}:{file_sha256(ANNOTATIONS)}".encode("ascii")
    ).hexdigest()
    assess = make_assessor(
        {row.image_id: row for row in annotations}, validations, data_hash, file_sha256(SPLITS)
    )
    store = RunStore(COMP)
    if args.action == "verify":
        for run_id in plan.candidates:
            verify_cv_run(
                store,
                run_id,
                assess,
                artifact_contract=oof_contract(validations),
                require_level="semantic_reverified",
            )
        return
    write_selection(OUT / f"selection-{args.phase}.json", select_runs(store, plan, assess))


if __name__ == "__main__":
    main()
