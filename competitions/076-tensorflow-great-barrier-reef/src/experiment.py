"""Quality Gate v3 を通す CV とモデル選定。"""

import argparse
import json
import re
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from audit import COMP, Annotation, checked_split, read_annotations
from evaluation import Detection, PreviousFrame, detection_counts, f2_score
from reef_model import (
    RECIPES,
    SEED,
    STEPS,
    WEIGHT_NAME,
    WEIGHT_SHA,
    Recipe,
    fit,
    model_state_sha256,
    predict,
    read_image,
    runtime_environment,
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
    verify_selection,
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


def load_design(
    archive_hash: str | None = None,
) -> tuple[list[Annotation], int, list[tuple[list[str], list[str]]]]:
    annotations = read_annotations(ANNOTATIONS)
    holdout, folds = checked_split(
        annotations,
        SPLITS,
        OUT / "pixels.json",
        (COMP / "pixel-audit.sha256").read_text().strip(),
        archive_hash if archive_hash is not None else file_sha256(ARCHIVE),
        file_sha256(ANNOTATIONS),
    )
    return annotations, holdout, folds


def reproduction_dir(reproduction: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", reproduction):
        raise ValueError("Invalid reproduction ID")
    return OUT / "reproductions" / reproduction


def plan_path(phase: str, reproduction: str | None) -> Path:
    if reproduction is None:
        return COMP / f"selection-{phase}.toml"
    return COMP / "reproductions" / reproduction_dir(reproduction).name / f"plan-{phase}.json"


def receipt_path(phase: str, reproduction: str | None) -> Path:
    directory = OUT if reproduction is None else reproduction_dir(reproduction)
    return directory / f"selection-{phase}.json"


def register_reproduction(
    phase: str,
    reproduction: str,
    store: RunStore,
    assess: Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]] | None,
) -> Path:
    path = plan_path(phase, reproduction)
    if path.exists():
        raise FileExistsError(f"Reproduction plan already exists: {path}")
    raw: dict[str, object] = {"reproduction": reproduction, "tolerance": 0.0}
    recipes = list(RECIPES)
    if phase == "p6":
        if assess is None:
            raise ValueError("P6 registration requires the P4 OOF assessor")
        parent = receipt_path("p4", reproduction)
        parent_hash = file_sha256(parent)
        selected = verify_selection(store, load_plan("p4", reproduction), parent, assess)
        if file_sha256(parent) != parent_hash:
            raise ValueError("P4 selection receipt changed during verification")
        raw.update(p4_winner=selected.winner, p4_selection_sha256=parent_hash)
        recipes = list(dict.fromkeys(("E00", selected.winner.split("-")[0], "E04")))
    candidates = [f"{recipe}-{reproduction}-{phase}" for recipe in recipes]
    for candidate in candidates:
        store.ensure_new(candidate)
    raw["candidates"] = candidates
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(raw, indent=2) + "\n")
    return path


def load_plan(phase: str, reproduction: str | None = None) -> SelectionPlan:
    path = plan_path(phase, reproduction)
    raw = (
        tomllib.loads(path.read_text(encoding="utf-8"))
        if reproduction is None
        else json.loads(path.read_bytes())
    )
    if reproduction is not None:
        recipes = (
            list(RECIPES)
            if phase == "p4"
            else list(dict.fromkeys(("E00", raw["p4_winner"].split("-")[0], "E04")))
        )
        if (
            raw["reproduction"] != reproduction
            or raw["candidates"] != [f"{recipe}-{reproduction}-{phase}" for recipe in recipes]
            or raw["tolerance"] != 0.0
        ):
            raise ValueError("Candidates do not match the registered reproduction")
    if phase == "p6":
        parent = receipt_path("p4", reproduction)
        if (
            file_sha256(parent) != raw["p4_selection_sha256"]
            or json.loads(parent.read_bytes())["winner"] != raw["p4_winner"]
        ):
            raise ValueError("P4 selection receipt differs from the P6 plan")
    return SelectionPlan(
        tuple(raw["candidates"]),
        float(raw["tolerance"]),
        configuration={"metric": METRIC, "seed": SEED, "steps": STEPS, **raw},
    )


def recipe_for(name: str) -> Recipe:
    if name == "E04":
        return Recipe(flip=True)
    return RECIPES[name]


def source_spec(
    recipe: Recipe, phase: str, data_hash: str, split_hash: str, reproduction: str | None = None
) -> SourceSpec:
    relative = COMP.relative_to(REPO).as_posix()
    files = [
        "uv.lock",
        f"{relative}/quality-gates.toml",
        f"{relative}/pixel-audit.sha256",
        plan_path(phase, reproduction).relative_to(REPO).as_posix(),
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


def run_cv(phase: str, recipe_name: str, attempt: str, reproduction: str | None = None) -> Path:
    began = perf_counter()
    recipe = recipe_for(recipe_name)
    if reproduction is not None:
        registered_attempt = f"{reproduction}-{phase}"
        if attempt and attempt != registered_attempt:
            raise ValueError("Attempt differs from the registered reproduction")
        attempt = registered_attempt
    run_id = f"{recipe_name}-{attempt}" if attempt else recipe_name
    plan = load_plan(phase, reproduction)
    if run_id not in plan.candidates:
        raise ValueError(f"Run {run_id} is not in the predeclared selection plan")
    archive_hash = file_sha256(ARCHIVE)
    annotations, holdout, folds = load_design(archive_hash)
    by_id = {row.image_id: row for row in annotations}
    validations = [validation for _, validation in folds]
    split_hash = file_sha256(SPLITS)
    annotation_hash = file_sha256(ANNOTATIONS)

    data_hash = sha256(f"{archive_hash}:{annotation_hash}".encode("ascii")).hexdigest()
    assess = make_assessor(by_id, validations, data_hash, split_hash)
    contract = oof_contract(validations)
    source = source_spec(recipe, phase, data_hash, split_hash, reproduction)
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
        environment = runtime_environment()
        fold_states = []
        with ZipFile(ARCHIVE) as archive:
            for train_ids, valid_ids in folds:
                print(
                    f"{run_id}: training {len(train_ids)}, validating {len(valid_ids)}", flush=True
                )
                model = fit(archive, [by_id[key] for key in train_ids], recipe, DATA / WEIGHT_NAME)
                fold_states.append(model_state_sha256(model))
                validation = [by_id[key] for key in valid_ids]
                group = infer(model, archive, validation, recipe)
                predictions.extend(group)
                fold_scores.append(score(validation, group))
                del model
        checks: tuple[tuple[str, Boundary, dict[str, int]], ...] = (
            ("model_load", "model_load", {"strict_loads": len(folds)}),
            (
                "pre_postprocess",
                "pre_postprocess",
                {"frames_roi_and_rpn_checked": len(predictions)},
            ),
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
            params={
                **source.settings,
                "runtime_environment": environment,
                "fold_state_sha256": fold_states,
            },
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
    parser.add_argument("action", choices=("register", "cv", "select", "verify"))
    parser.add_argument("--phase", choices=("p4", "p6"), default="p4")
    parser.add_argument("--recipe", default="E00")
    parser.add_argument("--attempt", default="")
    parser.add_argument("--reproduction")
    args = parser.parse_args()
    store = RunStore(COMP)
    if args.action == "register":
        if args.reproduction is None:
            parser.error("register requires --reproduction")
        if args.phase == "p4":
            print(register_reproduction("p4", args.reproduction, store, None))
            return
    if args.action == "cv":
        print(run_cv(args.phase, args.recipe, args.attempt, args.reproduction))
        return
    archive_hash = file_sha256(ARCHIVE)
    annotations, _, folds = load_design(archive_hash)
    validations = [ids for _, ids in folds]
    data_hash = sha256(f"{archive_hash}:{file_sha256(ANNOTATIONS)}".encode("ascii")).hexdigest()
    assess = make_assessor(
        {row.image_id: row for row in annotations}, validations, data_hash, file_sha256(SPLITS)
    )
    if args.action == "register":
        assert args.reproduction is not None
        print(register_reproduction("p6", args.reproduction, store, assess))
        return
    plan = load_plan(args.phase, args.reproduction)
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
    receipt = receipt_path(args.phase, args.reproduction)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_selection(receipt, select_runs(store, plan, assess))


if __name__ == "__main__":
    main()
