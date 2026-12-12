"""Definitions frozen before #075 model training."""

from collections.abc import Mapping

from kumite.quality_gates import SelectionPlan

TOLERANCE = 0.001
BASE: Mapping[str, object] = {
    "model": "torchvision fasterrcnn_resnet50_fpn; COCO_V1 detector initialization",
    "seed": 75,
    "optimizer": "SGD",
    "learning_rate": 0.005,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "lr_schedule": "linear warmup 500 steps from 0.001 times base LR, cosine afterwards",
    "steps": 12000,
    "batch": 4,
    "resolution": 640,
    "resize": "fit square and zero-pad; inverse transform to original geometry",
    "augmentation": "horizontal flip p=0.5 only",
    "normalize": "linear representable DICOM range",
    "training_truth": "exact coordinate union",
    "scoring_truth": "reader complete linkage 0.5",
    "tta": "off",
    "nms": 0.5,
    "nms_order": "per class; before maximum detection cap",
    "score_threshold": 0.05,
    "topk_pre_nms_per_class": 1000,
    "max_detections": 100,
    "no_finding": "emit only if no finding survived; confidence 1 minus max uncapped pre-NMS finding score; empty max 0",
}

P4: Mapping[str, Mapping[str, object]] = {
    "E00": {},
    "E01": {"training_truth": "reader complete linkage 0.5"},
    "E02": {"normalize": "rescaled full-image 1st/99th percentile"},
    "E03": {"nms": 0.35},
}

P6: Mapping[str, Mapping[str, object]] = {
    "E04": {"resolution": 800},
    "E05": {"tta": "original plus horizontal flip; inverse flip; pooled class NMS"},
}


def recipes(stage: str, p4_recipe: str | None = None) -> dict[str, Mapping[str, object]]:
    if stage == "P4":
        return {key: {**BASE, **change} for key, change in P4.items()}
    if stage != "P6" or p4_recipe is None or p4_recipe not in P4:
        raise ValueError("P6 requires the recipe from the verified P4 receipt")
    reference = {**BASE, **P4[p4_recipe]}
    return {p4_recipe: reference, **{key: {**reference, **change} for key, change in P6.items()}}


def stage_plan(
    stage: str, run_ids: Mapping[str, str], *, p4_recipe: str | None = None
) -> SelectionPlan:
    definitions = recipes(stage, p4_recipe)
    if stage == "P6":
        definitions = {key: definitions[key] for key in P6}
    if set(run_ids) != set(definitions) or len(set(run_ids.values())) != len(definitions):
        raise ValueError("selection requires exactly one distinct run ID per registered recipe")
    return SelectionPlan(
        candidates=tuple(run_ids[key] for key in definitions),
        tolerance=TOLERANCE,
        configuration={"stage": stage, "recipes": definitions, "metric": "reader-linkage-proxy-v2"},
        score_basis="pooled",
    )
