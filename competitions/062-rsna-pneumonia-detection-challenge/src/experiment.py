"""患者グループ CV から最終提出までを Quality Gate v2 に接続する。"""

import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torchvision
from model import (
    BATCH,
    EPOCHS,
    LR,
    MAX_BOXES,
    WEIGHT_DECAY,
    create_model,
    detections,
    fit,
    postprocess,
    predict,
    validate_prediction_batch,
)
from prepare import CACHE_SIDE, COMP, SEED, SPLIT, versions

from kumite.crossfit import FoldOutput, cross_fit_splits, folds_to_splits, split_roles
from kumite.cv_run import Evaluation, Trial, publish_cv_run
from kumite.detection import match_counts
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, checked_bytes, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_export,
    reserve_cv,
    select_runs,
    verify_parent_execution,
    verify_selection,
    write_selection,
)
from kumite.runs import RunStore

OUTPUT = COMP / "outputs"
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
WEIGHT_SHA256 = "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"


@dataclass(frozen=True)
class Recipe:
    side: int = 512
    threshold: float = 0.25
    nms: float = 0.50
    flip: bool = False


P4 = {
    "E00": Recipe(),
    "E01": Recipe(threshold=0.40),
    "E02": Recipe(nms=0.35),
    "E03": Recipe(side=768),
}
DETAILS = {
    "E00": ("位置と陰性画像の誤検出を比較する基準", "512 px Faster R-CNN"),
    "E01": ("陽性の見逃し増加より陰性の誤検出が減る", "スコア閾値を0.40に上げる"),
    "E02": ("重複予測と近接病変の検出が減る", "NMS IoU を0.35に下げる"),
    "E03": ("高 IoU で小病変の位置精度が改善する", "長辺768 px"),
    "S00": ("固定された親 run の OOF を再現する", "親 run の再認証"),
    "S01": ("反転画像の候補で見逃しが減る", "左右反転 TTA を追加"),
}


@dataclass(frozen=True)
class Prepared:
    digest: str
    rows: list[dict]
    pixels: np.ndarray


def load_prepared(path: Path, archive: Path) -> Prepared:
    payload = (path / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    if manifest["source"] != versions() or manifest["split"] != SPLIT:
        raise ValueError("Prepared generator, split or runtime differs")
    if file_sha256(archive) != manifest["official"]:
        raise ValueError("Official archive fingerprint differs")
    rows = json.loads(checked_bytes(path / "rows.json", manifest["files"]["rows.json"]))
    pixel_path = path / "pixels.npy"
    if file_sha256(pixel_path) != manifest["files"]["pixels.npy"]:
        raise ValueError("Pixel cache fingerprint differs")
    pixels = np.load(pixel_path, mmap_mode="r", allow_pickle=False)
    if pixels.dtype != np.uint8 or pixels.shape != (len(rows), CACHE_SIDE, CACHE_SIDE):
        raise ValueError("Invalid pixel cache")
    return Prepared(hashlib.sha256(payload).hexdigest(), rows, pixels)


def image_scores(boxes: list, array: np.ndarray) -> np.ndarray | None:
    truth = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    p = detections(array).astype(np.float64)
    if not len(truth) and not len(p):
        return None
    matches = np.array(match_counts(truth, p[:, :4], p[:, 4], THRESHOLDS))
    return matches / (len(truth) + len(p) - matches)


def audit(rows: list[dict], ids: np.ndarray, values: np.ndarray) -> dict[str, dict[str, object]]:
    by_group: dict[str, list[np.ndarray | None]] = {"all": []}
    for i, array in zip(ids, values, strict=True):
        record = rows[int(i)]
        boxes = record["boxes"]
        pred = detections(array)
        if (pred[:, 2] > record["width"]).any() or (pred[:, 3] > record["height"]).any():
            raise ValueError("Prediction exceeds original image bounds")
        result = image_scores(boxes, array)
        by_group["all"].append(result)
        group = record["class"]
        if boxes:
            area = np.array(boxes)
            area_fraction = (
                (area[:, 2:] - area[:, :2]).prod(axis=1) / (record["width"] * record["height"])
            ).min()
            group = "positive_small" if area_fraction < 0.05 else "positive_large"
        by_group.setdefault(group, []).append(result)
    report: dict[str, dict[str, object]] = {}
    for name, group_values in by_group.items():
        scored = [v for v in group_values if v is not None]
        report[name] = {
            "rows": len(group_values),
            "scored": len(scored),
            "map": float(np.mean(scored)) if scored else None,
            "iou_scores": np.mean(scored, axis=0).tolist() if scored else None,
        }
    return report


def post_all(values: np.ndarray, recipe: Recipe) -> np.ndarray:
    return np.stack([postprocess(p, recipe.threshold, recipe.nms) for p in values])


def settings(recipe: Recipe, digest: str) -> dict[str, object]:
    return {
        **asdict(recipe),
        "pretrained": digest,
        "training": "frozen COCO backbone, SGD momentum 0.9",
        "epochs": EPOCHS,
        "batch": BATCH,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "final_fit": "all eligible train rows after isolated holdout",
    }


def source(data: Prepared, recipe: Recipe, digest: str, parent: str | None) -> SourceSpec:
    local = Path(__file__).parent.relative_to(REPO_ROOT).as_posix()
    shared = (
        "__init__",
        "checks",
        "crossfit",
        "cv_run",
        "detection",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
    )
    return SourceSpec(
        REPO_ROOT,
        (
            "uv.lock",
            *(f"src/kumite/{name}.py" for name in shared),
            *(f"{local}/{name}.py" for name in ("experiment", "model", "prepare")),
        ),
        {"parent": parent, "split": SPLIT},
        ("src", local),
        execution=ExecutionContract(data.digest, settings(recipe, digest)),
    )


def plan_for(
    stage: str, digest: str, parent: str | None
) -> tuple[SelectionPlan, dict[str, Recipe]]:
    if stage == "p4":
        recipes = P4
    else:
        if parent is None:
            raise ValueError("Missing P6 parent")
        recipes = {"S00": P4[parent], "S01": replace(P4[parent], flip=True)}
    config = {"parent": parent, "recipes": {r: settings(v, digest) for r, v in recipes.items()}}
    return SelectionPlan(tuple(recipes), 0.002, config), recipes


def model_dependencies(
    store: RunStore, run: str, model_run: str, data_hash: str, digest: str, folds: int
) -> dict[str, str]:
    if run not in ("E01", "E02", "S01"):
        return {}
    verify_parent_execution(
        store, model_run, ExecutionContract(data_hash, settings(P4[model_run], digest))
    )
    names = ("raw.npy",)
    if run == "S01":
        names += tuple(f"fold-{k}.pth" for k in range(folds))
    return store.input_hashes(model_run, *names)


def submission(path: Path, rows: list[dict], ids: np.ndarray, values: np.ndarray) -> None:
    validate_prediction_batch(values, len(ids))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patientId", "PredictionString"])
        for i, boxes in zip(ids, values, strict=True):
            predictions = []
            for x1, y1, x2, y2, score in detections(boxes):
                predictions.extend(f"{v:.8f}" for v in (score, x1, y1, x2 - x1, y2 - y1))
            writer.writerow([rows[int(i)]["id"], " ".join(predictions)])


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("cv", "select", "export"))
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--weights", type=Path, default=OUTPUT / "coco.pth")
    cli.add_argument("--stage", choices=("p4", "p6"), default="p4")
    cli.add_argument("--run")
    args = cli.parse_args()
    if args.action != "select" and not args.run:
        cli.error("--run is required")
    if args.action == "export" and (args.stage != "p6" or args.run != "F00"):
        cli.error("The isolated holdout is reserved for F00")
    digest = file_sha256(args.weights)
    if digest != WEIGHT_SHA256:
        raise ValueError("Unexpected official torchvision weight fingerprint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    data = load_prepared(OUTPUT / "prepared", args.archive)
    dev = np.array([i for i, row in enumerate(data.rows) if row["fold"] >= 0])
    splits = folds_to_splits(np.array([data.rows[i]["fold"] for i in dev]))
    shape = (len(dev), MAX_BOXES, 5)

    def score(ids: np.ndarray, values: np.ndarray) -> float:
        validate_prediction_batch(values, len(ids), dtype=np.float64)
        result = audit(data.rows, ids, values)
        value = result["all"]["map"]
        if not isinstance(value, float):
            raise ValueError("No scorable images")
        return value

    assess = dense_oof(dev, splits, score, expected_shape=shape, data_hash=data.digest)
    store = RunStore(COMP)
    parent = None
    receipt = OUTPUT / "selection.json"
    if args.stage == "p6":
        p4_plan, _ = plan_for("p4", digest, None)
        verified = verify_selection(store, p4_plan, receipt, assess)
        parent = (COMP / "p6-parent.txt").read_text(encoding="utf-8").strip()
        if parent != verified.winner:
            raise ValueError("P6 parent differs from P4 winner")
        verify_parent_execution(
            store, parent, ExecutionContract(data.digest, settings(P4[parent], digest))
        )
        receipt = OUTPUT / "selection-p6.json"
    plan, recipes = plan_for(args.stage, digest, parent)
    if args.action == "select":
        write_selection(receipt, select_runs(store, plan, assess))
        return
    if args.action == "cv":
        run = args.run
        recipe = recipes[run]
        declared = source(data, recipe, digest, parent)
        model_run = "E03" if recipe.side == 768 else "E00"
        dependencies = model_dependencies(store, run, model_run, data.digest, digest, len(splits))
        if parent:
            dependencies.update(store.input_hashes(parent, "oof.npy"))

        def artifact(dependency: str, name: str) -> bytes:
            return checked_bytes(
                store.artifact_path(dependency, name), dependencies[f"{dependency}/{name}"]
            )

        started = time.perf_counter()
        with reserve_cv(store, run, declared, dependencies, plan) as (reservation, evidence):
            checkpoints = (
                OUTPUT
                / "training"
                / hashlib.sha256((evidence.source + data.digest + run).encode()).hexdigest()
            )
            checkpoints.mkdir(parents=True, exist_ok=True)
            raw = np.zeros(shape, dtype=np.float32)
            fixed = None
            if run == "S00" and parent:
                fixed = np.load(BytesIO(artifact(parent, "oof.npy")), allow_pickle=False)
            elif run in ("E01", "E02", "S01"):
                raw = np.load(BytesIO(artifact(model_run, "raw.npy")), allow_pickle=False)
            if fixed is not None:
                validate_prediction_batch(fixed, len(dev), dtype=np.float64)
            else:
                validate_prediction_batch(raw, len(dev))
            fold_numbers = {int(valid[0]): k for k, (_, valid) in enumerate(splits)}

            def fold(train: np.ndarray, valid: np.ndarray) -> FoldOutput:
                k = fold_numbers[int(valid[0])]
                ids = dev[valid]
                if fixed is not None:
                    result = fixed[valid]
                elif run == "S01":
                    model = create_model(recipe.side).to(device)
                    model.load_state_dict(
                        torch.load(
                            BytesIO(artifact(model_run, f"fold-{k}.pth")),
                            map_location=device,
                            weights_only=True,
                        )
                    )
                    mirrored = predict(
                        model, data.pixels, data.rows, ids, recipe.side, device, flip=True
                    )
                    result = post_all(np.concatenate((raw[valid], mirrored), axis=1), recipe)
                else:
                    if run in ("E00", "E03"):
                        model = fit(
                            data.pixels,
                            data.rows,
                            dev[train],
                            recipe.side,
                            args.weights,
                            device,
                            checkpoint=checkpoints / f"resume-{k}.pth",
                            checkpoint_context=evidence.source,
                        )
                        torch.save(model.state_dict(), checkpoints / f"fold-{k}.pth")
                        raw[valid] = predict(
                            model, data.pixels, data.rows, ids, recipe.side, device
                        )
                    result = post_all(raw[valid], recipe)
                return FoldOutput(result, np.empty(0), audit(data.rows, ids, result))

            results = cross_fit_splits(len(dev), splits, fold)
            evaluation = Evaluation(
                "062",
                "image_map",
                True,
                score,
                data.digest,
                SPLIT,
                array_sha256(split_roles(len(dev), splits)),
                SEED,
            )

            def write_cv(path: Path) -> None:
                if run in ("E00", "E03"):
                    import shutil

                    np.save(path / "raw.npy", raw)
                    for k in range(3):
                        shutil.copyfile(checkpoints / f"fold-{k}.pth", path / f"fold-{k}.pth")

            publish_cv_run(
                store,
                reservation,
                evaluation,
                Trial(
                    *DETAILS[run],
                    "Faster R-CNN MobileNetV3",
                    "official Stage 2",
                    params=settings(recipe, digest),
                    inputs=dependencies,
                ),
                dev,
                splits,
                results,
                time.perf_counter() - started,
                write_cv,
                save_query=False,
                gate=(declared, evidence, shape),
            )
        return

    chosen = verify_selection(store, plan, receipt, assess)
    recipe = recipes[chosen.winner]
    declared = source(data, recipe, digest, parent)
    holdout = np.array([i for i, row in enumerate(data.rows) if row["fold"] == -1])
    all_train = np.sort(np.concatenate((dev, holdout)))
    test = np.array([i for i, row in enumerate(data.rows) if row["partition"] == "test"])
    selection_digest = file_sha256(receipt)

    def infer(model, ids: np.ndarray) -> np.ndarray:
        raw = predict(model, data.pixels, data.rows, ids, recipe.side, device)
        if recipe.flip:
            mirrored = predict(model, data.pixels, data.rows, ids, recipe.side, device, flip=True)
            raw = np.concatenate((raw, mirrored), axis=1)
        return post_all(raw, recipe)

    def holdout_evidence(values: np.ndarray) -> dict[str, object]:
        validate_prediction_batch(values, len(holdout))
        return {
            "rows_sha256": array_sha256(holdout),
            "selection": selection_digest,
            "audit": audit(data.rows, holdout, values),
        }

    def write(path: Path, _winner: object) -> None:
        for role, training in (("holdout", dev), ("final", all_train)):
            checkpoint_dir = (
                OUTPUT
                / "training"
                / hashlib.sha256(
                    (declared.snapshot() + selection_digest + role).encode()
                ).hexdigest()
            )
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model = fit(
                data.pixels,
                data.rows,
                training,
                recipe.side,
                args.weights,
                device,
                checkpoint=checkpoint_dir / "resume.pth",
                checkpoint_context=declared.snapshot(),
            )
            if role == "holdout":
                values = infer(model, holdout)
                np.save(path / "holdout.npy", values)
                (path / "holdout.json").write_text(
                    json.dumps(holdout_evidence(values)), encoding="utf-8"
                )
            else:
                torch.save(model.state_dict(), path / "model.pth")
                submission(path / "submission.csv", data.rows, test, infer(model, test))

    def validate(path: Path) -> None:
        saved = np.load(path / "holdout.npy", allow_pickle=False)
        if file_sha256(receipt) != selection_digest or json.loads(
            (path / "holdout.json").read_bytes()
        ) != holdout_evidence(saved):
            raise ValueError("Holdout replay differs")
        model = create_model(recipe.side).to(device)
        model.load_state_dict(
            torch.load(path / "model.pth", map_location=device, weights_only=True)
        )
        import tempfile

        with tempfile.TemporaryDirectory(dir=path) as folder:
            replay = Path(folder) / "submission.csv"
            submission(replay, data.rows, test, infer(model, test))
            if file_sha256(replay) != file_sha256(path / "submission.csv"):
                raise ValueError("Saved model submission differs")

    publish_export(
        store,
        args.run,
        plan=plan,
        receipt=receipt,
        assess=assess,
        source=declared,
        write=write,
        validate_outputs=validate,
        required_outputs=("holdout.npy", "holdout.json", "model.pth", "submission.csv"),
    )


if __name__ == "__main__":
    main()
