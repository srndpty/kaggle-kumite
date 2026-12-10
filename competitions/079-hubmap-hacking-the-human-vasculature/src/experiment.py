"""#079 の入力監査、CV、再採点とモデル選定。"""

import argparse
import hashlib
import json
import tomllib
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
from metric import Detection, Match, average_precision, decode_bitmap, encode_bitmap, rank_matches
from tiles import SIZE, VALID_SLIDES, Tile, audit_tile_images, rasterize, read_tiles, split_tiles
from vessel_model import (
    RECIPES,
    SEED,
    STEPS,
    WEIGHTS_NAME,
    InferenceCounts,
    Recipe,
    make_model,
    predict,
    train,
)

from kumite.contracts import ArtifactContract, JsonSchema
from kumite.experiments import ExperimentRecord
from kumite.provenance import code_version, file_sha256
from kumite.quality_gates import (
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

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = ROOT / "data"
WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_NAME
WEIGHTS_SHA = "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0"
METRIC = "Open Images AP@0.60"
SPLIT = "dataset1-leave-one-wsi-out-v1"
OOF = "oof.json"
HYPOTHESES = {
    "E00": "Dataset 1 の Mask R-CNN を基準とする",
    "E01": "512 px で細い血管の見逃しが減る",
    "E02": "学習側 Dataset 2 の追加で AP が上がる",
    "E03": "水平反転でスライド間の AP の差が縮まる",
    "S00": "P4 勝者を同じ設定で再学習する",
    "S01": "直角回転を追加するとスライドをまたぐ AP が改善する",
}


def plan_file(phase: str) -> Path:
    return ROOT / ("selection-p6.toml" if phase == "p6" else "selection.toml")


def receipt_file(phase: str) -> Path:
    return ROOT / "outputs" / ("selection-p6.json" if phase == "p6" else "selection.json")


def recipe_config(recipe_name: str, phase: str) -> Recipe:
    if phase == "p4":
        return RECIPES[recipe_name]
    plan = tomllib.loads(plan_file(phase).read_text(encoding="utf-8"))
    p4_receipt = json.loads(receipt_file("p4").read_text(encoding="utf-8"))
    if plan["p4_winner"] != p4_receipt["winner"] or recipe_name not in ("S00", "S01"):
        raise ValueError("P6 の比較元が P4 の選定記録と一致しません")
    baseline = RECIPES[plan["p4_winner"].split("-")[0]]
    return replace(baseline, quarter_turn=recipe_name == "S01")


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verified_p4_parent(
    store: RunStore, tiles: list[Tile], data_hash: str, split_hash: str
) -> tuple[str, str]:
    receipt = receipt_file("p4")
    digest = file_sha256(receipt)
    winner = verify_selection(
        store, selection_plan("p4"), receipt, assessor(tiles, data_hash, split_hash)
    ).winner
    configured = tomllib.loads(plan_file("p6").read_text(encoding="utf-8"))["p4_winner"]
    if configured != winner or file_sha256(receipt) != digest:
        raise ValueError("P4 の選定記録が P6 計画と一致しません")
    return winner, digest


def audit_input() -> tuple[list[Tile], str, str]:
    tiles = read_tiles(DATA)
    origins: dict[str, Tile] = {}
    hashes = {}
    for tile in tiles:
        digest = file_sha256(DATA / "train" / f"{tile.id}.tif")
        if digest in origins and origins[digest].slide != tile.slide:
            raise ValueError(f"スライドをまたぐ同一 TIFF: {tile.id}, {origins[digest].id}")
        origins[digest] = tile
        hashes[tile.id] = digest
    data_hash = fingerprint(
        {
            "tiles": hashes,
            "metadata": file_sha256(DATA / "tile_meta.csv"),
            "polygons": file_sha256(DATA / "polygons.jsonl"),
        }
    )
    split_hash = fingerprint([(tile.id, tile.slide, tile.dataset) for tile in tiles])
    return tiles, data_hash, split_hash


def source_spec(
    recipe: Recipe, data_hash: str, split_hash: str, *, phase: str = "p4"
) -> SourceSpec:
    relative = ROOT.relative_to(REPO).as_posix()
    files = ["uv.lock", f"{relative}/quality-gates.toml", f"{relative}/{plan_file(phase).name}"]
    files.extend(
        f"{relative}/src/{module}.py"
        for module in ("tiles", "metric", "vessel_model", "experiment")
    )
    files.extend(path.relative_to(REPO).as_posix() for path in (REPO / "src/kumite").glob("*.py"))
    settings = {
        "recipe": asdict(recipe),
        "seed": SEED,
        "steps": STEPS,
        "weights_sha256": WEIGHTS_SHA,
        "split_sha256": split_hash,
    }
    return SourceSpec(
        REPO,
        tuple(sorted(files)),
        settings,
        import_roots=("src", f"{relative}/src"),
        execution=ExecutionContract(data_hash, settings),
    )


def selection_plan(phase: str = "p4") -> SelectionPlan:
    plan = tomllib.loads(plan_file(phase).read_text(encoding="utf-8"))
    configuration = {"metric": METRIC, "split": SPLIT, "seed": SEED, "steps": STEPS}
    if phase == "p6":
        configuration["p4_winner"] = plan["p4_winner"]
    return SelectionPlan(
        tuple(plan["candidates"]),
        float(plan["tolerance"]),
        configuration=configuration,
    )


def p6_source(source: SourceSpec, parent: str, receipt_sha: str, data_hash: str) -> SourceSpec:
    assert source.execution is not None
    return replace(
        source,
        execution=ExecutionContract(
            data_hash,
            {
                **source.execution.training,
                "p4_receipt_sha256": receipt_sha,
                "p4_parent": parent,
                "p4_recipe": asdict(RECIPES[parent.split("-")[0]]),
            },
        ),
    )


def read_oof(path: Path, tiles: list[Tile]) -> dict[str, list[Detection]]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, list) or len(saved) != len(tiles):
        raise ValueError("OOF のタイル数が一致しません")
    predictions = {}
    for tile, item in zip(tiles, saved, strict=True):
        if (item["id"], item["slide"]) != (tile.id, tile.slide):
            raise ValueError(f"OOF の ID またはスライドが一致しません: {tile.id}")
        predictions[tile.id] = [
            Detection(score, decode_bitmap(bitmap, (SIZE, SIZE))) for score, bitmap in item["masks"]
        ]
    return predictions


def score_oof(
    tiles: list[Tile],
    predictions: dict[str, list[Detection]],
) -> tuple[list[float], float]:
    if predictions.keys() != {tile.id for tile in tiles}:
        raise ValueError("OOF のタイル集合が一致しません")
    all_matches: list[Match] = []
    positives = 0
    fold_scores = []
    for slide in VALID_SLIDES:
        truth = {tile.id: rasterize(tile) for tile in tiles if tile.slide == slide}
        matches = rank_matches(truth, {tile_id: predictions[tile_id] for tile_id in truth})
        count = sum(map(len, truth.values()))
        fold_scores.append(average_precision(matches, count))
        all_matches.extend(matches)
        positives += count
    return fold_scores, average_precision(all_matches, positives)


def assessor(
    tiles: list[Tile],
    data_hash: str,
    split_hash: str,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    valid = [tile for tile in tiles if tile.dataset == 1]

    def assess(
        artifact: Callable[[str], Path],
        record: ExperimentRecord,
    ) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash) != (data_hash, split_hash):
            raise ValueError("正本の入力または分割が実験記録と一致しません")
        return score_oof(valid, read_oof(artifact(OOF), valid))

    return assess


def run(recipe_name: str, attempt: str, phase: str) -> Path:
    begun = perf_counter()
    recipe = recipe_config(recipe_name, phase)
    run_id = recipe_name if not attempt else f"{recipe_name}-{attempt}"
    tiles, data_hash, split_hash = audit_input()
    valid = [tile for tile in tiles if tile.dataset == 1]
    source = source_spec(recipe, data_hash, split_hash, phase=phase)
    store = RunStore(ROOT)
    plan = selection_plan(phase)
    if run_id not in plan.candidates:
        raise ValueError(f"事前の選定計画にない run ID: {run_id}")
    inputs = {}
    parents = {}
    if phase == "p6":
        parent, receipt_sha = verified_p4_parent(store, tiles, data_hash, split_hash)
        parent_recipe = RECIPES[parent.split("-")[0]]
        inputs = store.input_hashes(parent, "cv_evidence.json")
        parents[parent] = source_spec(parent_recipe, data_hash, split_hash).execution
        source = p6_source(source, parent, receipt_sha, data_hash)
    with reserve_cv(
        store,
        run_id,
        source,
        inputs,
        plan,
        dependency_contracts={key: value for key, value in parents.items() if value is not None},
    ) as (reservation, start):
        recorder = start.recorder
        assert recorder is not None
        recorder.run(
            "tile_image_uniqueness",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash},
            check=lambda: audit_tile_images(DATA, tiles),
        )
        if file_sha256(WEIGHTS) != WEIGHTS_SHA:
            raise ValueError("COCO 初期重みの SHA-256 が不一致です")
        recorder.register_asset_hashes({"torchvision_coco": WEIGHTS_SHA})
        splits = [
            split_tiles(tiles, slide, include_dataset2=recipe.include_dataset2)
            for slide in VALID_SLIDES
        ]
        recorder.run(
            "split_wsi_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash, "split_sha256": split_hash},
            check=lambda: {
                "partitions": [
                    {"train": len(training), "valid": len(validation)}
                    for training, validation in splits
                ]
            },
        )
        predictions = {}
        counts = InferenceCounts()
        for slide, (training, validation) in zip(VALID_SLIDES, splits, strict=True):
            torch.manual_seed(SEED)
            print(
                f"{run_id} / WSI {slide}: train {len(training)}, validation {len(validation)}",
                flush=True,
            )
            model = make_model(recipe, pretrained=WEIGHTS)
            train(model, DATA, training, recipe, steps=STEPS)
            fold_predictions = {
                tile.id: predict(model, DATA / "train" / f"{tile.id}.tif", counts)
                for tile in validation
            }
            predictions.update(fold_predictions)
            del model
        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"weights_sha256": WEIGHTS_SHA, "split_sha256": split_hash},
            check=lambda: {"strict_loads": len(splits)},
        )
        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"split_sha256": split_hash, "data_hash": data_hash},
            check=lambda: asdict(counts),
        )
        fold_scores, overall = score_oof(valid, predictions)
        record = ExperimentRecord(
            competition_id="079",
            run_id=run_id,
            metric=METRIC,
            greater_is_better=True,
            data_version="official-v1",
            data_hash=data_hash,
            split_version=SPLIT,
            split_hash=split_hash,
            seed=SEED,
            hypothesis=HYPOTHESES[recipe_name],
            changed_one_thing=HYPOTHESES[recipe_name],
            model="Mask R-CNN ResNet-50 FPN",
            params=dict(source.settings),
            inputs=inputs,
            fold_scores=fold_scores,
            oof_score=overall,
            runtime_sec=perf_counter() - begun,
            code_version=code_version(REPO),
        )

        def write(path: Path) -> None:
            rows = [
                {
                    "id": tile.id,
                    "slide": tile.slide,
                    "masks": [
                        (entry.confidence, encode_bitmap(entry.mask))
                        for entry in predictions[tile.id]
                    ],
                }
                for tile in valid
            ]
            (path / OOF).write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")

        return publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=source,
            before_training=start,
            assess=assessor(tiles, data_hash, split_hash),
            artifact_contract=ArtifactContract(
                rules={
                    OOF: JsonSchema(root_type="array", min_items=len(valid), max_items=len(valid)),
                }
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "cv", "select"))
    parser.add_argument("--recipe", choices=tuple(HYPOTHESES), default="E00")
    parser.add_argument("--attempt", default="")
    parser.add_argument("--phase", choices=("p4", "p6"), default="p4")
    args = parser.parse_args()
    if args.command == "cv":
        print(run(args.recipe, args.attempt, args.phase))
        return
    tiles, data_hash, split_hash = audit_input()
    if args.command == "audit":
        print(json.dumps(audit_tile_images(DATA, tiles)))
        for slide in VALID_SLIDES:
            train_rows, valid_rows = split_tiles(tiles, slide, include_dataset2=True)
            print(slide, len(train_rows), len(valid_rows))
        print(data_hash, split_hash)
        return
    receipt = select_runs(
        RunStore(ROOT), selection_plan(args.phase), assessor(tiles, data_hash, split_hash)
    )
    write_selection(receipt_file(args.phase), receipt)


if __name__ == "__main__":
    main()
