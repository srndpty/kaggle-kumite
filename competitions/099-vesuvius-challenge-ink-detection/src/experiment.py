"""固定分割で学習し、保存予測を再採点して公開する。"""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from fragments import CV_FOLDS, MANIFEST, SPLIT_VERSION, VerifiedFragment, cv_sources
from ink import SEED, THRESHOLD
from ink_model import (
    BATCH,
    LR,
    RECIPES,
    STEPS,
    Recipe,
    fit,
    infer,
    inputs,
    load_volume,
    network,
    probabilities,
    windows,
)

from kumite.contracts import ArraySchema, ArtifactContract, CheckRecorder
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, code_version
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
REPO = COMP.parents[1]
STORE = RunStore(COMP)
DATA = COMP / "data" / "train"
IDS = tuple(valid for _, valid in CV_FOLDS)
SPLIT_HASH = sha256(repr(CV_FOLDS).encode()).hexdigest()


def data_hash() -> str:
    manifest = json.loads(MANIFEST.read_bytes())
    return sha256(
        json.dumps({key: manifest[key] for key in IDS}, sort_keys=True).encode()
    ).hexdigest()


def load_plan(path: Path) -> SelectionPlan:
    config = json.loads(path.read_bytes())
    if (
        config["steps"],
        config["batch_size"],
        config["learning_rate"],
        config["seed"],
        config["split_version"],
        config["score_basis"],
        config["tolerance"],
    ) != (STEPS, BATCH, LR, SEED, SPLIT_VERSION, "mean_fold", 0.002):
        raise ValueError("実効設定と選定計画が一致しません")
    return SelectionPlan(
        tuple(config["candidates"]), 0.002, configuration=config, score_basis="mean_fold"
    )


def recipe_for(run_id: str, plan: SelectionPlan) -> Recipe:
    name = run_id.split("-", 1)[0]
    if name == "E04":
        assert plan.configuration is not None
        return replace(RECIPES[str(plan.configuration["control_recipe"])], flip=True)
    return RECIPES[name]


def source_for(recipe: Recipe, plan_path: Path) -> SourceSpec:
    rel = COMP.relative_to(REPO).as_posix()
    files = (
        "uv.lock",
        f"{rel}/quality-gates.toml",
        f"{rel}/source-sha256.json",
        plan_path.resolve().relative_to(REPO).as_posix(),
        *(
            f"{rel}/src/{name}.py"
            for name in (
                "fragments",
                "ink",
                "ink_model",
                "experiment",
                "p6_dependencies",
                "review_chain",
                "finalize",
                "submission",
            )
        ),
        *(path.relative_to(REPO).as_posix() for path in sorted((REPO / "src/kumite").glob("*.py"))),
    )
    settings = {
        "recipe": asdict(recipe),
        "seed": SEED,
        "steps": STEPS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "split_hash": SPLIT_HASH,
    }
    return SourceSpec(
        REPO, files, settings, ("src", f"{rel}/src"), ExecutionContract(data_hash(), settings)
    )


def validate_probabilities(probability: np.ndarray) -> None:
    if (
        probability.dtype != np.float32
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("保存予測の型または値域が不正です")


def counts(probability: np.ndarray, truth: np.ndarray) -> np.ndarray:
    if truth.shape != probability.shape or truth.dtype != np.bool_ or not truth.size:
        raise ValueError("保存 OOF と教師の形状が一致しません")
    validate_probabilities(probability)
    predicted = probability >= THRESHOLD
    return np.array(
        [
            np.count_nonzero(predicted & truth),
            np.count_nonzero(predicted),
            np.count_nonzero(truth),
            truth.size,
        ],
        dtype=np.int64,
    )


def metrics(values: np.ndarray) -> dict[str, float]:
    tp, predicted, positive, size = (int(value) for value in values)
    return {
        "f05": 5 * tp / (positive + 4 * predicted) if positive + 4 * predicted else 0.0,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / positive if positive else 0.0,
        "positive_rate": predicted / size,
    }


def oof_name(fragment_id: str) -> str:
    return f"oof-{fragment_id}.npy"


class CVData:
    def __init__(self, fragments: tuple[VerifiedFragment, VerifiedFragment]) -> None:
        self.fragments = {fragment.fragment_id: fragment for fragment in fragments}
        self.valid = {key: fragment.read_valid() for key, fragment in self.fragments.items()}
        self.labels = {
            key: fragment.read_labels(self.valid[key].shape)
            for key, fragment in self.fragments.items()
        }
        self.truth = {key: self.labels[key][self.valid[key]] for key in self.fragments}

    def volume(self, key: str, depth: int) -> np.ndarray:
        return load_volume(self.fragments[key], depth, self.valid[key].shape)

    def assess(self, artifact, record: ExperimentRecord) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash) != (data_hash(), SPLIT_HASH):
            raise ValueError("保存 OOF とデータ・分割が一致しません")
        fold_counts = [
            counts(
                np.load(artifact(oof_name(key)), mmap_mode="r", allow_pickle=False), self.truth[key]
            )
            for key in IDS
        ]
        return [metrics(values)["f05"] for values in fold_counts], metrics(
            np.sum(fold_counts, axis=0)
        )["f05"]

    def contract(self) -> ArtifactContract:
        names = {
            oof_name(key): ArraySchema((int(truth.size),), "float32", min_value=0.0, max_value=1.0)
            for key, truth in self.truth.items()
        }
        return ArtifactContract(names, roles={name: "oof" for name in names})


def record_checks(
    recorder: CheckRecorder,
    data: CVData,
    aligned: dict[str, list[int]],
    coverage: dict[str, int],
    raw_hashes: dict[str, str],
) -> None:
    subject = {"data_hash": data_hash(), "split": SPLIT_HASH}
    recorder.run(
        "surface_volume_alignment",
        kind="invariant",
        boundary="prepare",
        subject_hashes=subject,
        check=lambda: aligned,
    )
    recorder.run(
        "valid_pixel_coverage",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes=subject,
        check=lambda: coverage,
    )
    recorder.run(
        "pre_postprocess",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={**subject, **raw_hashes},
        check=lambda: {"checked": len(data.valid)},
    )


def portable_model(recipe: Recipe, state: dict[str, torch.Tensor], device: str) -> torch.nn.Module:
    model = network(recipe).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def inference_parity(
    recorder: CheckRecorder,
    model: torch.nn.Module,
    recipe: Recipe,
    volume: np.ndarray,
    valid: np.ndarray,
    *,
    state_path: Path | None = None,
) -> None:
    x = inputs(volume, windows(valid)[:2], "cuda")
    state = (
        dict(model.state_dict())
        if state_path is None
        else torch.load(state_path, weights_only=True)
    )
    portable = portable_model(recipe, state, "cuda")
    left = probabilities(model, x, recipe.flip)
    right = probabilities(portable, x, recipe.flip)
    recorder.verify_parity(
        "execution_path_parity",
        boundary="pre_postprocess",
        left_label="local",
        left=left,
        right_label="portable_reload",
        right=right,
        subject_hashes={"data_hash": data_hash(), "input_tiles": array_sha256(x.cpu().numpy())},
    )
    if state_path is not None:
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left_label="local",
            left=left,
            right_label="saved_reload",
            right=right,
            subject_paths={state_path.name: state_path},
        )


def run_cv(plan_path: Path, run_id: str) -> None:
    from p6_dependencies import prepare_dependencies

    plan = load_plan(plan_path)
    preflight_data, inputs, dependency_contracts = prepare_dependencies(plan_path, plan, run_id)
    recipe = recipe_for(run_id, plan)
    source = source_for(recipe, plan_path)
    began = perf_counter()
    with (
        reserve_cv(
            STORE, run_id, source, inputs, plan, dependency_contracts=dependency_contracts
        ) as (reservation, start),
        TemporaryDirectory(dir=COMP / "outputs") as directory,
    ):
        recorder = start.recorder
        assert recorder is not None
        verified: list[CVData] = []

        def check_sources() -> dict[str, object]:
            verified.append(
                preflight_data if preflight_data is not None else CVData(cv_sources(DATA, 0))
            )
            return {
                "cv": [list(fold) for fold in CV_FOLDS],
                "ids": list(verified[0].fragments),
            }

        recorder.run(
            "fragment_isolation",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash()},
            check=check_sources,
        )
        data = verified[0]
        staging = Path(directory)
        fold_metrics = {}
        fold_counts = []
        aligned = {}
        covered = {}
        raw_hashes = {}
        for index, (train_id, valid_id) in enumerate(CV_FOLDS):
            print(f"{run_id} fold {index}: {train_id} -> {valid_id}", flush=True)
            training = data.volume(train_id, recipe.depth)
            model, profile = fit([(training, data.valid[train_id], data.labels[train_id])], recipe)
            del training
            validation = data.volume(valid_id, recipe.depth)
            aligned[valid_id] = list(validation.shape)
            valid = data.valid[valid_id]
            if index == 0:
                inference_parity(recorder, model, recipe, validation, valid)
            probability = infer(model, validation, valid, recipe)[valid]
            values = counts(probability, data.truth[valid_id])
            fold_counts.append(values)
            raw_hashes[valid_id] = array_sha256(probability)
            covered[valid_id] = int(probability.size)
            fold_metrics[valid_id] = {**metrics(values), **profile}
            np.save(staging / oof_name(valid_id), probability, allow_pickle=False)
            print(f"{run_id} fold {index}: {fold_metrics[valid_id]}", flush=True)
            del probability, validation, model
        record_checks(recorder, data, aligned, covered, raw_hashes)
        pooled = metrics(np.sum(fold_counts, axis=0))
        record = ExperimentRecord(
            competition_id="099",
            run_id=run_id,
            metric="F0.5",
            greater_is_better=True,
            data_version="official-v1",
            data_hash=data_hash(),
            split_version=SPLIT_VERSION,
            split_hash=SPLIT_HASH,
            seed=SEED,
            hypothesis=run_id,
            changed_one_thing=run_id.split("-", 1)[0],
            model="2D U-Net",
            params={**source.settings, "folds": fold_metrics, "pooled": pooled},
            fold_scores=[metrics(values)["f05"] for values in fold_counts],
            oof_score=pooled["f05"],
            inputs=inputs,
            runtime_sec=perf_counter() - began,
            code_version=code_version(REPO),
        )

        def write(path: Path) -> None:
            for file in staging.iterdir():
                shutil.copyfile(file, path / file.name)

        print(
            publish_gated_cv(
                STORE,
                reservation,
                record,
                write,
                source=source,
                before_training=start,
                assess=data.assess,
                artifact_contract=data.contract(),
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--recipe")
    parser.add_argument("--attempt", default="")
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.selection:
        plan = load_plan(args.plan)
        selection = select_runs(STORE, plan, CVData(cv_sources(DATA, 0)).assess)
        write_selection(args.selection, selection)
        print(selection)
    elif args.recipe:
        run_cv(args.plan, f"{args.recipe}-{args.attempt}" if args.attempt else args.recipe)
    else:
        parser.error("--recipe または --selection が必要です")


if __name__ == "__main__":
    main()
