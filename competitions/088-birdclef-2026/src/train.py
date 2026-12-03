"""Quality Gate 付きの実験実行と選定。"""

import argparse
import json
import os
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from dataset import RATE, Dataset, crop, site_day
from evaluation import auc_columns, macro_auc, validate_scores
from model import STEPS, Training, fit, predict, training_sources
from numpy.typing import NDArray

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    Artifact,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

COMP = Path(__file__).resolve().parents[1]
ROOT = COMP / "data"


@dataclass(frozen=True)
class Trial:
    mil: bool
    strong: bool
    hypothesis: str
    frequency_mask: bool = False


TRIALS = {
    "E00": Trial(False, False, "窓単位の弱教師を基準とする"),
    "E01": Trial(True, False, "録音単位の max pooling が弱教師ノイズを減らす"),
    "E02": Trial(False, True, "注釈付き環境録音を加えると環境録音の AUC が上がる"),
    "E03": Trial(True, True, "窓教師を使う場合も録音単位の弱教師が効く"),
}


def plan_from(path: Path) -> SelectionPlan:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SelectionPlan(tuple(raw["candidates"]), raw["tolerance"])


def source(settings: dict[str, object], plan_path: Path) -> SourceSpec:
    relative = COMP.relative_to(REPO_ROOT).as_posix()
    paths = [
        COMP / "src" / f"{name}.py"
        for name in ("dataset", "evaluation", "model", "train", "submission")
    ]
    if plan_path.name == "selection-plan-final.json":
        paths.append(COMP / "src" / "finalize.py")
    shared = sorted((REPO_ROOT / "src" / "kumite").glob("*.py"))
    return SourceSpec(
        REPO_ROOT,
        (
            *[path.relative_to(REPO_ROOT).as_posix() for path in [*paths, *shared, plan_path]],
            "uv.lock",
        ),
        settings,
        ("src", f"{relative}/src"),
    )


def evaluate(data: Dataset, predictions: NDArray[np.float32]) -> dict[str, object]:
    validate_scores(data.targets.shape, predictions)

    def stats(mask: NDArray[np.bool_], columns: list[int]) -> dict[str, object]:
        auc = auc_columns(data.targets[mask][:, columns], predictions[mask][:, columns])
        return {
            "auc": float(np.nanmean(auc)) if np.isfinite(auc).any() else None,
            "classes": int(np.isfinite(auc).sum()),
            "windows": int(mask.sum()),
        }

    all_rows = np.ones(len(data.ids), dtype=np.bool_)
    all_columns = list(range(len(data.species)))
    sites = np.array([site_day(w.path.name).split("/")[0] for w in data.windows])
    return {
        "all": stats(all_rows, all_columns),
        "sites": {site: stats(sites == site, all_columns) for site in sorted(set(sites))},
        "taxa": {
            taxon: stats(
                all_rows, [i for i, code in enumerate(data.species) if data.taxa[code] == taxon]
            )
            for taxon in sorted(set(data.taxa.values()))
        },
        "no_focal": stats(
            all_rows,
            [i for i, code in enumerate(data.species) if code not in set(data.focal_labels)],
        ),
    }


def predict_rows(
    data: Dataset, net: torch.nn.Module, indices: NDArray[np.int64], device: torch.device
) -> NDArray[np.float32]:
    waves = {}
    clips = []
    for i in indices:
        window = data.windows[i]
        if window.path not in waves:
            waves[window.path] = data.read(window.path)
        clips.append(crop(waves[window.path], window.start * RATE))
    return predict(net, np.stack(clips), device)


def assess(
    data: Dataset, artifact: Artifact, record: ExperimentRecord
) -> tuple[list[float], float]:
    data.verify_tables()
    if record.data_hash != data.data_hash or record.split_hash != array_sha256(data.folds):
        raise ValueError("Input data or split differs")
    if not np.array_equal(np.load(artifact("folds.npy"), allow_pickle=False), data.folds):
        raise ValueError("Stored folds differ")
    if json.loads(artifact("row_ids.json").read_text(encoding="utf-8")) != data.ids:
        raise ValueError("Stored row IDs differ")
    oof = np.load(artifact("oof.npy"), allow_pickle=False)
    validate_scores(data.targets.shape, oof)
    return [
        macro_auc(data.targets[data.folds == fold], oof[data.folds == fold]) for fold in range(3)
    ], macro_auc(data.targets, oof)


def training_environment() -> dict[str, object]:
    return {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "soundfile": version("soundfile"),
        "librosa": version("librosa"),
        "numpy": version("numpy"),
    }


def run_cv(
    data: Dataset,
    run_id: str,
    trial: Trial,
    plan_path: Path,
    *,
    device: torch.device,
    steps: int = STEPS,
    store: RunStore | None = None,
    inputs: dict[str, str] | None = None,
    contract: dict[str, object] | None = None,
    training: Training | None = None,
) -> Path:
    store = RunStore(COMP) if store is None else store
    config = training or Training(trial.mil, trial.strong, trial.frequency_mask, steps)
    settings: dict[str, object] = {
        **asdict(trial),
        "device": str(device),
        "training": asdict(config),
        "training_sources": training_sources(REPO_ROOT),
        "rate": RATE,
        "fft": {"fft": 512, "hop": 160, "window": 400, "bands": 40},
        "environment": training_environment(),
        **(contract or {}),
    }
    dependencies = inputs or {}
    spec = source(settings, plan_path)
    start = perf_counter()
    with reserve_cv(store, run_id, spec, dependencies, plan_from(plan_path)) as (reservation, seal):
        oof = np.full(data.targets.shape, np.nan, dtype=np.float32)
        histories = []
        exposures = []
        fold_scores = []
        for fold in range(3):
            held = np.flatnonzero(data.folds == fold)
            net, losses, exposure = fit(
                data,
                np.flatnonzero(data.folds != fold),
                config=config,
                device=device,
            )
            oof[held] = predict_rows(data, net, held, device)
            histories.append(losses)
            exposures.append(exposure)
            fold_scores.append(macro_auc(data.targets[held], oof[held]))
            print(f"{run_id} fold {fold}: {fold_scores[-1]:.6f}", flush=True)
        summary = evaluate(data, oof)
        record = ExperimentRecord(
            competition_id=COMP.name,
            run_id=run_id,
            metric="macro_roc_auc",
            greater_is_better=True,
            data_version="official-v1",
            data_hash=data.data_hash,
            split_version="site-day-3-v1",
            split_hash=array_sha256(data.folds),
            seed=config.seed,
            hypothesis=trial.hypothesis,
            changed_one_thing=trial.hypothesis,
            model="log-mel small CNN",
            params=settings,
            fold_scores=fold_scores,
            oof_score=macro_auc(data.targets, oof),
            runtime_sec=perf_counter() - start,
            code_version=code_version(REPO_ROOT),
            inputs=dependencies,
        )

        def write(path: Path) -> None:
            data.verify_tables()
            np.save(path / "oof.npy", oof)
            np.save(path / "folds.npy", data.folds)
            for name, payload in {
                "row_ids": data.ids,
                "inputs": data.manifest,
                "metrics": summary,
                "loss": histories,
                "exposure": exposures,
            }.items():
                (path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

        return publish_gated_cv(
            store,
            reservation,
            record,
            write,
            source=spec,
            before_training=seal,
            assess=lambda artifact, rec: assess(data, artifact, rec),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select"))
    parser.add_argument("--run", choices=TRIALS)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.action == "cv" and args.run is None:
        parser.error("cv requires --run")
    data = Dataset(ROOT)
    (COMP / "outputs").mkdir(exist_ok=True)
    plan = COMP / "selection-plan.json"
    store = RunStore(COMP)
    if args.action == "cv":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        print(run_cv(data, args.run, TRIALS[args.run], plan, device=torch.device(args.device)))
    else:
        receipt = COMP / "outputs" / "selection-p4.json"
        write_selection(
            receipt, select_runs(store, plan_from(plan), lambda a, r: assess(data, a, r))
        )
        print(receipt, file_sha256(receipt))


if __name__ == "__main__":
    main()
