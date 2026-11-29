"""固定患者分割で CNN を学習し、共通 Quality Gate で選定する。"""

import argparse
import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import torch
from model import BATCH, EPOCHS, LR, WIDTHS, network, normalize, statistics, validate_statistics
from prepare import COMP, SEED, SPLIT, current
from spectrogram import VOTES, kl_rows, targets

from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version
from kumite.quality_gates import (
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

TRIALS = {
    "E00": "最多票の one-hot",
    "E01": "専門家の票分布",
    "E02": "票数の平方根による損失重み",
    "E03": "学習時の30フレームのマスク",
    "E04": "各クラスに0.02票を足す学習ラベル平滑化",
}
VOTE_EXPONENT = 0.5
MASK_PROBABILITY = 0.5
MASK_LENGTH = 30
PSEUDOCOUNT = 0.02


def runtime_environment(device: torch.device) -> dict[str, object]:
    return {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
    }


def trial_of(run_id: str) -> str:
    trial = run_id.split("-", 1)[0]
    if trial not in TRIALS:
        raise ValueError(f"未知の構成: {run_id}")
    return trial


def read_plan(path: Path) -> SelectionPlan:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    return SelectionPlan(tuple(value["candidates"]), value["tolerance"])


def source(plan: Path, trial: str) -> SourceSpec:
    local = (*sorted((COMP / "src").glob("*.py")), COMP / "quality-gates.toml", plan)
    shared = (
        "__init__",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
        "cv_run",
        "crossfit",
    )
    return SourceSpec(
        REPO_ROOT,
        (
            *(p.relative_to(REPO_ROOT).as_posix() for p in local if not p.name.startswith("test_")),
            *(f"src/kumite/{name}.py" for name in shared),
            "pyproject.toml",
            "uv.lock",
        ),
        {
            "trial": trial,
            "batch": BATCH,
            "epochs": EPOCHS,
            "lr": LR,
            "seed": SEED,
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "cuda_autocast": "bfloat16",
            "widths": list(WIDTHS),
            "vote_weight_exponent": VOTE_EXPONENT,
            "mask_probability": MASK_PROBABILITY,
            "mask_length": MASK_LENGTH,
            "pseudocount": PSEUDOCOUNT,
        },
        import_roots=("src", (COMP / "src").relative_to(REPO_ROOT).as_posix()),
    )


def target_for(trial: str, y: np.ndarray, counts: np.ndarray | None = None) -> np.ndarray:
    if trial not in TRIALS:
        raise ValueError(f"未知の構成: {trial}")
    if trial == "E00":
        return np.eye(len(VOTES), dtype=np.float32)[y.argmax(axis=1)]
    if trial == "E04":
        if counts is None:
            raise ValueError("平滑化には総票数が必要です")
        return (y * counts[:, None] + PSEUDOCOUNT) / (counts[:, None] + PSEUDOCOUNT * len(VOTES))
    return y


def training_weights(trial: str, counts: np.ndarray, train: np.ndarray) -> np.ndarray:
    weights = np.ones(len(counts), dtype=np.float32)
    if trial == "E02":
        weights[train] = counts[train] ** VOTE_EXPONENT
        weights[train] /= weights[train].mean()
    return weights


def augment(trial: str, x: torch.Tensor, rng: np.random.Generator, *, training: bool) -> None:
    if trial == "E03" and training:
        selected = np.flatnonzero(rng.random(len(x)) < MASK_PROBABILITY)
        for row, beginning in zip(
            selected, rng.integers(0, x.shape[-1] - MASK_LENGTH + 1, len(selected)), strict=True
        ):
            x[row, :, :, beginning : beginning + MASK_LENGTH] = 0


def fit_fold(
    trial: str,
    frames: np.ndarray,
    y: np.ndarray,
    counts: np.ndarray,
    train: np.ndarray,
    valid: np.ndarray,
    fold: int,
    output: Path,
    *,
    device: torch.device,
) -> np.ndarray:
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    shuffle = np.random.default_rng(SEED)
    masking = np.random.default_rng(SEED + 1)
    model = network().to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    mean, scale = (torch.from_numpy(a).to(device) for a in statistics(frames, train))
    validate_statistics(mean, scale)
    labels = target_for(trial, y, counts)
    weights = training_weights(trial, counts, train)
    for epoch in range(EPOCHS):
        order = shuffle.permutation(train)
        model.train()
        for start in range(0, len(order), BATCH):
            index = order[start : start + BATCH]
            x = normalize(torch.from_numpy(frames[index]).to(device), mean, scale)
            augment(trial, x, masking, training=model.training)
            t = torch.from_numpy(labels[index]).float().to(device)
            w = torch.from_numpy(weights[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x.contiguous(memory_format=torch.channels_last))
                loss = (-(t * logits.float().log_softmax(1)).sum(1) * w).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"学習損失が非有限です: {trial}, fold {fold}, epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
        print(trial, "fold", fold, "epoch", epoch + 1, flush=True)
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(valid), BATCH):
            x = torch.from_numpy(frames[valid[start : start + BATCH]]).to(device)
            predictions.append(model(normalize(x, mean, scale)).softmax(1).cpu().numpy())
    torch.save(
        {
            "state": {k: v.cpu() for k, v in model.state_dict().items()},
            "mean": mean.cpu(),
            "scale": scale.cpu(),
        },
        output,
    )
    return np.concatenate(predictions)


def assess_oof(rows: pl.DataFrame, oof: pl.DataFrame) -> tuple[list[float], float]:
    if oof.columns != ["eeg_id", *VOTES] or not oof["eeg_id"].equals(rows["eeg_id"]):
        raise ValueError("OOF の EEG ID・列・行順が不正です")
    y, _ = targets(rows.select(*VOTES).to_numpy())
    losses = kl_rows(y, oof.select(*VOTES).to_numpy())
    folds = rows["fold"].to_numpy()
    return [float(losses[folds == i].mean()) for i in range(3)], float(losses.mean())


def assessor(rows: pl.DataFrame, identity: str):
    split_hash = array_sha256(rows["fold"].to_numpy())

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if (record.data_hash, record.split_version, record.split_hash, record.params["trial"]) != (
            identity,
            SPLIT,
            split_hash,
            trial_of(record.run_id),
        ):
            raise ValueError("評価入力、分割、構成が記録と一致しません")
        return assess_oof(rows, pl.read_parquet(artifact("oof.parquet")))

    return assess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cv", "select"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-ids", nargs="+")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--baseline-plan", type=Path)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = read_plan(plan_path)
    baseline_path = args.baseline_plan.resolve() if args.baseline_plan else None
    baseline = read_plan(baseline_path) if baseline_path else None
    if baseline is not None and (
        len(baseline.candidates) != 1
        or trial_of(baseline.candidates[0]) != "E00"
        or baseline.candidates[0] in plan.candidates
    ):
        parser.error("外部評価用計画は固有の E00 run ID １件を指定してください")
    cache, identity, rows = current()
    assess = assessor(rows, identity)
    store = RunStore(COMP)
    if args.action == "select":
        if args.receipt is None:
            parser.error("--receipt が必要です")
        selection = select_runs(store, plan, assess)
        write_selection(args.receipt, selection)
        print(selection)
        return
    frames = np.load(cache / "frames.npy", mmap_mode="r", allow_pickle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    environment = runtime_environment(device)
    y, counts = targets(rows.select(*VOTES).to_numpy())
    folds = rows["fold"].to_numpy()
    for run_id in args.run_ids or plan.candidates:
        if run_id not in plan.candidates:
            raise ValueError(f"計画外の候補: {run_id}")
        trial = trial_of(run_id)
        spec = source(plan_path, trial)
        with ExitStack() as stack:
            reservation, evidence = stack.enter_context(reserve_cv(store, run_id, spec, {}, plan))
            companion = None
            if trial == "E00" and baseline is not None and baseline_path is not None:
                other_id = baseline.candidates[0]
                other_spec = source(baseline_path, trial)
                other_reservation, other_evidence = stack.enter_context(
                    reserve_cv(store, other_id, other_spec, {}, baseline)
                )
                companion = (other_id, other_spec, other_reservation, other_evidence)
            start = perf_counter()

            with TemporaryDirectory(dir=COMP / "outputs") as tmp:
                model_files = [Path(tmp) / f"fold-{i}.pt" for i in range(3)]
                oof = np.full(y.shape, np.nan)
                for i, model_file in enumerate(model_files):
                    valid = np.flatnonzero(folds == i)
                    oof[valid] = fit_fold(
                        trial,
                        frames,
                        y,
                        counts,
                        np.flatnonzero(folds != i),
                        valid,
                        i,
                        model_file,
                        device=device,
                    )
                output_predictions = rows.select("eeg_id").hstack(
                    pl.DataFrame(oof, schema=list(VOTES))
                )

                def write(
                    output: Path,
                    predictions: pl.DataFrame = output_predictions,
                    files: tuple[Path, ...] = tuple(model_files),
                ) -> None:
                    predictions.write_parquet(output / "oof.parquet")
                    for model_file in files:
                        (output / model_file.name).write_bytes(model_file.read_bytes())

                scores, overall = assess_oof(rows, output_predictions)
                if current()[1] != identity:
                    raise ValueError("学習中にキャッシュ世代が変わりました")
                record = ExperimentRecord(
                    competition_id="089",
                    run_id=run_id,
                    metric="KL divergence",
                    greater_is_better=False,
                    data_version="hms-spectrogram-v1",
                    data_hash=identity,
                    split_version=SPLIT,
                    split_hash=array_sha256(folds),
                    seed=SEED,
                    hypothesis=TRIALS[trial],
                    changed_one_thing=trial,
                    model="small 2D CNN",
                    params={"runtime": environment, **spec.settings},
                    fold_scores=scores,
                    oof_score=overall,
                    runtime_sec=perf_counter() - start,
                    code_version=code_version(REPO_ROOT),
                )
                publish_gated_cv(
                    store,
                    reservation,
                    record,
                    write,
                    source=spec,
                    before_training=evidence,
                    assess=assess,
                )
                if companion is not None:
                    other_id, other_spec, other_reservation, other_evidence = companion
                    publish_gated_cv(
                        store,
                        other_reservation,
                        replace(record, run_id=other_id),
                        write,
                        source=other_spec,
                        before_training=other_evidence,
                        assess=assess,
                    )
                print(run_id, overall, flush=True)


if __name__ == "__main__":
    main()
