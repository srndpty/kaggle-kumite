"""患者単位 CV を実行し、保存した OOF を採点してモデルを選定する。"""

import argparse
import hashlib
import json
import platform
import tomllib
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
from gi_data import (
    CLASSES,
    Slice,
    checked_bytes,
    encode_rle,
    index_scans,
    load_labels,
    split_patients,
    suppress_isolated_masks,
)
from gi_metric import METRIC, assess_masks
from gi_model import (
    TRIALS,
    Settings,
    UNet,
    input_image,
    loss,
    probabilities,
    require_finite,
    resize_prediction,
    target_image,
)
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from kumite.experiments import ExperimentRecord
from kumite.provenance import code_version, file_sha256
from kumite.quality_gates import (
    CV_EVIDENCE,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    selection_plan_hash,
    verify_cv_run,
    write_selection,
)
from kumite.runs import RunStore

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = ROOT / "data"
MANIFEST = ROOT / "outputs" / "split-v1.json"
PLAN = ROOT / "selection.toml"
OOF = "oof.json"
CHECKPOINTS = tuple(f"fold-{fold}.pt" for fold in range(4))
P6_BASE = TRIALS["E00"]
CONFIGS = {**TRIALS, "S00": P6_BASE, "S01": replace(P6_BASE, suppress_isolated=True)}


class TrainingSlices(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        keys: list[str],
        scans: dict[str, Slice],
        labels: dict[tuple[str, str], str],
        config: Settings,
        image_hashes: dict[str, str],
    ) -> None:
        self.keys = keys
        self.scans = scans
        self.labels = labels
        self.config = config
        self.image_hashes = image_hashes

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        scan = self.scans[self.keys[index]]
        return (
            input_image(scan, self.scans, self.config, self.image_hashes),
            target_image(scan, self.labels, self.config.size),
        )


def load_plan(path: Path) -> SelectionPlan:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    return SelectionPlan(tuple(config["candidates"]), config["tolerance"])


def dataset(data: Path = DATA, manifest: Path = MANIFEST):
    scans = index_scans(data / "train")
    payload = manifest.read_bytes()
    raw = json.loads(payload)
    csv_bytes = checked_bytes(data / "train.csv", raw["labels_sha256"])
    labels = load_labels(csv_bytes, scans)
    image_hashes = {key: file_sha256(scan.path) for key, scan in scans.items()}
    folds = split_patients(scans, image_hashes)
    actual = {
        "split_version": "v1",
        "labels_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "image_sha256": image_hashes,
        "folds": folds,
    }
    if raw != actual:
        raise ValueError("分割記録が現在のデータまたは患者分割と一致しません")
    return scans, labels, folds, hashlib.sha256(payload).hexdigest(), image_hashes


def source(config: Settings) -> SourceSpec:
    files = [path.relative_to(REPO).as_posix() for path in sorted((ROOT / "src").glob("gi_*.py"))]
    files.extend(((ROOT / "src" / "train.py").relative_to(REPO).as_posix(), "uv.lock"))
    files.extend(
        path.relative_to(REPO).as_posix() for path in sorted((REPO / "src/kumite").glob("*.py"))
    )
    return SourceSpec(
        REPO,
        tuple(files),
        asdict(config),
        import_roots=("src", (ROOT / "src").relative_to(REPO).as_posix()),
    )


def validate_trial(trial: str, run_id: str, plan: SelectionPlan, parent_id: str) -> None:
    trials = ("S00", "S01") if trial.startswith("S") else tuple(TRIALS)
    bindings = dict(zip(trials, plan.candidates, strict=True))
    if any(
        candidate != key and not candidate.startswith(f"{key}-")
        for key, candidate in bindings.items()
    ):
        raise ValueError("選定計画の trial と run ID が一致しません")
    if bindings[trial] != run_id:
        raise ValueError("trial と run ID が一致しません")
    if trial == "S01" and parent_id != bindings["S00"]:
        raise ValueError("S01 の親は同じ選定計画の S00 が必要です")


def training_contract(manifest_hash: str) -> dict[str, object]:
    return {
        "manifest": manifest_hash,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(),
        "bf16_autocast": True,
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


def require_parent(
    parent: ExperimentRecord,
    evidence: dict[str, object],
    plan: SelectionPlan,
    contract: dict[str, object],
) -> None:
    validate_trial("S01", plan.candidates[1], plan, parent.run_id)
    expected = {**asdict(P6_BASE), "training_contract": contract}
    if (
        parent.hypothesis != "S00"
        or parent.params != expected
        or evidence.get("source") != source(P6_BASE).snapshot()
        or evidence.get("plan_hash") != selection_plan_hash(plan)
    ):
        raise ValueError("S00 の学習契約、ソースまたは選定計画が一致しません")


def artifact_bytes(store: RunStore, record: ExperimentRecord, name: str) -> bytes:
    return checked_bytes(store.artifact_path(record.run_id, name), record.artifacts[name])


def read_oof(path: Path, record: ExperimentRecord, manifest_hash: str) -> list[dict[str, object]]:
    if (record.data_hash, record.split_hash) != (manifest_hash, manifest_hash):
        raise ValueError(f"OOF に対応するデータと分割が一致しません: {record.run_id}")
    payload = checked_bytes(path, record.artifacts[OOF]) if record.artifacts else path.read_bytes()
    return json.loads(payload)


def run(trial: str, run_id: str, plan_path: Path, smoke: bool, parent_id: str) -> None:
    config = CONFIGS[trial]
    scans, labels, folds, manifest_hash, image_hashes = dataset()
    keys = sorted(scans)
    store = RunStore(ROOT)
    spec = source(config)
    plan = load_plan(plan_path)
    if not smoke:
        validate_trial(trial, run_id, plan, parent_id)

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        result = assess_masks(scans, folds, labels, read_oof(artifact(OOF), record, manifest_hash))
        if not record.artifacts and dataset()[3] != manifest_hash:
            raise ValueError("学習中に入力が変化しました")
        return result

    def train_and_predict(fold: int) -> tuple[dict[str, dict[str, object]], dict[str, Tensor]]:
        torch.manual_seed(config.seed + fold)
        device = torch.device("cuda")
        network = UNet().to(device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate)
        train_keys = [key for key in keys if folds[key] != fold]
        valid_keys = [key for key in keys if folds[key] == fold]
        if smoke:
            train_keys = train_keys[:2]
            valid_keys = valid_keys[:2]
        loader = DataLoader(
            TrainingSlices(train_keys, scans, labels, config, image_hashes),
            batch_size=config.batch,
            shuffle=True,
            num_workers=0 if smoke else 4,
        )
        for epoch in range(1 if smoke else config.epochs):
            print(f"fold {fold} epoch {epoch + 1}", flush=True)
            for images, target in loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = loss(network(images.to(device)), target.to(device), config)
                require_finite(result, "training loss").backward()
                optimizer.step()
        network.eval()
        predictions: dict[str, dict[str, object]] = {}
        with torch.inference_mode():
            for offset in range(0, len(valid_keys), config.batch):
                batch = valid_keys[offset : offset + config.batch]
                images = torch.stack(
                    [input_image(scans[key], scans, config, image_hashes) for key in batch]
                )
                batch_probabilities = probabilities(network(images.to(device))).cpu()
                for key, probability in zip(batch, batch_probabilities, strict=True):
                    masks = resize_prediction(probability, scans[key]) >= config.threshold
                    predictions[key] = {
                        "id": key,
                        "fold": fold,
                        "masks": [encode_rle(mask.numpy()) for mask in masks],
                    }
        return predictions, {name: value.cpu() for name, value in network.state_dict().items()}

    if smoke:
        if config.suppress_isolated:
            raise ValueError("スモークテストには学習を行う候補を指定してください")
        predictions, _ = train_and_predict(0)
        print(f"smoke: {len(predictions)} スライスの推論に成功")
        return

    inputs = store.input_hashes(parent_id, OOF, *CHECKPOINTS) if config.suppress_isolated else {}
    contract = training_contract(manifest_hash)
    with reserve_cv(store, run_id, spec, inputs, plan) as (reservation, start):
        started = perf_counter()
        checkpoints: list[dict[str, Tensor]] = []
        rows: list[dict[str, object]]
        parent: ExperimentRecord | None = None
        if config.suppress_isolated:
            parent = verify_cv_run(store, parent_id, assess)
            evidence = json.loads(artifact_bytes(store, parent, CV_EVIDENCE))
            require_parent(parent, evidence, plan, contract)
            raw_rows = json.loads(artifact_bytes(store, parent, OOF))
            raw_masks = {
                (key, region): mask
                for key, row in zip(keys, raw_rows, strict=True)
                for region, mask in zip(CLASSES, row["masks"], strict=True)
            }
            masks = suppress_isolated_masks(raw_masks, scans)
            rows = [
                {"id": key, "fold": folds[key], "masks": [masks[key, region] for region in CLASSES]}
                for key in keys
            ]
        else:
            all_predictions: dict[str, dict[str, object]] = {}
            for fold in range(4):
                fold_predictions, checkpoint = train_and_predict(fold)
                all_predictions.update(fold_predictions)
                checkpoints.append(checkpoint)
            rows = [all_predictions[key] for key in keys]
        fold_scores, overall = assess_masks(scans, folds, labels, rows)
        record = ExperimentRecord(
            competition_id="080",
            run_id=run_id,
            metric=METRIC,
            greater_is_better=True,
            data_version="official-v1",
            data_hash=manifest_hash,
            split_version="v1",
            split_hash=manifest_hash,
            seed=config.seed,
            hypothesis=trial,
            changed_one_thing=trial,
            model="UNet",
            params={**asdict(config), "training_contract": contract},
            fold_scores=fold_scores,
            oof_score=overall,
            runtime_sec=perf_counter() - started,
            code_version=code_version(REPO),
            inputs=inputs,
        )

        def write(directory: Path) -> None:
            (directory / OOF).write_text(json.dumps(rows), encoding="utf-8")
            if parent is not None:
                for name in CHECKPOINTS:
                    (directory / name).write_bytes(artifact_bytes(store, parent, name))
            else:
                for name, checkpoint in zip(CHECKPOINTS, checkpoints, strict=True):
                    torch.save(checkpoint, directory / name)

        print(
            publish_gated_cv(
                store, reservation, record, write, source=spec, before_training=start, assess=assess
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=(*CONFIGS, "select"))
    parser.add_argument("--run-id")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--receipt", type=Path, default=ROOT / "outputs/selection.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--parent", default="S00")
    args = parser.parse_args()
    if args.trial != "select":
        run(args.trial, args.run_id or args.trial, args.plan, args.smoke, args.parent)
        return
    scans, labels, folds, manifest_hash, _ = dataset()

    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        return assess_masks(scans, folds, labels, read_oof(artifact(OOF), record, manifest_hash))

    selection = select_runs(RunStore(ROOT), load_plan(args.plan), assess)
    write_selection(args.receipt, selection)
    print(selection)


if __name__ == "__main__":
    main()
