"""公式 validation で比較し、保存した予測を Quality Gate で検証する。"""

import argparse
import json
import platform
import tomllib
from collections.abc import Callable
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from contrail_data import HARD, SIZE, VOTES, checked_bytes, features, label, load_bands
from contrail_model import TRIALS, Settings, UNet, loss, probability
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from kumite.experiments import ExperimentRecord
from kumite.provenance import code_version
from kumite.quality_gates import (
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
MANIFEST = ROOT / "outputs/official-v1.json"
PLAN = ROOT / "selection.toml"
OOF = "oof.npz"
WEIGHTS = "model.pt"


def load_manifest(path: Path = MANIFEST):
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if manifest["split_version"] != "official-v1":
        raise ValueError("Unexpected split version")
    for split in ("train", "validation"):
        checked_bytes(DATA / f"{split}_metadata.json", manifest["metadata"][split])
    return manifest, sha256(payload).hexdigest()


def read_plan(path: Path) -> SelectionPlan:
    content = tomllib.loads(path.read_text(encoding="utf-8"))
    return SelectionPlan(tuple(content["candidates"]), content["tolerance"])


def global_dice(counts: np.ndarray) -> float:
    tp, fp, fn = counts.sum(axis=0)
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else 0.0


def confusion(truth: np.ndarray, pred: np.ndarray) -> tuple[int, int, int]:
    tp = int(np.count_nonzero(truth & pred))
    return tp, int(pred.sum()) - tp, int(truth.sum()) - tp


def saved_counts(payload: bytes, validation: dict[str, dict[str, str]]) -> np.ndarray:
    keys = sorted(validation)
    with np.load(BytesIO(payload), allow_pickle=False) as saved:
        masks = saved["packed"]
        if (
            set(saved.files) != {"ids", "packed"}
            or saved["ids"].tolist() != keys
            or masks.dtype != np.uint8
            or masks.shape != (len(keys), SIZE * SIZE // 8)
        ):
            raise ValueError("OOF ID, coverage or mask shape mismatch")
    result = []
    for key, mask in zip(keys, masks, strict=True):
        truth = label(checked_bytes(DATA / "validation" / key / HARD, validation[key][HARD]))
        prediction = np.unpackbits(mask).reshape(SIZE, SIZE).astype(np.bool_)
        result.append(confusion(truth, prediction))
    return np.asarray(result, dtype=np.int64)


def assessor(manifest, digest: str):
    def assess(
        artifact: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if (record.data_hash, record.split_hash, record.split_version) != (
            digest,
            digest,
            "official-v1",
        ):
            raise ValueError("OOF data or split differs")
        path = artifact(OOF)
        payload = (
            checked_bytes(path, record.artifacts[OOF]) if record.artifacts else path.read_bytes()
        )
        value = global_dice(saved_counts(payload, manifest["validation"]))
        return [value], value

    return assess


class Tiles(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        split: str,
        rows: dict[str, dict[str, str]],
        config: Settings,
        norm: list[list[float]],
        limit: int | None = None,
    ) -> None:
        self.split = split
        self.rows = rows
        self.keys = sorted(rows)[:limit]
        self.config = config
        self.norm = norm

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        key = self.keys[index]
        directory = DATA / self.split / key
        fingerprints = self.rows[key]
        config = self.config
        x = features(
            load_bands(directory, fingerprints),
            self.norm,
            context=config.context,
            differences=config.differences,
        )
        soft = self.split == "train" and config.soft_labels
        name = VOTES if soft else HARD
        mask = label(checked_bytes(directory / name, fingerprints[name]), soft=soft)
        return torch.from_numpy(x), torch.from_numpy(mask.astype(np.float32))[None]


def source(settings: dict[str, object]) -> SourceSpec:
    paths = [
        ROOT / "src" / name
        for name in ("audit.py", "contrail_data.py", "contrail_model.py", "train.py")
    ]
    paths.extend(sorted((REPO / "src/kumite").glob("*.py")))
    plan_path = REPO / str(settings["plan_file"])
    checked_bytes(plan_path, str(settings["plan_fingerprint"]))
    paths.append(plan_path)
    files = (REPO / "uv.lock", REPO / "pyproject.toml", *paths)
    return SourceSpec(
        REPO,
        tuple(path.relative_to(REPO).as_posix() for path in files),
        settings,
        import_roots=("src", (ROOT / "src").relative_to(REPO).as_posix()),
    )


def fit(manifest, config: Settings, norm: list[list[float]], smoke: bool):
    torch.manual_seed(config.seed)
    device = torch.device("cuda")
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    train = Tiles("train", manifest["train"], config, norm, config.batch if smoke else None)
    valid = Tiles(
        "validation", manifest["validation"], config, norm, config.batch if smoke else None
    )
    workers = 0 if smoke else 4
    train_batches = DataLoader(
        train,
        batch_size=config.batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=bool(workers),
    )
    for epoch in range(1 if smoke else config.epochs):
        print(f"epoch {epoch + 1} / {config.epochs}", flush=True)
        for x, y in train_batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if config.size != SIZE:
                x = F.interpolate(
                    x, size=(config.size, config.size), mode="bilinear", align_corners=False
                )
                y = F.interpolate(y, size=(config.size, config.size), mode="nearest")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                objective = loss(model(x), y, config)
            objective.backward()
            optimizer.step()
    model.eval()
    masks = []
    counts = []
    with torch.inference_mode():
        for x, y in DataLoader(
            valid, batch_size=config.batch, num_workers=workers, pin_memory=True
        ):
            probabilities = probability(model, x.to(device), config)
            if config.size != SIZE:
                probabilities = F.interpolate(
                    probabilities, size=(SIZE, SIZE), mode="bilinear", align_corners=False
                )
            predictions = (probabilities[:, 0] >= config.threshold).cpu().numpy()
            truth = y[:, 0].numpy().astype(np.bool_)
            masks.extend(np.packbits(predictions.reshape(len(predictions), -1), axis=1))
            counts.extend(confusion(t, p) for t, p in zip(truth, predictions, strict=True))
    return model, valid.keys, np.asarray(masks), global_dice(np.asarray(counts))


def run(run_id: str, plan_file: Path, manifest, digest: str, smoke: bool) -> None:
    payload = plan_file.read_bytes()
    details = tomllib.loads(payload.decode("utf-8"))
    plan = SelectionPlan(tuple(details["candidates"]), details["tolerance"])
    configs = TRIALS
    if "base_trial" in details:
        if details["change"] not in ("soft_labels", "resolution"):
            raise ValueError("Unknown registered P6 change")
        selected = verify_selection(
            RunStore(ROOT),
            read_plan(PLAN),
            ROOT / "outputs/selection.json",
            assessor(manifest, digest),
        )
        if RunStore(ROOT).record(selected.winner).params["trial"] != details["base_trial"]:
            raise ValueError("P6 base does not match the verified P4 winner")
        base = TRIALS[details["base_trial"]]
        change = {"soft_labels": True} if details["change"] == "soft_labels" else {"size": 320}
        configs = {"S00": base, "S01": replace(base, **change)}
    trial_by_id = dict(zip(plan.candidates, configs, strict=True))
    if run_id not in trial_by_id or any(
        key != trial and not key.startswith(f"{trial}-") for key, trial in trial_by_id.items()
    ):
        raise ValueError("Run does not match the registered plan")
    trial = trial_by_id[run_id]
    config = configs[trial]
    if config.soft_labels and not manifest["soft_ready"]:
        raise ValueError("Annotation votes were not verified")
    norm = manifest["normalization"][int(config.differences)]
    if smoke:
        print("smoke global Dice", fit(manifest, config, norm, True)[3])
        return
    store = RunStore(ROOT)
    effective: dict[str, object] = {
        "model": asdict(config),
        "normalization": norm,
        "manifest": digest,
        "trial": trial,
        "plan_file": plan_file.resolve().relative_to(REPO).as_posix(),
        "plan_fingerprint": sha256(payload).hexdigest(),
    }
    spec = source(effective)
    with reserve_cv(store, run_id, spec, {}, plan) as (reservation, start):
        began = perf_counter()
        model, ids, packed, value = fit(manifest, config, norm, False)
        record = ExperimentRecord(
            competition_id="082",
            run_id=run_id,
            metric="global-dice",
            greater_is_better=True,
            data_version="official-v1",
            data_hash=digest,
            split_version="official-v1",
            split_hash=digest,
            seed=config.seed,
            hypothesis=run_id,
            changed_one_thing=run_id,
            model="UNet",
            params={
                **effective,
                "environment": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "gpu": torch.cuda.get_device_name(),
                    "amp": "bfloat16",
                },
            },
            fold_scores=[value],
            oof_score=value,
            runtime_sec=perf_counter() - began,
            code_version=code_version(REPO),
        )

        def write(directory: Path) -> None:
            np.savez_compressed(directory / OOF, ids=np.asarray(ids), packed=packed)
            torch.save(
                {name: value.cpu() for name, value in model.state_dict().items()},
                directory / WEIGHTS,
            )
            if load_manifest()[1] != digest:
                raise ValueError("Manifest changed before publication")

        print(
            publish_gated_cv(
                store,
                reservation,
                record,
                write,
                source=spec,
                before_training=start,
                assess=assessor(manifest, digest),
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--receipt", type=Path, default=ROOT / "outputs/selection.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest, digest = load_manifest()
    if args.run_id == "select":
        chosen = select_runs(RunStore(ROOT), read_plan(args.plan), assessor(manifest, digest))
        write_selection(args.receipt, chosen)
        print(chosen)
    else:
        run(args.run_id, args.plan, manifest, digest, args.smoke)


if __name__ == "__main__":
    main()
