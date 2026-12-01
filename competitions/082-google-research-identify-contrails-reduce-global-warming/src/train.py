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
from typing import cast

import numpy as np
import torch
from audit import SPLIT_VERSION, audit_contract
from contrail_data import (
    HARD,
    SIZE,
    VOTES,
    checked_bytes,
    features,
    label,
    load_bands,
    normalization_array,
)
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
CURRENT_MANIFEST = ROOT / f"outputs/{SPLIT_VERSION}.json"
PLAN = ROOT / "selection.toml"
OOF = "oof.npz"
WEIGHTS = "model.pt"


def load_manifest(path: Path = MANIFEST, *, require_current: bool = False):
    payload = path.read_bytes()
    manifest = json.loads(payload)
    if manifest["split_version"] not in ("official-v1", SPLIT_VERSION):
        raise ValueError("Unexpected split version")
    for split in ("train", "validation"):
        checked_bytes(DATA / f"{split}_metadata.json", manifest["metadata"][split])
    if require_current and (
        manifest["split_version"] != SPLIT_VERSION or manifest.get("audit") != audit_contract()
    ):
        raise ValueError("Manifest audit contract differs. Generate a new manifest.")
    if len(manifest["normalization"]) != 2:
        raise ValueError("Expected two feature normalizers")
    for stats in manifest["normalization"]:
        normalization_array(stats)
    return manifest, sha256(payload).hexdigest()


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
            manifest.get("split_version", "official-v1"),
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


def plan_contract(
    plan_file: Path,
    manifest,
    digest: str,
    p4_plan: Path,
    p4_receipt: Path,
    *,
    p4_only: bool = False,
) -> tuple[SelectionPlan, dict[str, dict[str, object]]]:
    payload = plan_file.read_bytes()
    details = tomllib.loads(payload.decode("utf-8"))
    plan = SelectionPlan(tuple(details["candidates"]), details["tolerance"])
    configs = TRIALS
    p4_evidence: dict[str, object] = {}
    if set(details) == {"candidates", "tolerance", "base_trial", "change"}:
        if p4_only:
            raise ValueError("Expected a P4 plan")
        if details["change"] not in ("soft_labels", "resolution"):
            raise ValueError("Unknown registered P6 change")
        p4, expected = plan_contract(p4_plan, manifest, digest, p4_plan, p4_receipt, p4_only=True)
        store = RunStore(ROOT)
        selected = verify_selection(
            store,
            p4,
            p4_receipt,
            contract_assessor(manifest, digest, expected),
        )
        winner = expected[selected.winner]
        if winner["trial"] != details["base_trial"]:
            raise ValueError("P6 base does not match the verified P4 winner")
        base = Settings(**cast(dict, winner["model"]))
        change = {"soft_labels": True} if details["change"] == "soft_labels" else {"size": 320}
        configs = {"S00": base, "S01": replace(base, **change)}
        p4_evidence = {"p4_selection": {"winner": selected.winner, "evidence": selected.evidence}}
    elif set(details) != {"candidates", "tolerance"}:
        raise ValueError("Invalid experiment plan fields")
    trial_by_id = dict(zip(plan.candidates, configs, strict=True))
    if any(key != trial and not key.startswith(f"{trial}-") for key, trial in trial_by_id.items()):
        raise ValueError("Run does not match the registered plan")
    return plan, {
        key: {
            "model": asdict(configs[trial]),
            "normalization": manifest["normalization"][int(configs[trial].differences)],
            "manifest": digest,
            "trial": trial,
            "plan_file": plan_file.resolve().relative_to(REPO).as_posix(),
            "plan_fingerprint": sha256(payload).hexdigest(),
            **p4_evidence,
        }
        for key, trial in trial_by_id.items()
    }


def contract_assessor(manifest, digest: str, expected: dict[str, dict[str, object]]):
    score = assessor(manifest, digest)

    def assess(artifact: Callable[[str], Path], record: ExperimentRecord):
        actual = {key: value for key, value in record.params.items() if key != "environment"}
        if actual != expected[record.run_id]:
            raise ValueError(f"{record.run_id}: stored trial, model or plan contract differs")
        return score(artifact, record)

    return assess


def run(
    run_id: str,
    plan: SelectionPlan,
    effective: dict[str, object],
    manifest,
    digest: str,
    smoke: bool,
    manifest_file: Path,
) -> None:
    config = Settings(**cast(dict, effective["model"]))
    if config.soft_labels and not manifest["soft_ready"]:
        raise ValueError("Annotation votes were not verified")
    norm = manifest["normalization"][int(config.differences)]
    if smoke:
        print("smoke global Dice", fit(manifest, config, norm, True)[3])
        return
    store = RunStore(ROOT)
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
            split_version=manifest["split_version"],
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
            if load_manifest(manifest_file, require_current=True)[1] != digest:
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
    add_contract_arguments(parser)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest, digest = load_manifest(args.manifest, require_current=True)
    plan, expected = plan_contract(args.plan, manifest, digest, args.p4_plan, args.p4_receipt)
    if args.run_id == "select":
        chosen = select_runs(RunStore(ROOT), plan, contract_assessor(manifest, digest, expected))
        write_selection(args.receipt, chosen)
        print(chosen)
    else:
        if args.run_id not in expected:
            parser.error("Run does not match the registered plan")
        run(args.run_id, plan, expected[args.run_id], manifest, digest, args.smoke, args.manifest)


def add_contract_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=CURRENT_MANIFEST)
    parser.add_argument("--p4-plan", type=Path, default=PLAN)
    parser.add_argument("--p4-receipt", type=Path, default=ROOT / "outputs/selection.json")


if __name__ == "__main__":
    main()
