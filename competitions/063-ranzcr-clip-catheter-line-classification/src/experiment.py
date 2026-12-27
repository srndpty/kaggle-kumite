"""患者・同一画像を隔離した3分割 CV。"""

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import torch
from audit import summarize
from core import normalize, pixels, probabilities, restore
from design import (
    LABELS,
    PATIENT,
    ROOT,
    UID,
    macro_auc,
    make_folds,
    patient_groups,
    positive_weights,
)
from protocol import WEIGHTS_SHA256, plan_dict, plan_from_audit, source_spec
from torchvision.models import resnet18

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    PinnedAsset,
    ValidatorContract,
    canonical_sha256,
    verify_pinned_asset,
)
from kumite.crossfit import folds_to_splits
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, code_version, file_sha256, peak_memory_mb
from kumite.quality_gates import (
    AssessOOF,
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    dense_oof,
    publish_gated_cv,
    reserve_cv,
)
from kumite.runs import RunStore

AUDIT = ROOT / "audit-r2.json"
DATA = file_sha256(AUDIT)
META = json.loads(AUDIT.read_text(encoding="utf-8"))
PLAN = plan_from_audit(AUDIT)
STORE = RunStore(ROOT)
WEIGHT = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
FILES = tuple(f"fold{k}.pt" for k in range(3))


def data(size: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if (
        json.loads((ROOT / "selection-plan.json").read_text()) != plan_dict(PLAN)
        or file_sha256(AUDIT) != DATA
    ):
        raise ValueError("事前計画または監査が変化")
    base = ROOT / "data"
    for name, h in META["csv"].items():
        if file_sha256(base / name) != h:
            raise ValueError(name)
    df = pd.read_csv(base / "train.csv", dtype={UID: str, PATIENT: str})
    ids = df[UID].tolist()
    x = np.empty((len(df), size, size, 3), dtype=np.uint8)

    def read(i: int) -> str:
        uid = ids[i]
        raw = (base / "train" / f"{uid}.jpg").read_bytes()
        if size:
            x[i] = pixels(raw, uid, size)
        return hashlib.sha256(raw).hexdigest()

    with ThreadPoolExecutor(12) as pool:
        hashes = list(pool.map(read, range(len(df))))
    if canonical_sha256(list(zip(ids, hashes, strict=True))) != META["train"]["hash"]:
        raise ValueError("学習 JPEG が変化")
    folds = make_folds(df, hashes)
    for key, v in summarize(df, folds, hashes).items():
        if META[key] != v:
            raise ValueError(key)
    groups = patient_groups(df[PATIENT].tolist(), hashes)
    return x, df[list(LABELS)].to_numpy(np.float32), folds, np.array(groups)


def assess(y: np.ndarray, f: np.ndarray) -> AssessOOF:
    return dense_oof(
        y,
        folds_to_splits(f),
        macro_auc,
        expected_shape=y.shape,
        data_hash=DATA,
        expected_dtype="float32",
        value_range=(0, 1),
    )


def validate_checkpoint(path: Path, *, settings: Mapping[str, Any]) -> dict[str, str]:
    restore(path, FILES.index(path.name), settings["run"], settings["size"])
    return {"sha256": file_sha256(path)}


def contract(n: int, run: str, size: int) -> ArtifactContract:
    validator = ValidatorContract(
        "resnet18",
        source({"validator": "v1"}),
        validate_checkpoint,
        settings={"run": run, "size": size},
    )
    return ArtifactContract(
        rules={
            "oof.npy": ArraySchema((n, 11), "float32", min_value=0, max_value=1),
            "logits.npy": ArraySchema((n, 11), "float32"),
            "steps.json": JsonSchema(required_keys=("folds",)),
            **{name: validator for name in FILES},
        },
        roles={name: "model" for name in FILES},
    )


def source(cfg: dict[str, Any], extra: tuple[str, ...] = ()) -> SourceSpec:
    base = source_spec(PLAN)
    return replace(
        base,
        files=(
            *base.files,
            *(f"competitions/{ROOT.name}/src/{name}.py" for name in ("core", "experiment", *extra)),
        ),
        execution=ExecutionContract(DATA, cfg),
    )


def asset(rec: CheckRecorder) -> None:
    pinned = PinnedAsset(
        "imagenet",
        "https://download.pytorch.org/models/" + WEIGHT.name,
        "IMAGENET1K_V1",
        {WEIGHT.name: WEIGHTS_SHA256},
        "local_observed",
    )

    def verify() -> dict[str, object]:
        verify_pinned_asset(WEIGHT.parent, pinned, recorder=rec)
        return pinned.snapshot()

    rec.run(
        "external_assets",
        kind="asset",
        boundary="prepare",
        subject_hashes={"weight": WEIGHTS_SHA256},
        check=verify,
    )


def initialize() -> torch.nn.Module:
    model = resnet18()
    state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    tensors = model.state_dict()
    if (
        len({t.data_ptr() for t in tensors.values()}) != len(tensors)
        or any(not torch.isfinite(t).all() for t in tensors.values())
        or not model.conv1.weight.count_nonzero()
    ):
        raise ValueError("事前重みが不正")
    model.fc = torch.nn.Linear(512, 11)
    return model


def batch(x: np.ndarray, idx: np.ndarray) -> torch.Tensor:
    return normalize(torch.from_numpy(x[idx]).cuda())


def loss_part(
    z: torch.Tensor, target: torch.Tensor, w: torch.Tensor | None, total: int
) -> torch.Tensor:
    return torch.nn.functional.binary_cross_entropy_with_logits(
        z.float(), target, pos_weight=w, reduction="sum"
    ) / (total * 11)


def trace_inputs(
    k: int, train: np.ndarray, targets: np.ndarray, weight: np.ndarray | None
) -> dict[str, Any]:
    return dict(
        fold=k,
        n_train=len(train),
        train_indices_sha256=array_sha256(train),
        train_labels_sha256=array_sha256(targets),
        positive_weights_sha256=None if weight is None else array_sha256(weight),
    )


def expected_inputs(y: np.ndarray, f: np.ndarray, weighted: bool) -> list[dict[str, Any]]:
    """固定 fold のマスクから呼び出し先とは独立に構成する。"""
    expected = []
    for k in range(3):
        labels = y[f != k]
        positives = np.count_nonzero(labels, axis=0)
        weight = np.sqrt((len(labels) - positives) / positives) if weighted else None
        expected.append(trace_inputs(k, np.flatnonzero(f != k), labels, weight))
    return expected


def fit(
    model: torch.nn.Module,
    x: np.ndarray,
    train: np.ndarray,
    targets: np.ndarray,
    weight: np.ndarray | None,
    cfg: dict[str, Any],
    augment: Callable[[torch.Tensor], torch.Tensor] | None,
    *,
    fold: int,
    expected: dict[str, Any],
) -> dict[str, Any]:
    observed = trace_inputs(fold, train, targets, weight)
    if observed != expected:
        raise ValueError(f"fold {fold}: 学習入力が固定分割と不一致")
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    w = torch.tensor(weight, dtype=torch.float32, device="cuda") if weight is not None else None
    labels = torch.from_numpy(targets).cuda()
    rng = np.random.default_rng(cfg["seed"])
    updates = skips = 0
    b = cfg["batch"]
    span = b * cfg["accumulation"]
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(train))
        for i in range(0, len(order), span):
            window = order[i : i + span]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(window), b):
                idx = window[j : j + b]
                inputs = batch(x, train[idx])
                if augment is not None:
                    inputs = augment(inputs)
                with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
                    z = model(inputs)
                loss = loss_part(z, labels[idx], w, len(window))
                if not torch.isfinite(loss):
                    raise ValueError("loss 非有限")
                scaler.scale(loss).backward()
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old:
                skips += 1
            else:
                updates += 1
        print("epoch", epoch + 1, updates, skips, flush=True)
    return {"updates": updates, "skips": skips, "inputs": observed}


@torch.no_grad()
def infer(model: torch.nn.Module, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    model.eval()
    return torch.cat(
        [model(batch(x, idx[i : i + 16])).cpu() for i in range(0, len(idx), 16)]
    ).numpy()


def invariant(rec: CheckRecorder, name: str, value: bool) -> None:
    def check() -> None:
        if not value:
            raise ValueError(name)

    rec.run(
        name,
        kind="invariant",
        boundary="feature_build",
        subject_hashes={"data_hash": DATA},
        check=check,
    )


def run(
    recipe: str,
    attempt: str = "",
    plan: SelectionPlan = PLAN,
    augment: Callable[[torch.Tensor], torch.Tensor] | None = None,
    extra: tuple[str, ...] = (),
) -> None:
    start = time.perf_counter()
    run_id = recipe + ("-" + attempt if attempt else "")
    if attempt:
        plan = replace(plan, candidates=tuple(r + "-" + attempt for r in plan.candidates))
    cfg: dict[str, Any] = dict(plan.configuration or {})
    cfg.update(cfg["recipes"][recipe], recipe=recipe)
    spec = source(cfg, extra)
    contract(META["train"]["n"], run_id, cfg["size"]).snapshot()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    size = cfg["size"]
    with (
        reserve_cv(STORE, run_id, spec, {}, plan) as (reservation, before),
        TemporaryDirectory() as tmp,
    ):
        rec = before.recorder
        assert rec is not None
        asset(rec)
        print("画像照合", run_id, flush=True)
        x, y, f, g = data(size)
        splits = folds_to_splits(f)
        expected = expected_inputs(y, f, cfg["weighted"])
        invariant(
            rec,
            "image_identity_and_label_order",
            len(x) == META["train"]["n"] and list(LABELS) == META["labels"],
        )
        for name in ("identical_jpeg_group_disjoint", "patient_group_disjoint"):
            invariant(rec, name, all(not set(g[t]) & set(g[v]) for t, v in splits))
        invariant(
            rec,
            "each_fold_binary_support",
            all(np.all(np.ptp(y[ix], axis=0) == 1) for pair in splits for ix in pair),
        )
        weights = [positive_weights(y, f, k) if cfg["weighted"] else None for k in range(3)]
        invariant(
            rec,
            "positive_weights_train_only",
            all(
                w is None or np.allclose(w, np.sqrt((1 - y[t]).sum(0) / y[t].sum(0)))
                for w, (t, _) in zip(weights, splits, strict=True)
            ),
        )
        models = []

        def init() -> dict[str, object]:
            for k in range(3):
                torch.manual_seed(cfg["seed"] + k)
                models.append(initialize())
            return {"folds": len(models)}

        rec.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"weight": WEIGHTS_SHA256},
            check=init,
        )
        z = np.full_like(y, np.nan)
        steps = []
        replay = []
        original = []
        for k, (tr, va) in enumerate(splits):
            torch.manual_seed(cfg["seed"] + k)
            model = models[k].to("cuda", memory_format=torch.channels_last)
            print(run_id, k, flush=True)
            steps.append(
                fit(model, x, tr, y[tr], weights[k], cfg, augment, fold=k, expected=expected[k])
            )
            pt = Path(tmp) / FILES[k]
            torch.save(
                dict(
                    run=run_id,
                    fold=k,
                    epoch=cfg["epochs"],
                    size=size,
                    state=model.cpu().state_dict(),
                ),
                pt,
            )
            model = model.to("cuda", memory_format=torch.channels_last)
            z[va] = infer(model, x, va)
            original.append(z[va[:16]])
            replay.append(
                infer(
                    restore(pt, k, run_id, size).cuda().to(memory_format=torch.channels_last),
                    x,
                    va[:16],
                )
            )
            model.cpu()
        invariant(
            rec,
            "outer_validation_label_independence",
            [step["inputs"] for step in steps] == expected,
        )
        rec.verify_parity(
            "execution_path_parity",
            boundary="cv_publish",
            left_label="CV",
            left=np.stack(original),
            right_label="再ロード",
            right=np.stack(replay),
            subject_hashes={"data_hash": DATA},
            atol=1e-5,
        )
        invariant(rec, "raw_logits_finite", bool(np.isfinite(z).all()))
        oof = np.empty_like(z)

        def transform() -> None:
            oof[:] = probabilities(torch.from_numpy(z)).numpy()

        rec.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            check=transform,
            subject_hashes={"data_hash": DATA},
        )

        def write(path: Path) -> None:
            for name in FILES:
                copyfile(Path(tmp) / name, path / name)
            np.save(path / "oof.npy", oof)
            np.save(path / "logits.npy", z)
            (path / "steps.json").write_text(json.dumps({"folds": steps}))

        record = ExperimentRecord(
            competition_id=ROOT.name[4:],
            run_id=run_id,
            metric="macro_roc_auc",
            greater_is_better=True,
            data_version="jpeg-v1",
            data_hash=DATA,
            split_version=cfg["split_version"],
            split_hash=cfg["split_hash"],
            seed=cfg["seed"],
            hypothesis={"E00": "基準", "E01": "解像度", "E02": "陽性重み", "E03": "交互作用"}.get(
                recipe, "上位解法の単独効果"
            ),
            changed_one_thing=recipe,
            model="ResNet18",
            params=cfg,
            fold_scores=[macro_auc(y[v], oof[v]) for _, v in splits],
            oof_score=macro_auc(y, oof),
            runtime_sec=time.perf_counter() - start,
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(ROOT.parents[1]),
        )
        print(record.oof_score, steps, flush=True)
        publish_gated_cv(
            STORE,
            reservation,
            record,
            write,
            source=spec,
            before_training=before,
            assess=assess(y, f),
            artifact_contract=contract(len(x), run_id, size),
        )
        print("公開", run_id, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", required=True, choices=PLAN.candidates)
    p.add_argument("--attempt", default="")
    args = p.parse_args()
    run(args.recipe, args.attempt)
