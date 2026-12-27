"""Statoil の固定計画に対する CV と実測検査。"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from design import AUDIT, CFG, PLAN, assess_oof, checked_splits, log_loss, make_folds, source_spec
from features import fit_scaling, transform
from groups import pairs
from inputs import ROOT, Images, read_images, validate_probability
from network import Augment, fit_predict, setup
from scipy.special import expit

from kumite.contracts import ArraySchema, ArtifactContract, CheckRecorder, JsonSchema
from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, code_version, file_sha256, peak_memory_mb
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
)
from kumite.runs import RunStore

STORE = RunStore(ROOT)
HASH = file_sha256(AUDIT)
META = json.loads(AUDIT.read_text("utf8"))
DIAG = json.loads((ROOT / "diagnostic-plan.json").read_text("utf8"))
BASE = SelectionPlan(("B00",), 0, CFG)
CONTRACT = ArtifactContract(
    rules={
        "oof.npy": ArraySchema((1604,), "float64", min_value=0, max_value=1),
        "checks.json": JsonSchema(required_keys=("folds", "gpu_mb")),
    }
)
SUBJECT = {"audit": HASH}


def source(cfg: dict[str, Any], extra: tuple[str, ...] = ()) -> SourceSpec:
    spec = source_spec()
    paths = tuple(
        f"competitions/{ROOT.name}/{p}"
        for p in ("src/network.py", "src/experiment.py", "diagnostic-plan.json", *extra)
    )
    return replace(spec, files=spec.files + paths, execution=ExecutionContract(HASH, cfg))


def config(name: str, seed: int = 42) -> dict[str, Any]:
    recipe = "E00" if name == "B00" else name
    return dict(
        recipe=recipe,
        seed=seed,
        inputs=CFG["recipes"][recipe],
        training=CFG["training"],
        architecture=CFG["architecture"],
    )


def load() -> tuple[Images, Images, np.ndarray]:
    train = read_images(training=True)
    test = read_images(training=False)
    return train, test, make_folds(train, set.union(*pairs(train.bands)))


def inspect_inputs(rec: CheckRecorder, train: Images, test: Images, folds: np.ndarray) -> None:
    def identity() -> dict[str, object]:
        if (
            train.identity() != META["train"]["identity"]
            or test.identity() != META["test"]["identity"]
        ):
            raise ValueError("入力対応")
        return {"train": len(train.ids), "test": len(test.ids)}

    def isolation() -> dict[str, object]:
        edges = set.union(*pairs(train.bands))
        checked_splits(train, edges, folds)
        return {"edges": len(edges)}

    def classes() -> dict[str, object]:
        splits = checked_splits(train, set(), folds)
        assert train.labels is not None
        return {"positive": [int(train.labels[v].sum()) for _, v in splits]}

    for name, check in [
        ("image_angle_label_identity", identity),
        ("duplicate_component_disjoint", isolation),
        ("both_classes_each_fold", classes),
    ]:
        rec.run(
            name, kind="invariant", boundary="feature_build", subject_hashes=SUBJECT, check=check
        )


def inspect_features(
    rec: CheckRecorder,
    train: Images,
    target: Images,
    blocks: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict[str, Any],
) -> None:
    def scaling() -> None:
        for tr, _ in blocks:
            s = fit_scaling(train, tr)
            obs = train.angles[tr]
            obs = obs[np.isfinite(obs)]
            np.testing.assert_allclose(
                [s.mean_angle, s.std_angle, s.median_angle], [obs.mean(), obs.std(), np.median(obs)]
            )
            b = train.bands[tr]
            for i, pixels in enumerate((b[:, 0], b[:, 1], b[:, 0] - b[:, 1])):
                np.testing.assert_allclose(
                    [s.mean.flat[i], s.std.flat[i]],
                    [pixels.mean(dtype=float), pixels.std(dtype=float)],
                )

    def mask() -> None:
        flags = cfg["inputs"]
        for tr, va in blocks:
            s = fit_scaling(train, tr)
            for rows, idx in ((train, tr), (target, va)):
                x, a = transform(rows, idx, s, cfg["recipe"])
                b = rows.bands[idx]
                for i, pixels in enumerate((b[:, 0], b[:, 1], b[:, 0] - b[:, 1])):
                    expected = (
                        (pixels - s.mean.flat[i]) / s.std.flat[i]
                        if flags["image" if i < 2 else "difference"]
                        else 0
                    )
                    np.testing.assert_allclose(x[:, i], expected, rtol=1e-6)
                angle = np.nan_to_num(rows.angles[idx], nan=s.median_angle)
                np.testing.assert_allclose(
                    a[:, 0],
                    (angle - s.mean_angle) / s.std_angle if flags["angle"] else 0,
                    rtol=1e-6,
                )

    for name, check in [
        ("scaling_and_imputation_train_only", scaling),
        ("recipe_channel_and_angle_mask", mask),
    ]:
        rec.run(
            name, kind="invariant", boundary="feature_build", subject_hashes=SUBJECT, check=check
        )


def independent(
    train: Images,
    tr: np.ndarray,
    va: np.ndarray,
    cfg: dict[str, Any],
    aug: Augment | None = None,
    *,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    assert train.labels is not None
    y = train.labels.copy()
    y[va] = 1 - y[va]
    changed = replace(train, labels=y)
    raw, stats = fit_predict(train, train, tr, va, cfg, aug, device=device)
    other, control = fit_predict(changed, changed, tr, va, cfg, aug, device=device)
    if stats != control or not np.array_equal(raw, other):
        raise ValueError("検証ラベル依存")
    return raw, {**stats, "logits": array_sha256(raw), "perturbed": array_sha256(other)}


def probabilities(rec: CheckRecorder, raw: np.ndarray, n: int) -> np.ndarray:
    def finite() -> dict[str, object]:
        if raw.shape != (n,) or not np.isfinite(raw).all():
            raise ValueError("生 logits 不正")
        return {"min": float(raw.min()), "max": float(raw.max())}

    out = np.empty(n)

    def convert() -> None:
        finite()
        out[:] = expit(raw)
        validate_probability(out, n)

    for name, check in [("raw_logits_finite", finite), ("pre_postprocess", convert)]:
        rec.run(
            name, kind="invariant", boundary="pre_postprocess", subject_hashes=SUBJECT, check=check
        )
    return out


def run(
    data: tuple[Images, Images, np.ndarray],
    name: str,
    seed: int = 42,
    attempt: str = "",
    *,
    aug: Augment | None = None,
    extra: tuple[str, ...] = (),
) -> None:
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    cfg = config(name if aug is None else "E00", seed)
    if aug is not None:
        cfg["augmentation"] = aug.__name__
    if seed != 42:
        if seed not in DIAG["training_seeds"] or name not in DIAG["recipes"]:
            raise ValueError("診断計画外")
        name = DIAG["run_pattern"].format(recipe=name, seed=seed)
    plan = (
        PLAN
        if name in PLAN.candidates
        else BASE
        if name == "B00"
        else SelectionPlan((name,), 0, {**CFG, "diagnostic": cfg})
    )
    if attempt:
        plan = replace(plan, candidates=tuple(f"{k}-{attempt}" for k in plan.candidates))
        name += "-" + attempt
    train, test, folds = data
    y = train.labels
    assert y is not None
    spec = source(cfg, extra)
    with reserve_cv(STORE, name, spec, {}, plan) as (reservation, before):
        rec = before.recorder
        assert rec is not None
        assess = assess_oof(train, test, folds)
        inspect_inputs(rec, train, test, folds)
        splits = checked_splits(train, set.union(*pairs(train.bands)), folds)
        inspect_features(rec, train, train, splits, cfg)
        raw = np.full(len(y), np.nan)
        stats = []

        def predict() -> dict[str, object]:
            for tr, va in splits:
                raw[va], info = independent(train, tr, va, cfg, aug)
                stats.append(info)
                print(name, len(stats), round(time.perf_counter() - start, 2), flush=True)
            return {"folds": len(stats), "logits": array_sha256(raw)}

        rec.run(
            "outer_validation_label_independence",
            kind="invariant",
            boundary="feature_build",
            subject_hashes=SUBJECT,
            check=predict,
        )
        oof = probabilities(rec, raw, len(y))
        gpu = torch.cuda.max_memory_reserved() / 2**20
        elapsed = time.perf_counter() - start
        if gpu > 12288 or elapsed > 7200:
            raise RuntimeError("計算予算超過")

        def write(path: Path) -> None:
            np.save(path / "oof.npy", oof)
            (path / "checks.json").write_text(
                json.dumps(dict(folds=stats, gpu_mb=gpu), allow_nan=False), "utf8"
            )

        note = (
            cfg.get("augmentation")
            or {
                "E00": "元画像のみ",
                "E01": "差を追加",
                "E02": "角度を追加",
                "E03": "差に角度を追加",
                "E04": "角度のみ",
            }[cfg["recipe"]]
        )
        record = ExperimentRecord(
            competition_id=ROOT.name[4:],
            run_id=name,
            metric="LogLoss",
            greater_is_better=False,
            data_version="statoil-v1",
            data_hash=HASH,
            split_version=CFG["split_version"],
            split_hash=META["split_sha256"],
            seed=seed,
            hypothesis=note,
            changed_one_thing=note,
            model="CNN",
            params=cfg,
            fold_scores=[log_loss(y[v], oof[v]) for _, v in splits],
            oof_score=log_loss(y, oof),
            runtime_sec=elapsed,
            peak_memory_mb=peak_memory_mb(),
            code_version=code_version(ROOT.parents[1]),
        )
        publish_gated_cv(
            STORE,
            reservation,
            record,
            write,
            source=spec,
            before_training=before,
            assess=assess,
            artifact_contract=CONTRACT,
        )
        print(name, record.oof_score, gpu, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", nargs="+", choices=[*CFG["recipes"], "B00"], required=True)
    parser.add_argument("--seed", nargs="+", type=int, default=[42])
    parser.add_argument("--attempt", default="")
    args = parser.parse_args()
    setup()
    data = load()
    for seed in args.seed:
        for recipe in args.recipe:
            run(data, recipe, seed, args.attempt)
