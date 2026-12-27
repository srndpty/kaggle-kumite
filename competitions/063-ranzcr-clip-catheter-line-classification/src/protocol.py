"""実データ監査を前提とする選定計画。"""

import json
from pathlib import Path
from typing import Any

from audit import audit
from design import FOLDS, LABELS, ROOT, SEED

from kumite.provenance import file_sha256
from kumite.quality_gates import SelectionPlan, SourceSpec

WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def plan_from_audit(path: Path) -> SelectionPlan:
    audit: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if audit["labels"] != list(LABELS) or len(audit["folds"]) != FOLDS:
        raise ValueError("監査結果のラベルまたは分割が不一致")
    return SelectionPlan(
        ("E00", "E02", "E01", "E03"),
        tolerance=0.001,
        configuration={
            "architecture": "resnet18",
            "weights_sha256": WEIGHTS_SHA256,
            "weights_origin": "local_observed",
            "audit_sha256": file_sha256(path),
            "split_version": "patient-jpeg-v1",
            "split_hash": audit["split_sha256"],
            "seed": SEED,
            "folds": FOLDS,
            "labels": list(LABELS),
            "metric": "macro_roc_auc",
            "loss": "BCEWithLogitsLoss",
            "positive_weight": "sqrt(n_negative/n_positive) per training fold",
            "rare": audit["rare"],
            "abnormal": [x for x in LABELS if x.endswith(" - Abnormal")],
            "recipes": {
                name: {"size": size, "weighted": weighted}
                for name, size, weighted in (
                    ("E00", 384, False),
                    ("E01", 640, False),
                    ("E02", 384, True),
                    ("E03", 640, True),
                )
            },
            "resize": "aspect_preserving_pad",
            "interpolation": "bilinear",
            "pad_value": 0,
            "normalization": "ImageNet RGB",
            "optimizer": "AdamW",
            "lr": 0.0003,
            "weight_decay": 0.01,
            "epochs": 5,
            "batch": 16,
            "accumulation": 2,
            "amp": True,
            "augmentation": "none",
            "export": {
                "policy": "cv_fold_ensemble_from_sealed_checkpoints",
                "checkpoint": "last_epoch",
                "folds": [0, 1, 2],
                "aggregation": "mean_probability",
                "inference_precision": "float32",
                "tta": False,
                "fallback": "fail_closed",
            },
            "bootstrap": {
                "invalid": "skip_and_count",
                "unit": "patient_jpeg_component",
                "repetitions": 1000,
                "seed": SEED,
                "threshold": 0.001,
            },
        },
    )


def plan_dict(plan: SelectionPlan) -> dict[str, Any]:
    return {
        "candidates": list(plan.candidates),
        "tolerance": plan.tolerance,
        "configuration": plan.configuration,
    }


def verify_inputs(root: Path = ROOT) -> SelectionPlan:
    """学習前に CSV・JPEG から監査と選定計画を再構成して突き合わせる。"""
    path = root / "audit-r2.json"
    observed = audit(root / "data")
    if observed != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("原本または分割が監査と不一致")
    plan = plan_from_audit(path)
    if json.loads((root / "selection-plan.json").read_text(encoding="utf-8")) != plan_dict(plan):
        raise ValueError("選定計画が不一致")
    return plan


def source_spec(plan: SelectionPlan) -> SourceSpec:
    files = (
        "quality-gates.toml",
        "selection-plan.json",
        "audit-r2.json",
        "src/design.py",
        "src/audit.py",
        "src/protocol.py",
    )
    shared = (
        "__init__",
        "checks",
        "contracts",
        "crossfit",
        "experiments",
        "paths",
        "provenance",
        "quality_gates",
        "runs",
        "source_audit",
        "group_folds",
        "multilabel_folds",
        "ranking",
    )
    return SourceSpec(
        ROOT.parents[1],
        (
            "uv.lock",
            *(f"src/kumite/{module}.py" for module in shared),
            *(f"competitions/{ROOT.name}/{p}" for p in files),
        ),
        dict(plan.configuration or {}),
        import_roots=("src", f"competitions/{ROOT.name}/src"),
    )


if __name__ == "__main__":
    plan = plan_from_audit(ROOT / "audit-r2.json")
    with (ROOT / "selection-plan.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(
            plan_dict(plan),
            f,
            indent=2,
        )
        f.write("\n")
