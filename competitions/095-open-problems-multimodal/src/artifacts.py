"""#095 の成果物契約（CITE OOF/Test、Multiome 低ランク OOF/Test/基底・学習証跡）。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from inputs import ROOT

from kumite.contracts import ArraySchema, ArtifactContract, JsonSchema, NpzSchema, ValidatorContract
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

CITE_OOF = "cite_oof.npy"
CITE_RAW = "cite_raw.npy"
CITE_TEST = "cite_test.npy"
CITE_TEST_FOLDS_RAW = "cite_test_folds_raw.npy"
MULTI_OOF_Z = "multi_oof_z.npy"
MULTI_TEST_Z = "multi_test_z.npy"
MULTI_BASIS = "multi_basis.npz"
SUMMARY_JSON = "summary.json"
MODELS_BUNDLE = "models.npz"


def validate_model_bundle(path: Path, settings: Mapping[str, object]) -> Mapping[str, str]:
    """保存されたモデル束 (.npz) に期待するキーが揃い、すべて有限配列であることを検証する。"""
    expected = settings["expected_keys"]
    if not isinstance(expected, list):
        raise ValueError("expected_keys が list ではありません")
    with np.load(path) as data:
        keys = sorted(data.files)
        if keys != sorted(str(k) for k in expected):
            raise ValueError(f"モデル束のキーが期待と異なります: got={keys}, expected={expected}")
        for key in keys:
            arr = data[key]
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"モデル束 {key} に NaN/Inf が含まれています")
    return {path.name: file_sha256(path)}


def cv_artifact_contract(
    *,
    n_cite_train: int,
    n_cite_test: int,
    n_cite_targets: int,
    n_multi_train: int,
    n_multi_test: int,
    n_multi_targets: int,
    n_folds: int,
    multi_target_k: int,
    expected_model_keys: list[str] | None = None,
) -> ArtifactContract:
    """CV run が公開する全成果物のスキーマ・役割契約を構築する。"""
    rules: dict[str, object] = {
        CITE_OOF: ArraySchema(shape=(n_cite_train, n_cite_targets), dtype="float32", finite="all"),
        CITE_RAW: ArraySchema(shape=(n_cite_train, n_cite_targets), dtype="float32", finite="all"),
        CITE_TEST: ArraySchema(shape=(n_cite_test, n_cite_targets), dtype="float32", finite="all"),
        CITE_TEST_FOLDS_RAW: ArraySchema(
            shape=(n_folds, n_cite_test, n_cite_targets), dtype="float32", finite="all"
        ),
        MULTI_OOF_Z: ArraySchema(
            shape=(n_multi_train, multi_target_k), dtype="float32", finite="all"
        ),
        MULTI_TEST_Z: ArraySchema(
            shape=(n_folds, n_multi_test, multi_target_k), dtype="float32", finite="all"
        ),
        MULTI_BASIS: NpzSchema(
            members={
                "components": ArraySchema(
                    shape=(n_folds, multi_target_k, n_multi_targets),
                    dtype="float32",
                    finite="all",
                ),
                "means": ArraySchema(
                    shape=(n_folds, n_multi_targets),
                    dtype="float32",
                    finite="all",
                ),
                "train_indices_hashes": ArraySchema(shape=(n_folds,), dtype="<U64", finite="all"),
                "basis_hashes": ArraySchema(shape=(n_folds,), dtype="<U64", finite="all"),
            }
        ),
        SUMMARY_JSON: JsonSchema(
            required_keys=(
                "cite_folds",
                "multi_folds",
                "multi_full_folds",
                "combined_folds",
                "cite_oof",
                "multi_oof",
                "multi_full_oof",
                "combined_oof",
            ),
            root_type="object",
        ),
    }
    roles: dict[str, str] = {
        CITE_OOF: "oof",
        MULTI_OOF_Z: "oof",
    }
    if expected_model_keys is not None:
        validator = ValidatorContract(
            validator_id="multimodal_model_bundle_v1",
            validate=validate_model_bundle,
            source=SourceSpec(
                ROOT,
                ("src/artifacts.py", "src/inputs.py"),
                {"kind": "multimodal_model_bundle_v1"},
                import_roots=("src",),
            ),
            settings={"expected_keys": sorted(expected_model_keys)},
        )
        rules[MODELS_BUNDLE] = validator
        roles[MODELS_BUNDLE] = "model"

    return ArtifactContract(rules=rules, allow_extra=False, roles=roles)  # type: ignore[arg-type]
