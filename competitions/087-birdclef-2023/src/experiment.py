"""#087 BirdCLEF 2023 の Quality Gate v3 実験入口。

主なコマンド:
- `--prepare-cache [--plan selection.toml]`
- `--recipe <E00..E05> [--attempt r1] [--plan selection.toml]`
- `--select [--plan selection.toml] [--receipt outputs/selection-p4.json]`
- `--export <F00> --receipt <outputs/selection-p4.json> [--plan selection.toml]`
- `--verify-cv <run_id> [--plan selection.toml]`
- `--verify-export <export_id> --receipt <outputs/selection-p4.json> [--plan selection.toml]`
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import tempfile
import time
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from data import (
    BirdClefDatasetBundle,
    CacheConfig,
    build_mel_basis,
    compute_domain_weights,
    is_east_africa,
    load_or_build_dataset,
    soundscape_to_window_mels,
    submission_table_schema,
)
from export import (
    BUNDLE_FILENAME,
    execute_submission_notebook_locally,
    write_and_validate_submission_notebook,
)
from metric import padded_cmap, per_class_padded_ap, verify_padded_cmap5_exact
from model import (
    CommonConfig,
    RecipeConfig,
    assert_finite_logits,
    fit_predict_fold,
    fit_temperature_on_train,
    logits_to_probs,
    reload_and_predict_logits_and_probs,
    reload_and_predict_probs,
    save_fold_bundle,
)
from numpy.typing import NDArray
from split import verify_author_and_audio_disjoint

from kumite.checks import check_label_independence
from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    JsonSchema,
    ValidatorContract,
)
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    AssessOOF,
    ExecutionContract,
    Selection,
    SelectionPlan,
    SourceSpec,
    audit_cv_run,
    audit_export,
    publish_export,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PLAN_NAME = "selection.toml"
_ATTEMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")

SOURCE_FILES: tuple[str, ...] = (
    "quality-gates.toml",
    "src/data.py",
    "src/experiment.py",
    "src/export.py",
    "src/metric.py",
    "src/model.py",
    "src/split.py",
)

EXPORT_ONLY_FILES: tuple[str, ...] = ()

VALIDATOR_SOURCE_FILES: tuple[str, ...] = (
    "src/data.py",
    "src/experiment.py",
    "src/export.py",
    "src/metric.py",
    "src/model.py",
    "src/split.py",
)


@dataclass(frozen=True)
class PlanBundle:
    plan_file: str
    split_version: str
    metric: str
    higher_is_better: bool
    score_basis: Literal["pooled", "mean_fold"]
    tolerance: float
    candidates: tuple[str, ...]
    common: CommonConfig
    recipes: dict[str, RecipeConfig]

    def to_selection_plan(self, *, attempt: str | None = None) -> SelectionPlan:
        cand_ids = tuple(format_run_id(cid, attempt) for cid in self.candidates)
        config: dict[str, Any] = {
            "plan_file": self.plan_file,
            "split_version": self.split_version,
            "metric": self.metric,
            "common": self.common.to_dict(),
            "recipes": {k: v.to_dict() for k, v in self.recipes.items()},
        }
        return SelectionPlan(
            candidates=cand_ids,
            tolerance=self.tolerance,
            score_basis=self.score_basis,
            configuration=config,
        )


def format_run_id(recipe_id: str, attempt: str | None = None) -> str:
    if not attempt:
        return recipe_id
    if not _ATTEMPT_RE.fullmatch(attempt):
        raise ValueError(f"不正な attempt 名です: {attempt}")
    return f"{recipe_id}-{attempt}"


def parse_recipe_and_attempt(
    run_id: str, recipes: Mapping[str, RecipeConfig]
) -> tuple[str, str | None]:
    if run_id in recipes:
        return run_id, None
    if "-" in run_id:
        prefix, suffix = run_id.split("-", 1)
        if prefix in recipes and _ATTEMPT_RE.fullmatch(suffix):
            return prefix, suffix
    raise KeyError(f"run_id からレシピを解決できません: {run_id}")


def load_plan_bundle(comp_dir: Path, plan_file: str = DEFAULT_PLAN_NAME) -> PlanBundle:
    raw = tomllib.loads((comp_dir / plan_file).read_text(encoding="utf-8"))
    common_raw = dict(raw["common"])
    common = CommonConfig(**common_raw)
    recipes: dict[str, RecipeConfig] = {}
    for rec_id, rec_raw in raw["recipes"].items():
        recipes[str(rec_id)] = RecipeConfig(recipe_id=str(rec_id), **dict(rec_raw))
    raw_basis = str(raw.get("score_basis", "pooled"))
    if raw_basis not in ("pooled", "mean_fold"):
        raise ValueError(f"Unsupported score_basis: {raw_basis}")
    score_basis: Literal["pooled", "mean_fold"] = raw_basis
    return PlanBundle(
        plan_file=plan_file,
        split_version=str(raw["split_version"]),
        metric=str(raw["metric"]),
        higher_is_better=bool(raw["higher_is_better"]),
        score_basis=score_basis,
        tolerance=float(raw["tolerance"]),
        candidates=tuple(str(c) for c in raw["candidates"]),
        common=common,
        recipes=recipes,
    )


def cache_config_from_common(common: CommonConfig) -> CacheConfig:
    return CacheConfig(
        sample_rate=common.sample_rate,
        n_mels=common.n_mels,
        n_fft=common.n_fft,
        hop_length=common.hop_length,
        fmin=common.fmin,
        fmax=common.fmax,
        cache_seconds=common.cache_seconds,
        window_seconds=common.window_seconds,
    )


def _validate_torch_bundle_file(path: Path) -> Mapping[str, str]:
    """PyTorch モデルバンドル `.pt` の読み取り専用バリデータ（トップレベル関数）。"""
    payload: Any = torch.load(path, map_location="cpu", weights_only=False)
    required = ("backbone_name", "head_type", "species", "fold_states", "fold_temperatures")
    if not isinstance(payload, dict) or any(k not in payload for k in required):
        raise ValueError(f"不正なモデルバンドル構造です: {path}")
    folds = payload["fold_states"]
    temps = payload["fold_temperatures"]
    if not isinstance(folds, list) or not folds or len(folds) != len(temps):
        raise ValueError(f"モデルバンドルの folds/temperatures が不正です: {path}")
    return {path.name: file_sha256(path)}


def build_torch_bundle_validator() -> ValidatorContract:
    return ValidatorContract(
        validator_id="birdclef087_torch_bundle_v1",
        validate=_validate_torch_bundle_file,
        source=SourceSpec(
            root=COMPETITION_DIR,
            files=VALIDATOR_SOURCE_FILES,
            settings={"kind": "birdclef087_torch_bundle_v1"},
            import_roots=("src",),
        ),
    )


def _validate_notebook_file(path: Path) -> Mapping[str, str]:
    """生成済み submit.ipynb の JSON 構造・Python 構文を検査するトップレベル関数。"""
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells")
    if not isinstance(cells, list) or len(cells) != 1:
        raise ValueError(f"不正な Notebook セル数です: {path}")
    source = "".join(cells[0].get("source", []))
    compile(source, str(path), "exec")
    return {path.name: file_sha256(path)}


def build_notebook_validator() -> ValidatorContract:
    return ValidatorContract(
        validator_id="birdclef087_notebook_v1",
        validate=_validate_notebook_file,
        source=SourceSpec(
            root=COMPETITION_DIR,
            files=VALIDATOR_SOURCE_FILES,
            settings={"kind": "birdclef087_notebook_v1"},
            import_roots=("src",),
        ),
    )


def build_execution_contract(
    dataset: BirdClefDatasetBundle,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    split_version: str,
    plan_file: str,
) -> ExecutionContract:
    return ExecutionContract(
        data_hash=dataset.data_hash,
        training={
            "plan_file": plan_file,
            "split_version": split_version,
            "common": common.to_dict(),
            "recipe": recipe.to_dict(),
            "cache_manifest_sha256": str(dataset.cache_receipt["manifest_sha256"]),
            "retrain_policy": {
                "mode": "fold_bagged_export",
                "description": "CV で学習・保存した 5-fold モデル群をそのまま export し、再ロードパリティと CPU Notebook 二重実行経路パリティを検証する",
            },
        },
    )


def build_source_spec(
    comp_dir: Path,
    dataset: BirdClefDatasetBundle,
    recipe: RecipeConfig,
    common: CommonConfig,
    *,
    split_version: str,
    plan_file: str,
) -> SourceSpec:
    execution = build_execution_contract(
        dataset,
        recipe,
        common,
        split_version=split_version,
        plan_file=plan_file,
    )
    return SourceSpec(
        root=comp_dir,
        files=SOURCE_FILES,
        settings={
            "plan_file": plan_file,
            "split_version": split_version,
            "common": common.to_dict(),
            "recipe": recipe.to_dict(),
            "data_hash": dataset.data_hash,
            "split_hash": dataset.split_hash,
        },
        import_roots=("src",),
        execution=execution,
    )


def build_cv_artifact_contract(
    comp_dir: Path,
    *,
    n_train: int,
    n_classes: int,
    n_test_windows: int,
) -> ArtifactContract:
    rules: dict[str, Any] = {
        "oof.npy": ArraySchema(
            shape=(n_train, n_classes),
            dtype="float32",
            min_value=0.0,
            max_value=1.0,
        ),
        "test_pred.npy": ArraySchema(
            shape=(n_test_windows, n_classes),
            dtype="float32",
            min_value=0.0,
            max_value=1.0,
        ),
        BUNDLE_FILENAME: build_torch_bundle_validator(),
        "diagnostics.json": JsonSchema(
            required_keys=(
                "oof_padded_cmap5",
                "fold_scores",
                "fold_temperatures",
                "east_africa_padded_cmap5",
                "rare_class_mean_ap",
                "common_class_mean_ap",
                "elapsed_sec",
            )
        ),
    }
    return ArtifactContract(
        rules=rules,
        roles={BUNDLE_FILENAME: "model"},
        allow_extra=False,
    )


def build_export_artifact_contract(
    comp_dir: Path,
    *,
    species: tuple[str, ...],
    n_test_windows: int,
) -> ArtifactContract:
    return ArtifactContract(
        rules={
            BUNDLE_FILENAME: build_torch_bundle_validator(),
            "submission.csv": submission_table_schema(species, n_test_windows),
            "submit.ipynb": build_notebook_validator(),
            "kernel-metadata.json": JsonSchema(
                required_keys=(
                    "id",
                    "title",
                    "code_file",
                    "language",
                    "kernel_type",
                    "is_private",
                    "enable_gpu",
                    "enable_internet",
                    "competition_sources",
                )
            ),
            "export_meta.json": JsonSchema(
                required_keys=(
                    "winner_run_id",
                    "backbone_name",
                    "head_type",
                    "bundle_sha256",
                    "n_test_windows",
                    "cpu_inference_sec",
                )
            ),
        },
        roles={
            BUNDLE_FILENAME: "model",
            "submission.csv": "submission",
        },
        allow_extra=False,
    )


def make_oof_assessor(dataset: BirdClefDatasetBundle) -> AssessOOF:
    """保存済み `oof.npy` から fold 別および全 OOF の padded cMAP5 を再計算する。"""
    y_true = dataset.primary_targets
    expected_shape = (len(dataset.train_df), len(dataset.species))

    def _assess(
        get_artifact: Any,
        record: ExperimentRecord,
    ) -> tuple[list[float], float]:
        if record.data_hash != dataset.data_hash:
            raise ValueError(
                f"data_hash mismatch: record={record.data_hash} != current={dataset.data_hash}"
            )
        if record.split_hash != dataset.split_hash:
            raise ValueError(
                f"split_hash mismatch: record={record.split_hash} != current={dataset.split_hash}"
            )
        oof_path = get_artifact("oof.npy")
        oof = np.load(oof_path)
        if oof.shape != expected_shape or oof.dtype != np.float32:
            raise ValueError(f"Unexpected oof.npy shape/dtype: {oof.shape} / {oof.dtype}")
        if not np.all(np.isfinite(oof)):
            raise ValueError("oof.npy contains NaN or Inf")
        if float(oof.min()) < 0.0 or float(oof.max()) > 1.0:
            raise ValueError("oof.npy out of [0, 1]")

        fold_scores = [
            padded_cmap(y_true[va_idx], oof[va_idx], padding_factor=5)
            for _, va_idx in dataset.splits
        ]
        overall = padded_cmap(y_true, oof, padding_factor=5)
        return fold_scores, overall

    return _assess


def _run_postprocess_label_independence_check(dataset: BirdClefDatasetBundle) -> dict[str, Any]:
    """外側学習 fold のみで温度較正を決める処理が検証ラベルに非依存であることを検査する。"""
    n_rows = len(dataset.train_df)
    n_classes = len(dataset.species)
    rng = np.random.default_rng(123)
    synth_logits = rng.normal(0.0, 1.5, size=(n_rows, n_classes)).astype(np.float32)

    # 先頭 1 fold の小規模サブセットで高速にラベル独立性を検証
    tr_idx, va_idx = dataset.splits[0]
    tr_sub = tr_idx[: min(512, len(tr_idx))]
    va_sub = va_idx[: min(128, len(va_idx))]
    subset_idx = np.concatenate([tr_sub, va_sub])
    local_tr = np.arange(len(tr_sub), dtype=np.int64)
    local_va = np.arange(len(tr_sub), len(subset_idx), dtype=np.int64)

    sub_logits = synth_logits[subset_idx]
    sub_targets = dataset.primary_targets[subset_idx]

    y_perturbed = sub_targets.copy()
    y_perturbed[local_va] = 1 - y_perturbed[local_va]

    def _build_val_probs(y_all: NDArray[np.uint8]) -> tuple[NDArray[np.float32]]:
        temp = fit_temperature_on_train(sub_logits[local_tr], y_all[local_tr])
        return (logits_to_probs(sub_logits[local_va], temperature=temp),)

    check_label_independence(_build_val_probs, sub_targets, y_perturbed)
    return {"checked_train_rows": len(tr_sub), "checked_val_rows": len(va_sub)}


def _record_common_invariants(
    recorder: CheckRecorder,
    dataset: BirdClefDatasetBundle,
) -> None:
    """CV と export の両方で必須の 3 件のドメイン不変条件を実行・記録する。"""
    recorder.run(
        "split_author_and_audio_disjoint",
        kind="invariant",
        boundary="prepare",
        subject_hashes={
            "data_hash": dataset.data_hash,
            "split_hash": dataset.split_hash,
        },
        check=lambda: verify_author_and_audio_disjoint(
            dataset.splits,
            dataset.train_df["author"].astype(str).tolist(),
            dataset.audio_hashes,
        ),
    )
    recorder.run(
        "padded_cmap5_exact",
        kind="invariant",
        boundary="cv_publish",
        subject_hashes={"data_hash": dataset.data_hash},
        check=verify_padded_cmap5_exact,
    )
    recorder.run(
        "postprocess_label_independence",
        kind="invariant",
        boundary="pre_postprocess",
        subject_hashes={
            "data_hash": dataset.data_hash,
            "split_hash": dataset.split_hash,
        },
        check=lambda: _run_postprocess_label_independence_check(dataset),
    )


def _select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _verify_notebook_execution_path_parity(
    *,
    comp_dir: Path,
    dataset: BirdClefDatasetBundle,
    cache_cfg: CacheConfig,
    bundle_path: Path,
    backbone_name: str,
    head_type: str,
    expected_ids: list[str],
    local_probs: NDArray[np.float32],
    recorder: CheckRecorder,
    boundary: Any = "cv_publish",
    notebook_dir: Path | None = None,
    subject_paths: Mapping[str, Path] | None = None,
) -> None:
    """生成した submit.ipynb をローカル実行し、ローカル Python 推論経路との数値パリティを検証する。"""
    with tempfile.TemporaryDirectory() as tmp_root_str:
        mock_root = Path(tmp_root_str)
        if notebook_dir is None:
            nb_dir = mock_root / "nb_stage"
            write_and_validate_submission_notebook(
                nb_dir,
                species=dataset.species,
                bundle_sha256=file_sha256(bundle_path),
                cache_config=cache_cfg.to_dict(),
                backbone_name=backbone_name,
                head_type=head_type,
                kernel_id="shion5/kumite-087-parity",
                title="kumite-087-parity",
            )
            nb_path = nb_dir / "submit.ipynb"
        else:
            nb_path = notebook_dir / "submit.ipynb"

        mock_comp = mock_root / "birdclef-2023"
        mock_sc = mock_comp / "test_soundscapes"
        mock_sc.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            comp_dir / "data" / "sample_submission.csv",
            mock_comp / "sample_submission.csv",
        )
        for p in dataset.test_soundscape_paths:
            shutil.copy2(p, mock_sc / p.name)
        mock_model = mock_root / "model_pkg"
        mock_model.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle_path, mock_model / BUNDLE_FILENAME)

        nb_csv = mock_root / "nb_submission.csv"
        nb_ids, nb_probs = execute_submission_notebook_locally(
            nb_path,
            mock_input_root=mock_root,
            out_csv=nb_csv,
        )
        if nb_ids != expected_ids:
            raise ValueError("Notebook 推論経路の row_id がローカル経路と一致しません")

    recorder.verify_parity(
        "execution_path_parity",
        boundary=boundary,
        left=local_probs,
        right=nb_probs,
        left_label="local_probs",
        right_label="notebook_cpu_probs",
        atol=1e-3,
        rtol=1e-3,
        subject_hashes={
            "data_hash": dataset.data_hash,
            "bundle_sha256": file_sha256(bundle_path),
        },
        subject_paths=dict(subject_paths) if subject_paths is not None else None,
    )


def _extract_test_soundscape_mels(
    dataset: BirdClefDatasetBundle,
    cache_cfg: CacheConfig,
) -> tuple[list[str], NDArray[np.float32]]:
    mel_basis = build_mel_basis(
        sample_rate=cache_cfg.sample_rate,
        n_fft=cache_cfg.n_fft,
        n_mels=cache_cfg.n_mels,
        fmin=cache_cfg.fmin,
        fmax=cache_cfg.fmax,
    )
    all_ids: list[str] = []
    all_mels: list[NDArray[np.float32]] = []
    for audio_path in dataset.test_soundscape_paths:
        ids, mels = soundscape_to_window_mels(audio_path, cache_cfg, mel_basis)
        all_ids.extend(ids)
        all_mels.append(mels)
    if not all_mels:
        raise ValueError("test_soundscapes/*.ogg が見つかりません")
    return all_ids, np.concatenate(all_mels, axis=0)


def run_prepare_cache(
    comp_dir: Path,
    *,
    plan_file: str = DEFAULT_PLAN_NAME,
) -> BirdClefDatasetBundle:
    bundle = load_plan_bundle(comp_dir, plan_file)
    cache_cfg = cache_config_from_common(bundle.common)
    return load_or_build_dataset(
        comp_dir,
        cache_cfg,
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
    )


def run_cv_recipe(
    comp_dir: Path,
    recipe_id: str,
    *,
    attempt: str | None = None,
    plan_file: str = DEFAULT_PLAN_NAME,
) -> ExperimentRecord:
    """指定レシピを Quality Gate v3 (`reserve_cv` -> `publish_gated_cv`) で学習・公開する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    if recipe_id not in bundle.recipes:
        raise KeyError(f"未定義のレシピです: {recipe_id}")
    recipe = bundle.recipes[recipe_id]
    run_id = format_run_id(recipe_id, attempt)
    store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)
    cache_cfg = cache_config_from_common(bundle.common)

    pre_dataset = load_or_build_dataset(
        comp_dir,
        cache_cfg,
        n_folds=bundle.common.n_folds,
        seed=bundle.common.seed,
    )
    source = build_source_spec(
        comp_dir,
        pre_dataset,
        recipe,
        bundle.common,
        split_version=bundle.split_version,
        plan_file=plan_file,
    )
    test_ids, test_mels = _extract_test_soundscape_mels(pre_dataset, cache_cfg)
    cv_contract = build_cv_artifact_contract(
        comp_dir,
        n_train=len(pre_dataset.train_df),
        n_classes=len(pre_dataset.species),
        n_test_windows=len(test_ids),
    )

    device = _select_device()
    t0 = time.perf_counter()

    with reserve_cv(store, run_id, source, {}, plan) as (reservation, start):
        recorder = start.recorder
        assert recorder is not None
        dataset = load_or_build_dataset(
            comp_dir,
            cache_cfg,
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
            recorder=recorder,
        )
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": str(dataset.cache_receipt["manifest_sha256"])},
            check=lambda: {
                "name": cache_cfg.name,
                "cache_hit": bool(dataset.cache_receipt.get("cache_hit", False)),
            },
        )
        _record_common_invariants(recorder, dataset)

        n_train = len(dataset.train_df)
        n_classes = len(dataset.species)
        domain_weights = compute_domain_weights(dataset.train_df)
        oof_logits = np.full((n_train, n_classes), np.nan, dtype=np.float32)
        oof_probs = np.full((n_train, n_classes), np.nan, dtype=np.float32)
        fold_states: list[dict[str, torch.Tensor]] = []
        fold_temps: list[float] = []
        load_infos: list[dict[str, Any]] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(dataset.splits):
            state_cpu, va_logits, temp, load_info = fit_predict_fold(
                tr_mels=dataset.train_mels[tr_idx],
                tr_primary=dataset.primary_targets[tr_idx],
                tr_secondary=dataset.secondary_targets[tr_idx],
                tr_domain_weights=domain_weights[tr_idx],
                va_mels=dataset.train_mels[va_idx],
                common=bundle.common,
                recipe=recipe,
                fold_idx=fold_idx,
                device=device,
            )
            fold_states.append(state_cpu)
            fold_temps.append(temp)
            load_infos.append(load_info)
            oof_logits[va_idx] = va_logits
            oof_probs[va_idx] = logits_to_probs(va_logits, temperature=temp)

        # テスト環境録音への 5-fold 平均予測と Notebook 二重実行経路パリティ検証
        backbone_name = recipe.backbone_override or bundle.common.backbone
        head_type = recipe.head_type_override or bundle.common.head_type
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_bundle = Path(tmp_dir) / BUNDLE_FILENAME
            save_fold_bundle(
                tmp_bundle,
                backbone_name=backbone_name,
                head_type=head_type,
                species=dataset.species,
                fold_states=fold_states,
                fold_temperatures=fold_temps,
                cache_config=cache_cfg.to_dict(),
            )
            bundle_bytes = tmp_bundle.read_bytes()
            bundle_digest = file_sha256(tmp_bundle)
            recorder.register_asset_hashes({BUNDLE_FILENAME: bundle_digest})
            recorder.run(
                "model_load",
                kind="invariant",
                boundary="model_load",
                subject_hashes={BUNDLE_FILENAME: bundle_digest},
                check=lambda: {"folds_loaded": len(load_infos), "first_fold": load_infos[0]},
            )
            test_probs = reload_and_predict_probs(
                tmp_bundle,
                test_mels,
                crop_frames=cache_cfg.n_frames_window,
                device=torch.device("cpu"),
            )
            _verify_notebook_execution_path_parity(
                comp_dir=comp_dir,
                dataset=dataset,
                cache_cfg=cache_cfg,
                bundle_path=tmp_bundle,
                backbone_name=backbone_name,
                head_type=head_type,
                expected_ids=test_ids,
                local_probs=test_probs,
                recorder=recorder,
            )

        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": dataset.data_hash,
                "oof_logits": array_sha256(oof_logits),
            },
            check=lambda: {
                "oof_shape": list(
                    assert_finite_logits(oof_logits, expected_shape=(n_train, n_classes)).shape
                ),
            },
        )

        assess = make_oof_assessor(dataset)
        fold_scores = [
            padded_cmap(dataset.primary_targets[va_idx], oof_probs[va_idx], padding_factor=5)
            for _, va_idx in dataset.splits
        ]
        overall = padded_cmap(dataset.primary_targets, oof_probs, padding_factor=5)
        ea_mask = is_east_africa(dataset.train_df)
        ea_score = (
            padded_cmap(dataset.primary_targets[ea_mask], oof_probs[ea_mask], padding_factor=5)
            if bool(np.any(ea_mask))
            else float("nan")
        )
        cls_ap = per_class_padded_ap(dataset.primary_targets, oof_probs, padding_factor=5)
        cls_counts = dataset.primary_targets.sum(axis=0)
        rare_mask = cls_counts < 10
        common_mask = ~rare_mask
        elapsed_sec = float(time.perf_counter() - t0)

        diagnostics: dict[str, Any] = {
            "oof_padded_cmap5": overall,
            "fold_scores": fold_scores,
            "fold_temperatures": fold_temps,
            "east_africa_padded_cmap5": ea_score,
            "rare_class_mean_ap": float(np.mean(cls_ap[rare_mask])) if np.any(rare_mask) else 0.0,
            "common_class_mean_ap": float(np.mean(cls_ap[common_mask]))
            if np.any(common_mask)
            else 0.0,
            "elapsed_sec": elapsed_sec,
        }

        def write_outputs(stage_dir: Path) -> None:
            np.save(stage_dir / "oof.npy", oof_probs)
            np.save(stage_dir / "test_pred.npy", test_probs)
            (stage_dir / BUNDLE_FILENAME).write_bytes(bundle_bytes)
            (stage_dir / "diagnostics.json").write_text(
                json.dumps(diagnostics, indent=2, sort_keys=True), encoding="utf-8"
            )

        record = ExperimentRecord(
            competition_id=comp_dir.name,
            run_id=run_id,
            created_at=datetime.now(UTC).isoformat(),
            metric=bundle.metric,
            greater_is_better=bundle.higher_is_better,
            data_version=cache_cfg.name,
            data_hash=dataset.data_hash,
            split_version=bundle.split_version,
            split_hash=dataset.split_hash,
            seed=bundle.common.seed,
            hypothesis=recipe.description,
            changed_one_thing=recipe.description,
            model=f"{backbone_name}:{head_type}",
            params=recipe.to_dict(),
            fold_scores=fold_scores,
            oof_score=overall,
            runtime_sec=elapsed_sec,
            code_version=code_version(REPO_ROOT),
            inputs={},
            artifacts={},
        )

        valid_mask = np.ones((n_train, n_classes), dtype=bool)
        publish_gated_cv(
            store,
            reservation,
            record,
            write_outputs,
            source=source,
            before_training=start,
            assess=assess,
            artifact_contract=cv_contract,
            valid_masks={"oof.npy": valid_mask},
        )
        return record


def run_select(
    comp_dir: Path,
    *,
    plan_file: str = DEFAULT_PLAN_NAME,
    receipt_path: Path,
    attempt: str | None = None,
) -> Selection:
    bundle = load_plan_bundle(comp_dir, plan_file)
    cache_cfg = cache_config_from_common(bundle.common)
    dataset = load_or_build_dataset(
        comp_dir, cache_cfg, n_folds=bundle.common.n_folds, seed=bundle.common.seed
    )
    store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)
    assess = make_oof_assessor(dataset)
    selection = select_runs(store, plan, assess)
    write_selection(receipt_path, selection)
    return selection


def _read_submission_csv_probs(
    path: Path, species: tuple[str, ...], expected_ids: list[str]
) -> NDArray[np.float32]:
    """保存済み submission.csv の列順・row_id・有限性・値域を検証し、確率行列を返す。"""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["row_id", *species]:
        raise ValueError(f"submission.csv ヘッダー不正: {path}")
    ids = [r[0] for r in rows[1:]]
    if ids != expected_ids:
        raise ValueError("submission.csv の row_id 順序が一致しません")
    vals = np.asarray([[float(v) for v in r[1:]] for r in rows[1:]], dtype=np.float64)
    if not np.all(np.isfinite(vals)) or float(vals.min()) < 0.0 or float(vals.max()) > 1.0:
        raise ValueError("submission.csv に範囲外または非有限値が含まれます")
    return vals.astype(np.float32)


def _validate_submission_csv(path: Path, species: tuple[str, ...], expected_ids: list[str]) -> None:
    _read_submission_csv_probs(path, species, expected_ids)


def run_export(
    comp_dir: Path,
    export_id: str,
    *,
    receipt_path: Path,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
    kernel_id: str = "shion5/kumite-087-submit",
    title: str = "kumite-087-submit",
    dataset_sources: tuple[str, ...] = (),
) -> Path:
    """選定済み勝者のモデルバンドル・CPU Notebook を export し、再ロードと二重経路パリティを検証する。"""
    bundle = load_plan_bundle(comp_dir, plan_file)
    receipt_raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner_run_id = str(receipt_raw["winner"])
    winner_recipe_id, winner_attempt = parse_recipe_and_attempt(winner_run_id, bundle.recipes)
    if attempt is None:
        attempt = winner_attempt
    winner_recipe = bundle.recipes[winner_recipe_id]
    cache_cfg = cache_config_from_common(bundle.common)

    dataset = load_or_build_dataset(
        comp_dir, cache_cfg, n_folds=bundle.common.n_folds, seed=bundle.common.seed
    )
    cv_store = RunStore(comp_dir)
    plan = bundle.to_selection_plan(attempt=attempt)
    assess = make_oof_assessor(dataset)
    source = build_source_spec(
        comp_dir,
        dataset,
        winner_recipe,
        bundle.common,
        split_version=bundle.split_version,
        plan_file=plan_file,
    )
    test_ids, test_mels = _extract_test_soundscape_mels(dataset, cache_cfg)
    export_contract = build_export_artifact_contract(
        comp_dir, species=dataset.species, n_test_windows=len(test_ids)
    )

    saved_test_probs = cv_store.load_array(winner_run_id, "test_pred.npy")
    src_bundle = cv_store.artifact_path(winner_run_id, BUNDLE_FILENAME)
    backbone_name = winner_recipe.backbone_override or bundle.common.backbone
    head_type = winner_recipe.head_type_override or bundle.common.head_type

    def write_export_outputs(stage_dir: Path, winner: ExperimentRecord) -> None:
        staged_bundle = stage_dir / BUNDLE_FILENAME
        staged_bundle.write_bytes(src_bundle.read_bytes())
        bundle_digest = file_sha256(staged_bundle)

        # CPU で実際に再推論して時間計測＋ submission.csv を書き出す
        t_cpu = time.perf_counter()
        cpu_probs = reload_and_predict_probs(
            staged_bundle,
            test_mels,
            crop_frames=cache_cfg.n_frames_window,
            device=torch.device("cpu"),
        )
        cpu_sec = float(time.perf_counter() - t_cpu)

        with (stage_dir / "submission.csv").open("w", encoding="utf-8", newline="") as out_f:
            w = csv.writer(out_f)
            w.writerow(["row_id", *dataset.species])
            for rid, row_vals in zip(test_ids, cpu_probs, strict=True):
                w.writerow([rid, *(f"{float(v):.6f}" for v in row_vals)])

        write_and_validate_submission_notebook(
            stage_dir,
            species=dataset.species,
            bundle_sha256=bundle_digest,
            cache_config=cache_cfg.to_dict(),
            backbone_name=backbone_name,
            head_type=head_type,
            kernel_id=kernel_id,
            title=title,
            dataset_sources=dataset_sources,
        )
        meta = {
            "winner_run_id": winner.run_id,
            "backbone_name": backbone_name,
            "head_type": head_type,
            "bundle_sha256": bundle_digest,
            "n_test_windows": len(test_ids),
            "cpu_inference_sec": cpu_sec,
        }
        (stage_dir / "export_meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )

    def validate_outputs(stage_dir: Path) -> None:
        _validate_submission_csv(stage_dir / "submission.csv", dataset.species, test_ids)

    def check_outputs(stage_dir: Path, recorder: CheckRecorder) -> None:
        verified_ds = load_or_build_dataset(
            comp_dir,
            cache_cfg,
            n_folds=bundle.common.n_folds,
            seed=bundle.common.seed,
            recorder=recorder,
        )
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={
                "cache_manifest_sha256": str(verified_ds.cache_receipt["manifest_sha256"])
            },
            check=lambda: {
                "name": cache_cfg.name,
                "cache_hit": bool(verified_ds.cache_receipt.get("cache_hit", False)),
            },
        )
        _record_common_invariants(recorder, verified_ds)

        staged_bundle = stage_dir / BUNDLE_FILENAME
        recorder.register_asset_hashes({BUNDLE_FILENAME: file_sha256(staged_bundle)})
        recorder.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_paths={"model_bundle": staged_bundle},
            check=lambda: _validate_torch_bundle_file(staged_bundle),
        )

        # export_reload: 保存済みモデルから実際の後処理前生ロジットと確率を再推論する
        reloaded_fold_logits, reloaded_fold_temps, reloaded_cpu_probs = (
            reload_and_predict_logits_and_probs(
                staged_bundle,
                test_mels,
                crop_frames=cache_cfg.n_frames_window,
                device=torch.device("cpu"),
            )
        )
        raw_logits_stack = np.stack(reloaded_fold_logits, axis=0)

        def _check_raw_logits_and_temps() -> dict[str, Any]:
            for f_idx, (lg, temp) in enumerate(
                zip(reloaded_fold_logits, reloaded_fold_temps, strict=True)
            ):
                if not np.isfinite(temp) or temp <= 0.0:
                    raise ValueError(f"Fold {f_idx} has invalid temperature: {temp}")
                assert_finite_logits(lg, expected_shape=(len(test_ids), len(dataset.species)))
            return {
                "n_folds": len(reloaded_fold_logits),
                "logits_shape": list(reloaded_fold_logits[0].shape),
                "temperatures": reloaded_fold_temps,
            }

        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": verified_ds.data_hash,
                "raw_logits_stack": array_sha256(raw_logits_stack),
            },
            check=_check_raw_logits_and_temps,
        )
        recorder.verify_parity(
            "export_reload",
            boundary="export_reload",
            left=saved_test_probs,
            right=reloaded_cpu_probs,
            left_label="saved_cv_test_probs",
            right_label="reloaded_cpu_test_probs",
            atol=1e-3,
            rtol=1e-3,
            subject_paths={
                "model_bundle": staged_bundle,
                "submission": stage_dir / "submission.csv",
            },
        )

        # P1-2: 保存済み submission.csv の実際の予測値を読み戻し、再推論結果と厳密照合する
        csv_probs = _read_submission_csv_probs(
            stage_dir / "submission.csv", dataset.species, test_ids
        )
        recorder.verify_parity(
            "export_reload_submission_csv",
            boundary="export_reload",
            left=reloaded_cpu_probs,
            right=csv_probs,
            left_label="reloaded_cpu_test_probs",
            right_label="submission_csv_probs",
            atol=1e-5,
            rtol=1e-4,
            subject_paths={
                "model_bundle": staged_bundle,
                "submission": stage_dir / "submission.csv",
            },
        )

        # execution_path_parity: 生成した submit.ipynb をローカル実行し、ローカル経路と突き合わせる
        _verify_notebook_execution_path_parity(
            comp_dir=comp_dir,
            dataset=verified_ds,
            cache_cfg=cache_cfg,
            bundle_path=staged_bundle,
            backbone_name=backbone_name,
            head_type=head_type,
            expected_ids=test_ids,
            local_probs=reloaded_cpu_probs,
            recorder=recorder,
            boundary="export_reload",
            notebook_dir=stage_dir,
            subject_paths={
                "model_bundle": staged_bundle,
                "submit_ipynb": stage_dir / "submit.ipynb",
                "submission": stage_dir / "submission.csv",
            },
        )

    return publish_export(
        cv_store,
        export_id,
        plan=plan,
        receipt=receipt_path,
        assess=assess,
        source=source,
        write=write_export_outputs,
        required_outputs=(
            BUNDLE_FILENAME,
            "submission.csv",
            "submit.ipynb",
            "kernel-metadata.json",
            "export_meta.json",
        ),
        validate_outputs=validate_outputs,
        export_files=EXPORT_ONLY_FILES,
        artifact_contract=export_contract,
        check_outputs=check_outputs,
    )


def run_verify_cv(
    comp_dir: Path,
    run_id: str,
    *,
    plan_file: str = DEFAULT_PLAN_NAME,
) -> dict[str, Any]:
    bundle = load_plan_bundle(comp_dir, plan_file)
    cache_cfg = cache_config_from_common(bundle.common)
    dataset = load_or_build_dataset(
        comp_dir, cache_cfg, n_folds=bundle.common.n_folds, seed=bundle.common.seed
    )
    test_ids, _ = _extract_test_soundscape_mels(dataset, cache_cfg)
    cv_contract = build_cv_artifact_contract(
        comp_dir,
        n_train=len(dataset.train_df),
        n_classes=len(dataset.species),
        n_test_windows=len(test_ids),
    )
    store = RunStore(comp_dir)
    assess = make_oof_assessor(dataset)
    valid_mask = np.ones((len(dataset.train_df), len(dataset.species)), dtype=bool)
    report = audit_cv_run(
        store,
        run_id,
        assess,
        artifact_contract=cv_contract,
        valid_masks={"oof.npy": valid_mask},
        require_level="semantic_reverified",
    )
    return {
        "level": report.level,
        "unverified_aspects": list(report.unverified_aspects),
    }


def run_verify_export(
    comp_dir: Path,
    export_id: str,
    *,
    receipt_path: Path,
    plan_file: str = DEFAULT_PLAN_NAME,
    attempt: str | None = None,
) -> dict[str, Any]:
    bundle = load_plan_bundle(comp_dir, plan_file)
    cache_cfg = cache_config_from_common(bundle.common)
    dataset = load_or_build_dataset(
        comp_dir, cache_cfg, n_folds=bundle.common.n_folds, seed=bundle.common.seed
    )
    test_ids, _ = _extract_test_soundscape_mels(dataset, cache_cfg)
    export_contract = build_export_artifact_contract(
        comp_dir, species=dataset.species, n_test_windows=len(test_ids)
    )
    export_store = RunStore(comp_dir / "outputs" / "exports")
    report = audit_export(
        export_store,
        export_id,
        artifact_contract=export_contract,
        require_level="semantic_reverified",
    )
    return {
        "level": report.level,
        "unverified_aspects": list(report.unverified_aspects),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="#087 BirdCLEF 2023 Quality Gate v3 実験入口")
    parser.add_argument("--plan", default=DEFAULT_PLAN_NAME)
    parser.add_argument("--prepare-cache", action="store_true")
    parser.add_argument("--recipe", default=None)
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--receipt", default="outputs/selection-p4.json")
    parser.add_argument("--export", default=None)
    parser.add_argument("--kernel-id", default="shion5/kumite-087-submit")
    parser.add_argument("--title", default="kumite-087-submit")
    parser.add_argument("--dataset-source", action="append", default=[])
    parser.add_argument("--verify-cv", default=None)
    parser.add_argument("--verify-export", default=None)
    args = parser.parse_args()

    comp_dir = COMPETITION_DIR
    receipt_path = comp_dir / args.receipt

    if args.prepare_cache:
        ds = run_prepare_cache(comp_dir, plan_file=args.plan)
        print(
            json.dumps(
                {
                    "data_hash": ds.data_hash,
                    "split_hash": ds.split_hash,
                    "n_train": len(ds.train_df),
                    "n_classes": len(ds.species),
                    "cache_hit": bool(ds.cache_receipt.get("cache_hit", False)),
                    "manifest_sha256": ds.cache_receipt["manifest_sha256"],
                },
                indent=2,
            )
        )
        return

    if args.recipe:
        rec = run_cv_recipe(comp_dir, args.recipe, attempt=args.attempt, plan_file=args.plan)
        print(
            json.dumps(
                {
                    "run_id": rec.run_id,
                    "oof_score": rec.oof_score,
                    "fold_scores": rec.fold_scores,
                    "runtime_sec": rec.runtime_sec,
                },
                indent=2,
            )
        )
        return

    if args.select:
        sel = run_select(
            comp_dir, plan_file=args.plan, receipt_path=receipt_path, attempt=args.attempt
        )
        print(json.dumps({"winner": sel.winner, "scores": sel.scores}, indent=2))
        return

    if args.export:
        out_dir = run_export(
            comp_dir,
            args.export,
            receipt_path=receipt_path,
            plan_file=args.plan,
            attempt=args.attempt,
            kernel_id=args.kernel_id,
            title=args.title,
            dataset_sources=tuple(args.dataset_source),
        )
        print(json.dumps({"export_id": args.export, "output_dir": str(out_dir)}, indent=2))
        return

    if args.verify_cv:
        rep = run_verify_cv(comp_dir, args.verify_cv, plan_file=args.plan)
        print(json.dumps(rep, indent=2, default=str))
        return

    if args.verify_export:
        rep = run_verify_export(
            comp_dir,
            args.verify_export,
            receipt_path=receipt_path,
            plan_file=args.plan,
            attempt=args.attempt,
        )
        print(json.dumps(rep, indent=2, default=str))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
