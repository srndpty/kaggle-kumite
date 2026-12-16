"""#097 Stanford Ribonanza RNA Folding の Quality Gate v3 学習・CV 公開・Length-OOD 診断・選定 CLI。"""

from __future__ import annotations

import argparse
import json
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from artifacts import (
    FOLD_TRAIN_EVIDENCE,
    MODELS_BUNDLE,
    OOF_EVAL,
    PROBE_PREDS,
    SUMMARY_JSON,
    cv_artifact_contract,
)
from cache import CACHE_DIR, PROBE_COUNT_PER_BUCKET, LoadedCache, load_or_build_cache
from folds import (
    LENGTH_OOD_SPECS,
    N_SPLITS,
    SPLIT_VERSION,
    check_sequence_group_disjoint,
    compute_split_hash,
    make_cluster_splits,
    make_length_ood_split,
    restrict_splits_to_eval_rows,
)
from inputs import (
    DATA,
    DATA_VERSION,
    MAX_TRAIN_LEN,
    REPO,
    ROOT,
    DataManifest,
    audit_input,
    kumite_source_files,
)
from metric import (
    HIGHER_IS_BETTER,
    METRIC_NAME,
    apply_clip_postprocess,
    check_raw_predictions_pre_postprocess,
    clipped_mae,
    compute_eval_mask,
    evaluate_oof_predictions,
)
from models import (
    FoldTrainEvidence,
    TrainConfig,
    predict_concat_sequences,
    predict_padded_tokens,
    resolve_device,
    save_fold_models,
    save_fold_train_evidence,
    train_single_fold,
    verify_target_weighting_train_only,
)

from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256, code_version
from kumite.quality_gates import (
    ExecutionContract,
    SelectionPlan,
    SourceSpec,
    audit_cv_run,
    publish_gated_cv,
    reserve_cv,
    select_runs,
    write_selection,
)
from kumite.runs import RunStore, validate_run_id

SEED = 42
COMPETITION_ID = "097-stanford-ribonanza-rna-folding"
PLANS: dict[str, tuple[str, str]] = {
    "p3": ("selection-p3.toml", "selection-p3.json"),
    "p4": ("selection.toml", "selection.json"),
    "p6": ("selection-p6.toml", "selection-p6.json"),
}
SOURCES = (
    "quality-gates.toml",
    "src/artifacts.py",
    "src/cache.py",
    "src/experiment.py",
    "src/folds.py",
    "src/inputs.py",
    "src/metric.py",
    "src/models.py",
)


@dataclass(frozen=True)
class Recipe:
    name: str
    arch: str  # "dilated_cnn" | "conv_bigru" | "rope_transformer"
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 4
    dropout: float = 0.1
    use_pair_bias: bool = False
    pos_encoding: str = "rope"  # "rope" | "alibi"
    pair_conv2d: bool = False
    use_depthwise_conv: bool = False
    sample_mode: str = "sn1_only"  # "sn1_only" | "all_snr_weighted"
    epochs: int = 12
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    sn0_max_weight: float = 0.25
    hypothesis: str = ""
    changed_one_thing: str = ""

    def model_kwargs(self) -> dict[str, Any]:
        if self.arch == "dilated_cnn":
            return {"d_model": self.d_model, "n_layers": self.n_layers, "dropout": self.dropout}
        if self.arch == "conv_bigru":
            return {"d_model": self.d_model, "n_layers": self.n_layers, "dropout": self.dropout}
        if self.arch == "rope_transformer":
            kw: dict[str, Any] = {
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "n_heads": self.n_heads,
                "dropout": self.dropout,
                "use_pair_bias": self.use_pair_bias,
            }
            if self.pos_encoding != "rope":
                kw["pos_encoding"] = self.pos_encoding
            if self.pair_conv2d:
                kw["pair_conv2d"] = True
            if self.use_depthwise_conv:
                kw["use_depthwise_conv"] = True
            return kw
        raise ValueError(f"未対応の arch です: {self.arch}")

    def to_train_config(self, *, epochs_override: int | None = None) -> TrainConfig:
        return TrainConfig(
            arch=self.arch,
            model_kwargs=self.model_kwargs(),
            sample_mode=self.sample_mode,
            epochs=self.epochs if epochs_override is None else epochs_override,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            seed=SEED,
            sn0_max_weight=self.sn0_max_weight,
        )


RECIPES: dict[str, Recipe] = {
    "E00": Recipe(
        name="E00",
        arch="dilated_cnn",
        d_model=128,
        n_layers=6,
        dropout=0.1,
        sample_mode="sn1_only",
        epochs=12,
        batch_size=256,
        lr=1.5e-3,
        hypothesis="長さ不変・パディング不変 1D Residual Dilated CNN (SN_filter==1 のみ) を基準線として固定する",
        changed_one_thing="Baseline",
    ),
    "E01": Recipe(
        name="E01",
        arch="dilated_cnn",
        d_model=128,
        n_layers=6,
        dropout=0.1,
        sample_mode="all_snr_weighted",
        epochs=8,
        batch_size=256,
        lr=1.5e-3,
        sn0_max_weight=0.25,
        hypothesis=(
            "SN_filter==0 を含む全配列を signal_to_noise 連続重み付き L1 損失で学習するレシピ (8 epoch) は "
            "SN=1 限定 (12 epoch) より OOF MAE を改善する (K045・計算予算の異なるレシピ比較)"
        ),
        changed_one_thing="recipe: sn1_only (12ep) -> all_snr_weighted (8ep, 学習対象・step予算含む)",
    ),
    "E02": Recipe(
        name="E02",
        arch="conv_bigru",
        d_model=128,
        n_layers=3,
        dropout=0.1,
        sample_mode="sn1_only",
        epochs=12,
        batch_size=256,
        lr=1.5e-3,
        hypothesis="1D Dilated CNN から 1D Conv + 3-layer BiGRU (pack_padded_sequence) へ変更し長距離対合文脈を伝播すると OOF MAE が大きく改善する",
        changed_one_thing="arch: dilated_cnn -> conv_bigru (同 lr/epoch/データ条件)",
    ),
    "E03": Recipe(
        name="E03",
        arch="rope_transformer",
        d_model=128,
        n_layers=4,
        n_heads=4,
        dropout=0.1,
        use_pair_bias=False,
        sample_mode="sn1_only",
        epochs=12,
        batch_size=256,
        lr=1.0e-3,
        hypothesis="BiGRU から長さ不変 RoPE Transformer Encoder (lr=1e-3) へ置き換えると遠距離塩基対の直接注意により OOF MAE が改善する",
        changed_one_thing="arch+lr: conv_bigru (1.5e-3) -> rope_transformer (1.0e-3)",
    ),
    "E04": Recipe(
        name="E04",
        arch="rope_transformer",
        d_model=128,
        n_layers=4,
        n_heads=4,
        dropout=0.1,
        use_pair_bias=True,
        sample_mode="sn1_only",
        epochs=12,
        batch_size=256,
        lr=1.0e-3,
        hypothesis="RoPE Transformer に塩基対合可能行列と 3-mer 反平行ステム連続性の 2D Attention Bias（距離減衰なし）を加えると OOF MAE がさらに改善する (K046)",
        changed_one_thing="use_pair_bias: False -> True (同一モデル規模・lr・epoch)",
    ),
    "S01": Recipe(
        name="S01",
        arch="rope_transformer",
        d_model=128,
        n_layers=4,
        n_heads=4,
        dropout=0.1,
        use_pair_bias=True,
        pos_encoding="alibi",
        pair_conv2d=True,
        use_depthwise_conv=False,
        sample_mode="sn1_only",
        epochs=12,
        batch_size=256,
        lr=1.0e-3,
        hypothesis="P5 上位解法 (1位・2位): RoPE を ALiBi 位置バイアスへ置換し、2D 対合行列を 2 層 3x3 2D ConvNet で空間処理すると主 CV と Length-OOD 外挿がともに改善する",
        changed_one_thing="pos_encoding: rope -> alibi + pair_conv2d: False -> True (P5 再現 1)",
    ),
    "S02": Recipe(
        name="S02",
        arch="rope_transformer",
        d_model=128,
        n_layers=4,
        n_heads=4,
        dropout=0.1,
        use_pair_bias=True,
        pos_encoding="alibi",
        pair_conv2d=True,
        use_depthwise_conv=True,
        sample_mode="sn1_only",
        epochs=12,
        batch_size=256,
        lr=1.0e-3,
        hypothesis="P5 上位解法 (2位・3位): S01 の各 Transformer 層に Squeezeformer 風 Depthwise 1D Conv モジュール (k=7) を内蔵すると局所モチーフと長距離対合の統合でさらに改善する",
        changed_one_thing="use_depthwise_conv: False -> True (P5 再現 2, Squeezeformer ブロック)",
    ),
}


def plan_file(phase: str, root: Path = ROOT) -> Path:
    if phase not in PLANS:
        raise ValueError(f"未知の phase です: {phase}")
    return root / PLANS[phase][0]


def receipt_file(phase: str, root: Path = ROOT) -> Path:
    if phase not in PLANS:
        raise ValueError(f"未知の phase です: {phase}")
    return root / PLANS[phase][1]


def load_selection_plan(
    phase: str,
    root: Path = ROOT,
    *,
    plan_path: Path | None = None,
) -> SelectionPlan:
    path = plan_path if plan_path is not None else plan_file(phase, root)
    if not path.is_file():
        raise FileNotFoundError(f"事前選定計画ファイルが見つかりません: {path}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    cands = tuple(str(c) for c in data["candidates"])
    tol = float(data["tolerance"])
    return SelectionPlan(
        candidates=cands,
        tolerance=tol,
        score_basis="pooled",
        configuration={"phase": phase, "plan_file": path.name},
    )


def create_attempt_selection_plan(
    *,
    base_phase: str,
    attempt: str,
    candidates: tuple[str, ...],
    root: Path = ROOT,
    tolerance: float | None = None,
) -> Path:
    """既存の選定計画ファイルを変更せず、再実行用の事前選定計画 TOML を新規作成する。"""
    validate_run_id(attempt)
    if not candidates:
        raise ValueError("再実行計画には 1 件以上の候補 run_id が必要です")
    for cand in candidates:
        validate_run_id(cand)
    if len(set(candidates)) != len(candidates):
        raise ValueError(f"再実行計画に重複候補があります: {candidates}")

    base_plan = load_selection_plan(base_phase, root)
    tol = base_plan.tolerance if tolerance is None else float(tolerance)
    out_path = root / f"selection-{base_phase}-{attempt}.toml"
    if out_path.exists():
        raise FileExistsError(f"既存の再実行計画ファイルは上書きしません: {out_path}")

    cand_literal = ", ".join(json.dumps(c) for c in candidates)
    body = (
        f"# Retry selection plan derived from phase={base_phase} (attempt={attempt})\n"
        f"candidates = [{cand_literal}]\n"
        f"tolerance = {tol}\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=out_path.parent, prefix=".tmp-plan-", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(body.encode("utf-8"))
    try:
        if out_path.exists():
            raise FileExistsError(f"公開直前に既存の再実行計画ファイルを検出しました: {out_path}")
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def source_spec(
    recipe: Recipe,
    manifest: DataManifest,
    *,
    policy_root: Path = ROOT,
    n_splits: int = N_SPLITS,
    max_train_len: int = MAX_TRAIN_LEN,
    epochs_override: int | None = None,
) -> SourceSpec:
    """CV と export で共有する SourceSpec + ExecutionContract を構築する（共通基盤 kumite も追跡）。"""
    rel_prefix = ROOT.relative_to(REPO).as_posix()
    policy_rel = (policy_root / "quality-gates.toml").relative_to(REPO).as_posix()
    comp_files = [f"{rel_prefix}/{f}" for f in SOURCES if f != "quality-gates.toml"]
    files = tuple(sorted([policy_rel, *comp_files, *kumite_source_files(REPO)]))
    effective_epochs = recipe.epochs if epochs_override is None else epochs_override
    settings: dict[str, Any] = {
        "recipe": asdict(recipe),
        "effective_epochs": effective_epochs,
        "seed": SEED,
        "n_splits": n_splits,
        "split_version": SPLIT_VERSION,
        "max_train_len": max_train_len,
    }
    execution = ExecutionContract(
        data_hash=manifest.data_hash,
        training={
            "recipe_name": recipe.name,
            "arch": recipe.arch,
            "model_kwargs": recipe.model_kwargs(),
            "sample_mode": recipe.sample_mode,
            "epochs": effective_epochs,
            "batch_size": recipe.batch_size,
            "lr": recipe.lr,
            "weight_decay": recipe.weight_decay,
            "sn0_max_weight": recipe.sn0_max_weight,
            "seed": SEED,
            "n_splits": n_splits,
        },
    )
    return SourceSpec(
        root=REPO,
        files=files,
        settings=settings,
        import_roots=("src", f"{rel_prefix}/src"),
        execution=execution,
    )


def make_assessor(
    cached: LoadedCache,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    expected_data_hash: str,
    expected_split_hash: str,
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    """保存 OOF (oof_eval.npy) を正本キャッシュから再採点する AssessOOF を返す。"""
    eval_idx = cached.eval_seq_indices
    eval_y = cached.reactivity[eval_idx]
    eval_sn = cached.sn_filter[eval_idx]
    eval_mask = compute_eval_mask(eval_y, eval_sn)
    eval_splits = restrict_splits_to_eval_rows(splits, eval_idx)
    expected_shape = eval_y.shape

    def assess(
        get_path: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        if record.data_hash != expected_data_hash:
            raise ValueError(
                f"data_hash 不一致: record={record.data_hash} != expected={expected_data_hash}"
            )
        if record.split_hash != expected_split_hash:
            raise ValueError(
                f"split_hash 不一致: record={record.split_hash} != expected={expected_split_hash}"
            )
        oof_path = get_path(OOF_EVAL)
        oof = np.load(oof_path)
        if oof.shape != expected_shape or oof.dtype != np.float32:
            raise ValueError(f"oof_eval.npy の形状/dtype 不正: {oof.shape}, {oof.dtype}")
        if not np.all(np.isfinite(oof)):
            raise ValueError("oof_eval.npy に NaN/Inf が含まれています")
        if float(oof.min()) < 0.0 or float(oof.max()) > 1.0:
            raise ValueError("oof_eval.npy に [0, 1] 範囲外の値があります")

        metrics = evaluate_oof_predictions(
            y_true=eval_y,
            oof_pred=oof,
            eval_mask=eval_mask,
            eval_splits=eval_splits,
            seq_len=cached.seq_len[eval_idx],
        )
        fold_scores = [float(x) for x in metrics["fold_scores"]]  # type: ignore[union-attr]
        oof_score = float(metrics["oof_score"])  # type: ignore[arg-type]
        return fold_scores, oof_score

    return assess


def check_submission_id_alignment_from_cache(cached: LoadedCache) -> dict[str, int]:
    """test_cache の id_min..id_max 連番・配列長完全一致を検証する（submission_id_alignment）。"""
    n_test = int(cached.test_seq_len.shape[0])
    if n_test == 0:
        raise ValueError("テスト配列が空です")
    if int(cached.test_id_min[0]) != 0:
        raise ValueError(f"test_id_min[0] != 0: {cached.test_id_min[0]}")
    spans = cached.test_id_max - cached.test_id_min + 1
    if not np.array_equal(spans, cached.test_seq_len.astype(np.int64)):
        raise ValueError("test id_max - id_min + 1 != test_seq_len")
    if n_test > 1 and not np.all(cached.test_id_min[1:] == cached.test_id_max[:-1] + 1):
        raise ValueError("test id_min..id_max が厳密連続ではありません")
    total_pos = int(cached.test_id_max[-1]) + 1
    if int(cached.test_tokens_concat.shape[0]) != total_pos:
        raise ValueError("test_tokens_concat の長さが総位置数と一致しません")
    return {"n_test_sequences": n_test, "n_test_positions": total_pos}


def run_cv_experiment(
    *,
    recipe_name: str,
    run_id: str,
    phase: str = "p4",
    plan_path: Path | None = None,
    root: Path = ROOT,
    repo: Path = REPO,
    data_dir: Path = DATA,
    cache_dir: Path = CACHE_DIR,
    n_splits: int = N_SPLITS,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
    epochs_override: int | None = None,
    device_str: str = "auto",
    read_only_cache: bool = False,
) -> ExperimentRecord:
    """単一レシピの 4-fold CV を実行し、Quality Gate v3 経由で公開する。"""
    if recipe_name not in RECIPES:
        raise ValueError(f"未知のレシピ名です: {recipe_name}")
    recipe = RECIPES[recipe_name]
    manifest = audit_input(data_dir)
    plan = load_selection_plan(phase, root, plan_path=plan_path)
    if run_id not in plan.candidates:
        plan_name = (plan.configuration or {}).get("plan_file")
        raise ValueError(
            f"run_id={run_id!r} は選定計画 {plan_name} の候補外です。"
            "既存計画を書き換えずに `register-attempt-plan` で別計画を作成し、`--plan-file` で指定してください。"
        )
    store = RunStore(root)
    src = source_spec(
        recipe,
        manifest,
        policy_root=root,
        n_splits=n_splits,
        max_train_len=max_train_len,
        epochs_override=epochs_override,
    )
    device = resolve_device(device_str)

    with reserve_cv(store, run_id, src, inputs={}, plan=plan) as (reservation, start):
        recorder = start.recorder
        if recorder is None:
            raise RuntimeError("Quality Gate v3 の CheckRecorder が発行されていません")

        cached = load_or_build_cache(
            manifest=manifest,
            cache_dir=cache_dir,
            max_train_len=max_train_len,
            probe_per_bucket=probe_per_bucket,
            recorder=recorder,
            read_only=read_only_cache,
        )
        has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
        splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=n_splits)
        split_hash = compute_split_hash(len(cached.tokens), splits)

        recorder.run(
            "sequence_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": manifest.data_hash, "split_hash": split_hash},
            check=lambda: check_sequence_group_disjoint(cached.cluster_id, splits),
        )
        recorder.run(
            "submission_id_alignment",
            kind="invariant",
            boundary="prepare",
            subject_hashes={
                "data_hash": manifest.data_hash,
                "test_cache": cached.asset_hashes["test_cache.npz"],
            },
            check=lambda: check_submission_id_alignment_from_cache(cached),
        )

        eval_idx = cached.eval_seq_indices
        eval_splits = restrict_splits_to_eval_rows(splits, eval_idx)
        n_eval = len(eval_idx)
        oof_raw = np.full((n_eval, max_train_len, 2), np.nan, dtype=np.float32)

        cfg = recipe.to_train_config(epochs_override=epochs_override)
        fold_models = []
        fold_evidences: list[FoldTrainEvidence] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            if np.intersect1d(tr_idx, va_idx).size > 0:
                raise ValueError(f"fold {fold_idx} で train/val が重複しています")
            model, fev = train_single_fold(
                outer_train_indices=tr_idx,
                train_tokens=cached.tokens[tr_idx],
                train_reactivity=cached.reactivity[tr_idx],
                train_sn_filter=cached.sn_filter[tr_idx],
                train_signal_to_noise=cached.signal_to_noise[tr_idx],
                train_cluster_id=cached.cluster_id[tr_idx],
                cfg=cfg,
                fold_idx=fold_idx,
                device=device,
            )
            fold_models.append(model)
            fold_evidences.append(fev)

            _, va_local = eval_splits[fold_idx]
            va_eval_global = eval_idx[va_local]
            va_raw = predict_padded_tokens(
                model,
                cached.tokens[va_eval_global],
                batch_size=max(256, cfg.batch_size),
                device=device,
            )
            oof_raw[va_local] = va_raw

        # P1-6: 各 fold の outer/inner/fit インデックス・クラスタ非重複・重みハッシュ再計算を実質検査
        recorder.run(
            "target_weighting_train_only",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": manifest.data_hash, "split_hash": split_hash},
            check=lambda: verify_target_weighting_train_only(
                fold_evidences=fold_evidences,
                splits=splits,
                reactivity=cached.reactivity,
                sn_filter=cached.sn_filter,
                signal_to_noise=cached.signal_to_noise,
                cluster_id=cached.cluster_id,
                cfg=cfg,
            ),
        )
        # P2-4: CV 固定プローブ予測もクリップ前に形状・有限性を検査する
        probe_raw = predict_concat_sequences(
            fold_models,
            tokens_concat=cached.test_tokens_concat,
            seq_len=cached.test_seq_len,
            id_min=cached.test_id_min,
            id_max=cached.test_id_max,
            seq_indices=cached.probe_seq_indices,
            batch_size=max(256, cfg.batch_size),
            device=device,
            clip=False,
        )
        n_probe_pos = int(cached.test_seq_len[cached.probe_seq_indices].astype(np.int64).sum())

        def _check_cv_pre_postprocess() -> dict[str, object]:
            oof_stats = check_raw_predictions_pre_postprocess(oof_raw, (n_eval, max_train_len, 2))
            probe_stats = check_raw_predictions_pre_postprocess(probe_raw, (n_probe_pos, 2))
            return {"oof_raw": oof_stats, "probe_raw": probe_stats}

        recorder.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": manifest.data_hash,
                "oof_raw": array_sha256(oof_raw),
                "probe_raw": array_sha256(probe_raw),
            },
            check=_check_cv_pre_postprocess,
        )

        oof_eval = apply_clip_postprocess(oof_raw)
        probe_preds = apply_clip_postprocess(probe_raw)

        eval_y = cached.reactivity[eval_idx]
        eval_mask = compute_eval_mask(eval_y, cached.sn_filter[eval_idx])
        metrics = evaluate_oof_predictions(
            y_true=eval_y,
            oof_pred=oof_eval,
            eval_mask=eval_mask,
            eval_splits=eval_splits,
            seq_len=cached.seq_len[eval_idx],
        )
        fold_scores = [float(x) for x in metrics["fold_scores"]]  # type: ignore[union-attr]
        oof_score = float(metrics["oof_score"])  # type: ignore[arg-type]

        training_budget: dict[str, object] = {
            "total_optimizer_steps": sum(ev.n_optimizer_steps for ev in fold_evidences),
            "total_runtime_sec": round(sum(ev.runtime_sec for ev in fold_evidences), 3),
            "per_fold": [ev.to_summary_dict() for ev in fold_evidences],
        }
        summary: dict[str, object] = {
            **metrics,
            "n_eval_sequences": n_eval,
            "n_eval_positions": int(eval_mask.sum()),
            "recipe": recipe.name,
            "arch": recipe.arch,
            "sample_mode": cfg.sample_mode,
            "training_budget": training_budget,
            "cache_generation_id": cached.generation_id,
        }

        record = ExperimentRecord(
            competition_id=COMPETITION_ID,
            run_id=run_id,
            hypothesis=recipe.hypothesis,
            changed_one_thing=recipe.changed_one_thing,
            metric=METRIC_NAME,
            greater_is_better=HIGHER_IS_BETTER,
            model=recipe.arch,
            params=asdict(recipe),
            fold_scores=fold_scores,
            oof_score=oof_score,
            seed=SEED,
            split_version=SPLIT_VERSION,
            split_hash=split_hash,
            data_version=DATA_VERSION,
            data_hash=manifest.data_hash,
            code_version=code_version(REPO),
            inputs={},
        )

        cv_contract = cv_artifact_contract(
            n_eval_sequences=n_eval,
            max_train_len=max_train_len,
            n_probe_positions=int(probe_preds.shape[0]),
            n_folds=n_splits,
            arch=recipe.arch,
        )
        assess = make_assessor(
            cached,
            splits,
            expected_data_hash=manifest.data_hash,
            expected_split_hash=split_hash,
        )

        def write_outputs(stage: Path) -> None:
            np.save(stage / OOF_EVAL, oof_eval)
            np.save(stage / PROBE_PREDS, probe_preds)
            save_fold_models(
                stage / MODELS_BUNDLE,
                models=fold_models,
                arch=recipe.arch,
                model_kwargs=recipe.model_kwargs(),
            )
            save_fold_train_evidence(stage / FOLD_TRAIN_EVIDENCE, fold_evidences)
            (stage / SUMMARY_JSON).write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

        publish_gated_cv(
            store,
            reservation,
            record,
            write_outputs,
            source=src,
            before_training=start,
            assess=assess,
            artifact_contract=cv_contract,
        )
        return record


def run_length_ood_diagnostic(
    *,
    recipe_name: str,
    diag_name: str = "ood_a",
    root: Path = ROOT,
    repo: Path = REPO,
    data_dir: Path = DATA,
    cache_dir: Path = CACHE_DIR,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
    train_max_len_override: int | None = None,
    val_len_override: int | None = None,
    epochs_override: int | None = None,
    device_str: str = "auto",
    attempt: str | None = None,
) -> Path:
    """長さ方向 OOD 補助診断（P1-1、選定規則には使わない）を実行し JSON 証跡を保存する。"""
    if recipe_name not in RECIPES:
        raise ValueError(f"未知のレシピ名です: {recipe_name}")
    if attempt is not None:
        validate_run_id(attempt)
    if train_max_len_override is not None and val_len_override is not None:
        tr_max, va_len = train_max_len_override, val_len_override
    else:
        if diag_name not in LENGTH_OOD_SPECS:
            raise ValueError(f"未知の Length-OOD 診断名です: {diag_name}")
        tr_max, va_len = LENGTH_OOD_SPECS[diag_name]

    recipe = RECIPES[recipe_name]
    diag_dir = root / "outputs" / "diagnostics"
    suffix = "" if attempt is None else f"-{attempt}"
    out_path = diag_dir / f"length_{diag_name}_{recipe.name}{suffix}.json"
    if out_path.exists():
        raise FileExistsError(
            f"既存の Length-OOD 診断証跡は上書きしません: {out_path}（再実行時は --attempt で別 ID を指定してください）"
        )
    manifest = audit_input(data_dir)
    cached = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
        read_only=True,
    )
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    ood = make_length_ood_split(
        cached.seq_len,
        cached.cluster_id,
        has_sn1,
        train_max_len=tr_max,
        val_len=va_len,
        name=diag_name,
    )

    cfg = recipe.to_train_config(epochs_override=epochs_override)
    device = resolve_device(device_str)
    tr_idx = ood.train_indices
    va_idx = ood.val_indices

    # 学習テンソルは train_max_len でスライスし、検証長 va_len への真の長さ外挿を測る
    model, fev = train_single_fold(
        outer_train_indices=tr_idx,
        train_tokens=cached.tokens[tr_idx, :tr_max],
        train_reactivity=cached.reactivity[tr_idx, :tr_max],
        train_sn_filter=cached.sn_filter[tr_idx],
        train_signal_to_noise=cached.signal_to_noise[tr_idx],
        train_cluster_id=cached.cluster_id[tr_idx],
        cfg=cfg,
        fold_idx=0,
        device=device,
    )
    va_raw = predict_padded_tokens(
        model,
        cached.tokens[va_idx, :va_len],
        batch_size=max(256, cfg.batch_size),
        device=device,
    )
    check_raw_predictions_pre_postprocess(va_raw, (len(va_idx), va_len, 2))
    va_pred = apply_clip_postprocess(va_raw)
    va_y = cached.reactivity[va_idx, :va_len]
    va_mask = compute_eval_mask(va_y, cached.sn_filter[va_idx])

    overall_mae = clipped_mae(va_y, va_pred, va_mask)
    dms_mae = clipped_mae(va_y[:, :, 0:1], va_pred[:, :, 0:1], va_mask[:, :, 0:1])
    two_a3_mae = clipped_mae(va_y[:, :, 1:2], va_pred[:, :, 1:2], va_mask[:, :, 1:2])

    # P2-3: 検証クラスタ数が少ない場合（Length-OOD A は 2 クラスタ）はクラスタ別 MAE も記録する
    va_cids = cached.cluster_id[va_idx]
    by_cluster: dict[str, dict[str, float | int]] = {}
    uniq_c = np.unique(va_cids)
    if uniq_c.size <= 16:
        for cid in uniq_c.tolist():
            sel = va_cids == cid
            if np.any(va_mask[sel]):
                by_cluster[str(cid)] = {
                    "n_sequences": int(sel.sum()),
                    "n_eval_positions": int(va_mask[sel].sum()),
                    "clipped_mae": clipped_mae(va_y[sel], va_pred[sel], va_mask[sel]),
                }

    diag_dir.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "diagnostic_name": diag_name,
        "recipe": recipe.name,
        "arch": recipe.arch,
        "train_max_len": tr_max,
        "val_len": va_len,
        "n_train_all": int(tr_idx.size),
        "n_val_sn1": int(va_idx.size),
        "n_val_clusters": ood.n_val_clusters,
        "dropped_by_cluster": ood.dropped_by_cluster,
        "n_eval_positions": int(va_mask.sum()),
        "train_indices_sha256": array_sha256(tr_idx),
        "val_indices_sha256": array_sha256(va_idx),
        "effective_config": asdict(cfg),
        "device": str(device),
        "code_version": code_version(REPO),
        "val_clipped_mae": overall_mae,
        "val_dms_mae": dms_mae,
        "val_2a3_mae": two_a3_mae,
        "by_cluster": by_cluster,
        "train_evidence": fev.to_summary_dict(),
        "data_hash": manifest.data_hash,
        "cache_generation_id": cached.generation_id,
    }
    if attempt is not None:
        doc["attempt"] = attempt
    payload = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=diag_dir, prefix=".tmp-ood-", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(payload.encode("utf-8"))
    try:
        if out_path.exists():
            raise FileExistsError(f"公開直前に既存の Length-OOD 診断証跡を検出しました: {out_path}")
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def run_selection(
    *,
    phase: str = "p4",
    plan_path: Path | None = None,
    receipt_path: Path | None = None,
    root: Path = ROOT,
    repo: Path = REPO,
    data_dir: Path = DATA,
    cache_dir: Path = CACHE_DIR,
    n_splits: int = N_SPLITS,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
) -> Path:
    """事前計画に従い全候補の CV 証跡と OOF を再採点して選定記録を保存する。"""
    manifest = audit_input(data_dir)
    cached = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
        read_only=True,
    )
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=n_splits)
    split_hash = compute_split_hash(len(cached.tokens), splits)
    assess = make_assessor(
        cached,
        splits,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    plan = load_selection_plan(phase, root, plan_path=plan_path)
    store = RunStore(root)
    selection = select_runs(store, plan, assess)
    if receipt_path is not None:
        out_path = receipt_path
    elif plan_path is not None:
        out_path = plan_path.with_suffix(".json")
    else:
        out_path = receipt_file(phase, root)
    write_selection(out_path, selection)
    return out_path


def verify_run(
    *,
    run_id: str,
    recipe_name: str,
    root: Path = ROOT,
    repo: Path = REPO,
    data_dir: Path = DATA,
    cache_dir: Path = CACHE_DIR,
    n_splits: int = N_SPLITS,
    max_train_len: int = MAX_TRAIN_LEN,
    probe_per_bucket: int = PROBE_COUNT_PER_BUCKET,
) -> dict[str, object]:
    """公開済み CV run を semantic_reverified レベルで読み取り専用再監査する。"""
    manifest = audit_input(data_dir)
    cached = load_or_build_cache(
        manifest=manifest,
        cache_dir=cache_dir,
        max_train_len=max_train_len,
        probe_per_bucket=probe_per_bucket,
        read_only=True,
    )
    has_sn1 = (cached.sn_filter[:, 0] == 1) | (cached.sn_filter[:, 1] == 1)
    splits = make_cluster_splits(cached.cluster_id, has_sn1, n_splits=n_splits)
    split_hash = compute_split_hash(len(cached.tokens), splits)
    assess = make_assessor(
        cached,
        splits,
        expected_data_hash=manifest.data_hash,
        expected_split_hash=split_hash,
    )
    recipe = RECIPES[recipe_name]
    n_probe_pos = int(cached.test_seq_len[cached.probe_seq_indices].astype(np.int64).sum())
    cv_contract = cv_artifact_contract(
        n_eval_sequences=len(cached.eval_seq_indices),
        max_train_len=max_train_len,
        n_probe_positions=n_probe_pos,
        n_folds=n_splits,
        arch=recipe.arch,
    )
    report = audit_cv_run(
        RunStore(root),
        run_id,
        assess,
        artifact_contract=cv_contract,
        require_level="semantic_reverified",
    )
    return {
        "run_id": run_id,
        "level": report.level,
        "unverified_aspects": report.unverified_aspects,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="#097 Ribonanza CV 実験・診断・選定・再監査 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser(
        "register-attempt-plan",
        help="既存計画を書き換えずに再実行用の事前選定計画 TOML を新規作成する",
    )
    p_plan.add_argument("--phase", default="p4", choices=sorted(PLANS))
    p_plan.add_argument("--attempt", required=True, help="再実行計画の識別子 (例: r2)")
    p_plan.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="再実行計画へ登録する候補 run_id 一覧 (例: E00-r2)",
    )
    p_plan.add_argument("--tolerance", type=float, default=None)

    p_train = sub.add_parser("train", help="レシピを実行して CV 公開する")
    p_train.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    p_train.add_argument("--attempt", default=None, help="再実行時の接尾辞 (例: r2, p3)")
    p_train.add_argument("--phase", default="p4", choices=sorted(PLANS))
    p_train.add_argument("--plan-file", default=None, help="別計画 TOML のパス（再実行時に指定）")
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--device", default="auto")

    p_ood = sub.add_parser("length-ood", help="長さ方向 OOD 補助診断を実行する")
    p_ood.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    p_ood.add_argument("--diag", default="ood_a", choices=sorted(LENGTH_OOD_SPECS))
    p_ood.add_argument("--attempt", default=None, help="再実行時の接尾辞 (例: r2)")
    p_ood.add_argument("--epochs", type=int, default=None)
    p_ood.add_argument("--device", default="auto")

    p_sel = sub.add_parser("select", help="事前計画に従い勝者を選定して receipt を保存する")
    p_sel.add_argument("--phase", default="p4", choices=sorted(PLANS))
    p_sel.add_argument("--plan-file", default=None, help="別計画 TOML のパス（再実行時に指定）")
    p_sel.add_argument("--receipt-file", default=None, help="選定記録 JSON の出力パス")

    p_ver = sub.add_parser("verify", help="公開済み CV run を semantic_reverified で再監査する")
    p_ver.add_argument("--run-id", required=True)
    p_ver.add_argument("--recipe", required=True, choices=sorted(RECIPES))

    args = parser.parse_args()
    if args.cmd == "register-attempt-plan":
        out = create_attempt_selection_plan(
            base_phase=args.phase,
            attempt=args.attempt,
            candidates=tuple(args.candidates),
            tolerance=args.tolerance,
        )
        print(f"wrote attempt selection plan: {out}")
    elif args.cmd == "train":
        run_id = args.recipe if not args.attempt else f"{args.recipe}-{args.attempt}"
        plan_path = Path(args.plan_file) if args.plan_file else None
        rec = run_cv_experiment(
            recipe_name=args.recipe,
            run_id=run_id,
            phase=args.phase,
            plan_path=plan_path,
            epochs_override=args.epochs,
            device_str=args.device,
        )
        print(
            f"published run_id={rec.run_id} oof={rec.oof_score:.6f} "
            f"folds={[round(x, 6) for x in rec.fold_scores]}"
        )
    elif args.cmd == "length-ood":
        out = run_length_ood_diagnostic(
            recipe_name=args.recipe,
            diag_name=args.diag,
            epochs_override=args.epochs,
            device_str=args.device,
            attempt=args.attempt,
        )
        print(f"wrote length-ood diagnostic: {out}")
    elif args.cmd == "select":
        plan_path = Path(args.plan_file) if args.plan_file else None
        receipt_path = Path(args.receipt_file) if args.receipt_file else None
        out = run_selection(phase=args.phase, plan_path=plan_path, receipt_path=receipt_path)
        print(f"wrote selection receipt: {out}")
    elif args.cmd == "verify":
        res = verify_run(run_id=args.run_id, recipe_name=args.recipe)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
