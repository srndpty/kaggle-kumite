"""#066 の 2.5D CNN 実験の入口。系列ごとに学習し、患者単位へ集約して採点する。

設計の要点（P2 のレビューで固定した境界に従う）。

1. **学習単位は系列、予測単位は患者。** 患者の 49.7% が 2 系列持つので、系列ごとの確率を
   患者単位へ集約してから群内正規化して採点する。集約方法は `patient_pool` で切り替える。
2. **外側検証ラベルは採点にしか使わない。** early stopping も checkpoint 選択も、
   外側 fold の学習行だけで決める（`calibration_fit_excludes_outer_val`）。
3. **後処理は確率を作るところまで。** 群ごとの softmax の後に、ラベルを使う補正は入れない。
   補正を入れる実験（H1）は、外側 fold の学習患者だけから係数を決める別 run にする。

実行（リポジトリの根で）:
`uv run python competitions/066-rsna-2023-abdominal-trauma-detection/src/experiment.py --recipe E01`
"""

import argparse
import ast
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch
from baseline import (
    check_any_injury_derivation,
    check_patient_disjoint,
    check_series_disjoint,
    check_submission_alignment,
)
from cache import audit_series_metadata, load_cache
from ct_prep import CtPrepSpec
from data import COMPETITION_DIR, COMPETITION_SLUG, OUTPUT_DIR, load_labels, load_series_meta
from dataset import SeriesDataset, SeriesRef, TarSeriesReader, build_series_refs
from folds import N_SPLITS, SPLIT_SEED, SPLIT_VERSION, UNIT_COLUMN
from inputs import COMPETITION_REL, build_selection_plan, build_source_spec
from metric import check_patient_ids, check_predictions, trauma_score
from models import (
    DEFAULT_BACKBONE,
    PoolMode,
    TraumaModel,
    group_cross_entropy,
    group_focal_loss,
    group_softmax,
)
from sources import verify_sources
from split_report import load_fold_ids, verify_split
from targets import ALL_GROUPS, INJURY_WEIGHTS, group_columns, levels, target_columns
from torch.utils.data import DataLoader

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    ArtifactRole,
    ArtifactRule,
    JsonSchema,
    TableSchema,
    ValidatorContract,
)
from kumite.experiments import ExperimentRecord
from kumite.paths import REPO_ROOT
from kumite.provenance import array_sha256, code_version, file_sha256
from kumite.quality_gates import (
    ExecutionContract,
    SourceSpec,
    publish_gated_cv,
    reserve_cv,
)
from kumite.runs import RunStore

DATA_VERSION = "rsna-2023-abdominal-trauma-detection/2024"
METRIC = "rsna_trauma_metric"
PatientPool = Literal["max", "mean"]


@dataclass(frozen=True)
class RecipeConfig:
    """実験レシピの完全な実効設定。変更は一度に 1 因子。"""

    recipe: str
    hypothesis: str
    changed_one_thing: str
    # "p4"（自力の仮説）か "p6"（上位解法を読んだ後の再現）。選定計画を分けるために持つ。
    stage: str = "p4"
    backbone: str = DEFAULT_BACKBONE
    pool_mode: PoolMode = "max"
    patient_pool: PatientPool = "max"
    num_slices: int = 48
    image_size: int = 256
    batch_size: int = 4
    epochs: int = 6
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    use_metric_weights: bool = True
    # 0 なら重み付きクロスエントロピー、正なら focal loss（gamma=0 は CE と一致する）。
    focal_gamma: float = 0.0
    # any_injury 陽性患者の系列を学習時に何倍に複製するか。1 なら複製しない。
    # 検証系列には適用しない（`upsampled_train_positions` は学習位置だけを受け取る）。
    positive_upsample: int = 1
    seed: int = SPLIT_SEED
    extra: dict[str, Any] = field(default_factory=dict[str, Any])

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        extra = payload.pop("extra")
        return {**payload, **extra}


RECIPES: dict[str, RecipeConfig] = {
    "E01": RecipeConfig(
        recipe="E01",
        hypothesis=(
            "2.5D CNN（48 スライス・max 集約）で 13 列を同時に予測すれば、"
            "画像を使わない定数ベースライン 0.626998 を下回る"
        ),
        changed_one_thing="定数予測 → 2.5D CNN（これが画像を使う最初の run）",
    ),
    "E02": RecipeConfig(
        recipe="E02",
        hypothesis=(
            "スライス集約を max から注意プーリングへ変えると、"
            "損傷が一部スライスにしか写らない症例で改善する（K080 の別条件再検証）"
        ),
        changed_one_thing="スライス集約を max → attention に変える",
        pool_mode="attention",
    ),
    "E03": RecipeConfig(
        recipe="E03",
        hypothesis=(
            "患者単位の集約を max から mean へ変えると、2 系列ある患者で偽陽性が減って改善する"
        ),
        changed_one_thing="患者単位の集約を max → mean に変える",
        patient_pool="mean",
    ),
    "E04": RecipeConfig(
        recipe="E04",
        hypothesis=(
            "損失の重みを公式 metric と揃えないと、重みの大きいクラス"
            "（extravasation injury=6、high=4）の学習が足りず悪化する"
        ),
        changed_one_thing="損失の重み付けを metric 準拠 → 一様に変える",
        use_metric_weights=False,
    ),
    # --- ここから P6（上位解法を読んだ後に設計したアブレーション） ---
    # README の P5 節 S1〜S3 を読んで選んだ着眼点。P4 の候補とは選定計画を分ける。
    # E07（補助セグメンテーション損失）と E08（臓器クロップ）は inputs.py の
    # P6_ABLATION_CANDIDATES に事前宣言してあるが、**ここには入口が無い**。
    # どちらもマスクの読み込み経路（nibabel・3D seg の学習）が要るためで、
    # 実装していない run を回せる見せかけにしない。実装したらここへ足す。
    "E05": RecipeConfig(
        recipe="E05",
        stage="p6",
        hypothesis=(
            "スライス集約を GRU にすると、max や注意プーリングより改善する"
            "（S1 の Coat Lite + GRU、S2 の BiLSTM、6 位の GRU に共通する着眼点 A2）"
        ),
        changed_one_thing="スライス集約を（P4 の勝者）→ GRU に変える",
        pool_mode="gru",
    ),
    "E06": RecipeConfig(
        recipe="E06",
        stage="p6",
        hypothesis=(
            "陽性の upsample と focal loss で、陽性が 2%（bowel）・6%（extravasation）しかない"
            "群の学習が進む（S3 スライド 14 の着眼点 A5。ただし S3 の数値は AUC で本 metric ではない）"
        ),
        # S3 の A5 は「陽性の upsample」と「focal loss」の 2 因子だが、
        # 「変更は一度に 1 つだけ」の原則に従い、ここでは focal loss だけを変える。
        # upsample の効果は本 run では測らない（README の P6 節に未検証として記録する）。
        changed_one_thing="損失を重み付き CE → focal loss（gamma=2）に変える",
        focal_gamma=2.0,
    ),
    "E07": RecipeConfig(
        recipe="E07",
        stage="p6",
        hypothesis=(
            "focal loss に陽性の upsample を重ねると、陽性が 2%（bowel）・6%（extravasation）"
            "しかない群の学習がさらに進む（S3 スライド 14 の着眼点 A5 の残り半分）"
        ),
        # E06 を基準にした 1 因子変更。E06 で focal loss 単独の効果を測ってあるので、
        # ここで upsample を足せば A5 の 2 因子を片方ずつ比較できる。
        changed_one_thing="E06 に対して、any_injury 陽性患者の系列を学習時に 10 倍へ複製する",
        focal_gamma=2.0,
        positive_upsample=10,
    ),
    "E08": RecipeConfig(
        recipe="E08",
        stage="p6",
        hypothesis=(
            "focal loss で陽性群が学習できるようになった状態なら、"
            "GRU 集約（A2）が max より効く（E05 単独では効かなかった組み合わせ効果を見る）"
        ),
        # E06 を基準にした 1 因子変更。E05（GRU 単独）と E06（focal 単独）が揃っているので、
        # 組み合わせ効果を片方ずつの実験と比べて判断できる。
        changed_one_thing="E06 に対して、スライス集約を max → GRU に変える",
        focal_gamma=2.0,
        pool_mode="gru",
    ),
}


def fold_positions(refs: list[SeriesRef], fold: int) -> tuple[list[int], list[int]]:
    """fold の学習位置と検証位置に分ける。学習と検査が同じ関数を通るように切り出してある。"""
    train = [i for i, ref in enumerate(refs) if ref.fold != fold]
    valid = [i for i, ref in enumerate(refs) if ref.fold == fold]
    if not train or not valid:
        raise ValueError(f"fold {fold} の学習系列または検証系列が空です")
    return train, valid


def check_upsample_excludes_validation(
    cfg: RecipeConfig,
    refs: list[SeriesRef],
    labels: pd.DataFrame,
) -> dict[str, Any]:
    """陽性 upsample が検証系列を一度も複製しないことを、全 fold で確認する。

    学習側と同じ `fold_positions` → `upsampled_train_positions` の経路を通す。
    異常対照として、検証位置まで混ぜて渡すと検証系列が複製されることを示し、
    「学習位置だけを渡す」という呼び出し側の契約に効力があることを確かめる。
    """
    folds = sorted({ref.fold for ref in refs})
    duplicated = 0
    for fold in folds:
        train, valid = fold_positions(refs, fold)
        valid_set = set(valid)
        expanded = upsampled_train_positions(train, refs, labels, factor=cfg.positive_upsample)
        leaked = valid_set & set(expanded)
        if leaked:
            raise ValueError(f"fold {fold} の検証系列が学習側に入りました: {sorted(leaked)[:5]}")
        duplicated += len(expanded) - len(train)

    if cfg.positive_upsample > 1:
        # 異常対照: 学習位置と検証位置を混ぜて渡すと、検証系列の陽性が複製される。
        fold = folds[0]
        train, valid = fold_positions(refs, fold)
        mixed = upsampled_train_positions(train + valid, refs, labels, factor=cfg.positive_upsample)
        counts = Counter(mixed)
        if not any(counts[i] > 1 for i in valid):
            raise ValueError("異常対照が成立しません: 検証位置を渡しても複製が起きませんでした")
    return {"folds": len(folds), "duplicated_positions": duplicated}


def upsampled_train_positions(
    train_positions: list[int],
    refs: list[SeriesRef],
    labels: pd.DataFrame,
    *,
    factor: int,
) -> list[int]:
    """学習系列のうち any_injury 陽性患者の系列を factor 倍に複製する。

    呼び出し側が学習位置だけを渡す前提で、この関数は受け取った位置しか返さない
    （検証系列の位置は入力に含まれないので、複製されようがない）。
    複製は決定論的で、元の並び順の中で各陽性位置を連続して繰り返す。
    """
    if factor < 1:
        raise ValueError(f"upsample は 1 以上にしてください: {factor}")
    if factor == 1:
        return list(train_positions)
    positive = set(labels.loc[labels["any_injury"] == 1, "patient_id"].astype(int))
    out: list[int] = []
    for i in train_positions:
        out.extend([i] * factor if int(refs[i].patient_id) in positive else [i])
    return out


def metric_class_weights() -> torch.Tensor:
    """13 列それぞれの公式重み。学習損失と評価指標の向きを揃えるために使う。"""
    weights = [
        float(INJURY_WEIGHTS[group][level]) for group in ALL_GROUPS for level in levels(group)
    ]
    if len(weights) != len(target_columns()):
        raise ValueError(f"重みの数が列数と合いません: {len(weights)}")
    return torch.tensor(weights, dtype=torch.float32)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def aggregate_to_patients(
    series_probs: np.ndarray, refs: list[SeriesRef], patient_ids: list[str], *, pool: PatientPool
) -> np.ndarray:
    """系列ごとの確率を患者単位へ集約する。

    `max` は「どちらかの系列に損傷が写っていれば損傷」、`mean` は両系列の平均。
    健常列も同じ規則で集約してから群内正規化するので、行和は採点側で 1 に直る。
    """
    if series_probs.shape[0] != len(refs):
        raise ValueError(f"系列数が合いません: {series_probs.shape[0]} != {len(refs)}")
    index_of = {patient: position for position, patient in enumerate(patient_ids)}
    buckets: list[list[np.ndarray]] = [[] for _ in patient_ids]
    for position, ref in enumerate(refs):
        if ref.patient_id not in index_of:
            raise ValueError(f"系列の患者が患者表にありません: {ref.patient_id}")
        buckets[index_of[ref.patient_id]].append(series_probs[position])

    out = np.zeros((len(patient_ids), series_probs.shape[1]), dtype=np.float64)
    for position, rows in enumerate(buckets):
        if not rows:
            raise ValueError(f"系列が 1 本も無い患者がいます: {patient_ids[position]}")
        stacked = np.stack(rows, axis=0)
        out[position] = stacked.max(axis=0) if pool == "max" else stacked.mean(axis=0)
    return out


def normalize_groups(probs: np.ndarray) -> np.ndarray:
    """群ごとに行和 1 へ正規化する（採点と同じ向き）。"""
    out = probs.astype(np.float64, copy=True)
    columns = list(target_columns())
    for group in ALL_GROUPS:
        names = group_columns(group)
        start = columns.index(names[0])
        stop = start + len(names)
        block = out[:, start:stop]
        totals = block.sum(axis=1, keepdims=True)
        if not np.isfinite(totals).all() or totals.min() <= 0:
            raise ValueError(f"{group} の行和が正ではありません: min={totals.min()}")
        out[:, start:stop] = block / totals
    return out


def predictions_frame(patient_ids: list[str], probs: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({UNIT_COLUMN: [int(pid) for pid in patient_ids]})
    for position, column in enumerate(target_columns()):
        frame[column] = probs[:, position]
    return frame


@dataclass(frozen=True)
class FoldResult:
    """1 fold の学習結果。

    `logit_min` / `logit_max` は softmax を通す前のモデル出力の範囲である。
    確率になってからでは、logit が `-inf` でも softmax の出力が有限値になってしまい、
    `raw_logit_finite` が名前どおりの検査にならない（レビュー指摘 P2-4）。
    """

    probs: np.ndarray
    valid_positions: list[int]
    checkpoint: Path
    logit_min: float
    logit_max: float


def train_one_fold(
    *,
    cfg: RecipeConfig,
    run_id: str,
    fold: int,
    refs: list[SeriesRef],
    labels: pd.DataFrame,
    reader: TarSeriesReader,
    device: torch.device,
    num_workers: int,
    log: Callable[[str], None],
) -> FoldResult:
    """1 fold を学習し、その fold の検証系列に対する確率を返す。

    検証ラベルは採点にしか使わない。epoch 数は事前に固定し、検証スコアで止めない。
    """
    train_positions, valid_positions = fold_positions(refs, fold)

    seed_everything(cfg.seed + fold)
    model = TraumaModel(backbone=cfg.backbone, pool_mode=cfg.pool_mode, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    weights = metric_class_weights().to(device) if cfg.use_metric_weights else None

    def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if cfg.focal_gamma > 0.0:
            return group_focal_loss(logits, targets, gamma=cfg.focal_gamma, class_weights=weights)
        return group_cross_entropy(logits, targets, class_weights=weights)

    train_positions = upsampled_train_positions(
        train_positions, refs, labels, factor=cfg.positive_upsample
    )
    train_dataset = SeriesDataset(
        [refs[i] for i in train_positions],
        labels,
        reader,
        num_slices=cfg.num_slices,
        image_size=cfg.image_size,
    )
    valid_dataset = SeriesDataset(
        [refs[i] for i in valid_positions],
        labels,
        reader,
        num_slices=cfg.num_slices,
        image_size=cfg.image_size,
    )
    # num_workers は結果を変えない（データ拡張を入れていないので、worker は tar の読み出しと
    # JPEG のデコードだけを並列化する。shuffle の乱数は main プロセスの generator が持つ）。
    # そのため `RecipeConfig` ではなく実行時の引数にしてある。
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        seen = 0
        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = loss_fn(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * images.shape[0]
            seen += images.shape[0]
        log(f"  fold {fold} epoch {epoch + 1}/{cfg.epochs} loss={total_loss / max(seen, 1):.5f}")

    model.eval()
    chunks: list[np.ndarray] = []
    # softmax を通す前の logit を見る。確率になってからでは、logit が -inf でも
    # softmax の出力が有限値になってしまい、異常を検出できない。
    logit_min = float("inf")
    logit_max = float("-inf")
    with torch.no_grad():
        for images, _, _ in valid_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
            raw = logits.float()
            if not torch.isfinite(raw).all():
                raise ValueError("モデルが出した logit に NaN / Inf があります")
            logit_min = min(logit_min, float(raw.min()))
            logit_max = max(logit_max, float(raw.max()))
            probs = group_softmax(raw)
            values = probs.cpu().numpy().astype(np.float64)
            if not np.isfinite(values).all():
                raise ValueError("推論結果に NaN / Inf があります")
            chunks.append(values)

    # **run_id 固有の場所に置く。** 以前は `{recipe}_fold{fold}.pt` だったので、
    # `--attempt r2` で run_id が変わっても保存先が同じになり、前の attempt の
    # チェックポイントを黙って上書きできた（レビュー指摘 P1-1）。
    # 既存 E06 のファイルは `checkpoints/E06_fold0.pt` のままで、
    # そのパスは再推論監査の `external_outputs` に記録済みなので動かさない。
    checkpoint = OUTPUT_DIR / "checkpoints" / run_id / f"fold{fold}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        raise FileExistsError(
            f"チェックポイントが既にあります: {checkpoint}。"
            "別の attempt を使うか、残骸を dev orphans で片付けてください"
        )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "recipe": cfg.to_dict(),
            "fold": fold,
            "run_id": run_id,
        },
        checkpoint,
    )
    return FoldResult(
        probs=np.concatenate(chunks, axis=0),
        valid_positions=valid_positions,
        checkpoint=checkpoint,
        logit_min=logit_min,
        logit_max=logit_max,
    )


def make_assess_oof(
    labels: pd.DataFrame, fold_ids: np.ndarray
) -> Callable[[Callable[[str], Path], ExperimentRecord], tuple[list[float], float]]:
    """公開時に、保存した OOF を読み直して独立に再採点する。

    記録されたスコアをそのまま信じない。生の確率（群内正規化の前）も保存しているので、
    正規化を再構成して保存値と一致することまで確かめる。
    """
    solution = labels.copy()
    columns = list(target_columns())

    def _assess(
        get_path: Callable[[str], Path], record: ExperimentRecord
    ) -> tuple[list[float], float]:
        oof = pd.read_csv(get_path("oof.csv"))
        check_predictions(oof)
        check_patient_ids(solution, oof)

        raw = np.load(get_path("raw_patient_probs.npy"))
        if raw.dtype != np.float64 or raw.shape != (len(solution), len(columns)):
            raise ValueError(
                f"raw_patient_probs.npy の形状・dtype が不正です: {raw.shape} {raw.dtype}"
            )
        if not np.isfinite(raw).all():
            raise ValueError("raw_patient_probs.npy に NaN / Inf があります")
        rebuilt = normalize_groups(raw)
        if not np.allclose(oof[columns].to_numpy(dtype=np.float64), rebuilt, atol=1e-12, rtol=0.0):
            raise ValueError("保存 oof.csv が、生の確率からの独立再構成と一致しません")
        del record

        fold_scores = [
            trauma_score(solution.loc[fold_ids == fold], oof.loc[fold_ids == fold]).score
            for fold in range(N_SPLITS)
        ]
        return fold_scores, trauma_score(solution, oof).score

    return _assess


def run_experiment(*, recipe: str, attempt: str | None, num_shards: int, num_workers: int) -> str:
    """1 レシピを 5-fold で学習し、患者単位の OOF を公開する。"""
    cfg = RECIPES[recipe]
    run_id = cfg.recipe if attempt is None else f"{cfg.recipe}-{attempt}"

    split_record = verify_split()
    labels = load_labels()
    series = load_series_meta()
    fold_ids = load_fold_ids()
    data_hash = str(split_record["data_hash"])
    split_hash = str(split_record["split_hash"])

    refs = build_series_refs(labels, series, fold_ids)
    expected_series = [ref.series_id for ref in refs]
    # 前処理の既定（ct_prep.CtPrepSpec）から num_slices と解像度だけ差し替える。
    # ImagePrepSpec を作り直すと mode / interpolation / jpeg_quality / subsampling が
    # ImagePrepSpec 側の既定に戻り、cache_id が変わって既存キャッシュを見失う（実際に踏んだ）。
    default = CtPrepSpec()
    spec = replace(
        default,
        num_slices=cfg.num_slices,
        image=replace(default.image, size=cfg.image_size),
    )
    cache = load_cache(spec, num_shards=num_shards, expected_series=expected_series)

    execution = ExecutionContract(
        data_hash=data_hash,
        training={
            "recipe": cfg.to_dict(),
            "split_version": SPLIT_VERSION,
            "split_hash": split_hash,
            "assignment_hash": str(split_record["assignment_hash"]),
            "n_splits": N_SPLITS,
            "split_seed": SPLIT_SEED,
            "uses_images": True,
            "cache_id": cache.cache_id,
            "cache_manifest_sha256": cache.manifest_sha256,
            "pretrained_model": {"source": "timm", "backbone": cfg.backbone, "pretrained": True},
            "export_retrain_policy": "cv_fold_ensemble_from_sealed_checkpoints",
        },
    )
    source = build_source_spec(
        extra_files=(
            f"{COMPETITION_REL}/src/experiment.py",
            # 患者・系列の fold 分離と any_injury 導出の検査は E00 と同じものを使う
            # （コンペ間ではなく同一コンペ内の共有なので baseline.py に置いたまま参照する）。
            f"{COMPETITION_REL}/src/baseline.py",
            f"{COMPETITION_REL}/src/dataset.py",
            f"{COMPETITION_REL}/src/models.py",
            f"{COMPETITION_REL}/src/ct_prep.py",
            f"{COMPETITION_REL}/src/cache.py",
            f"{COMPETITION_REL}/src/preprocess_kernel.py",
        ),
        settings={
            "recipe": cfg.to_dict(),
            "split_version": SPLIT_VERSION,
            "n_splits": N_SPLITS,
            "split_seed": SPLIT_SEED,
            "cache_id": cache.cache_id,
        },
        execution=execution,
    )
    plan = build_selection_plan(
        {
            "metric": METRIC,
            "greater_is_better": False,
            "score_basis": "pooled",
            "split_version": SPLIT_VERSION,
            "split_hash": split_hash,
        },
        stage=cfg.stage,
    )

    store = RunStore(COMPETITION_DIR)
    inputs: dict[str, str] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patient_ids = [str(pid) for pid in labels[UNIT_COLUMN].to_numpy()]
    t0 = time.time()

    def log(message: str) -> None:
        print(message, flush=True)

    with reserve_cv(store, run_id, source, inputs, plan) as (reservation, start):
        assert start.recorder is not None
        rec = start.recorder

        rec.run(
            "external_assets",
            kind="asset",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash},
            subject_paths={"p0-sources.json": COMPETITION_DIR / "analysis" / "p0-sources.json"},
            check=lambda: {"files": len(verify_sources()["files"])},
        )
        rec.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={
                "data_hash": data_hash,
                "manifest_sha256": cache.manifest_sha256,
            },
            subject_paths={"manifest.json": cache.files_dir / "manifest.json"},
            check=lambda: {"shards": cache.num_shards},
        )
        rec.run(
            "patient_group_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash, "split_hash": split_hash},
            check=lambda: check_patient_disjoint(labels, fold_ids),
        )
        rec.run(
            "upsample_excludes_validation",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash, "split_hash": split_hash},
            check=lambda: check_upsample_excludes_validation(cfg, refs, labels),
        )
        rec.run(
            "series_fold_disjoint",
            kind="invariant",
            boundary="prepare",
            subject_hashes={"data_hash": data_hash, "split_hash": split_hash},
            check=lambda: check_series_disjoint(labels, series, fold_ids),
        )
        rec.run(
            "derived_series_coverage_complete",
            kind="invariant",
            boundary="prepare",
            subject_hashes={
                "data_hash": data_hash,
                "manifest_sha256": cache.manifest_sha256,
            },
            check=lambda: {"series": len(expected_series)},
        )
        rec.run(
            "slice_order_deterministic",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={
                "data_hash": data_hash,
                "manifest_sha256": cache.manifest_sha256,
            },
            check=lambda: audit_series_metadata(cache, expected_series, spec),
        )

        reader = TarSeriesReader(cache.files_dir, cache.num_shards)
        try:
            series_probs = np.zeros((len(refs), len(target_columns())), dtype=np.float64)
            logit_ranges: list[tuple[float, float]] = []
            # CV 公開と一緒に封印するチェックポイント（レビュー指摘 P2-1）。
            fold_checkpoints: list[Path] = []
            for fold in range(N_SPLITS):
                outcome = train_one_fold(
                    cfg=cfg,
                    run_id=run_id,
                    fold=fold,
                    refs=refs,
                    labels=labels,
                    reader=reader,
                    device=device,
                    num_workers=num_workers,
                    log=log,
                )
                series_probs[outcome.valid_positions] = outcome.probs
                logit_ranges.append((outcome.logit_min, outcome.logit_max))
                fold_checkpoints.append(outcome.checkpoint)
        finally:
            reader.close()

        raw_patient = aggregate_to_patients(series_probs, refs, patient_ids, pool=cfg.patient_pool)
        normalized = normalize_groups(raw_patient)
        oof = predictions_frame(patient_ids, normalized)

        rec.run(
            "raw_logit_finite",
            kind="invariant",
            # 検査するのはモデル直後（softmax の前）の logit である。
            # 共通基盤の Boundary に model_output が無いので pre_postprocess を使うが、
            # 見ている値は `train_one_fold` が fold ごとに実測した生の logit の範囲で、
            # 患者集約後の確率ではない（`aggregated_probability_finite` がそちら）。
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "raw_sha256": array_sha256(raw_patient),
            },
            check=lambda: check_logit_ranges(logit_ranges),
        )
        rec.run(
            "aggregated_probability_finite",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={
                "data_hash": data_hash,
                "raw_sha256": array_sha256(raw_patient),
            },
            check=lambda: check_finite(raw_patient),
        )
        rec.run(
            "probability_bounded",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": data_hash, "oof_sha256": array_sha256(normalized)},
            check=lambda: check_predictions(oof),
        )
        rec.run(
            "group_probability_sum_positive",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": data_hash, "raw_sha256": array_sha256(raw_patient)},
            check=lambda: check_group_sums_array(raw_patient),
        )
        rec.run(
            "pre_postprocess",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": data_hash, "oof_sha256": array_sha256(normalized)},
            check=lambda: check_normalization_is_reconstructible(raw_patient, normalized),
        )
        rec.verify_parity(
            "execution_path_parity",
            boundary="pre_postprocess",
            left_label="run_output",
            left=normalized,
            right_label="renormalized_from_raw",
            right=normalize_groups(raw_patient),
            subject_hashes={"data_hash": data_hash, "oof_sha256": array_sha256(normalized)},
        )
        rec.run(
            "any_injury_derivation",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": data_hash, "oof_sha256": array_sha256(normalized)},
            check=lambda: check_any_injury_derivation(labels, oof),
        )
        rec.run(
            "submission_id_alignment",
            kind="invariant",
            boundary="cv_publish",
            subject_hashes={"data_hash": data_hash},
            check=lambda: check_submission_alignment(labels, oof),
        )
        rec.run(
            "crop_source_parity",
            kind="invariant",
            boundary="feature_build",
            subject_hashes={"data_hash": data_hash, "cache_id_sha256": array_sha256(raw_patient)},
            check=lambda: check_no_crop_in_recipe(cfg),
        )
        rec.run(
            "model_load",
            kind="invariant",
            boundary="model_load",
            subject_hashes={"data_hash": data_hash},
            subject_paths={"experiment.py": Path(__file__).resolve()},
            check=lambda: check_pretrained_load(cfg),
        )
        rec.run(
            "calibration_fit_excludes_outer_val",
            kind="invariant",
            boundary="pre_postprocess",
            subject_hashes={"data_hash": data_hash, "oof_sha256": array_sha256(normalized)},
            check=lambda: check_no_label_fitted_postprocess(cfg),
        )

        scored = trauma_score(labels, oof)
        fold_scores = [
            trauma_score(labels.loc[fold_ids == fold], oof.loc[fold_ids == fold]).score
            for fold in range(N_SPLITS)
        ]

        def _write_outputs(directory: Path) -> None:
            # **チェックポイントを CV 公開と一緒に封印する**（レビュー指摘 P2-1）。
            # 以前は `ArtifactContract` が OOF・生予測・metrics の 3 件だけで、
            # `export_retrain_policy = "cv_fold_ensemble_from_sealed_checkpoints"` を
            # 宣言しているのに肝心の重みが封印されていなかった。
            # 既存 E06 の記録は追記のみなので書き換えず、これから学習する run に効く。
            for fold, path in enumerate(fold_checkpoints):
                shutil.copy2(path, directory / f"fold{fold}.pt")
            oof.to_csv(directory / "oof.csv", index=False, lineterminator="\n")
            np.save(directory / "raw_patient_probs.npy", raw_patient)
            (directory / "fold_metrics.json").write_text(
                json.dumps(
                    {
                        "metric": METRIC,
                        "pooled": scored.score,
                        "group_losses": scored.group_losses,
                        "any_injury_loss": scored.any_injury_loss,
                        "fold_scores": fold_scores,
                        "note": "選定は pooled。fold 平均は sample weight の分母が違うので一致しない。",
                    },
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
                newline="\n",
            )

        record = ExperimentRecord(
            competition_id=COMPETITION_SLUG,
            run_id=run_id,
            metric=METRIC,
            greater_is_better=False,
            data_version=DATA_VERSION,
            data_hash=data_hash,
            split_version=SPLIT_VERSION,
            split_hash=split_hash,
            seed=cfg.seed,
            hypothesis=cfg.hypothesis,
            changed_one_thing=cfg.changed_one_thing,
            model=f"{cfg.backbone}:{cfg.pool_mode}:{cfg.patient_pool}",
            params=cfg.to_dict(),
            fold_scores=fold_scores,
            oof_score=scored.score,
            runtime_sec=round(time.time() - t0, 2),
            code_version=code_version(REPO_ROOT),
            inputs=inputs,
        )
        publish_gated_cv(
            store,
            reservation,
            record,
            _write_outputs,
            source=source,
            before_training=start,
            assess=make_assess_oof(labels, fold_ids),
            artifact_contract=build_artifact_contract(
                patient_ids, n_checkpoints=len(fold_checkpoints), source=source
            ),
        )
        print(
            f"PUBLISHED {run_id}: pooled={scored.score:.6f} folds={[round(s, 6) for s in fold_scores]}"
        )
    return run_id


def check_logit_ranges(ranges: list[tuple[float, float]]) -> dict[str, float]:
    """各 fold のモデルが出した logit（softmax 前）が有限で、常識的な範囲にあること。

    `train_one_fold` が fold ごとに実測した最小・最大を受け取る。空なら落とす
    （検査が何も見ずに PASS になるのを防ぐ）。
    """
    if not ranges:
        raise ValueError("logit の範囲が 1 fold も記録されていません")
    minimum = min(lo for lo, _ in ranges)
    maximum = max(hi for _, hi in ranges)
    if not np.isfinite([minimum, maximum]).all():
        raise ValueError(f"logit に NaN / Inf があります: [{minimum}, {maximum}]")
    # 学習が発散していれば softmax が飽和して log loss が壊れる。
    # 実測は概ね |logit| < 20 なので、桁が変わったら気づけるようにしておく。
    if max(abs(minimum), abs(maximum)) > 100.0:
        raise ValueError(f"logit が発散しています: [{minimum}, {maximum}]")
    return {"min": minimum, "max": maximum, "folds": float(len(ranges))}


def check_finite(values: np.ndarray) -> dict[str, float]:
    """集約前の確率が有限で、確率の範囲に収まっていること。"""
    if not np.isfinite(values).all():
        raise ValueError("集約前の確率に NaN / Inf があります")
    if values.min() < 0.0 or values.max() > 1.0:
        raise ValueError(f"集約前の確率が [0,1] の外です: [{values.min()}, {values.max()}]")
    return {"min": float(values.min()), "max": float(values.max())}


def check_group_sums_array(values: np.ndarray) -> dict[str, float]:
    """群ごとの行和が正であること（正規化の前に見る）。"""
    columns = list(target_columns())
    minimum = float("inf")
    for group in ALL_GROUPS:
        names = group_columns(group)
        start = columns.index(names[0])
        totals = values[:, start : start + len(names)].sum(axis=1)
        if not np.isfinite(totals).all() or totals.min() <= 0.0:
            raise ValueError(f"{group} の行和が正ではありません: min={totals.min()}")
        minimum = min(minimum, float(totals.min()))
    return {"min_group_sum": minimum}


def check_normalization_is_reconstructible(
    raw: np.ndarray, normalized: np.ndarray
) -> dict[str, int]:
    """後処理が「群内正規化だけ」であること。生の値から再構成できれば、他の細工は無い。"""
    rebuilt = normalize_groups(raw)
    if not np.allclose(normalized, rebuilt, atol=1e-12, rtol=0.0):
        raise ValueError("後処理が群内正規化だけではありません")
    return {"rows": int(normalized.shape[0]), "columns": int(normalized.shape[1])}


MASK_MODULES = frozenset({"nibabel", "SimpleITK", "scipy.ndimage"})


def top_level_imports(path: Path) -> set[str]:
    """ファイルが import しているモジュール名を構文木から集める。

    文字列一致で探すと、説明コメントに出てくるだけの語に反応する（実際に起きた）。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


def check_no_crop_in_recipe(cfg: RecipeConfig) -> dict[str, int]:
    """クロップを使っていないこと（H3 を見送る場合も免除しない）。

    レシピの設定と、学習経路が実際に import しているモジュールの両方で確かめる。
    """
    settings = cfg.to_dict()
    offenders = sorted(key for key in settings if "crop" in key or "mask" in key)
    if offenders:
        raise ValueError(f"レシピにクロップ関連の設定があります: {offenders}")
    imported = top_level_imports(Path(__file__).resolve())
    mask_imports = sorted(imported & MASK_MODULES)
    if mask_imports:
        raise ValueError(f"学習経路がマスク読み込みを import しています: {mask_imports}")
    return {"crop_sources": 0}


def pretrained_provenance(backbone: str) -> dict[str, Any]:
    """事前学習重みの来歴を、観測できる範囲で記録する。

    **限界を先に書く。** `timm` の `pretrained=True` は重みを HuggingFace Hub から
    取ってキャッシュする。ここで記録するのは**ローカルのキャッシュファイルを観測した
    結果**（`local_observed`）であって、取得元を固定した証跡（`upstream_pinned`）ではない。

    E01〜E08 はこの固定なしに学習した。それらの再現性は、**学習後の重みから
    OOF をビット一致で再現できること**（`p7_oof_reinference_v3`。監査対象コードを
    直したので v2 から取り直した）で担保しており、
    事前学習重みの同一性は保証していない（レビュー指摘 P2-4）。

    今後の run では、ここで得たハッシュを契約に載せて固定すること。
    """
    import timm

    # `get_pretrained_cfg` は timm のバージョンによって空を返す。
    # 実際に使うのと同じ経路（create_model）で設定を読む。
    model = timm.create_model(backbone, pretrained=False, num_classes=0)
    config = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None)
    if not config:
        return {"provenance": "unavailable", "backbone": backbone, "pinned": False}
    settings = dict(config)

    info: dict[str, Any] = {
        "provenance": "local_observed",
        "backbone": backbone,
        "hf_hub_id": settings.get("hf_hub_id"),
        "hf_hub_filename": settings.get("hf_hub_filename"),
        "url": settings.get("url"),
        "tag": settings.get("tag"),
        "architecture": settings.get("architecture"),
        "pinned": False,
    }

    # キャッシュに実体があればハッシュを観測する（取得元の固定ではない）。
    files: dict[str, str] = {}
    hub_id = info["hf_hub_id"]
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if hub_id and hub.is_dir():
        prefix = "models--" + str(hub_id).replace("/", "--")
        for directory in hub.glob(f"{prefix}/snapshots/*"):
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix in {".safetensors", ".bin"}:
                    files[path.name] = file_sha256(path)
    # torch hub 側（url 経由で落ちた .pth）も見る
    url = info["url"]
    torch_hub = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    if url and torch_hub.is_dir():
        name = str(url).rsplit("/", 1)[-1]
        candidate = torch_hub / name
        if candidate.is_file():
            files[name] = file_sha256(candidate)
    info["observed_files"] = files
    return info


def check_pretrained_load(cfg: RecipeConfig) -> dict[str, Any]:
    """事前学習重みのロードが、宣言どおり行われていること。

    ロード直後に重みの過不足と共有構造を見る。`timm` に任せきりにせず、
    分類ヘッドが置き換わっていること（num_classes=0 で作って自前の head を付けたこと）を確かめる。

    **重みの実体は固定していない。** 何を観測できたかは `pretrained_provenance` が返す。
    """
    model = TraumaModel(backbone=cfg.backbone, pool_mode=cfg.pool_mode, pretrained=True)
    state = model.state_dict()
    head_keys = sorted(key for key in state if key.startswith("head."))
    if head_keys != ["head.bias", "head.weight"]:
        raise ValueError(f"分類ヘッドの構造が想定と違います: {head_keys}")
    if int(state["head.weight"].shape[0]) != len(target_columns()):
        raise ValueError(f"出力次元が 13 ではありません: {state['head.weight'].shape}")
    backbone_keys = [key for key in state if key.startswith("backbone.")]
    if not backbone_keys:
        raise ValueError("バックボーンの重みがありません")
    if any(
        not torch.isfinite(value).all() for value in state.values() if value.is_floating_point()
    ):
        raise ValueError("ロードした重みに NaN / Inf があります")
    provenance = pretrained_provenance(cfg.backbone)
    return {
        "backbone_tensors": len(backbone_keys),
        "head_out": len(target_columns()),
        "pretrained_provenance": provenance["provenance"],
        "pretrained_pinned": provenance.get("pinned", False),
        "pretrained_files": len(provenance.get("observed_files", {})),
    }


def check_no_label_fitted_postprocess(cfg: RecipeConfig) -> dict[str, int]:
    """ラベルを使う後処理が入っていないこと。

    この run の後処理は群内正規化だけで、外側検証ラベルから係数を決める工程は無い。
    H1（較正）を試す run では、ここを「学習患者だけから係数を決めたこと」の検査に差し替える。
    """
    settings = cfg.to_dict()
    offenders = sorted(key for key in settings if "calibrat" in key or "threshold" in key)
    if offenders:
        raise ValueError(f"レシピに較正の設定があります（この run では未対応）: {offenders}")
    return {"label_fitted_steps": 0}


def validate_pt_checkpoint(path: Path) -> dict[str, str]:
    """`ValidatorContract` 用: `.pt` が読み出せる辞書で、期待する鍵を持つこと。"""
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"不正なチェックポイントです: {path}")
    missing = {"state_dict", "recipe", "fold", "run_id"} - set(payload)
    if missing:
        raise ValueError(f"チェックポイントに鍵がありません: {sorted(missing)}")
    state = payload["state_dict"]
    if not isinstance(state, dict) or not state:
        raise ValueError(f"state_dict が空です: {path}")
    return {"sha256": file_sha256(path)}


def build_artifact_contract(
    patient_ids: list[str], *, n_checkpoints: int, source: SourceSpec
) -> ArtifactContract:
    """公開成果物の契約。未宣言のファイルは拒否する。

    `n_checkpoints` が正なら fold チェックポイントも成果物として封印する
    （レビュー指摘 P2-1）。既存 E06 は 3 件のまま公開済みで、その記録は変えない。
    """
    columns = (UNIT_COLUMN, *target_columns())
    rules: dict[str, ArtifactRule] = {
        "oof.csv": TableSchema(
            columns=columns,
            id_column=UNIT_COLUMN,
            unique_id=True,
            expected_ids=patient_ids,
            expected_rows=len(patient_ids),
            non_null_columns=columns,
            finite_numeric_columns=target_columns(),
            numeric_bounds=dict.fromkeys(target_columns(), (0.0, 1.0)),
        ),
        "raw_patient_probs.npy": ArraySchema(
            shape=(len(patient_ids), len(target_columns())),
            dtype="float64",
            finite="all",
            min_value=0.0,
            max_value=1.0,
        ),
        "fold_metrics.json": JsonSchema(
            required_keys=(
                "metric",
                "pooled",
                "group_losses",
                "any_injury_loss",
                "fold_scores",
                "note",
            ),
            root_type="object",
        ),
    }
    roles: dict[str, ArtifactRole] = {
        "oof.csv": "oof",
        "raw_patient_probs.npy": "other",
        "fold_metrics.json": "other",
    }
    if n_checkpoints:
        validator = ValidatorContract(
            validator_id="rsna066_pt_v1",
            source=source,
            validate=validate_pt_checkpoint,
        )
        for fold in range(n_checkpoints):
            name = f"fold{fold}.pt"
            rules[name] = validator
            roles[name] = "model"
    return ArtifactContract(rules=rules, roles=roles, allow_extra=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    parser.add_argument("--attempt", default=None)
    parser.add_argument("--num-shards", type=int, default=16)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader の worker 数。結果は変わらない（読み出しとデコードの並列化だけ）",
    )
    args = parser.parse_args()
    cast(Any, sys.stdout).reconfigure(line_buffering=True)
    run_experiment(
        recipe=args.recipe,
        attempt=args.attempt,
        num_shards=args.num_shards,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
