"""#067 の fold ごとの学習と予測（whole / crop）。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from dicom_io import to_world
from inputs import Coordinate
from labels import GROUPS, LEVELS
from nets import Classifier, Localizer
from pipeline import (
    ALL_CHANNELS,
    CROP_CHANNELS,
    CROP_CONTEXT,
    CROP_OUT,
    CROP_TRAINING,
    GROUP_INDEX,
    LOCALIZER_TRAINING,
    SEED,
    SIDED,
    WHOLE_DEPTH,
    WHOLE_OUT,
    WHOLE_TRAINING,
    Counts,
    SeriesTable,
    Tracking,
    crop_inputs,
    fit_classifier,
    fit_localizer,
    group_labels,
    level_outputs,
    localizer_inputs,
    localizer_targets,
    predict_classifier,
    predict_points,
    predict_sides,
    prior,
    seed_everything,
    seeded_classifier,
    shared_pairs,
    whole_inputs,
)
from routing import ROUTES, check_coverage, check_series_routing, expected_writes

State = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Recipe:
    mode: str  # "whole" | "crop"
    policy: str  # routing.POLICIES のキー
    weighted_loss: bool
    reweight: bool
    parent: str = ""  # 空でなければ、その run のチェックポイントを読み直して予測だけ行う


@dataclass(frozen=True)
class Ablation:
    """P6 の変更点。P4 の記録済み設定（Recipe）を変えないよう別に持つ。"""

    share_sides: bool = False  # 3 位の Split LR（foraminal・subarticular の左右共有）
    spinal_boost: float = 1.0  # 2 位の後処理（脊柱管 severe 最大値の倍率）


@dataclass
class Result:
    raw: np.ndarray  # 未補正の確率 (studies, 25, 3)
    states: dict[str, State]  # "f{fold}/{group}"・"f{fold}/localizer"
    load_reports: list[dict[str, int]] = field(default_factory=list[dict[str, int]])
    diagnostics: dict[str, object] = field(default_factory=dict[str, object])
    writes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=int))
    valid_scopes: dict[int, str] = field(default_factory=dict[int, str])  # fold → 検証で読んだ範囲

    def __post_init__(self) -> None:
        if self.writes.size == 0:
            self.writes = np.zeros(self.raw.shape[:2], dtype=int)


def cpu_state(model: torch.nn.Module) -> State:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fallback_prior(grades: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """全 study を、その fold の学習 study の部位別頻度で埋めた初期値。"""
    raw = np.empty((*grades.shape, 3))
    for fold in sorted(set(folds.tolist())):
        raw[folds == fold] = prior(grades[folds != fold])
    return raw


def _channels(group: str) -> int:
    return WHOLE_DEPTH[ROUTES[group]]


def run_whole(
    recipe: Recipe,
    grades: np.ndarray,
    folds: np.ndarray,
    studies: Sequence[int],
    series: SeriesTable,
    counts: Counts,
    track: Tracking,
    weights: Path | None,
    states: Mapping[str, State] | None = None,
) -> Result:
    """states を渡すと学習せず、その重みで各 fold の検証 study を予測する。"""
    raw = fallback_prior(grades, folds)
    result = Result(raw, {})
    for gi, group in enumerate(GROUPS):
        x, keep = whole_inputs(track, series, counts, studies, group)
        keep_arr = np.asarray(keep)
        y = group_labels(grades, group)[keep_arr]
        for fold in sorted(set(folds.tolist())):
            in_fold = folds[keep_arr] == fold
            name = f"f{fold}/{group}"
            model = seeded_classifier(
                SEED + 100 * fold + gi,
                group,
                _channels(group),
                weights if states is None else None,
                crop=False,
            )
            result.load_reports.append(model.load_report)
            if states is None:
                fit_classifier(
                    model,
                    x[~in_fold],
                    y[~in_fold],
                    out=WHOLE_OUT,
                    frac=1.0,
                    weighted=recipe.weighted_loss,
                    training=WHOLE_TRAINING,
                    seed=SEED + 100 * fold + gi,
                )
            else:
                model.load_state_dict(states[name], strict=True)
            probs = predict_classifier(model, x[in_fold], out=WHOLE_OUT, frac=1.0)
            rows = keep_arr[in_fold]
            raw[np.ix_(rows, GROUP_INDEX[group])] = probs
            result.writes[np.ix_(rows, GROUP_INDEX[group])] += 1
            result.valid_scopes[fold] = track.scope  # 入力は全 study 分を一度だけ読む
            result.states[name] = cpu_state(model)
            print(
                f"whole {group} fold {fold}: train {int((~in_fold).sum())} valid {int(in_fold.sum())}",
                flush=True,
            )
            del model
        del x
    return result


def gt_spinal_world(
    studies: Sequence[int],
    coordinates: Sequence[Coordinate],
    geometry_of: Mapping[tuple[int, int], np.ndarray],
) -> np.ndarray:
    """脊柱管の正解座標を患者座標 (studies, 5, 3) に変換する（欠損は NaN）。"""
    position = {study: i for i, study in enumerate(studies)}
    world = np.full((len(studies), len(LEVELS), 3), np.nan)
    for c in coordinates:
        if c.condition != "spinal_canal_stenosis" or c.study not in position:
            continue
        geometry = geometry_of[(c.study, c.series)]
        (row,) = np.flatnonzero(geometry[:, 0] == c.instance)
        world[position[c.study], LEVELS.index(c.level)] = to_world(geometry, int(row), c.x, c.y)
    return world


def hide_validation(gt_world: np.ndarray, folds: np.ndarray, fold: int) -> np.ndarray:
    """検証 study の正解座標を NaN にした写し。学習側の入力作成にはこれだけを渡す。"""
    masked = gt_world.copy()
    masked[folds == fold] = np.nan
    return masked


def _crop_set(
    track: Tracking,
    series: SeriesTable,
    counts: Counts,
    studies: Sequence[int],
    rows: np.ndarray,
    group: str,
    points: np.ndarray,
    all_kinds: bool,
    grades: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[float]]:
    """rows の study の切り出しを (サンプル, C, R, R) で返す。labels は学習用（grades を渡したとき）。"""
    xs, ys, owners, distances = [], [], [], []
    outputs = level_outputs(group)
    for r in rows:
        mask = np.isfinite(points[r]).all(-1)
        if not mask.any():
            continue
        made = crop_inputs(track, series, counts, studies[r], group, points[r], mask, all_kinds)
        if made is None:
            continue
        crops, d = made
        xs.append(crops)
        distances.extend(d)
        for level in np.flatnonzero(mask):
            owners.append((int(r), int(level)))
            if grades is not None:
                ys.append(grades[r, outputs[level]])
    x = np.concatenate(xs) if xs else np.empty((0,))
    y = np.stack(ys) if ys else np.empty((0,))
    return x, y, owners, distances


def run_crop(
    recipe: Recipe,
    grades: np.ndarray,
    folds: np.ndarray,
    studies: Sequence[int],
    series: SeriesTable,
    counts: Counts,
    track: Tracking,
    weights: Path | None,
    gt_world: np.ndarray,
    ablation: Ablation,
    states: Mapping[str, State] | None = None,
) -> Result:
    """states を渡すと学習せず、その局所化器と分類器で各 fold の検証 study を予測する。"""
    raw = fallback_prior(grades, folds)
    result = Result(raw, {})
    all_kinds = recipe.policy == "crop_all"
    if ablation.share_sides and all_kinds:
        raise ValueError("左右共有は対応する種別だけの切り出し（crop）で使う")
    track.scope = "localizer"
    xl, keep, geometries = localizer_inputs(track, series, counts, studies)
    keep_arr = np.asarray(keep)
    predicted = np.full_like(gt_world, np.nan)
    errors: list[float] = []
    for fold in sorted(set(folds.tolist())):
        in_fold = folds[keep_arr] == fold
        targets = localizer_targets(geometries, hide_validation(gt_world, folds, fold)[keep_arr])
        train = ~in_fold & np.isfinite(targets).all(-1).any(-1)
        seed_everything(SEED + 100 * fold + 9)
        localizer = Localizer(weights if states is None else None)
        result.load_reports.append(localizer.load_report)
        if states is None:
            fit_localizer(
                localizer, xl[train], targets[train], LOCALIZER_TRAINING, SEED + 100 * fold + 9
            )
        else:
            localizer.load_state_dict(states[f"f{fold}/localizer"], strict=True)
        valid_rows = keep_arr[in_fold]
        predicted[valid_rows] = predict_points(
            localizer, xl[in_fold], [geometries[i] for i in np.flatnonzero(in_fold)]
        )
        result.states[f"f{fold}/localizer"] = cpu_state(localizer)
        # 診断のみ: 検証 study の正解座標との距離（入力には使わない）
        diff = np.linalg.norm(predicted[valid_rows] - gt_world[valid_rows], axis=-1)
        errors.extend(diff[np.isfinite(diff)].tolist())
        print(f"localizer fold {fold}: median error {np.nanmedian(diff):.2f} mm", flush=True)
        del localizer
    result.diagnostics["localizer_error_mm"] = _quantiles(errors)
    for gi, group in enumerate(GROUPS):
        channels = ALL_CHANNELS if all_kinds else CROP_CHANNELS[group]
        outputs = level_outputs(group)
        shared = ablation.share_sides and group in SIDED
        plane: list[float] = []
        for fold in sorted(set(folds.tolist())):
            name = f"f{fold}/{group}"
            model = seeded_classifier(
                SEED + 100 * fold + gi,
                group,
                channels,
                weights if states is None else None,
                crop=True,
                shared=shared,
            )
            result.load_reports.append(model.load_report)
            trained = 0
            if states is None:
                track.scope = f"f{fold}/train"
                x_tr, y_tr, _, _ = _crop_set(
                    track,
                    series,
                    counts,
                    studies,
                    np.flatnonzero(folds != fold),
                    group,
                    hide_validation(gt_world, folds, fold),
                    all_kinds,
                    grades,
                )
                if shared:
                    x_tr, y_tr = shared_pairs(group, x_tr, y_tr)
                trained = len(y_tr)
                fit_classifier(
                    model,
                    x_tr,
                    y_tr,
                    out=CROP_OUT,
                    frac=1 / CROP_CONTEXT,
                    weighted=recipe.weighted_loss,
                    training=CROP_TRAINING,
                    seed=SEED + 100 * fold + gi,
                )
                del x_tr
            else:
                model.load_state_dict(states[name], strict=True)
            valid_rows = np.flatnonzero(folds == fold)
            track.scope = result.valid_scopes[fold] = f"f{fold}/valid"
            x_va, _, owners_va, distances = _crop_set(
                track, series, counts, studies, valid_rows, group, predicted, all_kinds, None
            )
            plane.extend(distances)
            probs = predict_sides(model, x_va, group, shared, out=CROP_OUT, frac=1 / CROP_CONTEXT)
            for (r, level), p in zip(owners_va, probs, strict=True):
                raw[r, outputs[level]] = p
                result.writes[r, outputs[level]] += 1
            result.states[name] = cpu_state(model)
            print(f"crop {group} fold {fold}: train {trained} valid {len(owners_va)}", flush=True)
            del model, x_va
        result.diagnostics[f"plane_distance_mm/{group}"] = _quantiles(plane)
    track.scope = ""
    return result


def check_validation(
    result: Result,
    policy: str,
    series: SeriesTable,
    counts: Counts,
    studies: Sequence[int],
    folds: np.ndarray,
    track: Tracking,
) -> dict[str, object]:
    """検証予測の入力と書き込みを fold ごとに確かめる。

    - 各 fold の検証で実際に読んだシリーズが、その fold の study について規則どおりであること
    - 規則上予測すべき部位にちょうど 1 回書き込み、シリーズ欠損の部位には書き込んでいないこと
    """
    routing: dict[str, object] = {}
    for fold in sorted(set(folds.tolist())):
        members = [studies[int(i)] for i in np.flatnonzero(folds == fold)]
        routing[f"f{fold}"] = check_series_routing(
            policy,
            series,
            counts,
            members,
            track.assignment(result.valid_scopes[fold], set(members)),
        )
    coverage = check_coverage(expected_writes(policy, series, counts, studies), result.writes, 1)
    return {"routing": routing, "coverage": coverage}


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    q = np.quantile(np.asarray(values), [0.5, 0.9, 0.99])
    return {"n": len(values), "median": float(q[0]), "p90": float(q[1]), "p99": float(q[2])}


__all__ = [
    "Ablation",
    "Classifier",
    "Recipe",
    "Result",
    "check_validation",
    "run_crop",
    "run_whole",
]
