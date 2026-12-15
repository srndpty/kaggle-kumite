"""選定した run の fold モデルで、DICOM から提出ファイルを作る（Kaggle Notebook とローカル再生で共有）。

各 fold のモデル（crop 方式なら同じ fold の局所化器と分類器の組）で予測し、補正前の確率を fold 平均してから、
レシピが補正を含むときは p ∝ w·q をかけ、脊柱管の後処理の倍率が 1 でなければそれもかける。
左右共有の分類器は、右側を反転した切り出しで予測する。必要なシリーズが無い (study, 条件群) は、学習データ全体の
部位別頻度で埋める。
"""

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dicom_io import KINDS, read_series
from labels import GROUPS, LEVELS, LOCATIONS, SEVERITIES, read_labels
from nets import Localizer
from pipeline import (
    ALL_CHANNELS,
    CROP_CHANNELS,
    CROP_CONTEXT,
    CROP_OUT,
    GROUP_INDEX,
    SIDED,
    WHOLE_DEPTH,
    WHOLE_OUT,
    Tracking,
    classifier_for,
    crop_inputs,
    finalize,
    level_outputs,
    localizer_inputs,
    predict_classifier,
    predict_points,
    predict_sides,
    prior,
    whole_inputs,
)
from routing import ROUTES, check_coverage, expected_writes

COLUMNS = ["row_id", *SEVERITIES]


class DicomSource:
    """テスト study の DICOM を必要になったときに読み、メモリに保持する。"""

    def __init__(self, images: Path, kinds: Mapping[tuple[int, int], str]) -> None:
        self.images, self.kinds = images, kinds
        self.loaded: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def series(self, study: int, series: int) -> tuple[np.ndarray, np.ndarray]:
        key = (study, series)
        if key not in self.loaded:
            read = read_series(self.images / str(study) / str(series), self.kinds[key])
            self.loaded[key] = (read.pixels, read.geometry)
        return self.loaded[key]


def read_test_series(
    path: Path,
) -> tuple[dict[int, dict[str, list[int]]], dict[tuple[int, int], str]]:
    table: dict[int, dict[str, list[int]]] = {}
    kinds: dict[tuple[int, int], str] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            study, sid, kind = (
                int(row["study_id"]),
                int(row["series_id"]),
                row["series_description"],
            )
            if kind not in KINDS or (study, sid) in kinds:
                raise ValueError(f"テストのシリーズ一覧が不正です: {row}")
            kinds[(study, sid)] = kind
            table.setdefault(study, {}).setdefault(kind, []).append(sid)
    return {s: {k: sorted(v) for k, v in d.items()} for s, d in table.items()}, kinds


def predict_raw(
    recipe: Mapping[str, object],
    states: Mapping[str, Mapping[str, torch.Tensor]],
    studies: Sequence[int],
    series: Mapping[int, Mapping[str, list[int]]],
    counts: Mapping[tuple[int, int], int],
    source: Tracking,
    fallback: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """全 fold の平均確率 (studies, 25, 3)、部位ごとの書き込み回数、fold 数。

    予測できない (study, 条件群) は fallback (25, 3)。
    """
    folds = sorted({int(name.split("/")[0][1:]) for name in states})
    total = np.zeros((len(studies), len(LOCATIONS), 3))
    writes = np.zeros((len(studies), len(LOCATIONS)), dtype=int)
    if recipe["mode"] == "whole":
        for group in GROUPS:
            x, keep = whole_inputs(source, series, counts, studies, group)
            if not keep:  # 対象シリーズが全 study で欠損: この条件群は頻度予測のまま
                continue
            for fold in folds:
                model = classifier_for(group, WHOLE_DEPTH[ROUTES[group]], None, crop=False)
                model.load_state_dict(states[f"f{fold}/{group}"], strict=True)
                probs = predict_classifier(model, x, out=WHOLE_OUT, frac=1.0)
                total[np.ix_(keep, GROUP_INDEX[group])] += probs / len(folds)
                writes[np.ix_(keep, GROUP_INDEX[group])] += 1
    else:
        all_kinds = recipe["policy"] == "crop_all"
        xl, keep, geometries = localizer_inputs(source, series, counts, studies)
        # Sagittal T2 が全 study で欠損なら位置を予測できないので、全条件群が頻度予測のまま
        for fold in folds if keep else ():
            localizer = Localizer(None)
            localizer.load_state_dict(states[f"f{fold}/localizer"], strict=True)
            points = np.full((len(studies), len(LEVELS), 3), np.nan)
            points[keep] = predict_points(localizer, xl, geometries)
            for group in GROUPS:
                channels = ALL_CHANNELS if all_kinds else CROP_CHANNELS[group]
                shared = bool(recipe["share_sides"]) and group in SIDED
                model = classifier_for(group, channels, None, crop=True, shared=shared)
                model.load_state_dict(states[f"f{fold}/{group}"], strict=True)
                outputs = level_outputs(group)
                for r in keep:
                    made = crop_inputs(
                        source,
                        series,
                        counts,
                        studies[r],
                        group,
                        points[r],
                        np.ones(len(LEVELS), bool),
                        all_kinds,
                    )
                    if made is None:
                        continue
                    probs = predict_sides(
                        model, made[0], group, shared, out=CROP_OUT, frac=1 / CROP_CONTEXT
                    )
                    for level, p in enumerate(probs):
                        total[r, outputs[level]] += p / len(folds)
                        writes[r, outputs[level]] += 1
    return np.where(writes[..., None] > 0, total, fallback[None]), writes, len(folds)


def write_submission(path: Path, studies: Sequence[int], probs: np.ndarray) -> None:
    rows = sorted(
        (f"{study}_{location}", probs[i, j])
        for i, study in enumerate(studies)
        for j, location in enumerate(LOCATIONS)
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for row_id, p in rows:
            writer.writerow([row_id, *(repr(float(v)) for v in p)])


@dataclass(frozen=True)
class Inference:
    """提出の確率と、照合用の入力（補正前の確率・書き込み回数の検査結果・テストのシリーズ一覧・枚数と、
    推論が実際に読んだシリーズ）。"""

    raw: np.ndarray
    coverage: dict[str, int]
    final: np.ndarray
    studies: list[int]
    series: dict[int, dict[str, list[int]]]
    counts: dict[tuple[int, int], int]
    assignment: dict[tuple[int, str, str], tuple[int, ...]]


def run(data: Path, models: Path, recipe_file: Path, output: Path) -> Inference:
    recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
    states = torch.load(models, map_location="cpu", weights_only=True)
    series, kinds = read_test_series(data / "test_series_descriptions.csv")
    studies = sorted(series)
    counts = {
        key: len(list((data / "test_images" / str(key[0]) / str(key[1])).glob("*.dcm")))
        for key in kinds
    }
    source = Tracking(DicomSource(data / "test_images", kinds))
    fallback = prior(read_labels(data / "train.csv").grades)
    raw, writes, n_folds = predict_raw(recipe, states, studies, series, counts, source, fallback)
    coverage = check_coverage(
        expected_writes(str(recipe["policy"]), series, counts, studies), writes, n_folds
    )
    final = finalize(raw, bool(recipe["reweight"]), float(recipe["spinal_boost"]))
    write_submission(output, studies, final)
    return Inference(raw, coverage, final, studies, series, counts, source.assignment())
