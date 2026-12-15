"""#067 の正解表を study × 25 部位の重症度配列に変換する。"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONDITIONS = (
    "spinal_canal_stenosis",
    "left_neural_foraminal_narrowing",
    "right_neural_foraminal_narrowing",
    "left_subarticular_stenosis",
    "right_subarticular_stenosis",
)
LEVELS = ("l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1")
LOCATIONS = tuple(f"{condition}_{level}" for condition in CONDITIONS for level in LEVELS)
SEVERITIES = ("normal_mild", "moderate", "severe")
# train.csv の表記と SEVERITIES の添字の対応。空欄は採点対象外（-1）。
LABEL_INDEX = {"Normal/Mild": 0, "Moderate": 1, "Severe": 2}
MISSING = -1
# 公式指標の 3 つの条件群。左右の椎間孔・外側陥凹はそれぞれ 1 群にまとめて採点される。
GROUPS = ("spinal", "foraminal", "subarticular")


def group_of(location: str) -> str:
    for group in GROUPS:
        if group in location:
            return group
    raise ValueError(f"条件群を特定できない部位です: {location}")


GROUP_MASKS = {
    group: np.array([group_of(location) == group for location in LOCATIONS]) for group in GROUPS
}


@dataclass(frozen=True)
class Labels:
    """study 順の正解。`grades[i, j]` は study i・部位 LOCATIONS[j] の重症度添字。"""

    study_ids: tuple[int, ...]
    grades: np.ndarray

    def row_ids(self) -> list[str]:
        return [f"{study}_{location}" for study in self.study_ids for location in LOCATIONS]


def read_labels(path: Path) -> Labels:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or tuple(reader.fieldnames) != ("study_id", *LOCATIONS):
            raise ValueError(f"train.csv の列が想定と異なります: {reader.fieldnames}")
        rows = list(reader)
    study_ids = tuple(int(row["study_id"]) for row in rows)
    if len(set(study_ids)) != len(study_ids):
        raise ValueError("train.csv に重複した study_id があります")
    grades = np.full((len(rows), len(LOCATIONS)), MISSING, dtype=np.int8)
    for i, row in enumerate(rows):
        for j, location in enumerate(LOCATIONS):
            value = row[location]
            if value:
                if value not in LABEL_INDEX:
                    raise ValueError(f"未知の重症度ラベルです: {value}")
                grades[i, j] = LABEL_INDEX[value]
    order = np.argsort(study_ids)
    return Labels(tuple(study_ids[i] for i in order), grades[order])
