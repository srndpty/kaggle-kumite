"""#063 の画像・ラベル列契約、患者分割、重み、採点。"""

from pathlib import Path

import numpy as np
import pandas as pd

from kumite.checks import validate_multilabel_probabilities
from kumite.crossfit import folds_to_splits, split_roles
from kumite.group_folds import multilabel_group_folds
from kumite.multilabel_folds import validate_unit_folds
from kumite.provenance import array_sha256
from kumite.ranking import auc_pair_counts

ROOT = Path(__file__).resolve().parents[1]
UID = "StudyInstanceUID"
PATIENT = "PatientID"
LABELS = (
    "ETT - Abnormal",
    "ETT - Borderline",
    "ETT - Normal",
    "NGT - Abnormal",
    "NGT - Borderline",
    "NGT - Incompletely Imaged",
    "NGT - Normal",
    "CVC - Abnormal",
    "CVC - Borderline",
    "CVC - Normal",
    "Swan Ganz Catheter Present",
)
SEED = 42
FOLDS = 3


def validate_table(frame: pd.DataFrame, *, training: bool) -> None:
    expected = [UID, *LABELS] + ([PATIENT] if training else [])
    if frame.empty or list(frame.columns) != expected:
        raise ValueError("画像 ID またはラベル列の順序が不正")
    for name in [UID, PATIENT] if training else [UID]:
        if frame[name].isna().any() or frame[name].astype(str).str.strip().eq("").any():
            raise ValueError(f"{name} が欠損")
    if not frame[UID].is_unique:
        raise ValueError("画像 ID の重複")
    if training:
        validate_labels(frame[list(LABELS)].to_numpy())


def validate_labels(y: np.ndarray) -> None:
    if y.ndim != 2 or y.shape[1] != len(LABELS) or not len(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("11 列の二値ラベルが必要")


def both_classes(y: np.ndarray) -> np.ndarray:
    validate_labels(y)
    counts = y.sum(axis=0, dtype=np.int64)
    for label, n in zip(LABELS, counts, strict=True):
        if n == 0 or n == len(y):
            raise ValueError(f"正負が揃わないラベル: {label}")
    return counts


def validate_split(patients: np.ndarray, y: np.ndarray, folds: np.ndarray) -> str:
    validate_labels(y)
    if patients.shape != (len(y),) or folds.shape != (len(y),):
        raise ValueError("患者・ラベル・分割の行数が不一致")
    splits = folds_to_splits(folds)
    validate_unit_folds(patients, folds, splits, n_splits=FOLDS, unit_name="患者")
    for tr, va in splits:
        both_classes(y[tr])
        both_classes(y[va])
    return array_sha256(split_roles(len(y), splits))


def patient_groups(patients: list[str], hashes: list[str]) -> list[str]:
    """同一患者・同一 JPEG の推移閉包をとり、分割不能な単位を返す。"""
    parent = {p: p for p in patients}
    owners: dict[str, str] = {}

    def find(p: str) -> str:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    for patient, digest in zip(patients, hashes, strict=True):
        owner = owners.setdefault(digest, patient)
        parent[find(patient)] = find(owner)
    return [find(p) for p in patients]


def make_folds(frame: pd.DataFrame, hashes: list[str]) -> np.ndarray:
    validate_table(frame, training=True)
    patients = frame[PATIENT].astype(str).to_numpy()
    y = frame[list(LABELS)].to_numpy()
    groups = patient_groups(patients.tolist(), hashes)
    folds = multilabel_group_folds(groups, y.astype(bool), n_folds=FOLDS, seed=SEED)
    validate_split(patients, y, folds)
    return folds


def positive_weights(y: np.ndarray, folds: np.ndarray, valid_fold: int) -> np.ndarray:
    """事前に固定した分割の学習画像だけを使う。"""
    if (
        valid_fold not in range(FOLDS)
        or folds.shape != (len(y),)
        or set(np.unique(folds)) != set(range(FOLDS))
    ):
        raise ValueError("fold の指定が不正")
    train = y[folds != valid_fold]
    n = both_classes(train)
    return np.sqrt((len(train) - n) / n)


def checked_predictions(frame: pd.DataFrame, expected_ids: np.ndarray) -> np.ndarray:
    validate_table(frame, training=False)
    if not np.array_equal(frame[UID].to_numpy(), expected_ids):
        raise ValueError("予測の画像 ID が原順と不一致")
    values = frame[list(LABELS)].to_numpy(dtype=np.float64)
    validate_multilabel_probabilities(values, len(expected_ids), len(LABELS))
    return values


def label_auc(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    both_classes(y)
    validate_multilabel_probabilities(pred, len(y), len(LABELS))
    scores = []
    for truth, score in zip(y.T, pred.T, strict=True):
        wins, total = auc_pair_counts(score[truth == 1], score[truth == 0])
        scores.append(wins / total)
    return np.array(scores)


def macro_auc(y: np.ndarray, pred: np.ndarray) -> float:
    return float(label_auc(y, pred).mean())
